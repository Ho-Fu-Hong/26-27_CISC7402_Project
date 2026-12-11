"""Continue the frozen RGB DDPM and save EMA checkpoints for the quality validation."""

import argparse
import copy
import hashlib
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from blind_hal import read_json, write_json
from src import utils
from src.config import DiffusionConfig
from src.data import load_cifar10, loader
from src.diffusion import Diffusion
from src.models import ConditionalUNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--protocol", default="quality_protocol.json")
    args = parser.parse_args()
    root = Path(os.environ["CISC7402_CIFAR_PILOT_ROOT"])
    result_root = root / "results/cifar10_pilot"
    protocol = read_json(result_root / args.protocol)
    previous = result_root / protocol["baseline_dir"] / "ddpm.pt"
    if hashlib.sha256(previous.read_bytes()).hexdigest() != protocol["baseline_sha256"]:
        raise ValueError("The baseline checkpoint does not match the locked protocol.")
    out = result_root / protocol.get("work_dir", "quality_improvement") / ("training_smoke" if args.smoke else "models")
    milestones = [20] if args.smoke else protocol["additional_checkpoints"]
    if any((out / f"plus{step}" / "ddpm.pt").exists() for step in milestones):
        raise FileExistsError("An output checkpoint already exists for this run.")
    if not torch.cuda.is_available():
        raise RuntimeError("RGB continuation requires CUDA.")

    state = torch.load(previous, map_location="cpu", weights_only=True)
    cfg = DiffusionConfig(**state["config"])
    model = ConditionalUNet(base=cfg.base_channels, image_channels=cfg.image_channels)
    model.load_state_dict(state["state_dict"], strict=True)
    dataset = load_cifar10(root / "data/raw")
    if len(dataset) != read_json(root / "data/splits/cifar10_split.json")["ddpm_train"]["count"]:
        raise ValueError("The CIFAR-10 training split does not match the protocol.")
    weights = None
    if "bird_sampling_weight" in protocol:
        bird = dataset.classes.index("bird")
        weights = torch.ones(len(dataset), dtype=torch.float64)
        weights[torch.as_tensor(dataset.targets) == bird] = protocol["bird_sampling_weight"]
        if not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("All CIFAR-10 training weights must be finite and positive.")

    utils.GPU_LOCK = root / "results/GPU.lock"
    seed = protocol["training_seed"]
    device = torch.device("cuda")
    with utils.gpu_lock("CIFAR-10 DDPM quality continuation"):
        started = time.perf_counter()
        info = utils.run_info()
        utils.seed_everything(seed)
        model.to(device).train()
        ema = copy.deepcopy(model).eval()
        diffusion = Diffusion(cfg, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=protocol["initial_lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=milestones[-1], eta_min=protocol["final_lr"])
        step, epoch, loss_log = 0, 0, []
        bird_exposures, all_exposures = 0, 0
        batch_size = protocol["training_batch_size"]
        while step < milestones[-1]:
            if weights is None:
                batches = loader(dataset, batch_size, shuffle=True, seed=seed + epoch)
            else:
                generator = torch.Generator().manual_seed(seed + epoch)
                sampler = WeightedRandomSampler(weights, len(dataset), generator=generator)
                batches = DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True)
            for images, labels in batches:
                if weights is not None:
                    bird_exposures += int((labels == bird).sum())
                    all_exposures += len(labels)
                loss = diffusion.loss(model, images.to(device), labels.to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                with torch.no_grad():
                    for average, parameter in zip(ema.parameters(), model.parameters()):
                        average.lerp_(parameter, 0.001)
                step += 1
                if step % 200 == 0 or step in milestones:
                    value = loss.item()
                    if not math.isfinite(value):
                        raise RuntimeError("The DDPM continuation produced non-finite loss.")
                    loss_log.append({"step": step, "loss": value})
                    print(f"Additional DDPM updates {step}/{milestones[-1]} | loss {value:.5f}", flush=True)
                if step in milestones:
                    path = out / f"plus{step}" / "ddpm.pt"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"config": state["config"], "state_dict": ema.state_dict()}, path)
                    info.update(source_commit=protocol["source_commit"], protocol=args.protocol,
                                baseline_sha256=protocol["baseline_sha256"], training_seed=seed,
                                additional_updates=step, smoke=args.smoke, loss_log=loss_log,
                                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                elapsed_seconds=round(time.perf_counter() - started, 2))
                    if weights is not None:
                        info.update(bird_exposures=bird_exposures, all_exposures=all_exposures)
                    write_json(path.with_name("run.json"), info)
                if step == milestones[-1]:
                    break
            epoch += 1


if __name__ == "__main__":
    main()
