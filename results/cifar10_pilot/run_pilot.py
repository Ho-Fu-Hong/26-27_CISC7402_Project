"""Train and preview the pilot from a copy inside the pinned source snapshot."""

import argparse
import hashlib
import json
import math
import os
from collections import deque
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src import utils
from src.config import NULL_CLASS, DiffusionConfig
from src.data import load_cifar10
from src.proposal_sampling import advance, generator
from src.train import train_ddpm


@torch.inference_mode()
def sample(model, diffusion, sample_ids, scale, *, class_ids=None, hal_records=None, hal_window=10,
           noise_scale=1.0, cfg_final=None, clip_denoised=False):
    device = diffusion.device
    if class_ids is None:
        classes = torch.arange(len(sample_ids), device=device) % 10
    else:
        if len(class_ids) != len(sample_ids):
            raise ValueError("Each sampling seed requires one class ID.")
        classes = torch.as_tensor(class_ids, device=device, dtype=torch.long)
    streams = [generator(device, seed) for seed in sample_ids]

    def noise():
        return torch.stack([torch.randn((3, 32, 32), generator=rng, device=device) for rng in streams])

    x = noise()
    window = deque(maxlen=hal_window) if hal_records is not None else None
    last_step = max(diffusion.T - 1, 1)
    for t in reversed(range(diffusion.T)):
        guidance = scale if cfg_final is None else scale + (cfg_final - scale) * (diffusion.T - 1 - t) / last_step
        times = torch.full_like(classes, t)
        estimate = model(x, times, classes)
        if guidance != 1:
            unconditioned = model(x, times, torch.full_like(classes, NULL_CLASS))
            estimate = unconditioned + guidance * (estimate - unconditioned)
        if window is not None or clip_denoised:
            clean = diffusion.x0_from_eps(x, t, estimate)
        if window is not None:
            window.append(clean)
            reverse_step = diffusion.T - t
            if len(window) == hal_window and reverse_step in hal_records:
                variance = torch.stack(tuple(window)).var(dim=0, unbiased=False)
                hal_records[reverse_step] = variance.flatten(1).mean(1)
        if clip_denoised:
            estimate = (x - diffusion.sqrt_abar[t] * clean.clamp(-1, 1)) / diffusion.sqrt_1m_abar[t]
        innovation = noise() if t else None
        if t and noise_scale != 1.0:
            innovation = innovation * noise_scale
        x = advance(diffusion, x, t, estimate, innovation)

    if not torch.isfinite(x).all():
        raise RuntimeError("The generated RGB samples contain non-finite values.")
    return ((x.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()


def draw_previews(path, previews, classes, per_class):
    fig, axes = plt.subplots(len(previews) * per_class, len(classes), figsize=(13, 1.45 * len(previews) * per_class),
                             squeeze=False, layout="constrained")
    fig.suptitle("CIFAR-10 generated previews by requested class", fontweight="bold")
    for row, ax_row in enumerate(axes):
        scale, images = previews[row // per_class]
        offset = (row % per_class) * len(classes)
        for class_index, ax in enumerate(ax_row):
            ax.imshow(images[offset + class_index], interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if row == 0:
                ax.set_title(classes[class_index], fontsize=9)
        if row % per_class == 0:
            ax_row[0].set_ylabel(f"CFG {scale:g}", fontsize=9)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def draw_loss(path, metrics):
    steps = [row["step"] for row in metrics["loss_log"]]
    losses = [row["loss"] for row in metrics["loss_log"]]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(steps, losses, ".-", color="#007c76")
    ax.set(title="CIFAR-10 conditional DDPM training", xlabel="Training update", ylabel="Mini-batch loss")
    ax.grid(alpha=0.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--protocol", default="protocol.json")
    args = parser.parse_args()
    root = Path(os.environ["CISC7402_CIFAR_PILOT_ROOT"])
    result_root = root / "results" / "cifar10_pilot"
    protocol = json.loads((result_root / args.protocol).read_text())
    split = json.loads((root / "data" / "splits" / "cifar10_split.json").read_text())
    out = result_root / (protocol.get("smoke_output", "smoke") if args.smoke else protocol.get("output", "seed0"))
    if (out / "ddpm.pt").exists():
        raise FileExistsError(f"The output already contains trained weights: {out / 'ddpm.pt'}")
    if not torch.cuda.is_available():
        raise RuntimeError("The project environment does not have CUDA available.")
    out.mkdir(parents=True, exist_ok=True)
    utils.GPU_LOCK = root / "results" / "GPU.lock"
    seed = protocol["training_seed"]
    updates = protocol["smoke_updates" if args.smoke else "training_updates"]
    per_class = 1 if args.smoke else protocol["samples_per_class"]
    utils.seed_everything(seed)
    device = torch.device("cuda")
    cfg = DiffusionConfig(timesteps=protocol["timesteps"], base_channels=protocol["base_channels"],
                          image_channels=protocol["image_channels"])
    train_set = load_cifar10(root / "data" / "raw")
    if len(train_set) != split["ddpm_train"]["count"] or train_set[0][0].shape != (3, 32, 32):
        raise RuntimeError("The dataset does not match the fixed CIFAR-10 training split and RGB shape.")
    print(f"{len(train_set):,} RGB training images | {updates:,} updates | {torch.cuda.get_device_name(0)}", flush=True)
    with utils.gpu_lock("CIFAR-10 pilot smoke" if args.smoke else "CIFAR-10 pilot"):
        ema, diffusion, metrics = train_ddpm(cfg, device, steps=updates, batch_size=protocol["batch_size"],
                                              lr=protocol["learning_rate"], seed=seed, train_set=train_set)
        if not all(math.isfinite(row["loss"]) for row in metrics["loss_log"]):
            raise RuntimeError("The DDPM training loss is non-finite.")
        checkpoint = out / "ddpm.pt"
        torch.save({"state_dict": ema.state_dict(), "config": asdict(cfg)}, checkpoint)
        preview_start = protocol.get("sample_seed_start")
        sample_ids = [] if preview_start is None else list(range(preview_start, preview_start + 10 * per_class))
        previews = []
        for scale in protocol["cfg_scales"]:
            print(f"Sampling {len(sample_ids)} RGB previews at CFG {scale:g}", flush=True)
            previews.append((scale, sample(ema, diffusion, sample_ids, scale)))
        metrics["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)

    if previews:
        draw_previews(out / "generated_previews.png", previews, train_set.classes, per_class)
    draw_loss(out / "training_loss.png", metrics)
    info = utils.run_info({"source_commit": protocol["source_commit"], "training_seed": seed,
                           "smoke": args.smoke, "train_samples": len(train_set), "sample_seeds": sample_ids,
                           "cfg_scales": protocol["cfg_scales"], "diffusion_config": asdict(cfg),
                           "metrics": metrics, "training_protocol": args.protocol,
                           "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
    info["command"] = f"python -u -m run_pilot --protocol {args.protocol}" + (" --smoke" if args.smoke else "")
    utils.write_json(out / "run.json", info)
    print(f"Complete. {updates:,} updates in {metrics['train_seconds']:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
