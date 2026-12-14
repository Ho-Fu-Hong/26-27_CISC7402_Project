"""Continue the verified CIFAR-10 EMA on the local training split using the pinned RGB code."""
import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/cifar_rms"
PLAN = OUT / "protocol.json"
SNAP = ROOT / ".cache/cifar10-30f3988"
SPLIT = ROOT / "data/splits/cifar10_split.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    data = path.read_bytes()
    if path.suffix in (".json", ".py", ".csv", ".txt"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


P = read(PLAN)


def pinned():
    files = subprocess.check_output(["git", "ls-tree", "-r", P["source"], "src"], cwd=ROOT, text=True)
    for row in files.splitlines():
        meta, file = row.split("\t")
        blob = (SNAP / file).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha1(b"blob %d\0" % len(blob) + blob).hexdigest() != meta.split()[-1]:
            raise ValueError(f"Unexpected source {file}")
    if "src" in sys.modules:
        raise RuntimeError("Use a new process for the RGB snapshot.")
    sys.path.insert(0, str(SNAP))
    from src import utils
    utils.GPU_LOCK = ROOT / "results/GPU.lock"
    return utils


def restore(path, expected):
    from src.config import DiffusionConfig
    from src.models import ConditionalUNet
    if sha(path) != expected:
        raise ValueError("Unexpected EMA checkpoint.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = DiffusionConfig(**state["config"])
    if (cfg.base_channels, cfg.image_channels, cfg.timesteps, cfg.p_uncond) != (64, 3, 500, 0.1):
        raise ValueError("Unexpected model configuration.")
    model = ConditionalUNet(base=64, image_channels=3)
    model.load_state_dict(state["state_dict"], strict=True)
    return cfg, model, state["config"]


def start_log(command):
    if not torch.cuda.is_available():
        raise RuntimeError("This run requires CUDA.")
    torch.cuda.reset_peak_memory_stats()
    return dict(command=command, started=datetime.now().isoformat(timespec="seconds"),
                protocol_sha256=sha(PLAN), split_sha256=sha(SPLIT), torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, source=P["source"])


def finish(log, start, path):
    torch.cuda.synchronize()
    log.update(elapsed_seconds=round(time.perf_counter() - start, 3),
               reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
               allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
               finished=datetime.now().isoformat(timespec="seconds"))
    save(path, log)
    print(path.name, log["elapsed_seconds"], "seconds", log["reserved_mib"], "MiB reserved", flush=True)


def train(phase):
    utils = pinned()
    from src.data import load_cifar10, loader
    from src.diffusion import Diffusion
    conf = P["train"]
    steps = conf["smoke_updates" if phase == "smoke" else "updates"]
    weights = OUT / f"train_{phase}.pt"
    log = weights.with_suffix(".json")
    if log.exists() or weights.exists():
        raise FileExistsError(log)
    if phase == "full":
        smoke = read(OUT / "train_smoke.json")
        if (smoke["protocol_sha256"] != sha(PLAN) or smoke["script_sha256"] != sha(Path(__file__))
                or not smoke["restored"] or smoke["split_sha256"] != sha(SPLIT)):
            raise ValueError("Smoke test required for these inputs.")
    base = ROOT / P["base"]
    prior = read(base.with_name("run.json"))
    if prior["checkpoint_sha256"] != P["base_sha256"] or prior["additional_updates"] != 15000:
        raise ValueError("Unknown continuation baseline.")
    cfg, model, config = restore(base, P["base_sha256"])
    dataset = load_cifar10(ROOT / "data/raw")
    if (len(dataset) != read(SPLIT)["ddpm_train"]["count"] or dataset.classes != P["classes"]
            or not np.all(np.bincount(dataset.targets) == 5000)):
        raise ValueError("Training set mismatch.")
    with utils.gpu_lock("CIFAR-10 RMS continuation " + phase):
        start = time.perf_counter()
        info = start_log("python -u -m scripts.cifar_rms_train " + phase)
        utils.seed_everything(conf["seed"])
        model.cuda().train()
        ema = copy.deepcopy(model).eval()
        diffusion = Diffusion(cfg, torch.device("cuda"))
        opt = torch.optim.Adam(model.parameters(), lr=conf["initial_lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, conf["updates"], eta_min=conf["final_lr"])
        losses, visits = [], np.zeros(10, dtype=int)
        step = epoch = 0
        while step < steps:
            for x, y in loader(dataset, conf["batch"], shuffle=True, seed=conf["seed"] + epoch):
                visits += np.bincount(y.numpy(), minlength=10)
                loss = diffusion.loss(model, x.cuda(), y.cuda())
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss.")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                with torch.no_grad():
                    for a, b in zip(ema.parameters(), model.parameters()):
                        a.lerp_(b, 1 - conf["ema"])
                step += 1
                if step == steps or step % 250 == 0 or step == conf["smoke_updates"]:
                    losses.append(dict(step=step, loss=float(loss.detach()), next_lr=sched.get_last_lr()[0]))
                    if step == steps or step % 1000 == 0:
                        print(step, losses[-1]["loss"], flush=True)
                if step == steps:
                    break
            epoch += 1
        torch.save(dict(config=config, state_dict=ema.cpu().state_dict()), weights)
        digest = sha(weights)
        _, check, _ = restore(weights, digest)
        with torch.no_grad():
            result = check.eval()(x[:4], torch.zeros_like(y[:4]), y[:4])
            if result.shape != x[:4].shape or not torch.isfinite(result).all():
                raise ValueError("Invalid restored model.")
        info.update(script_sha256=sha(Path(__file__)), base_sha256=sha(base), checkpoint_sha256=digest,
                    seed=conf["seed"], updates=steps, samples_by_class=visits.tolist(), losses=losses,
                    restored=True, training_examples=len(dataset), config=config)
        finish(info, start, log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["smoke", "full"])
    train(parser.parse_args().phase)
