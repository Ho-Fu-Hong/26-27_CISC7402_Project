"""Train additional generators and a validation-selected judge for the matched MNIST study."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from scripts.mnist_fresh import read, save, sha
from src.config import DiffusionConfig, RESULTS_DIR, ROOT
from src.data import get_subsets, loader
from src.models import ConditionalUNet, LeNet5, ResNet18MNIST
from src.train import accuracy, train_classifier, train_ddpm
from src.utils import gpu_lock, seed_everything

OUT = RESULTS_DIR / "mnist_robustness"
PLAN = OUT / "protocol.json"
P = read(PLAN)
OLD = ROOT / P["baseline"]
GRID = np.unique(np.rint(np.linspace(1, P["timesteps"], P["grid_points"])).astype(int))
STEP = P["primary_step"]
INDEX = int(np.flatnonzero(GRID == STEP)[0])
SEEDS = P["train_seeds"]
DC = DiffusionConfig(timesteps=P["timesteps"], base_channels=P["base"])


def verify_inputs():
    original = read(ROOT / P["baseline_sha_source"])
    for name, expected in original["sha256"].items():
        if sha((OLD if name.endswith(".pt") else ROOT) / name) != expected:
            raise ValueError(f"Unexpected input {name}")
    used = set(np.loadtxt(OLD / "labels.csv", delimiter=",", skiprows=1, usecols=0, dtype=int))
    for start, count in [*original["cohorts"].values(), (P["smoke"]["first_seed"], P["sampling_batch"]),
                         P["fit"], P["evaluation"]]:
        if used.intersection(range(start, start + count)) or count % 10:
            raise ValueError("Generation seeds overlap or are unbalanced.")
        used.update(range(start, start + count))


def manifest(command):
    if not torch.cuda.is_available():
        raise RuntimeError("The matched CUDA protocol requires a GPU.")
    torch.cuda.reset_peak_memory_stats()
    return dict(command=command, started=datetime.now().isoformat(timespec="seconds"),
                protocol_sha256=sha(PLAN), torch=str(torch.__version__), cuda=torch.version.cuda,
                python=platform.python_version(), numpy=np.__version__, gpu=torch.cuda.get_device_name(0))


def finish(info, path, start):
    torch.cuda.synchronize()
    info.update(elapsed_seconds=time.perf_counter() - start,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                finished=datetime.now().isoformat(timespec="seconds"))
    save(path, info)
    print(path.name, "seconds", round(info["elapsed_seconds"], 2),
          "reserved MiB", info["peak_reserved_bytes"] // (2**20), flush=True)


def require_run(stem):
    run = read(OUT / f"{stem}.json")
    if run["protocol_sha256"] != sha(PLAN):
        raise ValueError(f"Protocol mismatch for {stem}")
    return run


def restore(network, path, expected):
    if sha(path) != expected:
        raise ValueError(f"Checkpoint mismatch for {path.name}")
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["weights"])
    return network.cuda().eval()


def networks(seed):
    original = read(ROOT / P["baseline_sha_source"])["sha256"]
    judge = restore(LeNet5(), OLD / "judge.pt", original["judge.pt"])
    if seed == SEEDS[0]:
        ddpm = restore(ConditionalUNet(P["base"]), OLD / "ddpm.pt", original["ddpm.pt"])
    else:
        name = f"ddpm_{seed}"
        ddpm = restore(ConditionalUNet(P["base"]), OUT / f"{name}.pt", require_run(name)["checkpoint_sha256"])
    run = require_run("resnet18")
    if run["metrics"]["val_acc"] < 0.97:
        raise ValueError("Secondary judge failed validation.")
    resnet = restore(ResNet18MNIST(), OUT / "resnet18.pt", run["checkpoint_sha256"])
    return ddpm, judge, resnet


def train_one(kind, seed, smoke):
    name = "resnet18" if kind == "judge" else f"ddpm_{seed}"
    if smoke:
        name = "smoke_" + name
    path = OUT / f"{name}.json"
    weights = OUT / f"{name}.pt"
    if path.exists() or weights.exists():
        raise FileExistsError(f"Use a clean study directory for {name}")
    action = "smoke" if smoke else ("judge" if kind == "judge" else str(seed))
    start = time.perf_counter()
    info = manifest(f"python -u -m scripts.mnist_robustness {action}")
    seed_everything(seed)
    if kind == "judge":
        model, metrics = train_classifier(
            "resnet18", "cuda", epochs=P["resnet_epochs"], batch_size=P["resnet_batch"],
            lr=P["resnet_lr"], max_steps=P["smoke"]["updates"] if smoke else None,
            seed=seed, evaluate_test=False, on_epoch=lambda record: print(json.dumps(record), flush=True))
        _, val, _ = get_subsets(include_test=False)
        selected = accuracy(model, loader(val, 512, shuffle=False), "cuda")
        history = [entry["val_acc"] for entry in metrics["epoch_history"]]
        if selected != max(history) or history.index(selected) + 1 != metrics["best_epoch"]:
            raise ValueError("Restored checkpoint does not match validation selection.")
        info["restored_validation_accuracy"] = selected
    else:
        steps = P["smoke"]["updates"] if smoke else P["train_updates"]
        model, _, metrics = train_ddpm(DC, "cuda", steps, P["train_batch"], P["learning_rate"], P["ema_decay"], seed)
    if not smoke:
        torch.save({"weights": model.cpu().state_dict()}, weights)
        info["checkpoint_sha256"] = sha(weights)
    info.update(training_seed=seed, metrics=metrics)
    finish(info, path, start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "judge", *map(str, SEEDS[1:])])
    action = parser.parse_args().action
    verify_inputs()
    with gpu_lock("MNIST robustness training " + action):
        smoke = P["smoke"]
        if action == "smoke":
            train_one("judge", smoke["judge_seed"], True)
            train_one("generator", smoke["model_seed"], True)
        elif action == "judge":
            require_run("smoke_resnet18")
            train_one("judge", P["resnet_seed"], False)
        else:
            require_run(f"smoke_ddpm_{smoke['model_seed']}")
            train_one("generator", int(action), False)


if __name__ == "__main__":
    main()
