"""Fresh MNIST trajectories. Run as python scripts/mnist_fresh.py from the project root."""
import argparse
from collections import deque
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/mnist_reproduction/fresh"
PLAN = OUT / "protocol.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    raw = path.read_bytes()
    if path.suffix in (".json", ".py"):
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


P = read(PLAN)
OLD = ROOT / P["weights"]
GRID = np.unique(np.rint(np.linspace(1, P["timesteps"], P["grid_points"])).astype(int))
TEST = ("A", "B", "C")


def load_snapshot():
    """Verify the archived Python sources before importing the original reporting code."""
    snapshot = ROOT / ".cache" / ("mnist-reproduction-" + P["source"][:7])
    records = subprocess.check_output(
        ["git", "ls-tree", "-r", P["source"], "scripts", "src"], cwd=ROOT, text=True)
    for line in records.splitlines():
        meta, key = line.split("\t")
        raw = (snapshot / key).read_bytes().replace(b"\r\n", b"\n")
        blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
        if meta.split()[-1] != blob:
            raise ValueError(f"Restore the pinned archive before running ({key}).")
    sys.path.insert(0, str(snapshot))


def verify_inputs():
    new = []
    for first, size in P["cohorts"].values():
        if size % 20:
            raise ValueError("Each digit must have an even number of candidates.")
        new.extend(range(first, first + size))
    old = np.loadtxt(OLD / "labels.csv", delimiter=",", skiprows=1, usecols=0, dtype=int)
    if len(set(new)) != len(new) or np.intersect1d(old, new).size:
        raise ValueError("Overlapping generation seeds.")
    for name, expected in P["sha256"].items():
        path = (OLD if name.endswith(".pt") else ROOT) / name
        if sha(path) != expected:
            raise ValueError(f"Input hash mismatch for {name}")
    original = read(OLD / "protocol.json")
    for field in ("timesteps", "base", "window", "bootstrap"):
        if P[field] != original[field]:
            raise ValueError(f"Protocol mismatch for {field}")
    if P["training_seed"] != original["seed"] or P["reference"] != read(OLD / "reference.json")["speciation_reverse_step"]:
        raise ValueError("Wrong training run or covariance reference.")


@torch.inference_mode()
def sample_batch(model, judge, diffusion, ids, first):
    from src.config import NULL_CLASS
    from src.proposal_sampling import advance, generator

    y = torch.as_tensor(ids % 10, device=diffusion.device, dtype=torch.long)
    streams = [generator(diffusion.device, seed) for seed in first + ids]

    def draw():
        return torch.stack([torch.randn((1, 28, 28), device=y.device, generator=g) for g in streams])

    x = draw()
    window = deque(maxlen=P["window"])
    hal, strength = [], []
    for t in reversed(range(diffusion.T)):
        tt = torch.full_like(y, t)
        eps = model(x, tt, y)
        window.append(diffusion.x0_from_eps(x, t, eps))
        if len(window) == P["window"]:
            hal.append(torch.stack(tuple(window)).var(0, unbiased=False).flatten(1).mean(1))
        else:
            hal.append(torch.full_like(y, torch.nan, dtype=x.dtype))
        if diffusion.T - t in GRID:
            uncond = model(x, tt, torch.full_like(y, NULL_CLASS))
            strength.append((eps - uncond).square().flatten(1).mean(1).sqrt())
        x = advance(diffusion, x, t, eps, draw() if t else None)

    final = x.clamp(-1, 1)
    probs = judge(final).softmax(1)
    return dict(seeds=first + ids, digits=ids % 10, pred=probs.argmax(1).cpu().numpy(),
                probability=probs.gather(1, y[:, None]).squeeze(1).cpu().numpy(),
                images=((final[:, 0] + 1) * 127.5).round().byte().cpu().numpy(),
                hal=torch.stack(hal, 1).cpu().numpy(), strength=torch.stack(strength, 1).cpu().numpy())


def smoke_parity(model, judge, diffusion, data):
    from src.proposal_sampling import observe

    cfg = SimpleNamespace(**read(OLD / "protocol.json"))
    cfg.seed = int(data["seeds"][0]) - 100000
    original = observe(model, judge, diffusion, np.arange(len(data["seeds"])), cfg, read(OLD / "reference.json"))
    for field in ("seeds", "digits", "images", "pred", "probability"):
        np.testing.assert_array_equal(data[field], original[field])
    np.testing.assert_array_equal(data["hal"], original["signals"][:, :, 0])
    np.testing.assert_array_equal(data["strength"], original["signals"][:, GRID - 1, 1])


def check(data, name):
    start, count = P["cohorts"][name]
    np.testing.assert_array_equal(data["seeds"], start + np.arange(count))
    np.testing.assert_array_equal(data["digits"], np.arange(count) % 10)
    if data["images"].shape != (count, 28, 28) or data["hal"].shape != (count, P["timesteps"]):
        raise ValueError("Incomplete trajectories.")
    if data["strength"].shape != (count, len(GRID)) or not np.isfinite(data["strength"]).all():
        raise ValueError("Invalid condition scores.")
    warmup = P["window"] - 1
    if not np.isnan(data["hal"][:, :warmup]).all() or not np.isfinite(data["hal"][:, warmup:]).all():
        raise ValueError("Invalid Hal window.")
    if not np.isfinite(data["probability"]).all() or not np.isin(data["pred"], np.arange(10)).all():
        raise ValueError("Invalid classifier outputs.")


def load(name):
    path = OUT / f"{name}.npz"
    run = read(OUT / f"{name}_run.json")
    if run["protocol_sha256"] != sha(PLAN) or run["archive_sha256"] != sha(path):
        raise ValueError("Protocol or archive changed.")
    with np.load(path) as archive:
        data = dict(archive)
    check(data, name)
    return data


def sample(name):
    from src import utils
    from src.config import DiffusionConfig
    from src.diffusion import Diffusion
    from src.models import ConditionalUNet, LeNet5

    verify_inputs()
    if name != "smoke":
        load("smoke")
        if not read(OUT / "smoke_run.json")["exact_parity"]:
            raise ValueError("Run the parity smoke check first.")
    if name in TEST:
        gate = read(OUT / "validation_gate.json")
        if gate["protocol_sha256"] != sha(PLAN) or gate["validation_sha256"] != sha(OUT / "validation.npz"):
            raise ValueError("Invalid validation gate.")
    path = OUT / f"{name}.npz"
    record = OUT / f"{name}_run.json"
    if path.exists() or record.exists():
        raise FileExistsError(f"Refusing to overwrite cohort {name}. Use a clean output directory.")
    first, count = P["cohorts"][name]
    utils.GPU_LOCK = ROOT / "results/GPU.lock"
    with utils.gpu_lock(f"MNIST fresh {name}"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for the frozen RNG protocol.")
        info = utils.run_info()
        info.update(command=f"python -u scripts/mnist_fresh.py sample {name}", cohort=name,
                    protocol_sha256=sha(PLAN), sampler_sha256=sha(Path(__file__)),
                    seed_first=first, seed_last=first + count - 1, count=count, numpy=np.__version__)
        if name in TEST:
            info["gate_sha256"] = sha(OUT / "validation_gate.json")
        torch.cuda.reset_peak_memory_stats()
        diffusion = Diffusion(DiffusionConfig(timesteps=P["timesteps"], base_channels=P["base"]), torch.device("cuda"))
        model, judge = ConditionalUNet(P["base"]), LeNet5()
        for net, key in [(model, "ddpm"), (judge, "judge")]:
            net.load_state_dict(torch.load(OLD / f"{key}.pt", map_location="cpu", weights_only=True)["weights"])
            net.cuda().eval()
        torch.cuda.synchronize()
        start = perf_counter()
        chunks = []
        for offset in range(0, count, P["batch"]):
            ids = np.arange(offset, min(offset + P["batch"], count))
            chunks.append(sample_batch(model, judge, diffusion, ids, first))
            if (offset + len(ids)) % 100 == 0 or offset + len(ids) == count:
                print(f"{name} {offset + len(ids)}/{count} in {perf_counter() - start:.2f}s", flush=True)
        torch.cuda.synchronize()
        info["sample_seconds"] = perf_counter() - start
        data = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
        check(data, name)
        if name == "smoke":
            smoke_parity(model, judge, diffusion, data)
            info["exact_parity"] = True
            info["seconds_including_parity"] = perf_counter() - start
        info.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
    np.savez_compressed(path, **data)
    info.update(archive_sha256=sha(path), archive_bytes=path.stat().st_size,
                finished=datetime.now().isoformat(timespec="seconds"))
    save(record, info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sample"])
    parser.add_argument("cohort", choices=P["cohorts"])
    args = parser.parse_args()
    load_snapshot()
    sample(args.cohort)
