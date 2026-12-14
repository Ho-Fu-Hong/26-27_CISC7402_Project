"""Restart a fixed DDPM at three decision points with independent future noise."""
import argparse
from collections import deque
import csv
from pathlib import Path
import time

import numpy as np
import torch

from scripts.mnist_budget import B, advance, noise
from scripts.mnist_robustness import (DC, OLD, P, finish, manifest, networks, read, require_run, sha,
                                      verify_inputs)
from scripts.mnist_robustness_sample import record
from src.config import NULL_CLASS, RESULTS_DIR, ROOT
from src.diffusion import Diffusion
from src.signals import condition_strength, hal_variance
from src.utils import gpu_lock

OUT = RESULTS_DIR / "mnist_continuations"
PLAN = OUT / "protocol.json"
C = read(PLAN)
STEPS = C["checkpoints"]
N = C["parent_batch"]
G = C["siblings_per_forward"]


def stream(split, step, block, group):
    return C[split]["noise_base"] + 1000 * STEPS.index(step) + 10 * block + group


def checks():
    verify_inputs()
    if N != P["sampling_batch"] or C["model_seed"] != P["train_seeds"][0]:
        raise ValueError("Parent protocol mismatch.")
    t = read(RESULTS_DIR / "speciation/mnist_train.json")["pooled"]["ddpm_t"]
    selected = read(RESULTS_DIR / "mnist_equal_budget/selected.json")["selected"]
    if STEPS != [DC.timesteps - t, P["primary_step"], B["policies"][selected][0]]:
        raise ValueError("Unexpected decision points.")
    used = set()
    for start, count in [P["fit"], P["evaluation"], B["smoke"], B["validation"], B["confirmation"]]:
        used.update(range(start, start + count))
    for split in ("smoke", "evaluation"):
        p = C[split]
        if p["count"] % N or p["siblings"] % G:
            raise ValueError("Partial batches are not allowed.")
        seeds = list(range(p["start"], p["start"] + p["count"]))
        seeds += [stream(split, s, i, g) for s in STEPS for i in range(p["count"] // N)
                  for g in range(p["siblings"] // G)]
        if used.intersection(seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("Overlapping seeds.")
        used.update(seeds)


def predictions(models, final):
    return {name: model(final).argmax(1).cpu().numpy()
            for name, model in zip(("lenet", "resnet"), models[1:])}


@torch.inference_mode()
def parents(models, d, seeds, digits):
    """The reverse mean precedes the independent draw at index t."""
    net = models[0]
    y = torch.as_tensor(digits, device=d.device, dtype=torch.long)
    streams = [torch.Generator(device=d.device).manual_seed(int(s)) for s in seeds]
    x = noise(streams, d.device)
    window = deque(maxlen=P["hal_window"])
    states = {}
    for t in reversed(range(d.T)):
        step = d.T - t
        tt = torch.full_like(y, t)
        eps = net(x, tt, y)
        window.append(d.x0_from_eps(x, t, eps))
        if step in STEPS:
            mean = (x - d.betas[t] / d.sqrt_1m_abar[t] * eps) / d.alphas[t].sqrt()
            uncond = net(x, tt, torch.full_like(y, NULL_CLASS))
            states[step] = dict(mean=mean, hal=hal_variance(list(window)).cpu().numpy(),
                                rms=condition_strength(eps, uncond).cpu().numpy())
        x = advance(d, x, t, eps, streams)
    final = x.clamp(-1, 1)
    return states, final[:, 0].cpu().numpy(), predictions(models, final)


@torch.inference_mode()
def branch(models, d, mean, digits, step, seed):
    """Four siblings per parent in one forward batch, using a separate stream."""
    t = d.T - step
    if t < 1:
        raise ValueError("A stochastic transition is required.")
    gen = torch.Generator(device=d.device).manual_seed(seed)
    y = torch.as_tensor(digits, device=d.device, dtype=torch.long).repeat_interleave(G)
    x = mean.repeat_interleave(G, dim=0)

    def draw():
        return torch.randn(x.shape, device=d.device, generator=gen, dtype=x.dtype)

    x = x + d.betas[t].sqrt() * draw()
    for k in reversed(range(t)):
        eps = models[0](x, torch.full_like(y, k), y)
        mu = (x - d.betas[k] / d.sqrt_1m_abar[k] * eps) / d.alphas[k].sqrt()
        x = mu + d.betas[k].sqrt() * draw() if k else mu
    final = x.clamp(-1, 1)
    return (final[:, 0].cpu().numpy().reshape(len(digits), G, 28, 28),
            {key: v.reshape(len(digits), G) for key, v in predictions(models, final).items()})


def collect(split, block, models, d):
    p = C[split]
    idx = block * N + np.arange(N)
    seeds, digits = p["start"] + idx, idx % 10
    states, images, pred = parents(models, d, seeds, digits)
    if split == "smoke":
        plain = record(models, d, seeds, digits, measure=False)
        np.testing.assert_array_equal(images, plain)
    saved = dict(seeds=seeds, digits=digits, original=images)
    rows = []
    for step, state in states.items():
        parts = [branch(models, d, state["mean"], digits, step, stream(split, step, block, g))
                 for g in range(p["siblings"] // G)]
        panel = np.concatenate([v[0] for v in parts], axis=1)
        if not np.isfinite(panel).all() or np.any(np.all(panel[:, 0] == panel[:, 1], axis=(1, 2))):
            raise ValueError("Invalid or repeated branch.")
        saved[f"images_{step}"] = panel
        saved[f"mean_{step}"] = state["mean"].cpu().numpy()
        labels = {k: np.concatenate([v[1][k] for v in parts], axis=1) for k in pred}
        for i in range(N):
            row = dict(seed=int(seeds[i]), digit=int(digits[i]), step=step,
                       hal=state["hal"][i], rms=state["rms"][i])
            for key in labels:
                row[key] = int(pred[key][i])
                row[key + "_siblings"] = "".join(map(str, labels[key][i]))
            rows.append(row)
    path = OUT / f"{split}_{block:02d}.npz"
    np.savez_compressed(path, **saved)
    return rows, sha(path)


def run(split):
    checks()
    p = C[split]
    path = OUT / f"{split}.csv"
    log = OUT / f"{split}.json"
    if path.exists() or log.exists() or any(OUT.glob(f"{split}_*.npz")):
        raise FileExistsError(split)
    code = sha(Path(__file__))
    if split == "evaluation":
        smoke = read(OUT / "smoke.json")
        if (smoke["runner_sha256"] != code or smoke["continuation_protocol"] != sha(PLAN)
                or not smoke["matched_uninterrupted"]):
            raise ValueError("Repeat the smoke test with the current runner.")
    with gpu_lock("MNIST stochastic continuation " + split):
        start = time.perf_counter()
        info = manifest(f"python -u -m scripts.mnist_continuations {split}")
        models = networks(C["model_seed"])
        d = Diffusion(DC, torch.device("cuda"))
        weights = read(ROOT / P["baseline_sha_source"])["sha256"]
        info.update(continuation_protocol=sha(PLAN), runner_sha256=code, split=p,
                    ddpm_sha256=weights["ddpm.pt"], lenet_sha256=weights["judge.pt"],
                    resnet_sha256=require_run("resnet18")["checkpoint_sha256"], blocks=[])
        rows = []
        for i in range(p["count"] // N):
            group, digest = collect(split, i, models, d)
            rows.extend(group)
            info["blocks"].append(dict(index=i, archive_sha256=digest))
            print(f"{split} {(i + 1) * N}/{p['count']} parents in {time.perf_counter() - start:.1f}s",
                  flush=True)
        with path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        info.update(csv_sha256=sha(path), matched_uninterrupted=True if split == "smoke" else None)
        finish(info, log, start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["smoke", "evaluation"])
    run(parser.parse_args().split)
