"""Recompute clean previews causally, then compare with a separate final-image diagnostic."""
import argparse
from collections import deque
from pathlib import Path
import time

import numpy as np
import torch

from scripts.mnist_robustness import (DC, GRID, OUT, P, SEEDS, finish, manifest, networks,
                                      read, require_run, sha, verify_inputs)
from scripts.mnist_robustness_sample import archive
from src.config import NULL_CLASS
from src.diffusion import Diffusion
from src.diffusion_classifier import class_errors, competition
from src.signals import condition_strength, hal_variance
from src.utils import gpu_lock

PLAN = OUT / "preview_protocol.json"
Q = read(PLAN)
STEPS = (Q["primary_step"], Q["secondary_step"])


@torch.inference_mode()
def replay_prefix(model, judge, d, seeds, digits):
    """Regenerate only through the last planned pre-update state, without access to endpoints."""
    streams = [torch.Generator(device=d.device).manual_seed(int(s)) for s in seeds]

    def draw():
        return torch.stack([torch.randn((1, 28, 28), device=d.device, generator=g) for g in streams])

    y = torch.as_tensor(digits, dtype=torch.long, device=d.device)
    x = draw()
    window = deque(maxlen=P["hal_window"])
    previews = []
    for step in range(1, max(STEPS) + 1):
        t = d.T - step
        tt = torch.full_like(y, t)
        eps, _ = model(x, tt, y, return_features=True)
        window.append(d.x0_from_eps(x, t, eps))
        if step in STEPS:
            clean = window[-1].clamp(-1, 1)
            pixels = ((clean[:, 0] + 1) * 127.5).round().byte().cpu().numpy()
            null = model(x, tt, torch.full_like(y, NULL_CLASS))
            previews.append(dict(pixels=pixels, hal=hal_variance(list(window)).cpu().numpy(),
                                 rms=condition_strength(eps, null).cpu().numpy(),
                                 preview=-judge(clean).softmax(1).gather(1, y[:, None]).squeeze(1).cpu().numpy()))
        if step < max(STEPS):
            mean = (x - d.betas[t] / d.sqrt_1m_abar[t] * eps) / d.alphas[t].sqrt()
            x = mean + d.betas[t].sqrt() * draw()
    return previews


@torch.inference_mode()
def final_diagnostic(model, d, seeds, digits, images):
    """Use the final image with one re-noising vector per sample, shared across levels."""
    cfg = Q["posthoc"]
    y = torch.as_tensor(digits, device=d.device, dtype=torch.long)
    clean = torch.as_tensor(images[:, None], device=d.device)
    noises = [np.random.default_rng([cfg["seed"], int(s)]).standard_normal((1, 28, 28), dtype=np.float32)
              for s in seeds]
    z = torch.as_tensor(np.stack(noises), device=d.device)
    estimates = []
    for t in range(cfg["start_t"], cfg["end_t"] - 1, -1):
        tt = torch.full_like(y, t)
        x = d.q_sample(clean, tt, z)
        estimates.append(d.x0_from_eps(x, t, model(x, tt, y)))
    return hal_variance(estimates).cpu().numpy()


def compute(model, judge, d, batch):
    seeds, y = batch["seeds"], batch["digits"]
    result = dict(seeds=seeds, digits=y)
    previews = replay_prefix(model, judge, d, seeds, y)
    for step, preview in zip(STEPS, previews):
        j = int(np.flatnonzero(GRID == step)[0])
        for field in ("hal", "rms", "preview"):
            np.testing.assert_array_equal(preview[field], batch[field][:, j])
        errors = class_errors(model, d, preview["pixels"], seeds, Q["noise_steps"], Q["repeats"],
                              Q["batch"], Q["noise_seed"])
        target, margin, rival = competition(errors, y)
        for name, values in (("target", target), ("margin", margin), ("rival", rival), ("errors", errors)):
            result[f"{name}_{step}"] = values
    result["posthoc"] = final_diagnostic(model, d, seeds, y, batch["images"])
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Incomplete preview measurements.")
    return result


def load_preview(seed, data):
    name = f"preview_{seed}"
    path = OUT / f"{name}.npz"
    meta = require_run(name)
    if meta["preview_protocol_sha256"] != sha(PLAN) or meta["archive_sha256"] != sha(path):
        raise ValueError("Preview protocol or outputs changed.")
    if meta["source_sha256"] != require_run(f"seed{seed}_evaluation")["archive_sha256"]:
        raise ValueError("Mismatched parent archive.")
    with np.load(path) as f:
        result = dict(f)
    for k in ("digits", "seeds"):
        np.testing.assert_array_equal(result[k], data[k])
    return result


def run(seed, smoke):
    verify_inputs()
    name = "preview_smoke" if smoke else f"preview_{seed}"
    path, log = OUT / f"{name}.npz", OUT / f"{name}.json"
    if path.exists() or log.exists():
        raise FileExistsError(name)
    if not smoke:
        prior = require_run("preview_smoke")
        if prior["preview_protocol_sha256"] != sha(PLAN) or prior["script_sha256"] != sha(Path(__file__)):
            raise ValueError("Smoke must match current protocol and implementation.")
    split = "smoke" if smoke else "evaluation"
    data = archive(seed, split)
    n = len(data["seeds"])
    with gpu_lock("MNIST preview " + name):
        start = time.perf_counter()
        action = "smoke" if smoke else str(seed)
        info = manifest(f"python -u -m scripts.mnist_preview_check {action}")
        model, judge, _ = networks(seed)
        d = Diffusion(DC, torch.device("cuda"))
        blocks = []
        for offset in range(0, n, P["sampling_batch"]):
            batch = {k: v[offset:offset + P["sampling_batch"]] for k, v in data.items()}
            blocks.append(compute(model, judge, d, batch))
            done = offset + len(batch["seeds"])
            if done % 500 == 0 or done == n:
                print(f"{name} {done}/{n} in {time.perf_counter()-start:.2f}s", flush=True)
        scores = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        np.savez_compressed(path, **scores)
        info.update(preview_protocol_sha256=sha(PLAN), script_sha256=sha(Path(__file__)),
                    source_sha256=require_run(f"seed{seed}_{split}")["archive_sha256"],
                    training_seed=seed, seed_first=int(scores["seeds"][0]), seed_last=int(scores["seeds"][-1]),
                    matched_hal_rms_and_external=True, archive_sha256=sha(path), count=n)
        finish(info, log, start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", *map(str, SEEDS)])
    args = parser.parse_args()
    is_smoke = args.action == "smoke"
    run(SEEDS[0] if is_smoke else int(args.action), is_smoke)
