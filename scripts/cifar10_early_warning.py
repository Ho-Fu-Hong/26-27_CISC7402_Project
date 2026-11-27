"""Measure four early-warning methods for wrong-class CIFAR-10 generations."""
import argparse
from collections import deque
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torchvision.datasets import CIFAR10

from scripts.evaluate import write_rows
from src.config import CHECKPOINT_DIR, NULL_CLASS, RESULTS_DIR, ROOT, DiffusionConfig
from src.diffusion import Diffusion
from src.models import ConditionalUNet
from src.proposal_report import METHODS, point_auc
from src.proposal_sampling import advance, generator
from src.utils import device, gpu_lock, run_info, write_json


def observe(model, judge, diffusion, ids, seed, cfg_scale):
    dev = diffusion.device
    labels = torch.as_tensor(ids % 10, device=dev)
    shape = (3, 32, 32)
    streams = [generator(dev, seed + int(i)) for i in ids]
    perturbation_rng = generator(dev, seed + 200000000 + int(ids[0]))

    def noise():
        return torch.stack([torch.randn(shape, device=dev, generator=rng) for rng in streams])

    x = noise()
    window = deque(maxlen=10)
    signals, features = [], []
    empty = torch.full_like(labels, NULL_CLASS)
    for t in reversed(range(diffusion.T)):
        times = torch.full_like(labels, t)
        eps, hidden = model(x, times, labels, return_features=True)
        unconditioned = model(x, times, empty)
        weak_condition = -(eps - unconditioned).square().flatten(1).mean(1).sqrt()
        if cfg_scale != 1:
            eps = unconditioned + cfg_scale * (eps - unconditioned)
        window.append(diffusion.x0_from_eps(x, t, eps))
        variation = (torch.stack(tuple(window)).var(0, unbiased=False).flatten(1).mean(1)
                     if len(window) == window.maxlen else x.new_full((len(ids),), torch.nan))
        draws = torch.randn((2, *x.shape), device=dev, generator=perturbation_rng)
        perturbed = (x[None] + 0.05 * draws).flatten(0, 1)
        perturbed_eps = model(perturbed, times.repeat(2), labels.repeat(2))
        if cfg_scale != 1:
            perturbed_empty_eps = model(perturbed, times.repeat(2), empty.repeat(2))
            perturbed_eps = perturbed_empty_eps + cfg_scale * (perturbed_eps - perturbed_empty_eps)
        guesses = diffusion.x0_from_eps(perturbed, t, perturbed_eps).reshape_as(draws)
        sensitivity = guesses.var(0, unbiased=False).flatten(1).mean(1)
        signals.append(torch.stack((variation, weak_condition, sensitivity), dim=1))
        features.append(hidden)
        x = advance(diffusion, x, t, eps, noise() if t else None)
    pixels = ((x.clamp(-1, 1) + 1) * 127.5).round() / 255
    predictions = judge(pixels).argmax(1)
    return (torch.stack(signals, dim=1).cpu().numpy(),
            torch.stack(features, dim=1).cpu().numpy(), predictions.cpu().numpy())


def draw_curves(path, steps, auc, test_size, failures, cfg_scale):
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100, layout="constrained")
    labels = ("Clean-image window variance", "Weak condition response",
              "Perturbation variance", "Supervised bottleneck probe")
    for label, curve in zip(labels, auc.T):
        ax.plot(steps, curve, label=label, linewidth=1.8)
    ax.axhline(0.5, color="0.5", linestyle="--", linewidth=1, label="Chance")
    ax.set(xlim=(1, len(steps)), ylim=(0, 1), xlabel="Reverse prediction step",
           ylabel="Within-class macro AUROC",
           title=f"CIFAR-10 early warning | CFG {cfg_scale:g} | Airbench96 ({failures}/{test_size} test failures)")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ddpm", type=Path, required=True)
    parser.add_argument("--judge", type=Path, default=CHECKPOINT_DIR / "cifar10_airbench96_seed0.pt")
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=748000)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "ddpm" / "cifar10_early_warning")
    args = parser.parse_args()
    if args.per_class < 4 or args.per_class % 2 or args.batch_size < 1 or args.seed < 0:
        parser.error("Use an even per-class count of at least four, a positive batch size and a nonnegative seed.")
    if not math.isfinite(args.cfg_scale) or args.cfg_scale < 1:
        parser.error("Use a finite CFG scale of at least 1.")

    dev = device()
    checkpoint = torch.load(args.ddpm, weights_only=True, map_location="cpu")
    cfg = DiffusionConfig(**checkpoint["config"])
    if cfg.image_channels != 3:
        parser.error("Provide weights for a CIFAR-10 RGB DDPM.")
    classes = CIFAR10(ROOT, train=False, download=False).classes
    ids = np.arange(10 * args.per_class)
    targets = ids % 10
    fit = ids // 10 % 2 == 0
    with gpu_lock("cifar10_early_warning"), torch.inference_mode():
        model = ConditionalUNet(base=cfg.base_channels, image_channels=cfg.image_channels).to(dev).eval()
        model.load_state_dict(checkpoint["state_dict"])
        judge = torch.jit.load(str(args.judge), map_location=dev).eval()
        diffusion = Diffusion(cfg, dev)
        parts = []
        for start in range(0, len(ids), args.batch_size):
            batch_ids = ids[start:start + args.batch_size]
            parts.append(observe(model, judge, diffusion, batch_ids, args.seed, args.cfg_scale))
            print(f"Observed {start + len(batch_ids)}/{len(ids)} trajectories", flush=True)
    signals, features, predicted = (np.concatenate(items) for items in zip(*parts))
    bad = predicted != targets
    if np.unique(bad[fit]).size != 2:
        raise RuntimeError("The probe fit split needs both successful and failed trajectories.")
    scores = np.full((int((~fit).sum()), cfg.timesteps, len(METHODS)), np.nan)
    scores[:, :, :3] = signals[~fit]
    with threadpool_limits(limits=1):
        for j in range(cfg.timesteps):
            probe = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
            probe.fit(features[fit, j], bad[fit])
            scores[:, j, 3] = probe.decision_function(features[~fit, j])
    auc, eligible = point_auc(scores, targets[~fit], bad[~fit])
    if not eligible:
        raise RuntimeError("No held-out class contains both successful and failed trajectories.")
    steps = np.arange(1, cfg.timesteps + 1)
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "auc.csv", ("reverse_step", "diffusion_t", "method", "auroc", "eligible_classes"),
               ((step, cfg.timesteps - step, method, None if np.isnan(value) else value, eligible)
                for step, row in zip(steps, auc) for method, value in zip(METHODS, row)))
    write_rows(args.out / "labels.csv", ("seed", "split", "target", "prediction", "wrong_class"),
               ((args.seed + i, "fit" if f else "test", classes[y], classes[p], int(b))
                for i, f, y, p, b in zip(ids, fit, targets, predicted, bad)))
    test_size, failures = int((~fit).sum()), int(bad[~fit].sum())
    draw_curves(args.out / "auc_720p.png", steps, auc, test_size, failures, args.cfg_scale)
    write_json(args.out / "run.json", run_info({
        "ddpm": str(args.ddpm), "judge": str(args.judge), "seed": args.seed, "batch_size": args.batch_size,
        "samples": len(ids), "per_class": args.per_class, "timesteps": cfg.timesteps,
        "condition_dropout_in_checkpoint": cfg.p_uncond, "cfg_scale": args.cfg_scale,
        "sampling": "conditional prediction only, no CFG" if args.cfg_scale == 1 else "classifier-free guidance",
        "fit_size": int(fit.sum()), "fit_failures": int(bad[fit].sum()), "test_size": test_size,
        "test_failures": failures, "eligible_classes": eligible,
        "outcome": "Airbench96 final prediction differs from requested class",
    }))
    print(f"Test failures: {failures}/{test_size}. AUROC uses {eligible} eligible classes.")


if __name__ == "__main__":
    main()
