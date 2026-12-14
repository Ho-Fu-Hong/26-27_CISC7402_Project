"""Test whether a conditional DDPM recognizes the wrong class in its own previews."""
import argparse
from pathlib import Path

import numpy as np

from scripts.evaluate import macro_auc, write_rows
import matplotlib.pyplot as plt
from src.config import MNIST_RGB, NUM_CLASSES, RESULTS_DIR, OBJECT_DATASETS
from src.data import rgb_test_split, load_mnist
from src.diffusion import Diffusion
from src.diffusion_classifier import class_errors, competition
from src.models import load_ddpm
from src.utils import device, gpu_lock, run_info, write_json


def check_clean(score, per_digit, seed, out, dataset_name):
    if dataset_name in ("cifar10", "svhn"):
        _, held_out = rgb_test_split(dataset_name)
        dataset = held_out.dataset
        pool = np.asarray(held_out.indices)
        filename = "clean_images.csv"
    else:
        dataset = load_mnist(False, dataset_name)
        pool = np.arange(len(dataset))
        filename = "clean_digits.csv" if dataset_name == "mnist" else "clean_images.csv"
    labels = np.asarray(dataset.labels if dataset_name == "svhn" else dataset.targets)
    rng = np.random.default_rng(seed)
    if per_digit > np.bincount(labels[pool], minlength=NUM_CLASSES).min():
        raise ValueError("Requested more clean images than are available per test class.")
    indices = np.concatenate([rng.choice(pool[labels[pool] == digit], per_digit, replace=False)
                              for digit in range(NUM_CLASSES)])
    truth = labels[indices]
    if dataset_name in MNIST_RGB:
        pixels = np.stack([dataset[i][0].movedim(0, -1).numpy() for i in indices])
        pixels = np.rint((pixels + 1) * 127.5).astype(np.uint8)
    else:
        pixels = np.asarray(dataset.data)[indices]
    if dataset_name == "svhn":
        pixels = np.moveaxis(pixels, 1, -1)
    errors = score(pixels, indices)
    guess = errors.argmin(axis=1)
    write_rows(out / filename, [f"{dataset_name}_index", "truth", "ddpm_guess",
               *[f"error_{d}" for d in range(NUM_CLASSES)]],
               ((i, y, g, *e) for i, y, g, e in zip(indices, truth, guess, errors)))
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    np.add.at(confusion, (truth, guess), 1)
    write_rows(out / "clean_confusion.csv", ["truth", *range(NUM_CLASSES)],
               ((digit, *counts) for digit, counts in enumerate(confusion)))
    correct = int((guess == truth).sum())
    print(f"Clean {dataset_name} recognition: {correct}/{len(truth)} ({correct / len(truth):.1%})", flush=True)
    return {"correct": correct, "total": len(truth), "accuracy": correct / len(truth)}


def destination_baseline(target, final, fit, indices):
    """Most common wrong destination per requested digit on fit seeds only.

    Leave one's own observation out when evaluating fit. Abstain if no examples.
    """
    counts = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    failed_fit = fit & (target != final)
    np.add.at(counts, (target[failed_fit], final[failed_fit]), 1)
    guesses = np.full(len(indices), -1)
    for row, i in enumerate(indices):
        frequencies = counts[target[i]].copy()
        if failed_fit[i]:
            frequencies[final[i]] -= 1
        if frequencies.sum():
            guesses[row] = frequencies.argmax()
    return guesses


def auc_report(out, scores, target, bad, progress, resamples, split, unit):
    estimates, coverage = macro_auc(scores, target, bad, resamples)
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if estimates is not None:
        # Bootstrap uses identical trajectories across methods for the paired delta.
        delta = estimates[:, :, 1] - estimates[:, :, 0]
        curves = np.concatenate([estimates, delta[:, :, None]], axis=2)
        names = ["Target error", "Target minus rival", "External judge", "Margin minus target AUROC"]
        for k, name in enumerate(names):
            point = curves[0, :, k]
            low, high = np.quantile(curves[1:, :, k], [0.025, 0.975], axis=0)
            rows.extend(zip(progress, [name] * len(progress), point, low, high, [coverage] * len(progress)))
            if k < 3:
                line, = ax.plot(progress, point, marker="o", label=name)
                ax.fill_between(progress, low, high, color=line.get_color(), alpha=0.13)
    else:
        print("AUROC undefined: no class in this split has both a success and a failure.")
    ax.axhline(0.5, linestyle="--", color="gray", label="Chance")
    ax.set(xlabel="Denoising completed (%)", ylabel="Within-class macro AUROC",
           xticks=progress, ylim=(0, 1), title=f"{split} seeds | {coverage}/10 eligible classes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "auc.png", dpi=160)
    plt.close(fig)
    write_rows(out / "auc.csv", ["progress_pct", "method", "estimate", "ci_low", "ci_high",
                                 unit], rows)
    return coverage


def evaluate_previews(data, score, split, resamples, out):
    target, final, fit = data["target"], data["predicted"], data["fit"]
    indices = np.flatnonzero(fit if split == "fit" else ~fit)
    if not len(indices):
        raise ValueError(f"No {split} seeds in the sample archive.")
    labels, actual, seeds = target[indices], final[indices], data["seed"][indices]
    bad = actual != labels
    common_guess = destination_baseline(target, final, fit, indices)
    covered = bad & (common_guess >= 0)
    progress = data["progress"]
    scores = np.empty((len(indices), len(progress), 3))
    rows, destinations = [], []
    for j, pct in enumerate(progress):
        print(f"Scoring {len(indices)} previews at {pct}% ...", flush=True)
        # The archive's last image is the final drawing. Read only the intermediate columns.
        errors = score(data["images"][indices, j], seeds)
        target_error, margin, rival = competition(errors, labels)
        guess = errors.argmin(axis=1)
        judge = data["b"][indices, j]
        scores[:, j] = np.column_stack([target_error, margin, judge])
        hits = int((bad & (rival == actual)).sum())
        destinations.append((pct, bad.sum(), hits, (bad & (guess == actual)).sum(),
                             covered.sum(), (covered & (common_guess == actual)).sum(),
                             (covered & (rival == actual)).sum()))
        print(f"  Best alternative matched final wrong class: {hits}/{bad.sum()}", flush=True)
        for i in range(len(indices)):
            rows.append((seeds[i], labels[i], actual[i], int(bad[i]), pct, target_error[i],
                         rival[i], margin[i], guess[i], judge[i], common_guess[i], *errors[i]))

    write_rows(out / "scores.csv", ["seed", "target", "final_judge", "bad", "progress_pct",
               "target_error", "best_rival", "risk_margin", "ddpm_guess", "judge_risk",
               "fit_baseline_guess", *[f"error_{d}" for d in range(NUM_CLASSES)]], rows)
    objects = data["dataset"] in OBJECT_DATASETS
    write_rows(out / ("wrong_class.csv" if objects else "wrong_digit.csv"), ["progress_pct", "failures", "best_rival_hits",
               "unrestricted_guess_hits", "baseline_covered_failures", "baseline_hits",
               "best_rival_hits_on_baseline_coverage"], destinations)
    unit = "eligible_classes" if objects else "eligible_digits"
    coverage = auc_report(out, scores, labels, bad, progress, resamples, split, unit)
    return {"trajectories": len(indices), "failures": int(bad.sum()), unit: coverage}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=Path, default=RESULTS_DIR / "mnist" / "samples.npz")
    p.add_argument("--ddpm", type=Path, help="Override checkpoint path recorded in the sample archive")
    p.add_argument("--out", type=Path, help="Default: SAMPLE_DIRECTORY/self_recognition/SPLIT")
    p.add_argument("--split", choices=["fit", "test"], default="test")
    p.add_argument("--noise-steps", nargs="+", type=int, default=[100, 250])
    p.add_argument("--repeats", type=int, default=2, help="Independent noise draws per noise level")
    p.add_argument("--clean-per-digit", "--clean-per-class", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8, help="Previews per batch; each tests 10 labels")
    p.add_argument("--seed", type=int, default=7402)
    p.add_argument("--bootstrap", type=int, default=500)
    args = p.parse_args()
    if min(args.repeats, args.clean_per_digit, args.batch_size, args.bootstrap) < 1 or args.seed < 0:
        p.error("Use positive counts and a nonnegative seed.")
    if not args.samples.is_file():
        p.error(f"Missing {args.samples}. Run scripts.sample first.")
    with np.load(args.samples, allow_pickle=False) as archive:
        data = {k: archive[k] for k in ("images", "target", "predicted", "b", "progress", "seed", "fit")}
        data["dataset"] = str(archive["dataset"].item()) if "dataset" in archive else "mnist"
        path = args.ddpm or Path(str(archive["ddpm"].item()).replace("\\", "/"))
    if not path.is_file():
        p.error(f"Missing {path}. Use --ddpm to locate the DDPM that generated these samples.")
    dev = device()
    model, cfg = load_ddpm(path, dev)
    if cfg.dataset != data["dataset"]:
        p.error("Sample dataset and DDPM dataset differ.")
    if any(t < 0 or t >= cfg.timesteps for t in args.noise_steps):
        p.error(f"Each noise step must be between 0 and {cfg.timesteps - 1}.")
    diffusion = Diffusion(cfg, dev)

    def score(pixels, ids):
        return class_errors(model, diffusion, pixels, ids, args.noise_steps,
                            args.repeats, args.batch_size, args.seed)

    out = args.out or args.samples.parent / "self_recognition" / args.split
    out.mkdir(parents=True, exist_ok=True)
    print(f"Using {dev} | noise levels {args.noise_steps} | {args.repeats} draws per level", flush=True)
    with gpu_lock("self_recognition"):
        clean = check_clean(score, args.clean_per_digit, args.seed, out, cfg.dataset)
        result = evaluate_previews(data, score, args.split, args.bootstrap, out)
    write_json(out / "run.json", run_info({"samples": str(args.samples), "ddpm": str(path),
               "seed": args.seed, "noise_steps": args.noise_steps, "repeats": args.repeats,
               "split": args.split, "bootstrap": args.bootstrap, "dataset": cfg.dataset,
               ("clean_digits" if cfg.dataset == "mnist" else "clean_images"): clean, **result}))
    print(f"Saved results in {out}")


if __name__ == "__main__":
    main()
