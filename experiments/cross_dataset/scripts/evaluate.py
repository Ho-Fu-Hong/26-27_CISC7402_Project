"""Compare internal instability, external judge and their combination on held-out seeds."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RESULTS_DIR, OBJECT_DATASETS


def macro_auc(scores, target, bad, resamples):
    """Paired class/outcome-stratified bootstrap. Row 0 uses original test data."""
    rng = np.random.default_rng(7402)
    curves = []
    for digit in np.unique(target):
        pos = np.flatnonzero((target == digit) & bad)
        neg = np.flatnonzero((target == digit) & ~bad)
        if not len(pos) or not len(neg):
            continue
        # Reuse the same indices for every checkpoint and method, including A+B minus B.
        p = np.vstack([pos, rng.choice(pos, (resamples, len(pos)))])
        n = np.vstack([neg, rng.choice(neg, (resamples, len(neg)))])
        ranks = rankdata(scores[np.concatenate([p, n], axis=1)], axis=1)
        u = ranks[:, :len(pos)].sum(axis=1) - len(pos) * (len(pos) + 1) / 2
        curves.append(u / (len(pos) * len(neg)))
    return (np.mean(curves, axis=0) if curves else None), len(curves)


def draw_examples(data, bad, out):
    target = data["target"]
    test = ~data["fit"]
    chosen = []
    digit = 7
    for candidate in [7, 0, 1, 2, 3, 4, 5, 6, 8, 9]:
        mask = test & (target == candidate)
        if bad[mask].any() and (~bad[mask]).any():
            digit = candidate
            break
    for outcome in [False, True]:
        chosen.extend(np.flatnonzero(test & (target == digit) & (bad == outcome))[:2])
    fig, axes = plt.subplots(len(chosen), 5, figsize=(8, 1.65 * len(chosen) + 0.6), squeeze=False)
    for row, i in enumerate(chosen):
        for col, image in enumerate(data["images"][i]):
            ax = axes[row, col]
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set(xticks=[], yticks=[])
            if row == 0:
                ax.set_title(["20%", "40%", "60%", "80%", "Final"][col])
        axes[row, 0].set_ylabel(f"seed {data['seed'][i]}\n{digit} to {data['predicted'][i]}")
    fig.tight_layout()
    fig.savefig(out / "trajectories.png", dpi=160)
    plt.close(fig)


def write_rows(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def evaluate(data, out, resamples):
    out.mkdir(parents=True, exist_ok=True)
    target, predicted, fit = data["target"], data["predicted"], data["fit"]
    bad = predicted != target
    test = ~fit
    progress = data["progress"]
    a, b = data["a"], data["b"]
    combined = np.full_like(a, np.nan, dtype=float)
    if len(np.unique(bad[fit])) == 2:
        for j in range(len(progress)):
            features = np.column_stack([a[:, j], b[:, j]])
            probe = make_pipeline(StandardScaler(), LogisticRegression())
            probe.fit(features[fit], bad[fit])
            combined[test, j] = probe.decision_function(features[test])
    else:
        print("A+B unavailable: fit seeds contain only one outcome. Increase --per-class.")
    write_rows(out / "scores.csv", ["seed", "split", "target", "predicted", "bad", "progress_pct",
               "A_variance", "B_risk", "AB_logit"],
               ((data["seed"][i], "fit" if fit[i] else "test", target[i], predicted[i], int(bad[i]),
                 pct, a[i, j], b[i, j], combined[i, j]) for i in range(len(target))
                for j, pct in enumerate(progress)))
    write_rows(out / "counts.csv", ["target", "split", "total", "failures"],
               ((digit, name, int(mask.sum()), int(bad[mask].sum())) for digit in range(10)
                for name, part in [("fit", fit), ("test", test)] for mask in [part & (target == digit)]))
    draw_examples(data, bad, out)
    scores = np.stack([a[test], b[test], combined[test]], axis=-1)
    curves, coverage = macro_auc(scores, target[test], bad[test], resamples)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rows = []
    if curves is not None:
        delta = curves[:, :, 2] - curves[:, :, 1]
        estimates = np.concatenate([curves, delta[:, :, None]], axis=-1)
        for k, name in enumerate(["A: instability", "B: judge", "A+B", "A+B minus B"]):
            runs = estimates[:, :, k]
            lo, hi = np.quantile(runs[1:], [0.025, 0.975], axis=0)
            for j, pct in enumerate(progress):
                rows.append((pct, name, runs[0,j], lo[j], hi[j], coverage))
            if k < 3 and np.isfinite(runs[0]).all():
                line, = ax.plot(progress, runs[0], marker="o", label=name)
                ax.fill_between(progress, lo, hi, color=line.get_color(), alpha=0.12)
    else:
        print("AUROC undefined: no test class contains both outcomes. Increase --per-class.")
    write_rows(out / "auc.csv", ["progress_pct", "method", "estimate", "ci_low", "ci_high",
                                 "eligible_classes" if data.get("dataset") in OBJECT_DATASETS else "eligible_digits"], rows)
    ax.axhline(0.5, color="gray", linestyle="--", label="Chance")
    ax.set(xlabel="Denoising completed (%)", ylabel="Within-class macro AUROC",
           xticks=progress, ylim=(0, 1), title=f"Held-out seeds | {coverage}/10 eligible classes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "auc.png", dpi=160)
    plt.close(fig)
    print(f"Test failures: {bad[test].sum()}/{test.sum()}; eligible classes: {coverage}/10. Results: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=RESULTS_DIR / "mnist" / "samples.npz")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    with np.load(args.samples, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    evaluate(data, args.out or args.samples.parent, args.bootstrap)


if __name__ == "__main__":
    main()
