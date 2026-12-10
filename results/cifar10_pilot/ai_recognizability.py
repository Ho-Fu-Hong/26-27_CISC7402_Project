"""Compare RGB Hal against the frozen AI recognizability ratings."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

from src.metrics import auc_pooled

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


def draw_auc(path, steps, by_class, macro):
    fig, (curve, ranks) = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True, layout="constrained",
                                       gridspec_kw={"height_ratios": [2, 1]})
    curve.set_title("Hal ranking by denoising step", loc="left", fontweight="bold")
    curve.axhline(0.5, color="#66747f", linestyle="--", linewidth=1)
    curve.plot(steps, macro, "o-", color="#24588b", markersize=3, linewidth=1.3)
    curve.set(ylabel="Mean within-class AUC", yticks=[0, 1 / 3, 1 / 2, 2 / 3, 1],
              yticklabels=["0", "1/3", "1/2", "2/3", "1"], ylim=(-0.06, 1.06))
    curve.grid(axis="x", alpha=0.2)

    palette = ListedColormap(["#c7745d", "#c8cdd1", "#227d76"])
    levels = BoundaryNorm([-0.25, 0.25, 0.75, 1.25], palette.N)
    step_halfwidth = (steps[1] - steps[0]) / 2
    ranks.imshow(list(by_class.values()), cmap=palette, norm=levels, interpolation="nearest",
                 aspect="auto", extent=(steps[0] - step_halfwidth, steps[-1] + step_halfwidth,
                                        len(by_class) - 0.5, -0.5))
    ranks.set(title="Within-class AUC · one image of each outcome per class",
              yticks=range(len(by_class)), yticklabels=[name.capitalize() for name in by_class],
              xlabel="Reverse denoising step (out of 500)")
    legend = [Patch(color=color, label=label) for color, label in zip(
        palette.colors, ["0 · Reversed", "0.5 · Tied", "1 · Unrecognizable ranked higher"])]
    ranks.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.43), ncol=3, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet_dir", type=Path)
    folder = parser.parse_args().packet_dir

    review_bytes = (folder / "ai_review.json").read_bytes()
    review = json.loads(review_bytes)
    counts = json.loads((folder / "ai_review_class_counts.json").read_text(encoding="utf-8"))
    key = json.loads((folder / "private_key.json").read_text(encoding="utf-8"))
    rows = key["rows"]
    ratings = review["ratings"]
    ids = [row["id"] for row in rows]
    if (review["reviewer"] != "AI" or review["packet_id"] != key["packet_id"]
            or counts["packet_id"] != review["packet_id"]
            or counts["saved_review_sha256"] != hashlib.sha256(review_bytes).hexdigest()
            or len(ratings) != len(ids) or set(ratings) != set(ids)
            or not set(ratings.values()).issubset(key["labels"])):
        raise ValueError("The AI ratings do not match the frozen review packet.")

    with np.load(folder / "hal_scores.npz", allow_pickle=False) as archive:
        hal, steps, ddpm_t = archive["hal"], archive["reverse_steps"], archive["ddpm_t"]
        if (archive["ids"].tolist() != ids or hal.shape != (len(ids), len(steps))
                or not np.isfinite(hal).all() or len(steps) < 2 or ddpm_t.shape != steps.shape):
            raise ValueError("The Hal archive does not match the review packet.")

    requested = np.asarray([row["requested"] for row in rows])
    bad = np.asarray([ratings[image_id] == "unrecognizable" for image_id in ids])
    by_class = {}
    for name in key["labels"][:-1]:
        in_class = requested == name
        if np.any(in_class & bad) and np.any(in_class & ~bad):
            by_class[name] = [auc_pooled(values, bad[in_class]) for values in hal[in_class].T]
    if not by_class:
        raise ValueError("No class contains both a recognizable and an unrecognizable image.")
    macro = np.mean(list(by_class.values()), axis=0)

    with (folder / "ai_recognizability_auc.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("reverse_step", "ddpm_t", *by_class, "macro_auc"))
        writer.writerows(zip(steps, ddpm_t, *by_class.values(), macro))
    draw_auc(folder / "ai_recognizability_auc.png", steps, by_class, macro)
    print(f"Computed {len(steps)} checkpoints for {', '.join(by_class)}.")


if __name__ == "__main__":
    main()
