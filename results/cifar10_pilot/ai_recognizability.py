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


def draw_auc(path, steps, by_class, macro, primary):
    fig, ax = plt.subplots(figsize=(10, 4.7), layout="constrained")
    ax.set_title("Can Hal rank unrecognizable CIFAR-10 images higher?", loc="left", fontweight="bold")
    ax.axhline(0.5, color="#808890", linestyle=":", linewidth=1.1)
    ax.plot(steps, macro, "--", color="#555f6b", linewidth=1.4, label="Class average")
    for name, values in by_class.items():
        line, = ax.plot(steps, values, "o-", markersize=2.8, linewidth=1.3, label=name.capitalize())
        if name in primary:
            step = primary[name]["reverse_step"]
            color = line.get_color()
            ax.axvline(step, color=color, linestyle=":", linewidth=1, alpha=0.7)
            ax.scatter([step], [primary[name]["auc"]], color=color, edgecolor="white", s=65, zorder=5)
    ax.set(xlabel="Reverse denoising step (out of 500)", ylabel="Within-class AUC", ylim=(-0.03, 1.03))
    ax.grid(axis="y", alpha=0.16)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet_dir", type=Path)
    folder = parser.parse_args().packet_dir

    review_bytes = (folder / "ai_review.json").read_bytes()
    review = json.loads(review_bytes)
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    protocol = run["protocol"]
    key = json.loads((folder / "private_key.json").read_text(encoding="utf-8"))
    rows = key["rows"]
    ratings = review["ratings"]
    ids = [row["id"] for row in rows]
    if (review["reviewer"] != "AI" or review["packet_id"] != key["packet_id"] or key["packet_id"] != run["packet_id"]
            or len(ratings) != len(ids) or set(ratings) != set(ids)
            or not set(ratings.values()).issubset(key["labels"])):
        raise ValueError("The AI ratings do not match the frozen review packet.")
    review_hash = hashlib.sha256(review_bytes).hexdigest()
    freeze_file = folder / "ai_review.sha256"
    if freeze_file.exists() and freeze_file.read_text(encoding="ascii").strip() != review_hash:
        raise ValueError("The saved blind ratings changed after they were frozen.")

    with np.load(folder / "hal_scores.npz", allow_pickle=False) as archive:
        hal, steps, ddpm_t = archive["hal"], archive["reverse_steps"], archive["ddpm_t"]
        if (archive["ids"].tolist() != ids or hal.shape != (len(ids), len(steps))
                or not np.isfinite(hal).all() or len(steps) < 2 or ddpm_t.shape != steps.shape):
            raise ValueError("The Hal archive does not match the review packet.")

    requested = np.asarray([row["requested"] for row in rows])
    labels = np.asarray([ratings[image_id] for image_id in ids])
    bad = labels == "unrecognizable"
    by_class = {}
    counts = {}
    for name in protocol.get("requested_classes", key["labels"][:-1]):
        in_class = requested == name
        counts[name] = {"recognizable": int(np.count_nonzero(in_class & ~bad)),
                        "unrecognizable": int(np.count_nonzero(in_class & bad)),
                        "recognizable_wrong_class": int(np.count_nonzero(in_class & ~bad & (labels != name)))}
        if np.any(in_class & bad) and np.any(in_class & ~bad):
            by_class[name] = [auc_pooled(values, bad[in_class]) for values in hal[in_class].T]
    if not by_class:
        raise ValueError("No class contains both a recognizable and an unrecognizable image.")
    macro = np.mean(list(by_class.values()), axis=0)

    primary = {}
    for name, step in protocol.get("primary_reverse_steps", {}).items():
        position = steps.tolist().index(step)
        primary[name] = {"reverse_step": step, "auc": None, "bootstrap_95_percent_interval": None}
        if name not in by_class:
            continue
        primary[name]["auc"] = by_class[name][position]
        bad_scores = hal[(requested == name) & bad, position]
        good_scores = hal[(requested == name) & ~bad, position]
        if min(len(bad_scores), len(good_scores)) >= 2:
            rng = np.random.default_rng(protocol["bootstrap_seed"])
            n = protocol["bootstrap_resamples"]
            bad_draws = rng.choice(bad_scores, (n, len(bad_scores)))[:, :, None]
            good_draws = rng.choice(good_scores, (n, len(good_scores)))[:, None, :]
            resampled = (bad_draws > good_draws).mean(axis=(1, 2)) + 0.5 * (bad_draws == good_draws).mean(axis=(1, 2))
            primary[name]["bootstrap_95_percent_interval"] = np.quantile(resampled, [0.025, 0.975]).tolist()

    with (folder / "ai_recognizability_auc.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("reverse_step", "ddpm_t", *by_class, "macro_auc"))
        writer.writerows(zip(steps, ddpm_t, *by_class.values(), macro))
    summary = {"packet_id": review["packet_id"], "review_sha256": review_hash, "outcomes": counts,
               "fixed_checkpoint_results": primary}
    (folder / "ai_recognizability_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    draw_auc(folder / "ai_recognizability_auc.png", steps, by_class, macro,
             {name: result for name, result in primary.items() if result["auc"] is not None})
    print(f"Computed {len(steps)} checkpoints for {', '.join(by_class)}.")


if __name__ == "__main__":
    main()
