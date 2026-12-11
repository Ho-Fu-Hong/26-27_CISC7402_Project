"""Compare RGB Hal against AI ratings and optional independent human ratings."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

from results.cifar10_pilot.blind_hal import UNRECOGNIZABLE, read_human_reviews, read_json, write_json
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


def estimate(scores, bad, protocol):
    bad_scores, good_scores = scores[bad], scores[~bad]
    support = min(len(bad_scores), len(good_scores))
    result = {"auc": auc_pooled(scores, bad) if support else None, "bootstrap_95_percent_interval": None}
    if support >= 2:
        rng = np.random.default_rng(protocol["bootstrap_seed"])
        n = protocol["bootstrap_resamples"]
        bad_draws = rng.choice(bad_scores, (n, len(bad_scores)))[:, :, None]
        good_draws = rng.choice(good_scores, (n, len(good_scores)))[:, None, :]
        resampled = (bad_draws > good_draws).mean(axis=(1, 2)) + 0.5 * (bad_draws == good_draws).mean(axis=(1, 2))
        result["bootstrap_95_percent_interval"] = np.quantile(resampled, [0.025, 0.975]).tolist()
    return result


def read_airbench_predictions(path, key, ids):
    meta = read_json(path.with_suffix(".json"))
    if (meta["packet_id"] != key["packet_id"]
            or meta["predictions_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError("The Airbench predictions do not match the packet or their saved hash.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    predictions = {row["image_id"]: row for row in rows}
    if (len(rows) != len(ids) or set(predictions) != set(ids)
            or any(row["packet_id"] != key["packet_id"] or row["predicted_class"] not in key["labels"][:-1]
                   for row in rows)):
        raise ValueError("Expected one Airbench class prediction per image in the packet.")
    labels = np.asarray([predictions[image_id]["predicted_class"] for image_id in ids])
    confidence = np.asarray([float(predictions[image_id]["top1_confidence"]) for image_id in ids])
    if not np.all(np.isfinite(confidence) & (confidence >= 0) & (confidence <= 1)):
        raise ValueError("Expected finite Airbench confidence scores in [0,1].")
    return labels, 1 - confidence, meta


def compare_human_reviews(folder, review_paths, key, protocol, hal, steps, ddpm_t, requested, ai_bad, review_hash,
                          airbench_path):
    checks = protocol.get("primary_reverse_steps")
    if not checks:
        raise ValueError("The review packet has no fixed Hal checkpoints to compare.")
    reviews = read_human_reviews(review_paths, key)
    ids = [row["id"] for row in key["rows"]]
    airbench = read_airbench_predictions(airbench_path, key, ids) if airbench_path else None
    first, second = (np.asarray([reviews[rater][image_id] for image_id in ids]) for rater in ("A", "B"))
    agree = first == second
    human_bad = first == UNRECOGNIZABLE
    outcomes, fixed = {}, {}
    for name in protocol["requested_classes"]:
        in_class = requested == name
        included = in_class & agree
        outcomes[name] = {
            "human_recognizable": int(np.count_nonzero(included & ~human_bad)),
            "human_unrecognizable": int(np.count_nonzero(included & human_bad)),
            "human_disagreement": int(np.count_nonzero(in_class & ~agree)),
            "ai_unrecognizable_on_consensus_images": int(np.count_nonzero(included & ai_bad)),
            "ai_agreement_on_recognizability": int(np.count_nonzero(included & (ai_bad == human_bad))),
        }
        if airbench:
            labels, uncertainty, _ = airbench
            wrong_class = labels != requested
            outcomes[name].update(
                airbench_wrong_class=int(np.count_nonzero(in_class & wrong_class)),
                airbench_human_class_agreement=int(np.count_nonzero(included & ~human_bad & (labels == first))),
                airbench_uncertainty_vs_human=estimate(uncertainty[included], human_bad[included], protocol),
                ai_binary_recognizability_vs_human=estimate(ai_bad[included].astype(float), human_bad[included], protocol),
            )
        if name in checks:
            step = checks[name]
            position = steps.tolist().index(step)
            scores = hal[:, position]
            fixed[name] = {
                "reverse_step": step, "ddpm_t": int(ddpm_t[position]),
                "human_consensus": estimate(scores[included], human_bad[included], protocol),
                "ai_on_consensus_images": estimate(scores[included], ai_bad[included], protocol),
                "ai_on_all_images": estimate(scores[in_class], ai_bad[in_class], protocol),
            }
            if airbench:
                fixed[name]["airbench_wrong_class_hal"] = estimate(scores[in_class], wrong_class[in_class], protocol)
    result_path = folder / "human_ai_recognizability_summary.json"
    summary = {"packet_id": key["packet_id"], "ai_review_sha256": review_hash,
               "human_exact_agreement_count": int(agree.sum()), "sample_count": len(ids),
               "outcomes": outcomes, "fixed_checkpoint_results": fixed}
    if airbench:
        meta = airbench[2]
        summary["airbench"] = {field: meta[field] for field in ("model_source", "checkpoint_sha256", "predictions_sha256")}
    write_json(result_path, summary)
    print(f"Saved fixed-checkpoint human–AI comparison to {result_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet_dir", type=Path)
    parser.add_argument("--reviews", type=Path, nargs=2, metavar=("REVIEW_A", "REVIEW_B"))
    parser.add_argument("--airbench", type=Path, help="Airbench prediction CSV for the same review packet")
    args = parser.parse_args()
    if args.airbench and not args.reviews:
        parser.error("--airbench requires the two human review exports.")
    folder = args.packet_dir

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
    bad = labels == UNRECOGNIZABLE
    if args.reviews:
        compare_human_reviews(folder, args.reviews, key, protocol, hal, steps, ddpm_t, requested, bad, review_hash,
                              args.airbench)
        return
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
        in_class = requested == name
        primary[name] = {"reverse_step": step, **estimate(hal[in_class, position], bad[in_class], protocol)}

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
