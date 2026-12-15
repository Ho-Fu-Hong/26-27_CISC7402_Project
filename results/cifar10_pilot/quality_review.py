"""Blind a paired sample of each validation variant and rank the frozen visual reviews."""

import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from results.cifar10_pilot.airbench_predict import load_packet
from results.cifar10_pilot.ai_recognizability import read_airbench_predictions
from results.cifar10_pilot.blind_hal import UNRECOGNIZABLE, read_json, write_json


ROOT = Path(__file__).resolve().parent


def prepare_visual_review(quality, protocol, holdout=False):
    selected = []
    lower_seed = protocol["review_seed_start" if holdout else "validation_seed_start"]
    class_count = len(protocol["requested_classes"])
    upper_seed = lower_seed + protocol["review_samples_per_class" if holdout else "visual_samples_per_class"] * class_count
    folders = ([(name, quality / name) for name in ("review", "control")] if holdout else
               [(variant["name"], quality / "validation" / variant["name"]) for variant in protocol["variants"]])
    for name, folder in folders:
        packet_id, ids, pixels = load_packet(folder)
        key = read_json(folder / "private_key.json")
        if packet_id != key["packet_id"] or set(ids) != {row["id"] for row in key["rows"]}:
            raise ValueError("The validation packet does not match its class key.")
        rgb = np.rint(pixels.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
        images = dict(zip(ids, rgb))
        for row in key["rows"]:
            if lower_seed <= row["seed"] < upper_seed:
                selected.append(({**row, "variant": name}, images[row["id"]]))
    order_seed = protocol["review_packet_order_seed"] + 2 if holdout else protocol["review_order_seed"]
    random.Random(order_seed).shuffle(selected)
    out = quality / ("visual_holdout" if holdout else "visual_validation")
    out.mkdir()
    write_json(out / "private_key.json", {"rows": [{**row, "blind_index": i + 1}
                                                   for i, (row, _) in enumerate(selected)]})
    write_contact_sheets(out, [rgb for _, rgb in selected])
    print(f"Prepared {len(selected)} blinded views without class or variant labels.")


def write_contact_sheets(out, images):
    for start in range(0, len(images), 15):
        sheet = Image.new("RGB", (1260, 786), color=(251, 251, 251))
        draw = ImageDraw.Draw(sheet)
        for offset, rgb in enumerate(images[start:start + 15]):
            left, top = (offset % 5) * 252 + 6, (offset // 5) * 262 + 4
            sheet.paste(Image.fromarray(rgb).resize((240, 240), Image.Resampling.NEAREST), (left, top))
            draw.text((left + 5, top + 244), str(start + offset + 1), fill=(20, 20, 20))
        sheet.save(out / f"blind_{start // 15 + 1}.png")


def read_visual_ratings(visual, protocol):
    labels_file = visual / "ai_review.json"
    review = read_json(labels_file)
    paired = read_json(visual / "private_key.json")["rows"]
    ratings = review["ratings"]
    if (review["reviewer"] != "AI" or len(ratings) != len(paired)
            or not set(ratings).issubset([*protocol["classes"], UNRECOGNIZABLE])):
        raise ValueError("An independent visual rating is required for every blinded view.")
    grouped = {}
    for row, rating in zip(paired, ratings):
        variant = grouped.setdefault(row["variant"], {})
        if row["id"] in variant:
            raise ValueError("The visual review contains duplicated image IDs.")
        variant[row["id"]] = rating
    return grouped, hashlib.sha256(labels_file.read_bytes()).hexdigest()


def score_variant(folder, ratings, protocol, sample_count, visual_count):
    key = read_json(folder / "private_key.json")
    rows = key["rows"]
    ids = [row["id"] for row in rows]
    target = np.asarray([row["requested"] for row in rows])
    predictions, uncertainty, meta = read_airbench_predictions(
        folder / "airbench96_upstream-local_predictions.csv", key, ids)
    if meta["checkpoint_sha256"] != protocol["airbench_sha256"]:
        raise ValueError("The variant must use the fixed Airbench96 checkpoint.")
    if not set(ratings).issubset(ids):
        raise ValueError("The visual review contains an image outside its packet.")
    per_class = {}
    for label in protocol["requested_classes"]:
        visual_labels = [ratings[row["id"]] for row in rows if row["requested"] == label and row["id"] in ratings]
        group = target == label
        if len(visual_labels) != visual_count or group.sum() != sample_count:
            raise ValueError("The rated samples are not balanced as specified.")
        per_class[label] = {"ai_recognizable": sum(rating != UNRECOGNIZABLE for rating in visual_labels),
                            "ai_correct": visual_labels.count(label),
                            "airbench_correct": int(np.count_nonzero((predictions == label) & group)),
                            "airbench_mean_confidence": float(np.mean(1 - uncertainty[group]))}
    return {"per_class": per_class, "ai_recognizable": sum(v["ai_recognizable"] for v in per_class.values()),
            "ai_correct": sum(v["ai_correct"] for v in per_class.values()),
            "airbench_correct": int(np.count_nonzero(predictions == target)),
            "airbench_mean_confidence": float(np.mean(1 - uncertainty))}


def quality_gate(baseline, candidate, requirements):
    bird_count = candidate["per_class"]["bird"]["ai_correct"]
    observed = {"additional_bird_matches": bird_count - baseline["per_class"]["bird"]["ai_correct"],
                "additional_total_matches": candidate["ai_correct"] - baseline["ai_correct"],
                "min_bird_matches": bird_count}
    return {"passed": all(observed[key] >= minimum for key, minimum in requirements.items()),
            "observed": observed, "requirements": requirements}


def rank_variants(quality, protocol):
    ratings, digest = read_visual_ratings(quality / "visual_validation", protocol)
    results = []
    for variant in protocol["variants"]:
        name = variant["name"]
        folder = quality / "validation" / name
        scores = score_variant(folder, ratings[name], protocol, protocol["validation_samples_per_class"],
                               protocol["visual_samples_per_class"])
        results.append({**variant, **scores})
    gate = None
    if "quality_gates" in protocol:
        baseline, *candidates = results
        gates = {row["name"]: quality_gate(baseline, row, protocol["quality_gates"]["validation"]) for row in candidates}
        candidate = max(candidates, key=lambda row: (gates[row["name"]]["passed"],
                                                     row["per_class"]["bird"]["ai_correct"], row["ai_correct"]))
        gate = gates[candidate["name"]]
        chosen = candidate if gate["passed"] else baseline
    elif protocol.get("selection_priority") == "bird":
        baseline = results[0]
        candidates = [result for result in results if result["ai_correct"] >= baseline["ai_correct"]]
        chosen = max(candidates, key=lambda row: (row["per_class"]["bird"]["ai_correct"], row["ai_correct"],
                                                  row["airbench_correct"], row["airbench_mean_confidence"]))
    else:
        chosen = max(results, key=lambda row: (row["ai_correct"], row["per_class"]["bird"]["ai_correct"],
                                                row["airbench_correct"], row["airbench_mean_confidence"]))
    summary = {"chosen_variant": chosen["name"], "visual_review_sha256": digest, "variants": results}
    if gate is not None:
        summary["quality_gate"] = gate
        if len(gates) > 1:
            summary["candidate_gates"] = gates
    write_json(quality / "validation_summary.json", summary)
    for result in results:
        print(f"{result['name']}: AI correct {result['ai_correct']}, Airbench correct {result['airbench_correct']}.")
    print(f"Chosen validation variant: {chosen['name']}.")


def summarize_holdout(quality, protocol):
    grouped, digest = read_visual_ratings(quality / "visual_holdout", protocol)
    chosen = read_json(quality / "validation_summary.json")["chosen_variant"]
    summary = {"chosen_variant": chosen, "visual_review_sha256": digest, "arms": {}}
    matches = {}
    frozen_reviews = []
    count = protocol["review_samples_per_class"]
    expected_seeds = list(range(protocol["review_seed_start"], protocol["review_seed_start"] + count * len(protocol["requested_classes"])))
    for phase, expected in (("review", chosen), ("control", protocol["variants"][0]["name"])):
        folder = quality / phase
        key = read_json(folder / "private_key.json")
        run = read_json(folder / "run.json")
        if run["protocol"]["name"] != expected or [row["seed"] for row in key["rows"]] != expected_seeds:
            raise ValueError("The held-out packet does not match the frozen choice or seed sequence.")
        ratings = grouped[phase]
        summary["arms"][phase] = {"variant": expected, **score_variant(folder, ratings, protocol, count, count)}
        matches[phase] = {row["seed"]: ratings[row["id"]] == row["requested"] for row in key["rows"]}
        path = folder / "ai_review.json"
        review = {"packet_id": key["packet_id"], "reviewer": "AI", "ratings": ratings}
        if path.exists() and read_json(path) != review:
            raise ValueError("The saved held-out ratings differ from the blinded review.")
        frozen_reviews.append((path, review))
    for path, review in frozen_reviews:
        if not path.exists():
            write_json(path, review)
        path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "\n", encoding="ascii")
    summary["newly_clear_and_correct"] = sum(matches["review"][seed] and not matches["control"][seed] for seed in expected_seeds)
    summary["no_longer_clear_and_correct"] = sum(matches["control"][seed] and not matches["review"][seed] for seed in expected_seeds)
    if "quality_gates" in protocol:
        summary["quality_gate"] = quality_gate(summary["arms"]["control"], summary["arms"]["review"],
                                              protocol["quality_gates"]["holdout"])
    write_json(quality / "holdout_summary.json", summary)
    for phase, result in summary["arms"].items():
        print(f"{phase}: AI matches {result['ai_correct']}, bird {result['per_class']['bird']['ai_correct']}; "
              f"Airbench matches {result['airbench_correct']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "rank", "holdout", "summarize-holdout"))
    parser.add_argument("--protocol", default="quality_protocol.json")
    args = parser.parse_args()
    protocol = read_json(ROOT / args.protocol)
    quality = ROOT / protocol.get("work_dir", "quality_improvement")
    if args.phase == "rank":
        rank_variants(quality, protocol)
    elif args.phase == "summarize-holdout":
        summarize_holdout(quality, protocol)
    else:
        prepare_visual_review(quality, protocol, holdout=args.phase == "holdout")


if __name__ == "__main__":
    main()
