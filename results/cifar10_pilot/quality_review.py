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
    for start in range(0, len(selected), 15):
        sheet = Image.new("RGB", (1260, 786), color=(251, 251, 251))
        draw = ImageDraw.Draw(sheet)
        for offset, (_, rgb) in enumerate(selected[start:start + 15]):
            left, top = (offset % 5) * 252 + 6, (offset // 5) * 262 + 4
            sheet.paste(Image.fromarray(rgb).resize((240, 240), Image.Resampling.NEAREST), (left, top))
            draw.text((left + 5, top + 244), str(start + offset + 1), fill=(20, 20, 20))
        sheet.save(out / f"blind_{start // 15 + 1}.png")
    print(f"Prepared {len(selected)} blinded views without class or variant labels.")


def rank_variants(quality, protocol):
    visual = quality / "visual_validation"
    labels_file = visual / "ai_review.json"
    review = read_json(labels_file)
    paired = read_json(visual / "private_key.json")["rows"]
    ratings = review["ratings"]
    if (review["reviewer"] != "AI" or len(ratings) != len(paired)
            or not set(ratings).issubset([*protocol["classes"], UNRECOGNIZABLE])):
        raise ValueError("An independent visual rating is required for every validation view.")
    results = []
    for variant in protocol["variants"]:
        name = variant["name"]
        folder = quality / "validation" / name
        key = read_json(folder / "private_key.json")
        ids = [row["id"] for row in key["rows"]]
        target = np.asarray([row["requested"] for row in key["rows"]])
        predictions, uncertainty, meta = read_airbench_predictions(
            folder / "airbench96_upstream-local_predictions.csv", key, ids)
        if meta["checkpoint_sha256"] != protocol["airbench_sha256"]:
            raise ValueError("The validation variant must use the fixed Airbench96 checkpoint.")
        rows = [(row["requested"], rating) for row, rating in zip(paired, ratings) if row["variant"] == name]
        per_class = {}
        for label in protocol["requested_classes"]:
            visual_labels = [rating for requested, rating in rows if requested == label]
            group = target == label
            if (len(visual_labels) != protocol["visual_samples_per_class"]
                    or group.sum() != protocol["validation_samples_per_class"]):
                raise ValueError("The validation samples are not balanced as specified.")
            per_class[label] = {"ai_recognizable": sum(rating != UNRECOGNIZABLE for rating in visual_labels),
                                "ai_correct": visual_labels.count(label),
                                "airbench_correct": int(np.count_nonzero((predictions == label) & group)),
                                "airbench_mean_confidence": float(np.mean(1 - uncertainty[group]))}
        results.append({**variant, "per_class": per_class, "ai_recognizable": sum(v["ai_recognizable"] for v in per_class.values()),
                        "ai_correct": sum(v["ai_correct"] for v in per_class.values()),
                        "airbench_correct": int(np.count_nonzero(predictions == target)),
                        "airbench_mean_confidence": float(np.mean(1 - uncertainty))})
    # Retain the earlier variant when the predeclared validation metrics tie.
    chosen = max(results, key=lambda row: (row["ai_correct"], row["per_class"]["bird"]["ai_correct"],
                                            row["airbench_correct"], row["airbench_mean_confidence"]))
    write_json(quality / "validation_summary.json",
               {"chosen_variant": chosen["name"], "visual_review_sha256": hashlib.sha256(labels_file.read_bytes()).hexdigest(),
                "variants": results})
    for result in results:
        print(f"{result['name']}: AI correct {result['ai_correct']}, Airbench correct {result['airbench_correct']}.")
    print(f"Chosen validation variant: {chosen['name']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "rank", "holdout"))
    parser.add_argument("--protocol", default="quality_protocol.json")
    args = parser.parse_args()
    protocol = read_json(ROOT / args.protocol)
    quality = ROOT / protocol.get("work_dir", "quality_improvement")
    if args.phase == "rank":
        rank_variants(quality, protocol)
    else:
        prepare_visual_review(quality, protocol, holdout=args.phase == "holdout")


if __name__ == "__main__":
    main()
