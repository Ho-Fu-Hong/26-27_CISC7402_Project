"""Pool matched CIFAR-10 bird samples and compare independent final-image ratings."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

from results.cifar10_pilot.ai_recognizability import read_airbench_predictions
from results.cifar10_pilot.airbench_predict import load_packet
from results.cifar10_pilot.blind_hal import (
    UNRECOGNIZABLE, encode_review_packet, read_human_reviews, read_json, write_csv, write_json,
)
from results.cifar10_pilot.quality_review import write_contact_sheets


PILOT = Path(__file__).resolve().parent
PROTOCOL = "quality_protocol_edm_birds.json"
BASELINE = "local_cfg55"
CANDIDATE = "edm_cond_vp"
BIRD = "bird"


def as_rgb(pixels):
    return np.rint(pixels.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)


def prepare(work, protocol, smoke, protocol_name=None):
    if smoke:
        sources = [work / "smoke", work / "edm_smoke"]
        first = protocol["smoke_seed_start"]
        seeds = list(range(first, first + protocol["smoke_samples_per_class"]))
    else:
        sources = [work / "validation" / variant for variant in (BASELINE, CANDIDATE)]
        first = protocol["validation_seed_start"]
        seeds = list(range(first, first + protocol["validation_samples_per_class"]))
    images = []
    source_rows = []
    source_packets = {}
    for arm, source, checksum in zip(
        (BASELINE, CANDIDATE), sources, (protocol["baseline_sha256"], protocol["checkpoint_sha256"]),
    ):
        packet, ids, pixels = load_packet(source)
        run = read_json(source / "run.json")
        key = read_json(source / "private_key.json")
        rows = key["rows"]
        if (key["packet_id"] != packet or sorted(ids) != sorted(row["id"] for row in rows)
                or run["checkpoint_sha256"] != checksum or run["protocol"]["name"] != arm
                or run["sample_seeds"] != seeds or [row["seed"] for row in rows] != seeds
                or any(row["requested"] != BIRD for row in rows)):
            raise ValueError(f"The source packet differs from the fixed bird protocol: {arm}.")
        by_id = dict(zip(ids, pixels.permute(0, 2, 3, 1).numpy()))
        images.extend(by_id[row["id"]] for row in rows)
        source_rows.extend({"arm": arm, "source_image_id": row["id"]} for row in rows)
        source_packets[arm] = {"packet_id": packet, "checkpoint_sha256": checksum}

    classes = protocol["classes"]
    template = (PILOT / "blind_review_template.html").read_text(encoding="utf-8")
    key, html = encode_review_packet(template, images, classes, [classes.index(BIRD)] * len(images),
                                     seeds * 2, protocol["mixed_order_seed"])
    for row, source_row in zip(key["rows"], source_rows):
        row.update(source_row)
    out = work / ("mixed_smoke" if smoke else "mixed")
    out.mkdir()
    (out / "review.html").write_text(html, encoding="utf-8")
    write_json(out / "private_key.json", key)
    write_json(out / "run.json", {"packet_id": key["packet_id"], "sample_count": len(images),
                                 "paired_seeds": seeds, "source_packets": source_packets,
                                 "protocol": protocol_name or PROTOCOL})
    _, ids, shuffled = load_packet(out)
    original = dict(zip((row["id"] for row in key["rows"]), images))
    if not np.array_equal(shuffled.permute(0, 2, 3, 1).numpy(), np.stack([original[i] for i in ids])):
        raise ValueError("Mixed packet changed the source pixels.")
    sheets = out / "visual"
    sheets.mkdir()
    if "ai_mask" in protocol:
        masked_sheets(sheets, ids, shuffled, protocol["ai_mask"])
    else:
        write_contact_sheets(sheets, as_rgb(shuffled))
    print(f"Prepared a shuffled blind review for {len(images)} images from {len(seeds)} seed pairs.")


def masked_sheets(sheets, ids, shuffled, mask):
    """Mix fixed archival examples into the AI display only. Keep the matched cohort intact."""
    items = [({"id": i, "cohort": "paired"}, rgb) for i, rgb in zip(ids, as_rgb(shuffled))]
    count = mask["first_per_class_per_arm"]
    for arm in (BASELINE, CANDIDATE):
        source = PILOT / mask["source"] / arm
        packet, source_ids, pixels = load_packet(source)
        key = read_json(source / "private_key.json")
        if packet != key["packet_id"] or sorted(source_ids) != sorted(r["id"] for r in key["rows"]):
            raise ValueError("Invalid archival packet.")
        by_id = dict(zip(source_ids, as_rgb(pixels)))
        for label in mask["classes"]:
            rows = sorted((r for r in key["rows"] if r["requested"] == label), key=lambda r: r["seed"])
            if label == BIRD or len(rows) < count:
                raise ValueError("Missing or invalid masking class.")
            for row in rows[:count]:
                items.append(({"id": row["id"], "cohort": "mask", "packet_id": packet}, by_id[row["id"]]))
    random.Random(mask["shuffle_seed"]).shuffle(items)
    write_json(sheets / "private_order.json", [row for row, _ in items])
    write_contact_sheets(sheets, [rgb for _, rgb in items])


def record_ai(out):
    packet, ids, _ = load_packet(out)
    labels = json.load(sys.stdin)
    allowed = read_json(out / "private_key.json")["labels"]
    order_path = out / "visual/private_order.json"
    order = read_json(order_path) if order_path.exists() else [{"id": i, "cohort": "paired"} for i in ids]
    if (not isinstance(labels, list) or len(labels) != len(order) or any(label not in allowed for label in labels)
            or sorted(r["id"] for r in order if r["cohort"] == "paired") != sorted(ids)):
        raise ValueError("Enter one valid visual rating for each sheet image in display order.")
    ratings = {r["id"]: label for r, label in zip(order, labels) if r["cohort"] == "paired"}
    review = {"packet_id": packet, "reviewer": "AI", "ratings": ratings}
    if order_path.exists():
        review.update(sheet_ratings=labels, order_sha256=hashlib.sha256(order_path.read_bytes()).hexdigest())
    path = out / "ai_review.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(review, stream, indent=2)
        stream.write("\n")
    (out / "ai_review.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "\n", encoding="ascii")
    print(f"Froze {len(labels)} visual ratings covering {len(ratings)} paired images.")


def compare(out, protocol, human_paths):
    packet, ids, _ = load_packet(out)
    key = read_json(out / "private_key.json")
    ai_path = out / "ai_review.json"
    ai = read_json(ai_path)
    if "ai_mask" in protocol:
        order_path = out / "visual/private_order.json"
        if (ai.get("order_sha256") != hashlib.sha256(order_path.read_bytes()).hexdigest()
                or (out / "ai_review.sha256").read_text().strip() != hashlib.sha256(ai_path.read_bytes()).hexdigest()):
            raise ValueError("The AI review or the presentation order changed after the freeze.")
    if (ai["reviewer"] != "AI" or ai["packet_id"] != packet or key["packet_id"] != packet
            or set(ai["ratings"]) != set(ids) or not set(ai["ratings"].values()).issubset(key["labels"])):
        raise ValueError("The frozen visual review does not match the mixed blind packet.")
    visual = {"AI": ai["ratings"]}
    if human_paths:
        visual.update(read_human_reviews(human_paths, key))

    labels, uncertainty, meta = read_airbench_predictions(out / "airbench96_upstream-local_predictions.csv", key, ids)
    if meta["checkpoint_sha256"] != protocol["airbench_sha256"]:
        raise ValueError("The comparison requires the fixed Airbench96 checkpoint.")
    airbench = dict(zip(ids, zip(labels.tolist(), (1 - uncertainty).tolist())))
    by_arm = {BASELINE: {}, CANDIDATE: {}}
    summary = {"packet_id": packet, "ai_review_sha256": hashlib.sha256(ai_path.read_bytes()).hexdigest(), "arms": {}}
    for row in key["rows"]:
        image_id = row["id"]
        prediction, confidence = airbench[image_id]
        by_arm[row["arm"]][row["seed"]] = {**row, **{name: ratings[image_id] for name, ratings in visual.items()},
                                         "Airbench96": prediction, "top1_confidence": confidence}
    classifiers = [*visual, "Airbench96"]
    for arm, paired in by_arm.items():
        images = paired.values()
        scores = {"sample_count": len(images)}
        for name in visual:
            bird = sum(image[name] == BIRD for image in images)
            unclear = sum(image[name] == UNRECOGNIZABLE for image in images)
            scores[name] = {"clear_bird": bird, "unrecognizable": unclear, "other_class": len(images) - bird - unclear,
                            "airbench_bird_but_unrecognizable": sum(
                                image["Airbench96"] == BIRD and image[name] == UNRECOGNIZABLE for image in images)}
        scores["Airbench96"] = {"bird_matches": sum(image["Airbench96"] == BIRD for image in images),
                                "mean_top1_confidence": float(np.mean([image["top1_confidence"] for image in images]))}
        if human_paths:
            scores["human_agreement"] = {"same_label": sum(image["A"] == image["B"] for image in images),
                                         "both_clear_bird": sum(image["A"] == image["B"] == BIRD for image in images)}
            for name in ("A", "B"):
                scores[name]["same_label_as_ai"] = sum(image[name] == image["AI"] for image in images)
        summary["arms"][arm] = scores

    baseline, candidate = by_arm[BASELINE], by_arm[CANDIDATE]
    expected = read_json(out / "run.json")["paired_seeds"]
    if list(baseline) != expected or list(candidate) != expected:
        raise ValueError("The mixed review key does not contain the expected seed pairs.")
    summary["paired_changes"] = {}
    for name in classifiers:
        paired_results = [(baseline[seed][name] == BIRD, candidate[seed][name] == BIRD) for seed in expected]
        summary["paired_changes"][name] = paired_counts(paired_results)
    if human_paths:
        summary["paired_changes"]["both_clear_bird"] = paired_counts([
            tuple(arm[s]["A"] == arm[s]["B"] == BIRD for arm in (baseline, candidate)) for s in expected
        ])
    stem = "review_comparison" if human_paths else "internal_comparison"
    write_json(out / f"{stem}.json", summary)
    write_csv(out / f"{stem}.csv", [row for paired in by_arm.values() for row in paired.values()])
    print(f"Saved {stem} for {len(expected)} seed pairs.")


def paired_counts(pairs):
    gains, losses = pairs.count((False, True)), pairs.count((True, False))
    return {"gains": gains, "losses": losses, "net": gains - losses,
            "both_success": pairs.count((True, True)), "both_failure": pairs.count((False, False)),
            "unchanged": len(pairs) - gains - losses, "rate_difference": (gains - losses) / len(pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "record-ai", "compare"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--protocol", default=PROTOCOL)
    parser.add_argument("--human", type=Path, nargs=2, metavar=("REVIEW_A", "REVIEW_B"))
    args = parser.parse_args()
    if args.human and args.phase != "compare":
        parser.error("--human requires the compare phase.")
    protocol = read_json(PILOT / args.protocol)
    work = PILOT / protocol["work_dir"]
    out = work / ("mixed_smoke" if args.smoke else "mixed")
    if args.phase == "prepare":
        prepare(work, protocol, args.smoke, args.protocol)
    elif args.phase == "record-ai":
        record_ai(out)
    else:
        compare(out, protocol, args.human)


if __name__ == "__main__":
    main()
