"""Evaluate choosing the lower-Hal bird from a pair of stochastic EDM samples."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from results.cifar10_pilot.ai_recognizability import read_airbench_predictions
from results.cifar10_pilot.airbench_predict import load_packet
from results.cifar10_pilot.bird_review import as_rgb, record_ai
from results.cifar10_pilot.blind_hal import UNRECOGNIZABLE, read_json, write_json
from results.cifar10_pilot.quality_review import write_contact_sheets


PILOT = Path(__file__).resolve().parent
PROTOCOL = "quality_protocol_edm_bird_hal.json"
BIRD = "bird"


def score(work, folder, protocol, cohort):
    packet, public_ids, _ = load_packet(folder)
    key = read_json(folder / "private_key.json")
    run = read_json(folder / "run.json")
    rows = key["rows"]
    ids = [row["id"] for row in rows]
    num_images = protocol[f"{cohort}_samples_per_class"]
    first = protocol[f"{cohort}_seed_start"]
    seeds = list(range(first, first + num_images))
    if (key["packet_id"] != packet or set(ids) != set(public_ids)
            or run["checkpoint_sha256"] != protocol["checkpoint_sha256"]
            or run["protocol"]["sampler"] != protocol["edm_sampler"]
            or run["sample_seeds"] != seeds or [row["seed"] for row in rows] != seeds
            or any(row["requested"] != BIRD for row in rows) or num_images % 2):
        raise ValueError("The bird images do not match the fixed pair protocol.")

    review_path = folder / "ai_review.json"
    review = read_json(review_path)
    ratings = review["ratings"]
    if (review["packet_id"] != packet or review["reviewer"] != "AI" or set(ratings) != set(ids)
            or not set(ratings.values()).issubset(key["labels"])):
        raise ValueError("The comparison requires complete visual ratings on the same images.")
    labels, uncertainty, meta = read_airbench_predictions(folder / "airbench96_upstream-local_predictions.csv", key, ids)
    if meta["checkpoint_sha256"] != protocol["airbench_sha256"]:
        raise ValueError("The comparison requires the fixed Airbench96 checkpoint.")
    with np.load(folder / "hal_scores.npz") as data:
        hal = data["hal"]
        steps = protocol["hal_steps"]
        if (data["seeds"].tolist() != seeds or data["steps"].tolist() != steps
                or hal.shape != (num_images, len(steps)) or not np.all(np.isfinite(hal) & (hal >= 0))):
            raise ValueError("The Hal array does not match the fixed pairs and checkpoints.")

    judged = np.asarray([ratings[image_id] for image_id in ids])
    first_indices = np.arange(0, num_images, 2)
    baseline = judged[first_indices] == BIRD
    choices = {"first_seed": first_indices}
    if cohort == "review":
        chosen = read_json(work / "validation_summary.json")["chosen_step"]
        steps = [chosen]
    for step in steps:
        pair_hal = hal[:, protocol["hal_steps"].index(step)].reshape(-1, 2)
        choices[f"hal_step_{step}"] = first_indices + np.argmin(pair_hal, axis=1)

    methods = {}
    for name, indices in choices.items():
        correct = judged[indices] == BIRD
        methods[name] = {"clear_birds": int(correct.sum()), "unrecognizable": int((judged[indices] == UNRECOGNIZABLE).sum()),
                         "airbench_bird_matches": int((labels[indices] == BIRD).sum()),
                         "airbench_mean_confidence": float((1 - uncertainty[indices]).mean()),
                         "gains": int((correct & ~baseline).sum()), "losses": int((~correct & baseline).sum()),
                         "selected_ids": [ids[i] for i in indices]}
    if cohort == "validation":
        chosen = max(steps, key=lambda step: methods[f"hal_step_{step}"]["clear_birds"])
    selected = methods[f"hal_step_{chosen}"]
    gain = selected["clear_birds"] - methods["first_seed"]["clear_birds"]
    gate = {"passed": gain >= protocol["minimum_gain"] and selected["clear_birds"] >= protocol["minimum_clear_birds"],
            "gain": gain, "clear_birds": selected["clear_birds"]}
    summary = {"packet_id": packet, "visual_review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
               "pair_count": len(first_indices), "methods": methods, "chosen_step": chosen,
               "chosen_variant": protocol["variants"][0]["name"], "quality_gate": gate,
               "oracle_clear_birds": int((judged.reshape(-1, 2) == BIRD).any(axis=1).sum())}
    write_json(work / f"{cohort}_summary.json", summary)
    for mode, result in methods.items():
        print(f"{mode}: {result['clear_birds']}/{len(first_indices)} clear birds in blind review, "
              f"{result['airbench_bird_matches']}/{len(first_indices)} Airbench96 bird matches.")
    print(f"Oracle {summary['oracle_clear_birds']}/{len(first_indices)}. Quality gate passed: {gate['passed']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "record-ai", "score"))
    parser.add_argument("--cohort", choices=("validation", "review"), default="validation")
    args = parser.parse_args()
    protocol = read_json(PILOT / PROTOCOL)
    work = PILOT / protocol["work_dir"]
    folder = work / "validation" / protocol["variants"][0]["name"] if args.cohort == "validation" else work / "review"
    if args.phase == "prepare":
        _, _, pixels = load_packet(folder)
        out = folder / "visual"
        out.mkdir()
        write_contact_sheets(out, as_rgb(pixels))
        print(f"Prepared {len(pixels)} numbered blind images.")
    elif args.phase == "record-ai":
        record_ai(folder)
    else:
        score(work, folder, protocol, args.cohort)


if __name__ == "__main__":
    main()
