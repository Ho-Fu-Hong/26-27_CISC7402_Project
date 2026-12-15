"""Compare interval guidance with the archived bird validation packet on the same seeds."""

from pathlib import Path

from results.cifar10_pilot.airbench_predict import load_packet
from results.cifar10_pilot.ai_recognizability import read_airbench_predictions
from results.cifar10_pilot.blind_hal import read_json, write_json
from results.cifar10_pilot.quality_review import read_visual_ratings


PILOT = Path(__file__).resolve().parent
PROTOCOL = "quality_protocol_edm_bird_interval_recheck.json"


def read_outcomes(folder, ratings, protocol, seeds):
    packet_id, public_ids, _ = load_packet(folder)
    key = read_json(folder / "private_key.json")
    run = read_json(folder / "run.json")
    rows = key["rows"]
    ids = [row["id"] for row in rows]
    if (packet_id != key["packet_id"] or set(ids) != set(public_ids) or set(ids) != set(ratings)
            or [row["seed"] for row in rows] != seeds or run["sample_seeds"] != seeds
            or not set(ratings.values()).issubset(key["labels"]) or any(row["requested"] != "bird" for row in rows)
            or run["checkpoint_sha256"] != protocol["checkpoint_sha256"]
            or run["protocol"]["sampler"] != protocol["edm_sampler"]):
        raise ValueError("Expected the complete matching bird validation batch.")
    labels, _, meta = read_airbench_predictions(folder / "airbench96_upstream-local_predictions.csv", key, ids)
    if meta["checkpoint_sha256"] != protocol["airbench_sha256"]:
        raise ValueError("The comparison requires the same Airbench96 checkpoint.")
    return [ratings[image_id] == "bird" for image_id in ids], int((labels == "bird").sum())


def main():
    protocol = read_json(PILOT / PROTOCOL)
    root = PILOT / protocol["work_dir"]
    baseline = PILOT / protocol["baseline_packet"]
    candidate = protocol["variants"][0]["name"]
    folder = root / "validation" / candidate
    first_seed = protocol["validation_seed_start"]
    count = protocol["validation_samples_per_class"]
    seeds = list(range(first_seed, first_seed + count))
    frozen = read_json(baseline / "ai_review.json")
    if frozen["reviewer"] != "AI" or frozen["packet_id"] != read_json(baseline / "run.json")["packet_id"]:
        raise ValueError("The earlier visual ratings do not match the baseline packet.")
    grouped, digest = read_visual_ratings(root / "visual_validation", protocol)
    before, air_before = read_outcomes(baseline, frozen["ratings"], protocol, seeds)
    after, air_after = read_outcomes(folder, grouped[candidate], protocol, seeds)
    gains = sum(not a and b for a, b in zip(before, after))
    losses = sum(a and not b for a, b in zip(before, after))
    unchanged = count - gains - losses
    summary = {"kind": "retrospective_validation_recheck", "sample_count": count, "seeds": seeds,
               "baseline_clear_birds": sum(before), "interval_clear_birds": sum(after),
               "baseline_airbench_matches": air_before, "interval_airbench_matches": air_after,
               "gains": gains, "losses": losses, "unchanged": unchanged, "visual_review_sha256": digest}
    write_json(root / "paired_summary.json", summary)
    print(f"Clear birds {sum(before)}/{count} to {sum(after)}/{count}: {gains} gains, {losses} losses.")
    print(f"Airbench96 matches {air_before}/{count} to {air_after}/{count}.")


if __name__ == "__main__":
    main()
