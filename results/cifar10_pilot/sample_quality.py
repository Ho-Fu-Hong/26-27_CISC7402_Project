"""Prepare matched validation variants and a fresh review packet from the chosen variant."""

import argparse
import os
from pathlib import Path

from blind_hal import prepare, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "validation", "review", "control"))
    parser.add_argument("--protocol", default="quality_protocol.json")
    parser.add_argument("--variant", help="Run a single local variant for validation or smoke testing")
    args = parser.parse_args()
    root = Path(os.environ["CISC7402_CIFAR_PILOT_ROOT"])
    result_root = root / "results/cifar10_pilot"
    protocol = read_json(result_root / args.protocol)
    quality = result_root / protocol.get("work_dir", "quality_improvement")
    variants = protocol["variants"]
    review = args.phase in {"review", "control"}
    smoke = args.phase == "smoke"
    if review:
        chosen = (read_json(quality / "validation_summary.json")["chosen_variant"]
                  if args.phase == "review" else variants[0]["name"])
        variants = [next(item for item in variants if item["name"] == chosen)]
    if smoke:
        variants = [variants[-1]]
    if args.variant:
        if review:
            parser.error("--variant is only valid for validation and smoke testing.")
        variants = [variant for variant in protocol["variants"] if variant["name"] == args.variant]
        if not variants:
            parser.error("The requested variant is missing from the protocol.")

    for variant in variants:
        name = variant["name"]
        updates = variant["additional_updates"]
        model_store = protocol.get("model_dir", "quality_improvement/models")
        checkpoint_dir = f"{model_store}/plus{updates}" if updates else protocol["baseline_dir"]
        path = result_root / checkpoint_dir
        checkpoint_hash = read_json(path / "run.json")["checkpoint_sha256"] if updates else protocol["baseline_sha256"]
        output = quality / args.phase if review or smoke else quality / "validation" / name
        output.parent.mkdir(parents=True, exist_ok=True)
        effective = {field: protocol[field] for field in ("classes", "requested_classes", "sampling_batch_size",
                                                          "hal_window", "reverse_step_interval", "smoke_seed_start")}
        if "smoke_samples_per_class" in protocol:
            effective["smoke_samples_per_class"] = protocol["smoke_samples_per_class"]
        effective.update(variant, training_protocol="base64_protocol.json", checkpoint_dir=checkpoint_dir,
                         checkpoint_sha256=checkpoint_hash, continuation_seed=protocol["training_seed"],
                         validation_seed_start=protocol["review_seed_start" if review else "validation_seed_start"],
                         samples_per_class=protocol["review_samples_per_class" if review else "validation_samples_per_class"],
                         review_order_seed=(protocol["review_packet_order_seed"] + (args.phase == "control") if review
                                            else protocol["review_order_seed"] + variants.index(variant)),
                         output=output.relative_to(result_root).as_posix(), smoke_output=output.relative_to(result_root).as_posix())
        if review:
            effective.update({field: protocol[field] for field in ("primary_reverse_steps", "bootstrap_seed", "bootstrap_resamples")})
        record = quality / f"{args.phase}_{name}_sampling.json"
        if output.exists():
            files = ("run.json", "review.html", "private_key.json", "hal_scores.npz")
            if (all((output / path).is_file() for path in files)
                    and read_json(output / "run.json")["protocol"] == effective):
                print(f"Reusing completed packet {output.name}.", flush=True)
                continue
            raise FileExistsError(f"An incomplete or mismatched packet exists at {output}.")
        write_json(record, effective)
        prepare(root, result_root, output, record.relative_to(result_root).as_posix(), effective, smoke)


if __name__ == "__main__":
    main()
