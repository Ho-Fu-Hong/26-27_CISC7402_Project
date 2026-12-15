"""Prepare a local CIFAR-10 blind review packet, then score independent reviews."""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import random
import time
from pathlib import Path

import numpy as np


UNRECOGNIZABLE = "unrecognizable"
OUTCOMES = ("correct", "wrong_class", UNRECOGNIZABLE, "disagreement")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def encode_review_packet(template, rgb, classes, conditions, seeds, order_seed):
    from PIL import Image

    order_rng = random.Random(order_seed)
    ids = [str(image_id) for image_id in order_rng.sample(range(1000000, 10000000), len(seeds))]
    order = list(range(len(seeds)))
    order_rng.shuffle(order)
    public = []
    for index in order:
        png = io.BytesIO()
        Image.fromarray(np.rint(255 * rgb[index]).astype(np.uint8)).save(png, format="PNG")
        public.append({"id": ids[index], "png": base64.b64encode(png.getvalue()).decode("ascii")})
    packet_id = hashlib.sha256(json.dumps(public).encode()).hexdigest()[:16]
    labels = classes + [UNRECOGNIZABLE]
    payload = json.dumps({"packet_id": packet_id, "labels": labels, "images": public})
    private = {"packet_id": packet_id, "labels": labels,
               "rows": [{"id": image_id, "seed": seed, "requested": classes[class_id]}
                        for image_id, seed, class_id in zip(ids, seeds, conditions)]}
    if template.count("__PACKET__") != 1:
        raise ValueError("The review template must contain one packet slot.")
    return private, template.replace("__PACKET__", payload)


def prepare(root, result_root, out, protocol_name, protocol, smoke):
    import torch

    from run_pilot import sample
    from src import utils
    from src.config import DiffusionConfig
    from src.diffusion import Diffusion
    from src.models import ConditionalUNet

    if out.exists():
        raise FileExistsError(f"The output directory already exists: {out}")

    training_name = protocol.get("training_protocol", "protocol.json")
    training = read_json(result_root / training_name)
    training_out = result_root / protocol.get("checkpoint_dir", training.get("output", "seed0"))
    expected_hash = protocol.get("checkpoint_sha256")
    if expected_hash is None:
        training_run = read_json(training_out / "run.json")
        if (training_run["training_protocol"] != training_name or training_run["smoke"]
                or training_run["metrics"]["steps"] != training["training_updates"]):
            raise ValueError("The RGB training record does not match the protocol.")
        expected_hash = training_run["checkpoint_sha256"]
    checkpoint = training_out / "ddpm.pt"
    sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if sha256 != expected_hash:
        raise ValueError("The RGB checkpoint does not match the protocol.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = DiffusionConfig(**state["config"])
    model = ConditionalUNet(base=cfg.base_channels, image_channels=cfg.image_channels)
    model.load_state_dict(state["state_dict"], strict=True)

    classes = protocol["classes"]
    requested_classes = protocol.get("requested_classes", classes)
    if not requested_classes or len(set(requested_classes)) != len(requested_classes):
        raise ValueError("The requested class cycle must contain unique class names.")
    class_cycle = [classes.index(label) for label in requested_classes]
    class_count = len(class_cycle)
    seed_start = protocol["smoke_seed_start" if smoke else "validation_seed_start"]
    per_class = protocol.get("smoke_samples_per_class", 1) if smoke else protocol["samples_per_class"]
    seeds = list(range(seed_start, seed_start + class_count * per_class))
    conditions = class_cycle * per_class
    batch_size = len(seeds) if smoke else protocol["sampling_batch_size"]
    window = protocol["hal_window"]
    interval = protocol["reverse_step_interval"]
    noise_scale = protocol.get("noise_scale", 1.0)
    if not np.isfinite(noise_scale) or noise_scale <= 0:
        raise ValueError("The reverse noise scale must be finite and positive.")
    sampling_options = {"noise_scale": noise_scale, "cfg_final": protocol.get("cfg_final"),
                        "clip_denoised": protocol.get("clip_denoised", False)}
    steps = list(range(interval, cfg.timesteps + 1, interval))
    if cfg.image_channels != 3 or len(classes) != 10 or batch_size % class_count or not steps or steps[0] < window:
        raise ValueError("The protocol requires complete class cycles, an RGB model, and full Hal windows.")

    utils.GPU_LOCK = root / "results" / "GPU.lock"
    started = time.perf_counter()
    images, scores = [], []
    with utils.gpu_lock("CIFAR-10 RGB Hal blind review"):
        if not torch.cuda.is_available():
            raise RuntimeError("This pilot requires CUDA in the project environment.")
        free_start = torch.cuda.mem_get_info()[0] // 2**20
        device = torch.device("cuda")
        model.to(device).eval()
        diffusion = Diffusion(cfg, device)
        info = utils.run_info()
        for start in range(0, len(seeds), batch_size):
            batch = seeds[start:start + batch_size]
            class_ids = conditions[start:start + batch_size]
            records = dict.fromkeys(steps)
            rgb = sample(model, diffusion, batch, protocol["cfg_scale"], class_ids=class_ids,
                         hal_records=records, hal_window=window, **sampling_options)
            scores.append(torch.stack(list(records.values()), dim=1).cpu().numpy())
            images.append(rgb)
            if smoke:
                reference = sample(model, diffusion, batch, protocol["cfg_scale"], class_ids=class_ids,
                                   **sampling_options)
                if not np.array_equal(rgb, reference):
                    raise RuntimeError("Recording Hal changed the final RGB samples under the same seeds.")
            print(f"Sampled {start + len(batch)}/{len(seeds)} RGB images", flush=True)
        torch.cuda.synchronize()
        info["cuda_free_start_mib"] = free_start
        info["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        info["cuda_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 2)
        info["cuda_free_end_mib"] = torch.cuda.mem_get_info()[0] // 2**20

    rgb = np.concatenate(images)
    hal = np.concatenate(scores)
    if rgb.shape != (len(seeds), 32, 32, 3) or not np.any(rgb[..., 0] != rgb[..., 1]):
        raise RuntimeError("The generated images do not have the expected color shape.")
    if hal.shape != (len(seeds), len(steps)) or not np.all(np.isfinite(hal) & (hal >= 0)):
        raise RuntimeError("The Hal array does not match the protocol.")

    template = (result_root / "blind_review_template.html").read_text(encoding="utf-8")
    private, html = encode_review_packet(template, rgb, classes, conditions, seeds, protocol["review_order_seed"])
    ids = [row["id"] for row in private["rows"]]

    out.mkdir()
    write_json(out / "private_key.json", private)
    np.savez_compressed(out / "hal_scores.npz", ids=ids, hal=hal, reverse_steps=steps,
                        ddpm_t=cfg.timesteps - np.asarray(steps))
    command = f"python -u -m blind_hal --protocol {protocol_name} prepare"
    info.update({"command": command + (" --smoke" if smoke else ""), "training_protocol": training_name,
                 "source_commit": training["source_commit"], "training_seed": training["training_seed"],
                 "checkpoint": checkpoint.relative_to(root).as_posix(), "checkpoint_sha256": sha256,
                 "packet_id": private["packet_id"], "protocol": protocol, "smoke": smoke,
                 "smoke_final_images_equal": True if smoke else None, "sample_seeds": seeds,
                 "sample_count": len(seeds), "samples_per_requested_class": per_class,
                 "hal_shape": list(hal.shape), "hal_finite_nonnegative": bool(np.all(np.isfinite(hal) & (hal >= 0))),
                 "reverse_steps": steps, "elapsed_seconds": round(time.perf_counter() - started, 2)})
    write_json(out / "run.json", info)
    (out / "review.html").write_text(html, encoding="utf-8")
    print(f"Saved {len(seeds)} images and {len(steps)} Hal checkpoints per image in {out}", flush=True)


def read_human_reviews(review_paths, key):
    ids = {row["id"] for row in key["rows"]}
    reviews = {}
    for path in review_paths:
        review = read_json(path)
        rater = review["reviewer"]
        ratings = review["ratings"]
        if rater not in {"A", "B"} or rater in reviews or review["packet_id"] != key["packet_id"]:
            raise ValueError(f"Expected distinct reviewers A and B using the same packet: {path.name}")
        if set(ratings) != ids or not set(ratings.values()).issubset(key["labels"]):
            raise ValueError(f"Expected one valid rating for each image: {path.name}")
        reviews[rater] = ratings
    if set(reviews) != {"A", "B"}:
        raise ValueError("Both independent review exports are required.")
    return reviews


def analyze(out, review_paths):
    from sklearn.metrics import roc_auc_score

    key = read_json(out / "private_key.json")
    rows = key["rows"]
    classes = key["labels"][:-1]
    ids = [row["id"] for row in rows]
    reviews = read_human_reviews(review_paths, key)

    with np.load(out / "hal_scores.npz") as data:
        hal, steps, ddpm_t = data["hal"], data["reverse_steps"], data["ddpm_t"]
        if data["ids"].tolist() != ids or hal.shape != (len(ids), len(steps)) or not np.isfinite(hal).all():
            raise ValueError("The Hal archive does not match the blind review key.")

    statuses = []
    for row in rows:
        first, second = (reviews[rater][row["id"]] for rater in ("A", "B"))
        if first != second:
            statuses.append("disagreement")
        elif first == UNRECOGNIZABLE:
            statuses.append(UNRECOGNIZABLE)
        else:
            statuses.append("correct" if first == row["requested"] else "wrong_class")

    status = np.asarray(statuses)
    requested = np.asarray([row["requested"] for row in rows])
    count_rows, auc_rows = [], []
    curves = []
    for label in classes:
        in_class = requested == label
        counts = {name: int(np.count_nonzero(in_class & (status == name))) for name in OUTCOMES}
        pairs = counts["correct"] * counts["wrong_class"]
        count_rows.append({"requested_class": label, "total": int(in_class.sum()), **counts,
                           "correct_wrong_pairs": pairs, "auc_eligible": bool(pairs)})
        if not pairs:
            continue
        mask = in_class & np.isin(status, ["correct", "wrong_class"])
        bad = status[mask] == "wrong_class"
        curve = [roc_auc_score(bad, values) for values in hal[mask].T]
        curves.append(curve)
        auc_rows.extend({"requested_class": label, "reverse_step": step, "ddpm_t": t, "auroc": auc}
                        for step, t, auc in zip(steps, ddpm_t, curve))

    macro = np.mean(curves, axis=0) if curves else [None] * len(steps)
    auc_rows.extend({"requested_class": "macro", "reverse_step": step, "ddpm_t": t, "auroc": auc}
                    for step, t, auc in zip(steps, ddpm_t, macro))
    label_agreement = int(np.count_nonzero(status != "disagreement"))
    recognizable_agreement = int(np.count_nonzero(np.isin(status, ["correct", "wrong_class"])))
    eligible = [row["requested_class"] for row in count_rows if row["auc_eligible"]]
    summary = {"packet_id": key["packet_id"], "sample_count": len(rows),
               "exact_agreement_count": label_agreement, "exact_agreement_rate": label_agreement / len(rows),
               "recognizable_agreement_count": recognizable_agreement,
               "recognizable_agreement_rate": recognizable_agreement / len(rows),
               "unrecognizable_by_reviewer": {rater: list(values.values()).count(UNRECOGNIZABLE)
                                               for rater, values in reviews.items()},
               "outcome_counts": {name: statuses.count(name) for name in OUTCOMES},
               "auc_eligible_classes": eligible}
    write_csv(out / "class_counts.csv", count_rows)
    write_csv(out / "hal_auc.csv", auc_rows)
    write_json(out / "review_summary.json", summary)
    print(f"Recognizable agreement: {recognizable_agreement}/{len(rows)}. "
          f"AUROC eligible classes: {len(eligible)}/{len(classes)}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="blind_hal_protocol.json")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("--smoke", action="store_true")
    commands.add_parser("analyze").add_argument("--reviews", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    root = Path(os.environ["CISC7402_CIFAR_PILOT_ROOT"])
    result_root = root / "results" / "cifar10_pilot"
    protocol = read_json(result_root / args.protocol)
    smoke = getattr(args, "smoke", False)
    name = (protocol.get("smoke_output", "blind_smoke") if smoke
            else protocol.get("output", f"blind_hal_seed{protocol['validation_seed_start']}"))
    out = result_root / name
    if args.command == "prepare":
        prepare(root, result_root, out, args.protocol, protocol, smoke)
    else:
        analyze(out, args.reviews)


if __name__ == "__main__":
    main()
