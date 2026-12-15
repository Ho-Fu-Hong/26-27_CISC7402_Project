"""Compare first draw with denoiser-based selection on fixed CIFAR-10 candidate pools."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from results.cifar10_pilot.ai_recognizability import read_airbench_predictions
from results.cifar10_pilot.airbench_predict import load_packet
from results.cifar10_pilot.bird_review import as_rgb, paired_counts, record_ai
from results.cifar10_pilot.blind_hal import (
    UNRECOGNIZABLE, encode_review_packet, read_human_reviews, read_json, write_csv, write_json,
)
from results.cifar10_pilot.quality_review import write_contact_sheets
from results.cifar10_pilot.sample_edm_reference import ROOT, PILOT, load_denoiser, upstream_sampler
from src.utils import gpu_lock, run_info

PROTOCOL = PILOT / "quality_protocol_ten_class.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose(errors, target):
    """Maximize the nearest rival's excess reconstruction error, breaking ties by draw order."""
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite reconstruction error.")
    margins = np.delete(errors, target, axis=1).min(axis=1) - errors[:, target]
    return int(margins.argmax()), margins.tolist()


@torch.inference_mode()
def reconstruction_errors(images, config, group_count, smoke):
    # Reuse perturbations within a pool across candidates and across conditioning labels.
    size = config["candidates_per_group"]
    labels = len(config["classes"])
    chunk = config["score_batch_size"] // labels
    if chunk < 1 or len(images) != size * group_count:
        raise ValueError("Incomplete generation pools or invalid batch size.")
    noise_seed = config["noise_seed"] + int(smoke)
    rng = torch.Generator().manual_seed(noise_seed)
    upstream_sampler(ROOT / ".cache/edm-upstream", config["checkpoint_source_commit"])
    with gpu_lock("CIFAR-10 ten-class self-selection"):
        start = time.perf_counter()
        info = run_info()
        model = load_denoiser("edm-cifar10-32x32-cond-vp.pkl", config["checkpoint_sha256"], labels, "cuda")
        identity = torch.eye(labels, device="cuda")
        clean = images.cuda() * 2 - 1
        total = clean.new_zeros((len(images), labels))
        draws = 0
        for level in config["score_sigmas"]:
            sigma = clean.new_tensor(level)
            for _ in range(config["noise_repeats"]):
                noise = torch.randn((group_count, 3, 32, 32), generator=rng)
                noise = noise.repeat_interleave(size, dim=0).cuda()
                for sign in (-1, 1):
                    noisy = clean + sign * level * noise
                    for i in range(0, len(images), chunk):
                        part = noisy[i:i + chunk]
                        estimate = model(part.repeat_interleave(labels, dim=0), sigma,
                                         identity.repeat(len(part), 1))
                        diff = estimate.reshape(len(part), labels, 3, 32, 32) - clean[i:i + chunk, None]
                        total[i:i + chunk] += diff.square().mean((2, 3, 4)) / level**2
                    draws += 1
        errors = (total / draws).cpu().numpy()
        info.update(elapsed_seconds=round(time.perf_counter() - start, 2),
                    cuda_peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2),
                    cuda_free_end_mib=torch.cuda.mem_get_info()[0] // 2**20,
                    noise_seed=noise_seed, evaluations_per_image=draws * labels)
    return errors, info


def rank(work, config, smoke):
    out = work / ("smoke_rank" if smoke else "rank")
    if out.exists():
        raise FileExistsError(out)
    phase = "smoke" if smoke else "validation"
    folder = work / ("edm_smoke" if smoke else "validation/edm_cond_vp")
    packet, ids, pixels = load_packet(folder)
    run, key = read_json(folder / "run.json"), read_json(folder / "private_key.json")
    rows = key["rows"]
    classes = config["classes"]
    size = config["candidates_per_group"]
    count = config[phase + "_samples_per_class"]
    first = config[phase + "_seed_start"]
    seeds = list(range(first, first + len(classes) * count))
    if (key["packet_id"] != packet or count % size or run["sample_seeds"] != seeds
            or [r["seed"] for r in rows] != seeds or [r["requested"] for r in rows] != classes * count
            or sorted(r["id"] for r in rows) != sorted(ids)
            or run["checkpoint_sha256"] != config["checkpoint_sha256"]
            or run["protocol"]["sampler"] != config["edm_sampler"]
            or run["protocol"]["guidance_scale"] != 1):
        raise ValueError("Source packet differs from the fixed cohort.")
    ordered = [r for label in classes for r in rows if r["requested"] == label]
    indices = {name: i for i, name in enumerate(ids)}
    errors, info = reconstruction_errors(pixels[[indices[r["id"]] for r in ordered]],
                                         config, len(rows) // size, smoke)
    groups = []
    for i in range(0, len(rows), size):
        pool = ordered[i:i + size]
        label = pool[0]["requested"]
        winner, margins = choose(errors[i:i + size], classes.index(label))
        groups.append(dict(requested=label, group=(i % count) // size, selected=winner,
                           seeds=[r["seed"] for r in pool], ids=[r["id"] for r in pool], margins=margins))
    out.mkdir()
    np.savez_compressed(out / "errors.npz", ids=[r["id"] for r in ordered], errors=errors)
    write_json(out / "run.json", dict(info, source_packet=packet, protocol_sha256=digest(PROTOCOL),
                                     checkpoint_sha256=config["checkpoint_sha256"], groups=groups))
    (out / "rank.sha256").write_text(digest(out / "run.json"), encoding="ascii")
    print(f"Scored {len(rows)} images in {len(groups)} complete pools, {info['elapsed_seconds']} s, "
          f"peak reserved {info['cuda_peak_reserved_mib']} MiB, free {info['cuda_free_end_mib']} MiB.")


def real_controls(config, smoke):
    from torchvision.datasets import CIFAR10

    split = read_json(ROOT / "data/splits/cifar10_split.json")
    lo, hi = split["airbench96"]["validation_indices"]
    dataset = CIFAR10(ROOT / "data/raw", train=True, download=False)
    if dataset.classes != config["classes"]:
        raise ValueError("Unexpected CIFAR-10 classes.")
    rng = np.random.default_rng(config["real_seed"])
    for number, label in enumerate(dataset.classes):
        indices = np.flatnonzero(np.array(dataset.targets[lo:hi]) == number) + lo
        val, check = rng.choice(indices, (2, config["real_per_class"]), replace=False)
        for index in (check if smoke else val):
            yield {"kind": "real", "index": int(index), "requested": label}, dataset.data[index]


def prepare(work, config, smoke):
    folder = work / ("edm_smoke" if smoke else "validation/edm_cond_vp")
    out = work / ("smoke_rank" if smoke else "rank")
    packet, ids, pixels = load_packet(folder)
    run = read_json(out / "run.json")
    sha = digest(out / "run.json")
    if (run["source_packet"] != packet or sha != (out / "rank.sha256").read_text()
            or run["protocol_sha256"] != digest(PROTOCOL)):
        raise ValueError("Ranking or protocol changed.")
    source = dict(zip(ids, as_rgb(pixels)))
    controls = list(real_controls(config, smoke))
    template = (PILOT / "blind_review_template.html").read_text(encoding="utf-8")
    for audience in ("ai", "human"):
        data = []
        for group in run["groups"]:
            if audience == "human" and group["group"] >= config["human_first_groups_per_class"]:
                continue
            # If both policies return the same image, show it once and share that rating.
            for pick in sorted({0, group["selected"]}):
                name = group["ids"][pick]
                item = dict(kind="generated", requested=group["requested"], group=group["group"],
                            source_id=name, seed=group["seeds"][pick], first=pick == 0, selected=pick == group["selected"])
                data.append((item, source[name]))
        data.extend(controls)
        items, originals = zip(*data)
        images = np.stack(originals)
        classes = config["classes"]
        key, html = encode_review_packet(template, images.astype(np.float32) / 255, classes,
                                         [classes.index(r["requested"]) for r in items],
                                         [r.get("seed") for r in items], config[audience + "_order_seed"] + int(smoke))
        for row, item in zip(key["rows"], items):
            row.update(item)
        dest = out / audience
        dest.mkdir()
        write_json(dest / "private_key.json", key)
        write_json(dest / "run.json", dict(packet_id=key["packet_id"], sample_count=len(data),
                                            rank_sha256=sha, audience=audience, smoke=smoke))
        if audience == "human":
            html = dual_view(html)
        (dest / "review.html").write_text(html, encoding="utf-8")
        _, shuffled, decoded = load_packet(dest)
        by_id = dict(zip(shuffled, as_rgb(decoded)))
        if not np.array_equal(images, np.stack([by_id[r["id"]] for r in key["rows"]])):
            raise ValueError("Image values changed in the review packet.")
        if audience == "ai":
            (dest / "visual").mkdir()
            write_contact_sheets(dest / "visual", as_rgb(decoded))
        print(f"{audience}: {len(data)} anonymous images, source pixels verified.")


def dual_view(html):
    """Display identical embedded pixels at native size and two zoom settings."""
    return (html.replace("CIFAR-10 image review", "Image review")
            .replace("#image { width: min(100%, 240px);", "#image { width: min(44%, 192px);")
            .replace("</style>", "#smooth { width: min(44%, 192px); height: auto; } "
                     "#native { display: block; margin: 0 auto .5rem; } </style>")
            .replace('<img id="image"', '<img id="native" width="32" height="32" alt="Original">'
                     '<img id="smooth" width="32" height="32" alt="Smooth zoom"> <img id="image"')
            .replace("byId('image').src =", "byId('native').src = byId('smooth').src = byId('image').src =")
            .replace("Review the images independently.", "Rate each image independently. "
                     "The original and both zooms show the same image.")
            .replace("cifar10-review-", "ten-class-review-"))

def identity(row):
    return row["kind"], row["index"] if row["kind"] == "real" else row["source_id"]


def summarize(records, names, classes):
    def outcome(row):
        values = {row[name] for name in names}
        if len(values) != 1:
            return "disagree"
        if UNRECOGNIZABLE in values:
            return "unclear"
        return "correct" if row["requested"] in values else "wrong"

    def counts(rows):
        result = Counter(outcome(row) for row in rows)
        return dict(n=len(rows), **{name: result[name] for name in ("correct", "unclear", "wrong", "disagree")},
                    mean_top1_confidence=float(np.mean([r["confidence"] for r in rows])))

    def report(rows):
        arms = {}
        for flag in ("first", "selected"):
            chosen = [r for r in rows if r.get(flag)]
            arms[flag] = {(r["requested"], r["group"]): r for r in chosen}
            if len(arms[flag]) != len(chosen):
                raise ValueError("Duplicate policy output.")
        if not arms["first"] or arms["first"].keys() != arms["selected"].keys():
            raise ValueError("Incomplete matched groups.")
        pairs = [(outcome(arms["first"][k]) == "correct", outcome(arms["selected"][k]) == "correct")
                 for k in arms["first"]]
        return dict(first=counts(list(arms["first"].values())), selected=counts(list(arms["selected"].values())),
                    real=counts([r for r in rows if r["kind"] == "real"]), **paired_counts(pairs))

    return {"total": report(records),
            "by_class": {c: report([r for r in records if r["requested"] == c]) for c in classes}}


def compare(out, config, human_paths):
    ai = out / "ai"
    packet, ids, pixels = load_packet(ai)
    key = read_json(ai / "private_key.json")
    labels = read_json(ai / "ai_review.json")
    frozen = digest(ai / "ai_review.json")
    if (frozen != (ai / "ai_review.sha256").read_text().strip() or labels["reviewer"] != "AI"
            or labels["packet_id"] != packet or packet != key["packet_id"]
            or sorted(labels["ratings"]) != sorted(ids)
            or not set(labels["ratings"].values()).issubset(key["labels"])):
        raise ValueError("Invalid frozen AI review.")
    predictions, uncertainty, meta = read_airbench_predictions(
        ai / "airbench96_upstream-local_predictions.csv", key, ids)
    if meta["checkpoint_sha256"] != config["airbench_sha256"]:
        raise ValueError("Unexpected secondary judge.")
    lookup = dict(zip(ids, zip(predictions.tolist(), (1 - uncertainty).tolist(), as_rgb(pixels))))
    source = {identity(r): r for r in key["rows"]}
    folder = out / ("human" if human_paths else "ai")
    review_id, review_ids, rgb = load_packet(folder)
    review_key = read_json(folder / "private_key.json")
    rows = review_key["rows"]
    if (review_id != review_key["packet_id"] or sorted(review_ids) != sorted(r["id"] for r in rows)
            or digest(out / "run.json") != read_json(folder / "run.json")["rank_sha256"]):
        raise ValueError("Review does not match the frozen ranking.")
    visual = read_human_reviews(human_paths, review_key) if human_paths else {}
    original = dict(zip(review_ids, as_rgb(rgb)))
    records = []
    for row in rows:
        ref = source[identity(row)]
        pred, confidence, pixels = lookup[ref["id"]]
        if (not np.array_equal(pixels, original[row["id"]])
                or any(row.get(k) != ref.get(k) for k in ("requested", "group", "first", "selected"))):
            raise ValueError("Different outputs for the same review item.")
        records.append(dict(id=row["id"], requested=row["requested"], kind=row["kind"],
                            group=row.get("group"), seed=row["seed"], real_index=row.get("index"),
                            first=row.get("first", False), selected=row.get("selected", False),
                            AI=labels["ratings"][ref["id"]], Airbench96=pred, confidence=confidence,
                            **{name: ratings[row["id"]] for name, ratings in visual.items()}))
    raters = {"AI": ["AI"], "Airbench96": ["Airbench96"]}
    if human_paths:
        raters.update(A=["A"], B=["B"], joint=["A", "B"])
    summary = {name: summarize(records, roles, config["classes"]) for name, roles in raters.items()}
    summary.update(packet_id=review_id, ai_sha256=frozen)
    if human_paths:
        summary["human_sha256"] = [digest(path) for path in human_paths]
    else:
        total = summary["AI"]["total"]
        summary["ai_screen_passed"] = (total["net"] >= config["screen_min_net"]
                                       and total["selected"]["correct"] >= config["screen_min_correct"])
    write_json(folder / "comparison.json", summary)
    write_csv(folder / "comparison.csv", records)
    for name in raters:
        print(name, json.dumps(summary[name]["total"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["rank", "prepare", "record-ai", "compare"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--human", type=Path, nargs=2)
    args = parser.parse_args()
    config = read_json(PROTOCOL)
    work = PILOT / config["work_dir"]
    if read_json(work / "protocol.json") != config:
        raise ValueError("The saved protocol differs from the input.")
    out = work / ("smoke_rank" if args.smoke else "rank")
    if args.action == "rank":
        rank(work, config, args.smoke)
    elif args.action == "prepare":
        prepare(work, config, args.smoke)
    elif args.action == "record-ai":
        record_ai(out / "ai")
    else:
        compare(out, config, args.human)


if __name__ == "__main__":
    main()
