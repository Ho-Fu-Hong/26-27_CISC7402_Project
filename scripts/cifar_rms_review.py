"""Create shuffled CIFAR-10 packets and require a complete ballot before classifier inference."""
import argparse
import csv
import hashlib
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision.datasets import CIFAR10

from results.cifar10_pilot.airbench_predict import load_packet
from results.cifar10_pilot.blind_hal import encode_review_packet
from scripts.cifar_rms_sample import LOCAL, OUT, P, PLAN, ROOT, SPLIT, read, save, sha, write
from scripts.cifar_rms_train import finish, start_log
from src.utils import gpu_lock

CLASSES = P["classes"]
LABELS = CLASSES + ["unrecognizable"]
PILOT = ROOT / "results/cifar10_pilot"


def csv_rows(path):
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def controls(phase):
    cfg = P["visual"]
    start, stop = read(SPLIT)["airbench96"]["validation_indices"]
    raw = CIFAR10(ROOT / "data/raw", train=True, download=False)
    rng = np.random.default_rng(cfg["real_seed"])
    count = cfg["controls_per_class"]
    result = []
    offset = 0 if phase == "validation" else count
    for y in range(10):
        allowed = np.flatnonzero(np.asarray(raw.targets)[start:stop] == y) + start
        chosen = rng.choice(allowed, 2 * count, replace=False)
        for i in chosen[offset:offset + count]:
            result.append((dict(arm="real", seed=int(i), target=y), raw.data[i]))
    return result


def inputs(phase):
    log = read(OUT / ("confirmation_suffix.json" if phase == "confirmation" else "validation_both.json"))
    if log["protocol_sha256"] != sha(PLAN):
        raise ValueError("Unexpected sampling protocol.")
    cards = []
    for arm, digest in log["outputs"].items():
        path = LOCAL / phase / f"{arm}_images.npz"
        if sha(path) != digest:
            raise ValueError("Unexpected image checksum.")
        with np.load(path) as data:
            np.testing.assert_array_equal(data["seeds"], P[phase][0] + np.arange(log["counts"][arm]))
            np.testing.assert_array_equal(data["labels"], np.arange(log["counts"][arm]) % 10)
            np.testing.assert_array_equal(data["pixels"], np.rint(data["rgb"] * 255).astype(np.uint8))
            for seed, target, image in zip(data["seeds"], data["labels"], data["pixels"]):
                cards.append((dict(arm=arm, seed=int(seed), target=int(target)), image))
    return cards + controls(phase)


def sheet(pixels, offset, path):
    image = Image.new("RGB", (6 * 148, 5 * 171), "#f6f7f8")
    draw = ImageDraw.Draw(image)
    for i, pixels_ in enumerate(pixels):
        x, y = i % 6 * 148, i // 6 * 171
        item = Image.fromarray(pixels_)
        image.paste(item.resize((128, 128), Image.Resampling.NEAREST), (x + 10, y + 4))
        image.paste(item, (x + 30, y + 135))
        draw.text((x + 75, y + 145), f"{offset + i + 1:03d}", fill="#173650")
    image.save(path)


def prepare(phase, human=False):
    folder = LOCAL / phase / ("human" if human else "ai")
    if folder.exists():
        raise FileExistsError(folder)
    cards = inputs(phase)
    if human:
        if phase != "confirmation":
            raise ValueError("Use only the fresh confirmation subset.")
        # First complete octet per class and one real control per class, independent of outcomes.
        cards = cards[:80] + [r for r in cards if r[0]["arm"] == "real"][::2]
    order_seed = P["visual"]["human_shuffle"] if human else P["visual"]["shuffle"] + int(phase == "confirmation")
    template = (PILOT / "blind_review_template.html").read_text(encoding="utf-8")
    template = template.replace("cifar10-review-", "cifar-rms-review-")
    pixels = np.stack([im for _, im in cards])
    key, html = encode_review_packet(template, pixels.astype(float) / 255, CLASSES,
                                     [r["target"] for r, _ in cards], list(range(len(cards))), order_seed)
    for row, (meta, im) in zip(key["rows"], cards):
        row.update(meta, pixel_sha256=hashlib.sha256(im.tobytes()).hexdigest())
    folder.mkdir(parents=True)
    page = folder / "review.html"
    page.write_text(html, encoding="utf-8")
    save(folder / "private_key.json", key)
    record = dict(packet_id=key["packet_id"], sample_count=len(cards), page_sha256=sha(page),
                  order_seed=order_seed, key_sha256=sha(folder / "private_key.json"),
                  protocol_sha256=sha(PLAN), command=f"python -m scripts.cifar_rms_review {phase} prepare")
    save(folder / "run.json", record)
    _, ids, floating = load_packet(folder)
    decoded = (floating.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    mapping = {r["id"]: i for i, r in enumerate(key["rows"])}
    np.testing.assert_array_equal(decoded, pixels[[mapping[i] for i in ids]])
    if not human:
        record["sheets"] = []
        for offset in range(0, len(decoded), 30):
            path = folder / f"blind_{offset // 30 + 1:02d}.png"
            sheet(decoded[offset:offset + 30], offset, path)
            record["sheets"].append(sha(path))
    else:
        share = LOCAL / "share"
        share.mkdir()
        (share / "review.html").write_bytes(page.read_bytes())
        if sha(share / "review.html") != record["page_sha256"]:
            raise ValueError("Sharing copy differs from the masked review.")
    save(OUT / f"{phase}_{folder.name}_packet.json", record)
    print(folder.name, key["packet_id"], len(ids), "PNG identities checked", flush=True)


def packet(phase, human=False):
    folder = LOCAL / phase / ("human" if human else "ai")
    record = read(OUT / f"{phase}_{folder.name}_packet.json")
    if (record["key_sha256"] != sha(folder / "private_key.json") or record["protocol_sha256"] != sha(PLAN)
            or record["page_sha256"] != sha(folder / "review.html")):
        raise ValueError("Packet mismatch.")
    key = read(folder / "private_key.json")
    digest, ids, images = load_packet(folder)
    if digest != record["packet_id"] or digest != key["packet_id"] or key["labels"] != LABELS:
        raise ValueError("Unexpected image identities.")
    return key, ids, images


def ballot(phase):
    record = read(OUT / f"{phase}_ai_packet.json")
    lines = (OUT / f"{phase}_ai.txt").read_text(encoding="utf-8").splitlines()
    reads = "".join(lines)
    if (len(reads) != record["sample_count"] or set(reads) - set("0123456789?")
            or len(lines) != len(record["sheets"]) or any(len(v) != 30 for v in lines[:-1])):
        raise ValueError("Expected one class or abstention per masked image in sheet order.")
    return [LABELS[-1] if ch == "?" else CLASSES[int(ch)] for ch in reads]


def freeze(phase):
    labels = ballot(phase)
    key, ids, _ = packet(phase)
    reading = dict(zip(ids, labels))
    rows = [dict(arm=r["arm"], seed=r["seed"], target=r["requested"], image_id=r["id"],
                 visual=reading[r["id"]], pixel_sha256=r["pixel_sha256"]) for r in key["rows"]]
    path = OUT / f"{phase}_visual.csv"
    write(path, rows)
    save(OUT / f"{phase}_ballot.json", dict(command=f"python -m scripts.cifar_rms_review {phase} freeze",
         visual_sha256=sha(path), packet_id=key["packet_id"], ai_sha256=sha(OUT / f"{phase}_ai.txt")))


def verified(phase):
    record = read(OUT / f"{phase}_ballot.json")
    if (record["visual_sha256"] != sha(OUT / f"{phase}_visual.csv")
            or record["ai_sha256"] != sha(OUT / f"{phase}_ai.txt")
            or record["packet_id"] != read(OUT / f"{phase}_ai_packet.json")["packet_id"]):
        raise ValueError("Invalid visual vote lock.")
    return csv_rows(OUT / f"{phase}_visual.csv")


@torch.inference_mode()
def classify(phase, smoke):
    verified(phase)
    key, ids, pixels = packet(phase)
    action = "smoke" if smoke else "airbench"
    stem = f"{phase}_airbench" + ("_smoke" if smoke else "")
    path = OUT / f"{stem}.json"
    checkpoint = ROOT / P["airbench"]
    if path.exists() or sha(checkpoint) != P["airbench_sha256"]:
        raise ValueError("Existing run or unverified classifier.")
    if not smoke:
        trial = read(OUT / f"{phase}_airbench_smoke.json")
        if trial["script_sha256"] != sha(Path(__file__)) or trial["packet_id"] != key["packet_id"]:
            raise ValueError("Repeat the classifier smoke on this packet.")
    with gpu_lock("CIFAR-10 RMS Airbench " + phase):
        start = time.perf_counter()
        info = start_log(f"python -m scripts.cifar_rms_review {phase} {action}")
        net = torch.jit.load(str(checkpoint), map_location="cuda").eval()
        prob = torch.cat([net(batch.cuda()).float().softmax(1).cpu() for batch in
                           (pixels[:32] if smoke else pixels).split(32)])
        if prob.shape != (32 if smoke else len(ids), 10) or not torch.isfinite(prob).all():
            raise ValueError("Invalid probability output.")
        info.update(script_sha256=sha(Path(__file__)), checkpoint_sha256=sha(checkpoint),
                    packet_id=key["packet_id"], count=len(prob), visual_sha256=sha(OUT / f"{phase}_visual.csv"))
        if not smoke:
            by_id = dict(zip(ids, prob))
            rows = []
            for r in key["rows"]:
                v = by_id[r["id"]]
                rows.append(dict(image_id=r["id"], predicted=CLASSES[int(v.argmax())],
                                 confidence=float(v.max()), target_probability=float(v[r["target"]])))
            dest = OUT / f"{stem}.csv"
            write(dest, rows)
            info["csv_sha256"] = sha(dest)
        finish(info, start, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["validation", "confirmation"])
    parser.add_argument("action", choices=["prepare", "freeze", "smoke", "airbench"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.phase)
        if args.phase == "confirmation":
            prepare(args.phase, human=True)
    elif args.action == "freeze":
        freeze(args.phase)
    else:
        classify(args.phase, args.action == "smoke")
