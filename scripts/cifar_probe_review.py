"""Separate masked readings from the answer key and classifier for the pre-review studies."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from scripts.cifar_probe_sample import pixel_hash, rows
from scripts.cifar_probe_train import (
    LOCAL, OUT, P, PLAN, PRIOR, Q, ROOT, SPLIT, check_source, finish, log_start, read, save, sha,
)
from scripts.cifar_rms_review import sheet
from scripts.cifar_rms_sample import write
from src.utils import gpu_lock

NAMES = P["classes"]
LABELS = NAMES + ["unrecognizable"]
R = Q["reading"]
PHASES = list(R["real_per_class"])


def controls(phase):
    data = CIFAR10(ROOT / "data/raw", train=True, download=False)
    start, stop = read(SPLIT)["airbench96"]["validation_indices"]
    rng = np.random.default_rng(R["real_seed"])
    previous = np.random.default_rng(P["visual"]["real_seed"])
    n = P["visual"]["controls_per_class"]
    counts = list(R["real_per_class"].values())
    a = sum(counts[:PHASES.index(phase)])
    b = a + R["real_per_class"][phase]
    for label in range(10):
        pool = start + np.flatnonzero(np.asarray(data.targets)[start:stop] == label)
        used = previous.choice(pool, 2 * n, replace=False)
        fresh = rng.choice(np.setdiff1d(pool, used), sum(counts), replace=False)
        for idx in fresh[a:b]:
            yield "real", int(idx), label, data.data[idx]


def cards(phase):
    log = OUT / (phase + ("_suffix.json" if phase == "confirmation" else "_both.json"))
    source = read(log)
    if source["protocol_sha256"] != sha(PLAN):
        raise ValueError("Unexpected sample run.")
    start, count = Q[phase]
    for arm, digest in source["outputs"].items():
        path = LOCAL / phase / f"{arm}.npz"
        if sha(path) != digest:
            raise ValueError("Unexpected image hash.")
        with np.load(path) as raw:
            np.testing.assert_array_equal(raw["seeds"], start + np.arange(count))
            np.testing.assert_array_equal(raw["pixels"], np.rint(raw["rgb"] * 255).astype(np.uint8))
            for seed, im in zip(raw["seeds"], raw["pixels"]):
                yield arm, int(seed), int(seed % 10), im
    yield from controls(phase)


def ballot(phase):
    path = OUT / f"{phase}_ai.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    info = read(OUT / f"{phase}_packet.json")
    if (len(lines) != len(info["sheets"]) or any(len(s) != 30 for s in lines)
            or set("".join(lines)) - set("0123456789?")):
        raise ValueError("Expected one complete ballot in sheet order.")
    return [LABELS[-1] if x == "?" else LABELS[int(x)] for x in "".join(lines)]


def packet(phase, action):
    check_source()
    data = list(cards(phase))
    folder = LOCAL / phase
    order_seed = R["shuffle"] + PHASES.index(phase)
    order = np.random.default_rng(order_seed).permutation(len(data))
    images = np.stack([data[i][-1] for i in order])
    path = OUT / f"{phase}_packet.json"
    if len(images) % 30:
        raise ValueError("Incomplete sheet.")
    hashes = []
    for i in range(0, len(images), 30):
        page = folder / f"blind_{i//30+1:02d}.png"
        if action == "prepare":
            if page.exists():
                raise FileExistsError(page)
            sheet(images[i:i+30], i, page)
        hashes.append(sha(page))
    command = f"python -m scripts.cifar_probe_review {phase} {action}"
    info = dict(shuffle=order_seed, count=len(images), sheets=hashes, images_sha256=pixel_hash(images),
                protocol_sha256=sha(PLAN), script_sha256=sha(Path(__file__)))
    if action == "prepare":
        save(path, dict(info, command=command))
        print(phase, len(images), "images in", len(hashes), "sheets")
        return
    if any(read(path)[key] != v for key, v in info.items()):
        raise ValueError("Masked packet changed.")
    votes = ballot(phase)
    inverse = np.argsort(order)
    records = [dict(arm=arm, seed=seed, target=NAMES[y], number=int(num)+1, visual=votes[num],
                    pixel_sha256=pixel_hash(im)) for num, (arm, seed, y, im) in zip(inverse, data)]
    visual = OUT / f"{phase}_visual.csv"
    write(visual, records)
    save(OUT / f"{phase}_ballot.json", dict(command=command, packet_sha256=sha(path),
         ai_sha256=sha(OUT / f"{phase}_ai.txt"), visual_sha256=sha(visual)))


@torch.inference_mode()
def classify(phase):
    check_source()
    visual = OUT / f"{phase}_visual.csv"
    log = read(OUT / f"{phase}_ballot.json")
    if (sha(visual) != log["visual_sha256"] or sha(OUT / f"{phase}_ai.txt") != log["ai_sha256"]
            or sha(OUT / f"{phase}_packet.json") != log["packet_sha256"]):
        raise ValueError("Missing frozen readings.")
    ckpt = ROOT / P["airbench"]
    if sha(ckpt) != P["airbench_sha256"]:
        raise ValueError("Unexpected classifier.")
    data = list(cards(phase))
    table = rows(visual)
    if [pixel_hash(im) for _, _, _, im in data] != [r["pixel_sha256"] for r in table]:
        raise ValueError("Image order changed.")
    pixels = torch.from_numpy(np.stack([item[-1] for item in data])).permute(0, 3, 1, 2).float() / 255
    dest = OUT / f"{phase}_airbench.csv"
    if dest.exists():
        raise FileExistsError(dest)
    with gpu_lock("CIFAR-10 early probe Airbench96 " + phase):
        start = time.perf_counter()
        info = log_start(f"python -m scripts.cifar_probe_review {phase} classify", __file__)
        net = torch.jit.load(str(ckpt), map_location="cuda").eval()
        cold = net(pixels[:32].cuda()).float().softmax(1).cpu()
        trial = net(pixels[:32].cuda()).float().softmax(1).cpu()
        if trial.shape != (32, 10) or not torch.isfinite(trial).all():
            raise ValueError("Airbench smoke failed.")
        prob = torch.cat([net(batch.cuda()).float().softmax(1).cpu() for batch in pixels.split(32)])
        torch.testing.assert_close(trial, prob[:32])
        if not torch.isfinite(prob).all():
            raise ValueError("Non-finite predictions.")
        write(dest, [dict(arm=r["arm"], seed=r["seed"], predicted=NAMES[int(v.argmax())],
                          confidence=float(v.max()), target_probability=float(v[NAMES.index(r["target"])]))
                     for v, r in zip(prob, table)])
        info.update(smoke_count=len(trial), count=len(table), visual_sha256=sha(visual),
                    cold_max_change=float((cold-trial).abs().max()),
                    cold_class_changes=int((cold.argmax(1) != trial.argmax(1)).sum()),
                    warmed_max_change=float((trial-prob[:32]).abs().max()),
                    airbench_sha256=sha(ckpt), csv_sha256=sha(dest))
        finish(info, start, dest.with_suffix(".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("action", choices=["prepare", "freeze", "classify"])
    args = parser.parse_args()
    if args.action == "classify":
        classify(args.phase)
    else:
        packet(args.phase, args.action)
