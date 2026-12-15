"""Mask the image rounds, require complete ballots and score the same pixels separately."""
import argparse
import time

import numpy as np
from PIL import Image
import torch

from scripts.airplane_sample import (ARMS, CFG, LOCAL, OUT, PLAN, checked, log_start,
                                     manifest, name, read, require_smoke, sha, write)
from scripts.airplane_train import finish
from scripts.cifar_rms_review import LABELS, csv_rows, sheet
from scripts.cifar_rms_train import P, ROOT, save
from src.utils import gpu_lock


def order(phase, count):
    return np.random.default_rng(CFG[phase]["shuffle"]).permutation(count)


def verified_input(phase):
    pixels = checked(phase)
    rows = manifest(phase, pixels)
    saved = csv_rows(OUT / f"{phase}_manifest.csv")
    if saved != [{k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError("Unmatched seed, class, arm or pixels")
    return rows, pixels


def packet(phase, create=False):
    _, pixels = verified_input(phase)
    folder = LOCAL / phase
    if create:
        folder.mkdir(exist_ok=False)
    index = order(phase, len(pixels))
    record = dict(command=f"python -u -m scripts.airplane_review {phase} prepare",
                  protocol_sha256=sha(PLAN), pixel_count=len(index), sheets={})
    for start in range(0, len(index), 30):
        path = folder / f"sheet_{start // 30 + 1:02}.png"
        items = pixels[index[start:start + 30]]
        if create:
            sheet(items, start, path)
        with Image.open(path) as page:
            arr = np.asarray(page.convert("RGB"))
            for i, cube in enumerate(items):
                y, x = i // 6 * 171, i % 6 * 148
                np.testing.assert_array_equal(arr[y+135:y+167, x+30:x+62], cube)
                np.testing.assert_array_equal(arr[y+4:y+132, x+10:x+138],
                                              cube.repeat(4, 0).repeat(4, 1))
        record["sheets"][path.name] = sha(path)
    path = OUT / f"{phase}_packet.json"
    if create:
        save(path, record)
        print(len(index), "images verified on", len(record["sheets"]), "masked sheets")
    elif read(path) != record:
        raise ValueError("Sheet or configuration changed")
    return index


def decode(phase):
    index = packet(phase)
    rows, _ = verified_input(phase)
    labels = (OUT / f"{phase}_ai.txt").read_text(encoding="utf-8").splitlines()
    if [len(line) for line in labels] != [len(index[i:i+30]) for i in range(0, len(index), 30)]:
        raise ValueError("One ballot line required per sheet, in image order")
    votes = "".join(labels)
    if set(votes) - set("0123456789?"):
        raise ValueError("Label must be one of the ten class digits or ?")
    for pos, source in enumerate(index):
        v = votes[pos]
        rows[source].update(tile=pos+1, visual=LABELS[-1 if v == "?" else int(v)])
    return rows


def lock_record():
    rows = decode("validation")
    hits = {name(a): sum(r["visual"] == "airplane" for r in rows
                         if r["arm"] == name(a) and r["target"] == 0) for a in ARMS}
    winner = min((a for a in ARMS if a[0]), key=lambda a: (-hits[name(a)], *a))
    return dict(protocol_sha256=sha(PLAN), labels_sha256=sha(OUT / "validation_ai.txt"),
                arm=list(winner), matches=hits, count=CFG["validation"]["count"])


def freeze(phase):
    rows = decode(phase)
    dest = OUT / f"{phase}_visual.csv"
    write(dest, rows)
    save(OUT / f"{phase}_ballot.json", dict(
        command=f"python -u -m scripts.airplane_review {phase} freeze",
        packet_sha256=sha(OUT / f"{phase}_packet.json"),
        ai_sha256=sha(OUT / f"{phase}_ai.txt"), visual_sha256=sha(dest)))
    if phase == "validation":
        lock = lock_record()
        save(OUT / "locked.json", lock)
        print(lock)
    print("Frozen", len(rows), "visual labels")


def verified(phase):
    ballot = read(OUT / f"{phase}_ballot.json")
    for key, filename in [("ai", "ai.txt"), ("visual", "visual.csv"), ("packet", "packet.json")]:
        if ballot[key + "_sha256"] != sha(OUT / f"{phase}_{filename}"):
            raise ValueError("Changed ballot")
    rows = decode(phase)
    if csv_rows(OUT / f"{phase}_visual.csv") != [{k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError("Ballot mismatch")
    if lock_record() != read(OUT / "locked.json"):
        raise ValueError("Winner does not follow the locked rule")
    return rows


@torch.inference_mode()
def classify(phase, smoke):
    rows = verified(phase)
    pixels = checked(phase)
    checkpoint = ROOT / P["airbench"]
    if sha(checkpoint) != P["airbench_sha256"]:
        raise ValueError("Wrong classifier")
    action = "smoke" if smoke else "airbench"
    dest = OUT / f"{phase}_{action}.json"
    if dest.exists():
        raise FileExistsError(dest)
    with gpu_lock("Airplane classifier " + phase):
        start = time.perf_counter()
        info = log_start("airplane_review", f"{phase} {action}")
        info.update(visual_sha256=sha(OUT / f"{phase}_visual.csv"), judge_sha256=sha(checkpoint))
        if not smoke:
            path = OUT / f"{phase}_smoke.json"
            require_smoke(info, path)
            if info["visual_sha256"] != read(path)["visual_sha256"]:
                raise ValueError("New classifier smoke required")
        net = torch.jit.load(str(checkpoint), map_location="cuda").eval()
        x = torch.from_numpy(pixels[:32] if smoke else pixels).permute(0, 3, 1, 2).float() / 255
        pred = torch.cat([net(b.cuda()).float().softmax(1).cpu() for b in x.split(32)])
        if pred.shape != (len(x), 10) or not torch.isfinite(pred).all():
            raise ValueError("Invalid output")
        info["count"] = len(x)
        if not smoke:
            for r, p in zip(rows, pred):
                r.update(predicted=LABELS[int(p.argmax())], confidence=float(p.max()),
                         target_probability=float(p[r["target"]]))
            path = OUT / f"{phase}_airbench.csv"
            write(path, rows)
            info["table_sha256"] = sha(path)
        finish(info, start, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["validation", "confirmation"])
    parser.add_argument("action", choices=["prepare", "freeze", "smoke", "airbench"])
    args = parser.parse_args()
    if args.action == "prepare":
        packet(args.phase, create=True)
    elif args.action == "freeze":
        freeze(args.phase)
    else:
        classify(args.phase, args.action == "smoke")
