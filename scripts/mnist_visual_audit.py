"""Create masked MNIST sheets before collecting any visual labels. Decode only after a full ballot."""
import argparse
import csv
import hashlib

import numpy as np
from PIL import Image, ImageDraw
from torchvision.datasets import MNIST

from scripts.mnist_robustness import SEEDS, read, save, sha
from scripts.mnist_robustness_sample import archive, outcome_masks
from src.config import RAW_DIR, RESULTS_DIR
from src.data import SPLIT_FILE

OUT = RESULTS_DIR / "mnist_visual_audit"
PLAN = OUT / "protocol.json"
A = read(PLAN)
COUNT = 30
KEYS = A["strata"] + ["real"]


def sample():
    rng = np.random.default_rng(A["seed"])
    cards = []
    for model in SEEDS:
        data = archive(model, "evaluation")
        mask = outcome_masks(data)
        left, right = mask["wrong"], mask["second_judge"]
        groups = [~left & ~right & ~mask["fragment"], ~left & ~right & mask["fragment"],
                  left & ~right, ~left & right, left & right]
        np.testing.assert_array_equal(np.sum(groups, axis=0), 1)
        for group, eligible in zip(A["strata"], groups):
            for j in rng.choice(np.flatnonzero(eligible), A["per_group_per_model"], replace=False):
                image = np.rint(127.5 * (1 + data["images"][j])).astype(np.uint8)
                cards.append((image, dict(group=group, model=model, source=int(data["seeds"][j]),
                                          target=int(data["digits"][j]), lenet=int(data["lenet_pred"][j]),
                                          resnet=int(data["resnet_pred"][j]))))
    mnist = MNIST(RAW_DIR, train=True, download=False)
    validation = np.array(read(SPLIT_FILE)["val"])
    for digit in range(10):
        allowed = validation[mnist.targets.numpy()[validation] == digit]
        for j in rng.choice(allowed, A["real_per_digit"], replace=False):
            cards.append((mnist.data[j].numpy(), dict(group="real", model="", source=int(j),
                                                      target=digit, lenet="", resnet="")))
    rng.shuffle(cards)
    if len(cards) != 6 * COUNT:
        raise ValueError("Sheet count mismatch.")
    return cards


def render(cards, offset):
    sheet = Image.new("L", (6 * 150, 5 * 166), 245)
    canvas = ImageDraw.Draw(sheet)
    for j, (im, _) in enumerate(cards):
        x, y = j % 6 * 150, j // 6 * 166
        sheet.paste(Image.fromarray(im).resize((140, 140), Image.Resampling.NEAREST), (x + 5, y + 2))
        canvas.text((x + 65, y + 146), f"{offset + j + 1:03d}", fill=15)
    return sheet


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ballot():
    lines = (OUT / "ai.txt").read_text(encoding="utf-8").splitlines()
    if len(lines) != 6 or any(len(line) != COUNT or set(line) - set("0123456789?") for line in lines):
        raise ValueError("Each sheet must have 30 readings.")
    return "".join(lines)


def summarize(rows):
    stats = {}
    if [int(r["index"]) for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Invalid order.")
    for name in KEYS:
        group = [r for r in rows if r["group"] == name]
        n = len(group)
        unclear = sum(r["read"] == "?" for r in group)
        hits = sum(r["read"] == str(r["target"]) for r in group)
        result = dict(n=n, target=hits, other=n - hits - unclear, unclear=unclear)
        if name != "real":
            result.update({judge: sum(r["read"] == str(r[judge]) for r in group)
                           for judge in ("lenet", "resnet")})
            result["neither_clear"] = sum(r["read"] not in ("?", str(r["lenet"]), str(r["resnet"]))
                                          for r in group)
        stats[name] = result
    return stats


def run(action):
    ratings = ballot() if action == "decode" else None
    cards = sample()
    metadata = dict(protocol_sha256=sha(PLAN), split_sha256=sha(SPLIT_FILE), sheets=[])
    for i in range(6):
        offset = i * COUNT
        page = render(cards[offset:offset + COUNT], offset)
        path = OUT / f"sheet_{i + 1}.png"
        if ratings is None:
            if path.exists():
                raise FileExistsError(path)
            page.save(path)
        with Image.open(path) as saved:
            if page.tobytes() != saved.tobytes():
                raise ValueError("Review pixels have changed.")
        metadata["sheets"].append(digest(page.tobytes()))
    if ratings is None:
        save(OUT / "sheets.json", metadata)
        return
    if read(OUT / "sheets.json") != metadata:
        raise ValueError("Review setup mismatch.")
    rows = [dict(index=i + 1, read=ratings[i], **record) for i, (_, record) in enumerate(cards)]
    with (OUT / "readings.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    stats = summarize(rows)
    save(OUT / "summary.json", stats)
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "decode"])
    run(parser.parse_args().action)
