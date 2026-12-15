"""Select one archived two-candidate trial per LeNet disagreement cell by a fixed hash."""
import hashlib

import numpy as np

from .support import DEST, MN, P, cli, emit, read, record, require, rows, sha

RULE = P["cases"]
CELLS = ("RMS only correct", "Hal only correct", "Both correct", "Both wrong")
KEYS = ("rms_only_pass", "hal_only_pass", "both_pass", "both_fail")
SOURCES = [MN / f for f in ("protocol.json", "complete.json", "confirmation_choices.csv",
                            "confirmation_outcomes.csv")] + [DEST / "opposite.csv"]


def key(model, seed):
    return hashlib.sha256(f"{RULE['seed']}:{model}:{seed}".encode("ascii")).hexdigest()


def choose():
    cfg, log = read(SOURCES[0]), read(SOURCES[1])
    selection = rows(SOURCES[2], log["choices_sha256"])
    outcome = rows(SOURCES[3], log["outcomes_sha256"])
    labels = {(int(r["model"]), int(r["seed"])): r for r in outcome}
    first, n = cfg["confirmation"]
    require(len(labels) == len(outcome) == 2*len(selection) == n*len(cfg["model_seeds"]), "Missing outcomes.")
    buckets = {name: [] for name in CELLS}
    for pair in selection:
        m, a, b, d = map(int, (pair["model"], pair["seed_a"], pair["seed_b"], pair["digit"]))
        require(m in cfg["model_seeds"] and first <= a < b < first+n and b-a == 10 and a % 10 == d,
                "Invalid source pair.")
        if pair["hal_pick"] == pair["rms_pick"]:
            continue
        row = dict(model=m, digit=d, seed_a=a, seed_b=b, hash=key(m, a))
        passed = []
        for policy in ("hal", "rms"):
            pick = int(pair[policy+"_pick"])
            require(pick in (0, 1), "Invalid choice.")
            s = (a, b)[pick]
            label = labels[m, s]
            require(int(label["digit"]) == d, "Inconsistent request.")
            row[policy+"_seed"] = s
            for judge in ("lenet", "resnet"):
                row[policy+"_"+judge] = int(label[judge])
            passed.append(row[policy+"_lenet"] == d)
        name = CELLS[[(False, True), (True, False), (True, True), (False, False)].index(tuple(passed))]
        buckets[name].append(row)
    summary = next(r for r in rows(SOURCES[-1]) if r["panel"] == "calls781" and r["endpoint"] == "wrong")
    result = []
    for name, count_key in zip(CELLS, KEYS):
        group = buckets[name]
        require(len(group) == int(summary[count_key]) > 0, "Different stratum size.")
        result.append(dict(cell=name, population=len(group), **min(group, key=lambda r: r["hash"])))
    return result


def path(m):
    return MN / f"confirmation_{m}_final.npz"


def extract(examples):
    # Classifiers were evaluated on the original tensors. The conversion below is for display only.
    log = read(SOURCES[1])
    source = rows(SOURCES[3], log["outcomes_sha256"])
    images = {}
    for m in read(SOURCES[0])["model_seeds"]:
        require(sha(path(m)) == log[f"final_{m}_sha256"], "Invalid image archive.")
        table = [r for r in source if int(r["model"]) == m]
        with np.load(path(m), allow_pickle=False) as data:
            for col, field in (("seeds", "seed"), ("digits", "digit"), ("lenet", "lenet"), ("resnet", "resnet")):
                np.testing.assert_array_equal(data[col], [int(r[field]) for r in table])
            values = data["images"]
            require(values.shape == (len(table), 28, 28) and (np.abs(values) <= 1).all(), "Invalid pixels.")
            for row in examples:
                if row["model"] == m:
                    for p in ("hal", "rms"):
                        s = row[p+"_seed"]
                        idx = int(np.flatnonzero(data["seeds"] == s).item())
                        images[m, s] = np.rint((values[idx]+1)*127.5).astype(np.uint8)
    pixels = []
    for row in examples:
        for p in ("hal", "rms"):
            m, s = row["model"], row[p+"_seed"]
            for y, line in enumerate(images[m, s]):
                pixels.append(dict(model=m, seed=s, y=y, **{f"x{x}": int(z) for x, z in enumerate(line)}))
    return pixels


def display_arrays(examples):
    table = rows(DEST / "case_pixels.csv")
    order = [(r["model"], r[p+"_seed"], y) for r in examples for p in ("hal", "rms") for y in range(28)]
    require([(int(r["model"]), int(r["seed"]), int(r["y"])) for r in table] == order, "Invalid pixel order.")
    values = np.array([[int(r[f"x{i}"]) for i in range(28)] for r in table])
    require(((values >= 0) & (values < 256)).all(), "Invalid grayscale.")
    return values.reshape(len(examples), 2, 28, 28).astype(np.uint8)


def main(action):
    selected = choose()
    if action == "smoke":
        require(len({r["hash"] for r in selected}) == 4, "Missing a case.")
        print("All four LeNet outcome cells selected without reading pixels.")
        return
    if action == "save" or all(path(s).exists() for s in read(SOURCES[0])["model_seeds"]):
        emit("case_pixels.csv", extract(selected), action)
        print("Verified all local image archives, seed order and predictions.")
    emit("cases.csv", selected, action)
    display_arrays(selected)
    info = record(__file__, "python -m scripts.final_checks.cases save", SOURCES+[DEST/"case_pixels.csv"])
    info.update(smoke="python -m scripts.final_checks.cases smoke", rule=RULE,
                conversion="round((x + 1) * 127.5) to uint8 for nearest-neighbor display only.",
                local="Source hashes are in complete.json. Check re-extracts when all NPZ files exist.")
    emit("cases.json", info, action)
    print("Replayed hash selection and eight 28 x 28 arrays.")


if __name__ == "__main__":
    cli(__doc__, main)
