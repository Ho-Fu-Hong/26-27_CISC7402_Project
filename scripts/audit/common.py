"""Shared integrity checks and canonical output formats for CPU diagnostics."""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/report_checks"
MN = ROOT / "results/mnist_equal_budget"
CONT = ROOT / "results/mnist_continuations"
RGB = ROOT / "results/cifar_rms"
PROBE = ROOT / "results/cifar_probe"
PLAN = OUT / "protocol.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    data = path.read_bytes()
    if path.suffix in (".csv", ".json", ".py", ".md", ".txt", ".ipynb"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rows(path, expected=None):
    if expected is not None:
        require(sha(path) == expected, f"Input changed: {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def emit(name, data, check):
    path = OUT / name
    if name.endswith(".csv"):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
        text = buf.getvalue()
    else:
        text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if check:
        require(text == path.read_text(encoding="utf-8"), f"Replay mismatch: {name}")
    else:
        with path.open("x", encoding="utf-8", newline="") as f:
            f.write(text)


def manifest(script, action, inputs):
    script = Path(script)
    files = [PLAN, Path(__file__), script, *inputs]
    return dict(command=f"python -m scripts.audit.{script.stem} {action}",
                sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in files})


def groups(n, k):
    require(n > 0 and k >= 2 and n % (k * 10) == 0, "Incomplete balanced pools.")
    return np.arange(n).reshape(-1, 10).T.reshape(10, -1, k)


def pick(score, g):
    require(np.isfinite(score).all(), "Invalid scores.")
    return np.take_along_axis(g, score[g].argmax(axis=-1, keepdims=True), axis=-1)[..., 0]


def visual(folder, phase, arm):
    path = folder / f"{phase}_visual.csv"
    ballot = read(folder / f"{phase}_ballot.json")
    rec = [r for r in rows(path, ballot["visual_sha256"]) if r["arm"] == arm]
    first, count = read(folder / "protocol.json")[phase]
    require([(int(r["seed"]), r["target"]) for r in rec] ==
            [(s, NAMES[s % 10]) for s in range(first, first + count)], "Misaligned visual rows.")
    require(all(r["visual"] in NAMES + ["unrecognizable"] for r in rec), "Invalid reading.")
    return rec


def hits(rec):
    return np.array([int(r["target"] == r["visual"]) for r in rec])


def policy_seeds(folder, k):
    lock = read(folder / "choices.json")
    choices = rows(folder / "choices.csv", lock["choices_sha256"])
    start, n = read(folder / "protocol.json")["confirmation"]
    g = groups(n, k)
    table = [r for r in choices if int(r["k"]) == k]
    require([(r["target"], int(r["first"])) for r in table] ==
            [(NAMES[p[0] % 10], start+p[0]) for p in g.reshape(-1, k)], "Unexpected pool order.")
    fields = ({"low279": "direct", "high201": "validated", "lowHal279": "hal"} if folder == RGB
              else {"probe": "probe", "high201": "rms", "lowHal201": "hal"})
    result = {name: np.array([int(r[col])-start for r in table]).reshape(g.shape[:2])
              for name, col in fields.items()}
    require(all((g == idx[..., None]).any(axis=-1).all() for idx in result.values()), "Out-of-pool pick.")
    return result


CFG = read(PLAN)
NAMES = read(RGB / "protocol.json")["classes"]
