"""Small shared I/O helpers for immutable, CPU-only report checks."""
import argparse
import csv
import io
import json
from pathlib import Path

from scripts.audit.common import CONT, MN, ROOT, read, require, rows, sha

ROB = ROOT / "results/mnist_robustness"
DEST = ROOT / "results/final_checks"
PLAN = DEST / "plan.json"
P = read(PLAN)


def record(script, command, inputs):
    files = [PLAN, Path(__file__), Path(script)] + list(inputs)
    return dict(command=command, inputs={f.relative_to(ROOT).as_posix(): sha(f) for f in files})


def emit(name, content, action):
    path = DEST / name
    if name.endswith(".csv"):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(content[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(content)
        text = buf.getvalue()
    else:
        text = json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if action == "check":
        require(path.read_text(encoding="utf-8") == text, f"Replay mismatch for {name}.")
    elif action == "save":
        with path.open("x", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        raise ValueError(action)


def cli(description, main, extra=()):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("action", choices=("smoke", "save", "check", *extra))
    main(parser.parse_args().action)
