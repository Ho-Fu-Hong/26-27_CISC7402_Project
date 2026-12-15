"""Build a portable numeric notebook, then execute the exact exported cells without Jupyter."""
import argparse
import base64
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import (CONT, MN, NAMES, OUT, PROBE, RGB, ROOT, emit, hits, manifest, read, require,
                     rows, sha, visual)

BOOK = ROOT / "notebooks/diffusion_evidence.ipynb"
CELLS = Path(__file__).with_name("replay_cells.txt")
GMM = ROOT / "results/gmm_pilot/commitment/curves.csv"
DIGITS = ROOT / "results/mnist_robustness/step201.csv"


def payload():
    inputs = []

    def source(path):
        inputs.append(path)
        return rows(path)

    def column(rs, key, dtype=float):
        return np.array([r[key] for r in rs], dtype=dtype)

    data = {}
    curves = source(GMM)
    for arm in ("learned", "learned_gap", "learned_outside"):
        panel = [r for r in curves if r["group"] == arm]
        data[arm] = np.array([[int(r[key]) for key in ("reverse_step", "n", "seen", "persistent")]
                              for r in panel], dtype=np.int32)
    digits = source(DIGITS)
    require([(int(r["training_seed"]), int(r["seed"])) for r in digits] ==
            [(s, i) for s in (33, 43, 53) for i in range(834000, 837000)], "Step-201 order.")
    for field in ("wrong", "second_judge", "hal"):
        data[field] = column(digits, field, float if field == "hal" else np.int8).reshape(3, -1)
    original = source(CONT / "evaluation.csv")
    for t in (115, 201, 279):
        panel = [r for r in original if int(r["step"]) == t]
        np.testing.assert_array_equal(column(panel, "seed", int), 851000 + np.arange(2000))
        data[f"siblings{t}"] = np.array([r["lenet_siblings"].count(r["digit"]) for r in panel], np.int8)
        data[f"parent{t}"] = column(panel, "rms")
        data["parent_ok"] = np.array([r["lenet"] == r["digit"] for r in panel], np.int8)
    for split in ("validation", "confirmation"):
        choices = source(MN / f"{split}_choices.csv")
        final = source(MN / f"{split}_outcomes.csv")
        labels = {(r["model"], r["seed"]): r for r in final}
        for judge in ("lenet", "resnet"):
            data[f"{split}_{judge}"] = np.array([
                [int(labels[r["model"], r[c]][judge] != r["digit"]) for c in ("seed_a", "seed_b")]
                for r in choices], dtype=np.int8).reshape(3, 10, -1, 2)
        data[split+"_choices"] = np.stack([column(choices, k+"_pick", np.int8).reshape(3, 10, -1)
                                         for k in ("hal", "rms", "target", "margin")])
        if split == "confirmation":
            data["budget_rms"] = np.stack([column(choices, k) for k in ("rms_a", "rms_b")],
                                          axis=-1).reshape(3, 10, -1, 2)
    rgb = source(RGB / "confirmation_scores.csv")
    masked = visual(RGB, "confirmation", "trained")
    inputs.append(RGB / "confirmation_visual.csv")
    pred = {r["image_id"]: r["predicted"] for r in source(RGB / "confirmation_airbench.csv")}
    data["visual"] = hits(masked).astype(np.int8)
    data["air"] = np.array([int(pred[r["image_id"]] == r["target"]) for r in masked], np.int8)
    for step in (201, 279):
        data[f"rgb{step}"] = column(rgb, f"rms{step}")
    for tag, phase in (("train", "fit"), ("val", "validation"), ("eval", "confirmation")):
        path = PROBE / f"{phase}_features.csv"
        inputs.append(path)
        data[tag+"_x"] = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)[:, 1:]
        folder, arm = (RGB, "trained") if tag == "val" else (PROBE, "baseline")
        inputs.append(folder / f"{phase}_visual.csv")
        data[tag+"_y"] = hits(visual(folder, phase, arm)).astype(np.int8)
    distances = source(OUT / "pixel_distances.csv")
    for name in ("transfer", "probe"):
        data[name+"_dist"] = np.array([[int(r["rgb"]), int(r["coarse"])] for r in distances
                                       if r["panel"] == name], dtype=np.uint64).reshape(10, -1, 2)
    require(all(a.dtype.kind in "ifu" and np.isfinite(a).all() for a in data.values()), "Numeric data only.")
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    return buf.getvalue(), inputs


def make_cells(blob):
    digest = hashlib.sha256(blob).hexdigest()
    encoded = base64.b64encode(blob).decode("ascii")
    literals = "\n".join('    "' + encoded[i:i+2048] + '"' for i in range(0, len(encoded), 2048))
    cells = []
    for idx, block in enumerate(CELLS.read_text(encoding="utf-8").split("# %% ")[1:]):
        kind, body = block.split("\n", 1)
        require(kind in ("code", "markdown"), "Unexpected cell type.")
        embedded = "NUMERIC_INPUTS" in body
        source = body.strip().replace("NUMERIC_INPUTS", literals).replace("INPUT_HASH", digest)
        cell = dict(cell_type=kind, id=f"evidence-{idx:02d}", source=source.splitlines(keepends=True), metadata={})
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
            if embedded:
                cell["metadata"] = {"jupyter": {"source_hidden": True}, "cellView": "form"}
        cells.append(cell)
    return cells, digest


def execute(cells):
    state, count, lines = {"__name__": "__main__"}, 0, []
    plt.close("all")
    for item in cells:
        if item["cell_type"] != "code":
            continue
        count += 1
        out = io.StringIO()
        with redirect_stdout(out):
            exec(compile("".join(item["source"]), item["id"], "exec"), state)
        stdout = out.getvalue()
        item.update(execution_count=count, outputs=[])
        if stdout:
            lines.append(stdout)
            item["outputs"].append(dict(output_type="stream", name="stdout", text=stdout.splitlines(True)))
        for f in plt.get_fignums():
            buf = io.BytesIO()
            plt.figure(f).savefig(buf, format="png", bbox_inches="tight", dpi=110)
            item["outputs"].append(dict(output_type="display_data", metadata={},
                data={"image/png": base64.b64encode(buf.getvalue()).decode("ascii")}))
        plt.close("all")
    require(state.get("verified") is True, "Missing end-to-end checks.")
    return count, "".join(lines)


def main(action):
    if action == "smoke":
        trial = io.BytesIO()
        np.savez_compressed(trial, demo=np.arange(4))
        cells, _ = make_cells(trial.getvalue())
        for c in cells:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), c["id"], "exec")
        print("Notebook syntax smoke passed.")
        return
    blob, inputs = payload()
    cells, digest = make_cells(blob)
    check = action == "check"
    if check:
        book = read(BOOK)
        require(book["nbformat"] == 4 and len(cells) == len(book["cells"]), "Unexpected notebook structure.")
        for a, b in zip(cells, book["cells"]):
            require(all(a[k] == b[k] for k in ("source", "cell_type", "id")), "Changed notebook cell.")
        cells = book["cells"]
    count, output = execute(cells)
    if not check:
        notebook = dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3",
            "language": "python", "name": "python3"}, "language_info": {"name": "python"},
            "colab": {"provenance": []}}, nbformat=4, nbformat_minor=5)
        with BOOK.open("x", encoding="utf-8", newline="") as handle:
            json.dump(notebook, handle, ensure_ascii=False, indent=1)
            handle.write("\n")
    info = manifest(__file__, "build", [CELLS, *inputs])
    emit("notebook.json", dict(**info, smoke="python -m scripts.audit.notebook smoke",
          check="python -m scripts.audit.notebook check", numeric_sha256=digest, notebook_sha256=sha(BOOK),
          code_cells=count, execution="Local Python in an empty namespace with the plot backend set to Agg.",
          stdout=output.splitlines()), check)
    print(count, "code cells passed.")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "build", "check"])
    main(parser.parse_args().action)
