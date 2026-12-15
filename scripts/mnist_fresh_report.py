"""Analyze the validation gate and prespecified fresh MNIST outcomes on CPU."""
import argparse
import csv
from datetime import datetime
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from mnist_fresh import GRID, OLD, OUT, P, PLAN, TEST, load, load_snapshot, read, save, sha

STEP = P["primary_step"]
J = int(np.flatnonzero(GRID == STEP)[0])


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields.split())
        writer.writerows(rows)


def interval(values):
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def summarize(scores, digits, bad, method):
    """Apply the original simultaneous band and check the primary point independently."""
    from src.proposal_report import bootstrap_grid, onset_row, point_auc

    points, eligible = point_auc(scores, digits, bad)
    runs = bootstrap_grid(scores[:, :, None], digits, bad, np.arange(len(GRID)), P["bootstrap"])[:, :, 0]
    np.testing.assert_allclose(points, runs[0], equal_nan=True)
    by_digit = []
    for digit in range(10):
        mask = digits == digit
        wrong = int(bad[mask].sum())
        total = int(mask.sum())
        auc = float(roc_auc_score(bad[mask], scores[mask, J])) if 0 < wrong < total else None
        by_digit.append([digit, total, wrong, auc])
    estimates = [row[3] for row in by_digit if row[3] is not None]
    if eligible != len(estimates):
        raise ValueError("Digit support mismatch.")
    if eligible:
        np.testing.assert_allclose(points[J], np.mean(estimates))
    onset = onset_row("wrong_digit", method, GRID, runs, P["reference"])
    valid = np.isfinite(points)
    width = None
    if valid.any():
        width = float(np.quantile(np.abs(runs[1:, valid] - points[valid]).max(axis=1), 0.95))
    grid_rows = []
    for j in np.flatnonzero(valid):
        grid_rows.append([int(GRID[j]), int(P["timesteps"] - GRID[j]), points[j],
                          *interval(runs[1:, j]), points[j] - width, points[j] + width])
    row = dict(n=len(bad), wrong=int(bad.sum()), eligible_digits=int(eligible),
               auc_201=float(points[J]) if eligible else None,
               pointwise_95=interval(runs[1:, J]) if eligible else None,
               simultaneous_half_width=width, onset=onset[2], status=onset[-1])
    return row, by_digit, grid_rows, runs


def regression():
    """Reproduce the old held-out check without using it for selection."""
    parts = []
    for shard in sorted((OLD / "parents").glob("*.npz")):
        with np.load(shard) as data:
            m = (data["ids"] // 10) % 2 == 1
            parts.append((data["signals"][m][:, GRID - 1, 0], data["digits"][m], data["pred"][m]))
    hal, digits, pred = [np.concatenate(col) for col in zip(*parts)]
    row = summarize(hal, digits, pred != digits, "hal")[0]
    baseline = read(OLD / "hal_reproduction.json")
    for key, old_key in [("wrong", "wrong_digits"), ("n", "held_out"), ("onset", "warning_onset"),
                         ("auc_201", "local_hal_auc_at_201"), ("simultaneous_half_width", "simultaneous_half_width")]:
        np.testing.assert_allclose(row[key], baseline[old_key], rtol=1e-12, atol=1e-12)
    save(OUT / "regression.json", row)
    print(json.dumps(row, indent=2))


def gate():
    path = OUT / "validation_gate.json"
    if path.exists() or any((OUT / f"{name}_run.json").exists() for name in TEST):
        raise FileExistsError("The decision must be recorded once, before the test runs.")
    data = load("validation")
    digits = data["digits"]
    bad = data["pred"] != digits
    row, counts, _, _ = summarize(data["strength"], digits, bad, "strong_condition")
    passed = row["eligible_digits"] == 10 and row["pointwise_95"][0] > 0.5
    result = dict(frozen_at=datetime.now().isoformat(timespec="seconds"), protocol_sha256=sha(PLAN),
                  validation_sha256=sha(OUT / "validation.npz"), command="python scripts/mnist_fresh_report.py gate",
                  validation_positive_rms=row, test_positive_rms=passed, preserve_negative_rms=True)
    write_csv(OUT / "validation_digits.csv", "digit n wrong positive_rms_auc_201", counts)
    save(path, result)
    print(json.dumps(result, indent=2))


def held_out(name):
    info = read(OUT / f"{name}_run.json")
    if info["gate_sha256"] != sha(OUT / "validation_gate.json"):
        raise ValueError("The preregistered decision has changed.")
    data = load(name)
    return data, data["digits"], data["pred"] != data["digits"]


def write_tables(prefix, summary, digits, grid):
    save(OUT / f"{prefix}.json", summary)
    write_csv(OUT / f"{prefix}_digits.csv", "cohort method digit n wrong auc_201", digits)
    write_csv(OUT / f"{prefix}_grid.csv",
              "cohort method reverse_step ddpm_t auc point_low point_high simultaneous_low simultaneous_high", grid)
    print(json.dumps(summary, indent=2))


def hal_report():
    summary, digits, grid, labels = {}, [], [], []
    for name in TEST:
        data, y, bad = held_out(name)
        row, counts, rows, _ = summarize(data["hal"][:, GRID - 1], y, bad, "hal")
        summary[name] = row
        digits.extend([[name, "hal", *c] for c in counts])
        grid.extend([[name, "hal", *r] for r in rows])
        labels.extend(zip([name] * len(y), data["seeds"], y, data["pred"], data["probability"],
                          bad.astype(int), data["hal"][:, STEP - 1]))
    write_csv(OUT / "labels.csv", "cohort seed digit pred p_target wrong hal_201", labels)
    write_tables("hal", summary, digits, grid)


def condition_report():
    from src.proposal_report import bootstrap_grid

    gate_result = read(OUT / "validation_gate.json")
    methods = {"weak_condition": -1}
    if gate_result["test_positive_rms"]:
        methods["strong_condition"] = 1
    hal = read(OUT / "hal.json")
    summary, digits, grid, paired, values = {}, [], [], [], []
    for name in TEST:
        data, y, bad = held_out(name)
        summary[name] = {}
        strength = data["strength"]
        values.extend(zip([name] * len(y), data["seeds"], y, strength[:, J]))
        hal_step = data["hal"][:, STEP - 1]
        shared = np.stack([hal_step, strength[:, J]], axis=-1)
        runs = bootstrap_grid(shared[:, None], y, bad, [0], P["bootstrap"])[:, 0, :]
        np.testing.assert_allclose(runs[0, 0], hal[name]["auc_201"])
        for method, sign in methods.items():
            row, counts, rows, boot = summarize(sign * strength, y, bad, method)
            summary[name][method] = row
            digits.extend([[name, method, *c] for c in counts])
            grid.extend([[name, method, *r] for r in rows])
            np.testing.assert_allclose(boot[:, J], runs[:, 1] if sign == 1 else 1 - runs[:, 1])
            diff = boot[:, J] - runs[:, 0]
            paired.append([name, method, STEP, diff[0], *interval(diff[1:])])
    write_csv(OUT / "strength.csv", "cohort seed digit rms_201", values)
    write_csv(OUT / "paired_auc.csv", "cohort method step auc_minus_hal point_low point_high", paired)
    write_tables("condition", summary, digits, grid)


if __name__ == "__main__":
    actions = {"regression": regression, "gate": gate, "hal": hal_report, "condition": condition_report}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=actions)
    args = parser.parse_args()
    load_snapshot()
    actions[args.analysis]()
