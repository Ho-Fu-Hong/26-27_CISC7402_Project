"""Independently replay the Hal warning criterion from archived trajectories and portable ranks."""
import gzip
import io

import numpy as np
from scipy.stats import rankdata

from .support import DEST, ROB, ROOT, cli, emit, read, record, require, rows, sha
from .pooling import COLUMNS, GRID, MODELS, SOURCE

OLD = ROOT / "results/mnist_reproduction/seed33"
FRESH = OLD.parent / "fresh"
HISTORY = DEST / "hal_history.csv.gz"
STEPS = np.array(GRID[1:])
INDEX = GRID.index(201)-1
F = read(FRESH / "protocol.json")
FILES = [OLD / f for f in ("protocol.json", "labels.csv", "curves.csv", "onsets.csv", "reference.json")]
FILES += [FRESH / f for f in ("protocol.json", "regression.json", "labels.csv", "hal.json", "hal_grid.csv",
                              "A_run.json", "B_run.json", "C_run.json")]
FILES += [ROB / f for f in ("protocol.json", "estimates.csv", "grid.csv", "step201.csv")]
FILES += [SOURCE, ROOT/"scripts/final_checks/pooling.py"]


def rank_history():
    batches = sorted((OLD/"parents").glob("*.npz"))
    columns = {name: [] for name in ("digits", "pred", "seeds", "signals")}
    for path in batches:
        with np.load(path, allow_pickle=False) as archive:
            for k in columns:
                data = archive[k]
                columns[k].append(data[:, STEPS-1, 0] if k == "signals" else data)
    original = {k: np.concatenate(v) for k, v in columns.items()}
    table = rows(OLD/"labels.csv")
    outputs = []
    for i, cohort in enumerate(("original", "A", "B", "C")):
        if i == 0:
            for k, col in (("digits", "digit"), ("pred", "final_class"), ("seeds", "seed")):
                np.testing.assert_array_equal(original[k], [int(r[col]) for r in table])
            idx = np.array([r["split"] == "test" for r in table])
            signal, seeds = original["signals"][idx], original["seeds"][idx]
        else:
            path = FRESH / f"{cohort}.npz"
            require(sha(path) == read(FRESH/f"{cohort}_run.json")["archive_sha256"], "Changed Hal inputs.")
            with np.load(path, allow_pickle=False) as data:
                signal, seeds = data["hal"][:, STEPS-1], data["seeds"]
                labels = [r for r in rows(FRESH/"labels.csv") if r["cohort"] == cohort]
                for k, col in (("digits", "digit"), ("pred", "pred"), ("seeds", "seed")):
                    np.testing.assert_array_equal(data[k], [int(r[col]) for r in labels])
        require(signal.shape == (1000, 20) and np.isfinite(signal).all(), "Incomplete Hal history.")
        outputs.append(np.column_stack([np.full(len(seeds), i), seeds, rankdata(signal, axis=0, method="dense")]))
    return np.vstack(outputs).astype(int)


def history(action):
    header = "cohort_id,seed,"+",".join(f"hal_{t}" for t in STEPS)
    if action == "save":
        buf = io.StringIO()
        np.savetxt(buf, rank_history(), fmt="%d", delimiter=",", comments="", header=header)
        with HISTORY.open("xb") as f:
            f.write(gzip.compress(buf.getvalue().encode("ascii"), compresslevel=6, mtime=0))
    with gzip.open(HISTORY, "rt", encoding="ascii") as f:
        require(f.readline().strip() == header, "Incorrect Hal columns.")
        matrix = np.loadtxt(f, dtype=int, delimiter=",")
    require(matrix.shape == (4000, 22), "Missing Hal ranks.")
    if action == "check" and (OLD/"parents").exists() and all((FRESH/f"{name}.npz").exists() for name in "ABC"):
        np.testing.assert_array_equal(matrix, rank_history())
        print("Re-extracted ranks from all four local cohorts.")
    return matrix


def frequencies(rng, n, draws):
    sampled = rng.integers(n, size=(draws, n)) + n*np.arange(draws)[:, None]
    out = np.bincount(sampled.ravel(), minlength=n*draws).reshape(draws, n)
    return np.vstack([np.ones(n, dtype=int), out])


def auc_grid(x, digits, fail, draws, seed):
    """Count lower, equal and higher negative scores by binary search in each stratum."""
    rng = np.random.default_rng(seed)
    total = np.zeros((draws+1, x.shape[1]))
    for d in np.unique(digits):
        pos = x[(digits == d) & fail]
        neg = x[(digits == d) & ~fail]
        require(len(pos) and len(neg), "Both outcomes needed for this audit.")
        vp, vn = (frequencies(rng, len(group), draws) for group in (pos, neg))
        for j in range(x.shape[1]):
            order = np.argsort(neg[:, j])
            ref = neg[order, j]
            left = np.searchsorted(ref, pos[:, j], "left")
            right = np.searchsorted(ref, pos[:, j], "right")
            # One copy for strictly below and one copy for at most. Their mean credits ties by half.
            count = np.column_stack([np.zeros(draws+1), np.cumsum(vn[:, order], axis=1)])
            credit = count[:, left]+count[:, right]
            total[:, j] += (credit*vp).sum(axis=1)/(2*len(pos)*len(neg))
    return total/len(np.unique(digits))


def summarize(name, outcome, raw, table, label, reference):
    digit = np.array([int(r["digit"]) for r in table])
    fail = np.array([bool(int(r[label])) for r in table])
    scores = auc_grid(raw, digit, fail, F["bootstrap"], F["bootstrap_seed"])
    width = np.percentile(np.max(np.abs(scores[1:]-scores[0]), axis=1), 95)
    low, high = np.percentile(scores[1:, INDEX], [2.5, 97.5])
    above = scores[0] - width > .5
    idx = np.flatnonzero(above[1:] & above[:-1])
    onset = int(STEPS[idx[0]]) if len(idx) else None
    expected = [float(reference["auc_201"]), float(reference["simultaneous_half_width"]),
                *map(float, reference["pointwise_95"])]
    np.testing.assert_allclose([scores[0, INDEX], width, low, high], expected, rtol=0, atol=1e-12)
    require(len(fail) == int(reference["n"]) and fail.sum() == int(reference["wrong"]) and
            onset == reference["onset"], "Onset or support mismatch.")
    result = dict(panel=name, outcome=outcome, n=len(digit), failures=int(fail.sum()), onset=onset,
                  auc_201=round(scores[0, INDEX], 9), point_low=round(low, 9), point_high=round(high, 9),
                  simultaneous_width=round(width, 9))
    return result, scores[0]


def masks(table):
    reference = read(OLD/"reference.json")
    for r in table:
        d = int(r["digit"])
        wrong = int(r["lenet_pred"]) != d
        observed = (wrong, int(r["resnet_pred"]) != d,
                    wrong or float(r["lenet_p"]) < reference["confidence_floor"][d],
                    not wrong and int(r["area"]) > reference["fragment_area_floor"][d])
        require(observed == tuple(int(r[k]) for k in ("wrong", "second_judge", "reject", "fragment")),
                "Endpoint mismatch.")


def main(action):
    if action == "smoke":
        v = np.array([[1], [1], [2], [0]])
        draws = auc_grid(v, np.zeros(4), np.array([1, 0, 1, 0], bool), 4, 17)
        require(draws[0, 0] == .875, "Tied ranking fixture.")
        print("Ordered comparison fixture passed.")
        return
    params = read(ROB / "protocol.json")
    require(F["bootstrap_seed"] == params["bootstrap_seed"] == 7402 and
            F["bootstrap"] == params["bootstrap_repeats"] == read(OLD/"protocol.json")["bootstrap"] == 500,
            "Bootstrap design differs.")
    data, output = history(action), []
    for i, name in enumerate(("original", "A", "B", "C")):
        if i == 0:
            group = [r for r in rows(OLD/"labels.csv") if r["split"] == "test"]
            summary = read(FRESH/"regression.json")
            expected = [float(r["auc"]) for r in rows(OLD/"curves.csv") if r["population"] == "all_test"
                        and r["outcome"] == "wrong_digit" and r["method"] == "x0_window_variance"
                        and int(r["reverse_step"]) in STEPS]
            label = "wrong_digit"
        else:
            group = [r for r in rows(FRESH/"labels.csv") if r["cohort"] == name]
            summary = read(FRESH/"hal.json")[name]
            expected = [float(r["auc"]) for r in rows(FRESH/"hal_grid.csv") if r["cohort"] == name]
            label = "wrong"
        block = data[data[:, 0] == i]
        np.testing.assert_array_equal(block[:, 1], [int(r["seed"]) for r in group])
        row, grid = summarize(name, "wrong", block[:, 2:], group, label, summary)
        np.testing.assert_allclose(grid, expected, rtol=0, atol=1e-12)
        output.append(row)
    matched = rows(ROB/"step201.csv")
    masks(matched)
    main_grid = rows(ROB/"grid.csv")
    with gzip.open(SOURCE, "rt", encoding="ascii") as f:
        require(f.readline().strip().split(",")[2:] == COLUMNS, "Invalid matched column order.")
        signals = np.loadtxt(f, delimiter=",", dtype=int)
    np.testing.assert_array_equal(signals[:, :2], [[int(r["training_seed"]), int(r["seed"])] for r in matched])
    for ref in rows(ROB/"estimates.csv"):
        if ref["method"] != "hal":
            continue
        model, endpoint = ref["training_seed"], ref["outcome"]
        scores = signals[signals[:, 0] == int(model)][:, [2+COLUMNS.index(f"hal_{t}") for t in STEPS]]
        group = [r for r in matched if r["training_seed"] == model]
        summary = dict(n=ref["n"], wrong=ref["failures"], onset=int(ref["onset"]) if ref["onset"] else None,
                       pointwise_95=[ref["low"], ref["high"]], simultaneous_half_width=ref["width"],
                       auc_201=ref["auc_201"])
        row, curve = summarize("matched"+model, endpoint, scores, group, endpoint, summary)
        ref_grid = [r for r in main_grid if (r["training_seed"], r["outcome"], r["method"]) ==
                    (model, endpoint, "hal")]
        np.testing.assert_array_equal(STEPS, [int(r["step"]) for r in ref_grid])
        np.testing.assert_allclose(curve, [float(r["auc"]) for r in ref_grid], rtol=0, atol=1e-12)
        np.testing.assert_allclose(curve-float(ref["width"]), [float(r["simultaneous_low"]) for r in ref_grid],
                                   rtol=0, atol=1e-12)
        output.append(row)
    require(len(output) == 4+4*len(MODELS), "Missing cohorts.")
    config = record(__file__, "python -m scripts.final_checks.onsets save", FILES+[HISTORY])
    config.update(smoke="python -m scripts.final_checks.onsets smoke", grid=STEPS.tolist(), draws=F["bootstrap"],
                  seed=F["bootstrap_seed"], history="Dense ranks. Cohort IDs 0 through 3 map to original, A, B, C.",
                  strata="Requested digit and binary outcome. Paired draws over valid grid points.",
                  detection="First of two adjacent lower simultaneous limits strictly over chance. Window ten.")
    emit("onset_replay.csv", output, action)
    emit("onset_replay.json", config, action)
    print("Reproduced 16 panel-endpoint onsets, pointwise limits and 320 AUROCs.")


if __name__ == "__main__":
    cli(__doc__, main)
