"""Estimate within-digit bounds on attainable ranking and two-way retention from repeated outcomes."""
from math import comb

import numpy as np
from threadpoolctl import threadpool_limits

from .support import CONT, P, cli, emit, read, record, require, rows, sha

CFG = P["ceiling"]
K = CFG["siblings"]
JUDGES = ("lenet", "resnet")
INPUTS = [CONT / x for x in ("protocol.json", "evaluation.json", "evaluation.csv")]


def split_kernel(total, k):
    """Conditional mean of (held-out error A - B) * sign(score A - B).

    Entry [i,j] integrates all independent k-subsets of two panels with i and j
    failures. The split is averaged exactly, even when the score counts tie.
    """
    require(0 < k < total, "Each panel needs both score and held-out observations.")
    m, a = np.arange(total+1)[:, None], np.arange(k+1)[None, :]
    h = np.array([[comb(i, j)*comb(total-i, k-j)/comb(total, k)
                   for j in range(k+1)] for i in range(total+1)])
    held = h * (m-a)/(total-k)
    directed = held @ np.sign(a.T-a) @ h.T
    return directed + directed.T


def kernels(total, counts):
    q = np.arange(total+1)[:, None]/total
    return dict(den=q*(1-q.T)+q.T*(1-q), upper=np.abs(q-q.T),
                **{f"split{k}": split_kernel(total, k) for k in counts})


def off_diagonal(hist, kernel):
    """U-statistic. Exclude self comparisons but keep distinct parents with equal counts."""
    size = hist.sum(axis=-1)
    require(np.all(size >= 2), "Need two parents.")
    return ((hist @ kernel * hist).sum(axis=-1)-hist @ kernel.diagonal())/(size*(size-1))


def rank_numerator(score, q, weight):
    """Evaluate an observed prefix signal against independent sibling fractions.

    Combine tied scores before computing weighted Mann-Whitney midranks.
    Return E[(q_i-q_j) sign(s_i-s_j)] over ordered pairs of distinct slots.
    """
    order = np.argsort(score, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    w = weight[:, order]
    count = np.add.reduceat(w, starts, axis=1)
    err = np.add.reduceat(w*q[order], starts, axis=1)
    n = count.sum(axis=1)
    difference = 2*count.cumsum(axis=1)-count-n[:, None]
    return 2*(err*difference).sum(axis=1)/(n*(n-1))


def failure_count(s, digit, total=K):
    require(len(s) == total and all(c in "0123456789" for c in s), "Missing sibling prediction.")
    return total-s.count(str(digit))


def load_panels():
    design, log = read(INPUTS[0]), read(INPUTS[1])
    require(sha(INPUTS[0]) == log["continuation_protocol"], "Changed generation design.")
    spec = design["evaluation"]
    require(design["checkpoints"] == CFG["steps"] and spec == log["split"] and
            design["model_seed"] == 33 and spec["siblings"] == K, "Different sampling panel.")
    data = rows(INPUTS[2], log["csv_sha256"])
    require(len(data) == spec["count"]*len(CFG["steps"]), "Wrong panel size.")
    start, n = spec["start"], spec["count"]
    panels, original = {}, None
    for step in CFG["steps"]:
        panel = sorted((r for r in data if int(r["step"]) == step), key=lambda r: int(r["seed"]))
        require([(int(r["seed"]), int(r["digit"])) for r in panel] ==
                [(start+i, i % 10) for i in range(n)], "Bad step alignment.")
        current = [(r["lenet"], r["resnet"]) for r in panel]
        require(original is None or current == original, "Original outcomes changed across steps.")
        original = current
        # The original outcomes are used only to check alignment.
        for d in range(10):
            block = panel[d::10]
            signals = {s: np.array([float(r[s]) for r in block]) for s in ("hal", "rms")}
            require(all(np.isfinite(v).all() for v in signals.values()), "Invalid signal.")
            errors = {j: np.array([failure_count(r[j+"_siblings"], d) for r in block]) for j in JUDGES}
            panels[d, step] = (signals, errors)
    return panels


def bootstrap_weights(rng, n, repeats):
    # Row zero is the observed sample. Use the same parent draws at all steps and for both judges.
    draw = rng.integers(n, size=(repeats, n)) + n*np.arange(repeats)[:, None]
    w = np.bincount(draw.ravel(), minlength=n*repeats).reshape(repeats, n)
    return np.vstack([np.ones((1, n)), w])


def estimate(counts, signals, w, mats):
    hist = w @ np.eye(K+1)[counts]
    values = {name: off_diagonal(hist, mat) for name, mat in mats.items()}
    denom = values.pop("den")
    require((denom > 0).all(), "A digit has no outcome variation. Do not silently drop it.")
    for signal, score in signals.items():
        values[signal] = rank_numerator(score, counts/K, w)
    estimates = {}
    for name, t in values.items():
        estimates["auc", name] = 0.5+t/(2*denom)
        estimates["gain_pp", name] = 50*t
    return denom, estimates


def numeric(x):
    return round(float(x), 9)


def analyze(panels, repeats):
    mats = kernels(K, CFG["selection_counts"])
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    detail, mean = [], {}
    for d in range(10):
        n = len(panels[d, CFG["steps"][0]][1]["lenet"])
        weight = bootstrap_weights(rng, n, repeats)
        for step in CFG["steps"]:
            signals, errors = panels[d, step]
            for judge in JUDGES:
                denom, estimates = estimate(errors[judge], signals, weight, mats)
                key = (judge, step)
                row = dict(judge=judge, step=step, digit=d, parents=n, failures=int(errors[judge].sum()),
                           trials=n*K, cross_parent_disagreement=numeric(denom[0]))
                for (metric, name), v in estimates.items():
                    row[metric+"_"+name] = numeric(v[0])
                    # Average the ten ratios, never pool parents across requested digits.
                    mean.setdefault((*key, metric, name), np.zeros(repeats+1))[:] += v/10
                detail.append(row)
    summary = []
    for judge in JUDGES:
        for step in CFG["steps"]:
            for metric in ("auc", "gain_pp"):
                key = judge, step, metric
                result = dict(judge=judge, step=step, ddpm_index=500-step, metric=metric)
                for name in ("hal", "rms", "split1", "split4", "split8", "split15", "upper",
                             "split15_minus_rms"):
                    v = (mean[(*key, "split15")]-mean[(*key, "rms")] if name == "split15_minus_rms"
                         else mean[(*key, name)])
                    result[name] = numeric(v[0])
                    lo, hi = np.percentile(v[1:], [2.5, 97.5])
                    result[name+"_lo"], result[name+"_hi"] = numeric(lo), numeric(hi)
                summary.append(result)
    return summary, detail


def main(action):
    with threadpool_limits(limits=1):
        if action == "smoke":
            np.testing.assert_allclose(split_kernel(2, 1), [[0, 0, 1], [0, -.5, 0], [1, 0, 0]])
            require(failure_count("0001", 0, 4) == 1, "Leading zeros lost.")
            outputs, detail = analyze(load_panels(), 4)
            require(len(outputs) == 12 and len(detail) == 60, "Incomplete smoke.")
            print("Panel alignment, two-sibling kernel and four draws passed.")
            return
        config = record(__file__, "python -m scripts.final_checks.ceiling save", INPUTS)
        config.update(smoke="python -m scripts.final_checks.ceiling smoke", settings=CFG,
                      bootstrap="Whole-parent percentiles within digit. Each low and high is pointwise.",
                      supplemental="Matched proxy scores use all sibling outcomes. The paired split15 minus "
                                   "RMS diagnostic uses the same resamples. No candidate selection.",
                      unit="Uniform macro-average over ten requested digits. Original outcomes excluded.")
        summary, detail = analyze(load_panels(), CFG["repeats"])
        emit("ceiling.csv", summary, action)
        emit("ceiling_digits.csv", detail, action)
        emit("ceiling.json", config, action)
        print("Verified", len(summary), "macro rows and", len(detail), "digit panels.")


if __name__ == "__main__":
    cli(__doc__, main)
