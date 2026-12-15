"""Parent-level inference for stochastic continuations. Requires only tracked CSVs."""
import argparse
import csv
import hashlib

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.mnist_continuations import C, OUT, PLAN, STEPS
from scripts.mnist_fresh import read, save, sha
from scripts.mnist_matched_metrics import bounds, sample_counts


def panel(split, judge):
    p = C[split]
    path = OUT / f"{split}.csv"
    meta = read(OUT / f"{split}.json")
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if meta["continuation_protocol"] != sha(PLAN) or meta["csv_sha256"] != digest:
        raise ValueError("Unexpected continuation archive.")
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != p["count"] * len(STEPS):
        raise ValueError("Unexpected row count.")
    digits = np.arange(p["count"]) % 10
    data = []
    for step in STEPS:
        batch = [r for r in rows if int(r["step"]) == step]
        np.testing.assert_array_equal([int(r["seed"]) for r in batch], p["start"] + np.arange(len(digits)))
        np.testing.assert_array_equal([int(r["digit"]) for r in batch], digits)
        raw = [r[judge + "_siblings"] for r in batch]
        if any(len(v) != p["siblings"] or not v.isdigit() for v in raw):
            raise ValueError("Missing sibling label.")
        labels = np.array([[int(v) for v in text] for text in raw])
        scores = np.array([[float(r["hal"]), float(r["rms"])] for r in batch])
        pred = np.array([int(r[judge]) for r in batch])
        if not np.isfinite(scores).all() or not np.isin(pred, np.arange(10)).all():
            raise ValueError("Missing score or invalid parent.")
        if data:
            np.testing.assert_array_equal(data[0][0], pred)
        data.append((pred, labels != digits[:, None], scores))
    return digits, data[0][0] != digits, np.stack([z[1] for z in data], axis=1), np.stack([z[2] for z in data], axis=1)


def rates(counts, k, weights):
    """Average disagreements across distinct siblings or distinct parents in one digit."""
    n = counts.shape[0]
    if n < 2 or k < 2 or np.any((counts < 0) | (counts > k)):
        raise ValueError("Need multiple parents and siblings with valid failure counts.")
    same = (weights @ (2.0 * counts * (k - counts))) / (n * k * (k - 1))
    wrong = weights @ counts
    both = wrong * (n * k - wrong)
    diagonal = weights @ (counts * (k - counts))
    separate = 2 * (both - diagonal) / (n * (n - 1) * k**2)
    return same, separate


def disagreement(siblings, digits, repeats, seed):
    rng = np.random.default_rng(seed)
    count = siblings.sum(axis=-1)
    groups = []
    for y in np.unique(digits):
        local = count[digits == y]
        weights = sample_counts(rng, len(local), repeats)
        groups.append(rates(local, siblings.shape[-1], weights))
    same, separate = np.mean(groups, axis=0)
    if np.any(separate == 0):
        raise ValueError("Ratio undefined for a degenerate panel.")
    return same, separate, same / separate


def rank(original, siblings, scores, digits):
    """The original binary label is absent from both halves of every risk estimate."""
    first, last = np.split(siblings, 2, axis=1)
    a, b = first.mean(axis=1), last.mean(axis=1)
    risks = dict(hal=scores[:, 0], rms=scores[:, 1], first=a, last=b, all=siblings.mean(axis=1))
    rows = []
    for y in np.unique(digits):
        idx = digits == y
        wrong = original[idx]
        eligible = np.unique(wrong).size == 2
        varying = np.ptp(a[idx]) > 0 and np.ptp(b[idx]) > 0
        record = dict(digit=int(y), n=int(idx.sum()), wrong=int(wrong.sum()),
                      first_zero=int((a[idx] == 0).sum()), last_zero=int((b[idx] == 0).sum()),
                      rho=float(spearmanr(a[idx], b[idx]).statistic) if varying else None)
        for name, risk in risks.items():
            record[name] = float(roc_auc_score(wrong, risk[idx])) if eligible else None
        rows.append(record)
    summary = {}
    for key in ["rho", *risks]:
        observed = [r[key] for r in rows if r[key] is not None]
        summary[key] = float(np.mean(observed)) if observed else None
        summary[key + "_digits"] = len(observed)
    for key in ("wrong", "first_zero", "last_zero"):
        summary[key] = sum(r[key] for r in rows)
    return summary, rows


def interval(samples):
    low, high = bounds(samples[1:])
    return dict(value=float(samples[0]), low=low, high=high)


@threadpool_limits.wrap(limits=1)
def analyze(split):
    result = dict(command="python -m scripts.mnist_continuations_report " + split,
                  protocol_sha256=sha(PLAN), input_sha256=read(OUT / f"{split}.json")["csv_sha256"])
    for judge in ("lenet", "resnet"):
        digits, original, siblings, scores = panel(split, judge)
        same, across, remaining = disagreement(siblings, digits, C["bootstrap_repeats"], C["bootstrap_seed"])
        stats = dict(early_minus_late=interval(same[:, 0] - same[:, -1]), checkpoints=[])
        for j, step in enumerate(STEPS):
            summary, by_digit = rank(original, siblings[:, j], scores[:, j], digits)
            stats["checkpoints"].append(dict(step=step, same=interval(same[:, j]),
                                             across=interval(across[:, j]), remaining=interval(remaining[:, j]),
                                             ranking=summary, digits=by_digit))
        result[judge] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["smoke", "evaluation"])
    split = parser.parse_args().split
    result = analyze(split)
    save(OUT / f"{split}_summary.json", result)
    for judge in ("lenet", "resnet"):
        print(judge, "115 minus 279", result[judge]["early_minus_late"])
        for r in result[judge]["checkpoints"]:
            print(r["step"], r["same"], r["remaining"], r["ranking"])
