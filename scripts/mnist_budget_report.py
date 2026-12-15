"""Audit precommitted choices and compare policies with a shared pair-index bootstrap."""
import csv
import hashlib

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.mnist_budget import B, OUT, PLAN, POLICIES, SEEDS, read, read_rows, sha
from scripts.mnist_matched_metrics import bounds, sample_counts


def csv_hash(name):
    return hashlib.sha256((OUT / f"{name}.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_choices(split):
    """Reconstruct the pairing and picks without reading any final label."""
    frozen = read(OUT / f"{split}_freeze.json")
    if frozen["protocol_sha256"] != sha(PLAN) or frozen["choices_sha256"] != csv_hash(split + "_choices"):
        raise ValueError("Changed design or decision table.")
    if split == "confirmation" and frozen["selected_sha256"] != sha(OUT / "selected.json"):
        raise ValueError("Decision table was not generated under the saved validation choice.")
    start, n = B[split]
    models = SEEDS[:1] if split == "smoke" else SEEDS
    rows = read_rows(split + "_choices")
    if len(rows) != len(models) * n // 2:
        raise ValueError("Incomplete choice table.")
    a = np.arange(start, start + n).reshape(-1, 10).T[:, ::2].ravel()
    digits = (a - start) % 10
    tie = np.random.default_rng(B["tie_seed"]).integers(2, size=len(a))
    random = np.random.default_rng(B["random_seed"]).integers(2, size=len(a))
    picks = {k: [] for k in (*POLICIES, "random")}
    for seed in models:
        group = [r for r in rows if int(r["model"]) == seed]

        def vector(key, dtype=int):
            return np.array([r[key] for r in group], dtype=dtype)

        np.testing.assert_array_equal(vector("digit"), digits)
        np.testing.assert_array_equal(vector("seed_a"), a)
        np.testing.assert_array_equal(vector("seed_b"), a + 10)
        for key in picks:
            if key == "random":
                expected = random
            else:
                left, right = vector(key + "_a", float), vector(key + "_b", float)
                if not (np.isfinite(left).all() and np.isfinite(right).all()):
                    raise ValueError("Invalid risk.")
                expected = np.where(left == right, tie, (right < left).astype(int))
            np.testing.assert_array_equal(expected, vector(key + "_pick"))
            picks[key].append(expected)
    return digits, {k: np.stack(v) for k, v in picks.items()}


def verify_outcomes(split):
    digits, picks = verify_choices(split)
    log = read(OUT / ("complete.json" if split == "confirmation" else f"{split}.json"))
    frozen = read(OUT / f"{split}_freeze.json")
    if (log["outcomes_sha256"] != csv_hash(split + "_outcomes")
            or log["choices_sha256"] != frozen["choices_sha256"]
            or log["suffix_started_at"] < frozen["choices_saved_at"]):
        raise ValueError("Unexpected output provenance.")
    labels = read_rows(split + "_outcomes")
    start, n = B[split]
    models = SEEDS[:1] if split == "smoke" else SEEDS
    if len(labels) != len(models) * n:
        raise ValueError("Unexpected label count.")
    errors = {}
    for judge in ("lenet", "resnet"):
        blocks = []
        for seed in models:
            group = [r for r in labels if int(r["model"]) == seed]
            np.testing.assert_array_equal([int(r["seed"]) for r in group], start + np.arange(n))
            np.testing.assert_array_equal([int(r["digit"]) for r in group], np.arange(n) % 10)
            wrong = np.array([int(r[judge] != r["digit"]) for r in group])
            blocks.append(wrong.reshape(-1, 10).T.reshape(-1, 2))
        errors[judge] = np.stack(blocks)
    return digits, picks, errors


def chosen_errors(errors, picks):
    return {k: np.take_along_axis(errors, v[..., None], axis=-1)[..., 0] for k, v in picks.items()}


def verify_gate():
    _, picks, labels = verify_outcomes("validation")
    errors = chosen_errors(labels["lenet"], picks)
    counts = {k: int(errors[k].sum()) for k in POLICIES}
    selected = read(OUT / "selected.json")
    if (counts != selected["wrong"] or min(counts, key=counts.get) != selected["selected"]
            or selected["validation_sha256"] != sha(OUT / "validation.json")
            or selected["protocol_sha256"] != sha(PLAN)):
        raise ValueError("Validation decision mismatch.")
    return selected["selected"]


def bootstrap(matrix, digits, repeats, seed):
    """Columns are contrasts. Average generators first to resample common pairs together."""
    rng = np.random.default_rng(seed)
    means = matrix.mean(axis=0)
    sums = np.zeros((repeats, means.shape[1]))
    for digit in np.unique(digits):
        group = means[digits == digit]
        weights = sample_counts(rng, len(group), repeats)[1:]
        sums += weights @ group
    return sums * (100 / len(digits))


@threadpool_limits.wrap(limits=1)
def analyze():
    selected = verify_gate()
    digits, picks, labels = verify_outcomes("confirmation")
    rows = []
    columns = []
    for judge, all_errors in labels.items():
        values = chosen_errors(all_errors, picks)
        for model in ["combined", *SEEDS]:
            idx = slice(None) if model == "combined" else [SEEDS.index(model)]
            outcomes = all_errors[idx]
            uniform = outcomes.mean(axis=-1)
            oracle = outcomes.min(axis=-1)
            for key in POLICIES:
                wrong = values[key][idx]
                vs_random = values["random"][idx] - wrong
                contrasts = np.stack([uniform - wrong, vs_random, values["hal"][idx] - wrong], axis=-1)
                columns.append(contrasts.mean(axis=0))
                step, extra = B["policies"][key]
                row = dict(judge=judge, model=model, policy=key, validation_choice=int(key == selected),
                           decision_step=step, cost=B["timesteps"] + step + 2 * extra,
                           seed_pairs=len(digits), returned=wrong.size, wrong=int(wrong.sum()),
                           expected_wrong=uniform.sum(), oracle_wrong=int(oracle.sum()),
                           random_wrong=int(values["random"][idx].sum()),
                           gains=int((vs_random > 0).sum()), losses=int((vs_random < 0).sum()), net=int(vs_random.sum()))
                rows.append(row)
    # Each column has one observation per shared seed pair. Use the same draws for every contrast.
    matrix = np.concatenate(columns, axis=1)[None, :, :]
    draws = bootstrap(matrix, digits, B["bootstrap_repeats"], B["bootstrap_seed"])
    for i, row in enumerate(rows):
        for j, name in enumerate(("uniform", "random", "hal")):
            row[name + "_gain_pp"] = 100 * columns[i][:, j].mean()
            row[name + "_low"], row[name + "_high"] = bounds(draws[:, 3 * i + j])
    return rows


if __name__ == "__main__":
    summary = analyze()
    with (OUT / "effects.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    for item in summary:
        if item["model"] == "combined" and item["validation_choice"]:
            print(item)
