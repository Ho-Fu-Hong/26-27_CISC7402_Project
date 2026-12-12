"""Replay two equal-budget retention policies on disjoint, matched MNIST pairs."""
import csv
import json

import numpy as np

from scripts.mnist_fresh import GRID, OUT, P, TEST, load, read, save, sha


def choose(seeds, digits, hal, cohort):
    """Inputs deliberately exclude labels, confidence and future denoising steps."""
    if len(np.unique(seeds)) != len(seeds) or not np.isfinite(hal).all():
        raise ValueError("Expect unique seeds and complete decision-time Hal values.")
    order = np.lexsort((seeds, digits))
    if len(order) % 2 or np.any(digits[order[::2]] != digits[order[1::2]]):
        raise ValueError("Every requested digit must have an even number of candidates.")
    left, right = order[::2], order[1::2]

    def flips(key):
        return np.random.default_rng([P[key], cohort]).integers(2, size=len(left)).astype(bool)

    tie = hal[left] == hal[right]
    prefer_right = (hal[right] < hal[left]) | (tie & flips("tie_seed"))
    return left, right, np.where(prefer_right, right, left), np.where(flips("random_seed"), right, left)


def replay(data, cohort):
    seeds, y = data["seeds"], data["digits"]
    hal = data["hal"][:, P["primary_step"] - 1]
    a, b, keep, random = choose(seeds, y, hal, cohort)
    wrong = (data["pred"] != y).astype(int)
    return dict(cohort=np.full(len(a), TEST[cohort]), digit=y[a], seed_a=seeds[a], seed_b=seeds[b],
                hal_a=hal[a], hal_b=hal[b], wrong_a=wrong[a], wrong_b=wrong[b],
                hal_seed=seeds[keep], random_seed=seeds[random], hal_wrong=wrong[keep],
                random_wrong=wrong[random], gain=wrong[random] - wrong[keep])


def counts(pairs):
    gain = pairs["gain"]
    high, low = pairs["wrong_a"], pairs["wrong_b"]
    expected = (high + low) / 2
    selected = pairs["hal_wrong"]
    return dict(pairs=len(gain), ties=int((pairs["hal_a"] == pairs["hal_b"]).sum()),
                hal_wrong=int(selected.sum()), random_wrong=int(pairs["random_wrong"].sum()),
                gains=int((gain > 0).sum()), losses=int((gain < 0).sum()), net=int(gain.sum()),
                reduction_pp=float(100 * gain.mean()), uniform_expected_wrong=float(expected.sum()),
                expected_reduction_pp=float(100 * (expected - selected).mean()),
                oracle_wrong=int((high & low).sum()), discordant_candidates=int((high != low).sum()))


def paired_bootstrap(pairs):
    """Resample whole pairs, preserving counts for each cohort and target digit."""
    rng = np.random.default_rng(P["paired_seed"])
    diff = np.column_stack([pairs["gain"],
                            (pairs["wrong_a"] + pairs["wrong_b"]) / 2 - pairs["hal_wrong"]])
    totals = np.zeros((P["paired_repeats"], 2))
    for name in np.unique(pairs["cohort"]):
        for digit in np.unique(pairs["digit"]):
            idx = np.flatnonzero((pairs["cohort"] == name) & (pairs["digit"] == digit))
            if len(idx):
                samples = rng.choice(idx, size=(P["paired_repeats"], len(idx)))
                totals += diff[samples].sum(axis=1)
    lower, upper = np.quantile(totals * (100 / len(diff)), [0.025, 0.975], axis=0)
    return dict(reduction_pp_95=[lower[0], upper[0]], expected_reduction_pp_95=[lower[1], upper[1]])


def main():
    prior = read(OUT / "hal.json")
    groups = []
    for i, name in enumerate(TEST):
        if read(OUT / f"{name}_run.json")["gate_sha256"] != sha(OUT / "validation_gate.json"):
            raise ValueError("Validation decision changed.")
        pairs = replay(load(name), i)
        np.testing.assert_equal(pairs["wrong_a"].sum() + pairs["wrong_b"].sum(), prior[name]["wrong"])
        groups.append(pairs)
    all_pairs = {k: np.concatenate([g[k] for g in groups]) for k in groups[0]}
    with (OUT / "selection_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(all_pairs.keys())
        writer.writerows(zip(*all_pairs.values()))
    by_digit = [dict(digit=digit, **counts({k: v[all_pairs["digit"] == digit] for k, v in all_pairs.items()}))
                for digit in range(10)]
    with (OUT / "selection_digits.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=by_digit[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(by_digit)
    step, total = P["primary_step"], P["timesteps"]
    summary = dict(command="python -m scripts.mnist_pair_selection", decision_step=step,
                   policy_conditional_nfe=2 * step + (total - step), single_nfe=total,
                   oracle_conditional_nfe=2 * total, actual_archive_nfe_per_pair=2 * (total + len(GRID)))
    for name, pairs in zip((*TEST, "combined"), [*groups, all_pairs]):
        summary[name] = {**counts(pairs), **paired_bootstrap(pairs)}
    save(OUT / "selection.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
