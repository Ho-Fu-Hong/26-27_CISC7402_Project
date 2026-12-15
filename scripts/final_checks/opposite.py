"""Decompose two MNIST selection comparisons by which candidate each policy kept."""
import numpy as np

from .support import MN, P, ROB, ROOT, cli, emit, read, record, require, rows

CFG = P["disagreement"]
INPUTS = [ROB / "protocol.json", ROB / "step201.csv", ROB / "policy.csv", MN / "protocol.json",
          MN / "confirmation_choices.csv", MN / "confirmation_outcomes.csv", MN / "complete.json",
          MN / "effects.csv", ROOT / "results/report_checks/notebook.json"]
MODELS = read(MN / "protocol.json")["model_seeds"]


def lower(values, tie_seed):
    """Value shape is model x digit x pair x two candidates. Ties share the original coins."""
    require(np.isfinite(values).all() and values.shape[-1] == 2, "Invalid risk.")
    a, b = values[..., 0], values[..., 1]
    tie = np.random.default_rng(tie_seed).integers(2, size=a.shape[1:])
    return np.where(a == b, tie, (b < a).astype(int))


def at201():
    cfg = read(ROB / "protocol.json")
    first, n = cfg["evaluation"]
    digest = read(INPUTS[-1])["sha256"]["results/mnist_robustness/step201.csv"]
    data = rows(ROB / "step201.csv", digest)
    require(MODELS == cfg["train_seeds"] and len(data) == n*len(MODELS), "Missing seed rows.")
    require([(int(r["training_seed"]), int(r["seed"]), int(r["digit"])) for r in data] ==
            [(m, s, s % 10) for m in MODELS for s in range(first, first+n)], "Wrong seed order.")

    def panel(key, dtype=int):
        flat = np.array([r[key] for r in data], dtype=dtype)
        return flat.reshape(len(MODELS), -1, 10).transpose(0, 2, 1).reshape(len(MODELS), 10, -1, 2)

    bad = {k: panel(k) for k in ("wrong", "second_judge", "reject", "fragment")}
    for k, judge in (("wrong", "lenet"), ("second_judge", "resnet")):
        np.testing.assert_array_equal(bad[k], panel(judge+"_pred") != panel("digit"))
    require((bad["reject"] >= bad["wrong"]).all() and not np.any(bad["wrong"] & bad["fragment"]),
            "Endpoint definitions changed.")
    bad["low_conf_correct"] = bad["reject"] - bad["wrong"]
    policy = {k: lower(panel(k, float), cfg["tie_seed"]) for k in ("hal", "rms")}
    for r in rows(ROB / "policy.csv"):
        j = MODELS.index(int(r["training_seed"]))
        e = retained(bad[r["outcome"]], policy[r["method"]])
        require(e[j].sum() == int(r["selected_wrong"]), "Different 201 choices.")
    return policy, bad


def at781():
    cfg, log = read(MN / "protocol.json"), read(MN / "complete.json")
    first, n = cfg["confirmation"]
    choices = rows(MN / "confirmation_choices.csv", log["choices_sha256"])
    outcome = rows(MN / "confirmation_outcomes.csv", log["outcomes_sha256"])
    require([(int(r["model"]), int(r["seed"]), int(r["digit"])) for r in outcome] ==
            [(m, i, i % 10) for m in MODELS for i in range(first, first+n)], "Incomplete budget labels.")
    require([(int(r["model"]), int(r["digit"]), int(r["seed_a"]), int(r["seed_b"])) for r in choices] ==
            [(m, d, i, i+10) for m in MODELS for d in range(10)
             for i in range(first+d, first+n, 20)], "Budget pair mismatch.")
    policy, bad = {}, {}
    for method in ("hal", "rms"):
        risks = np.array([[float(r[method+"_a"]), float(r[method+"_b"])] for r in choices])
        idx = lower(risks.reshape(len(MODELS), 10, -1, 2), cfg["tie_seed"])
        np.testing.assert_array_equal(idx.ravel(), [int(r[method+"_pick"]) for r in choices])
        policy[method] = idx
    for key, judge in (("wrong", "lenet"), ("second_judge", "resnet")):
        errors = np.array([int(r[judge] != r["digit"]) for r in outcome])
        bad[key] = errors.reshape(len(MODELS), -1, 10).transpose(0, 2, 1).reshape(len(MODELS), 10, -1, 2)
        for r in rows(MN / "effects.csv"):
            if r["judge"] == judge and r["model"] == "combined" and r["policy"] in policy:
                require(retained(bad[key], policy[r["policy"]]).sum() == int(r["wrong"]), "Wrong budget tally.")
    return policy, bad


def retained(y, idx):
    return np.take_along_axis(y, idx[..., None], axis=-1)[..., 0]


def cells(split, h, r):
    """Columns refer to proxy failure. A gain means Hal failed and RMS passed."""
    require(split.shape == h.shape == r.shape and np.isin(h, [0, 1]).all() and np.isin(r, [0, 1]).all(),
            "Expected aligned binary failures.")
    require(not np.any((~split) & (h != r)), "Same pick with different endpoints.")
    wins, losses = int((h > r).sum()), int((h < r).sum())
    return dict(pairs=h.size, opposite=int(split.sum()), shared_fail=int(h[~split].sum()),
                both_pass=int(((h+r == 0) & split).sum()), both_fail=int(((h+r == 2) & split).sum()),
                rms_only_pass=wins, hal_only_pass=losses, hal_fail=int(h.sum()), rms_fail=int(r.sum()),
                net=wins-losses, gain_pp=round(float(100*(h-r).mean()), 8))


def intervals(delta, repeats):
    # One index per original pair. Keep the three models and all endpoints together.
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    means = delta.mean(axis=0)
    c, n, q = means.shape
    draws = np.zeros((repeats, q))
    for group in means:
        for start in range(0, repeats, 250):
            part = draws[start:start+250]
            idx = rng.integers(n, size=(len(part), n))
            part += group[idx].sum(axis=1)
    return np.percentile(draws*(100/(c*n)), [2.5, 97.5], axis=0).round(8)


def analyze(panel, policy, labels, repeats):
    split = policy["hal"] != policy["rms"]
    pairs = {k: [retained(y, policy[m]) for m in ("hal", "rms")] for k, y in labels.items()}
    bounds = intervals(np.stack([h-r for h, r in pairs.values()], axis=-1), repeats)
    summary, detail = [], []
    for i, (key, (h, r)) in enumerate(pairs.items()):
        row = cells(split, h, r)
        summary.append(dict(panel=panel, endpoint=key, **row, low=bounds[0, i], high=bounds[1, i]))
        for j, model in enumerate(MODELS):
            for digit in range(10):
                detail.append(dict(panel=panel, endpoint=key, model=model, digit=digit,
                                   **cells(split[j, digit], h[j, digit], r[j, digit])))
    # Direction on the subset where both judges see exactly one valid answer.
    d1 = pairs["wrong"][0]-pairs["wrong"][1]
    d2 = pairs["second_judge"][0]-pairs["second_judge"][1]
    overlap = dict(panel=panel, rms_both_judges=int(((d1 == 1) & (d2 == 1)).sum()),
                   hal_both_judges=int(((d1 == -1) & (d2 == -1)).sum()),
                   opposite_winners=int(((d1*d2) == -1).sum()),
                   one_judge_only=int(((d1 == 0) != (d2 == 0)).sum()))
    return summary, detail, overlap


def correct_pairs(policy, labels):
    """Descriptive guard: a wrong prediction cannot have the fragmentation label."""
    split = policy["hal"] != policy["rms"]
    mask = split & ~labels["wrong"].astype(bool).any(axis=-1)
    result = []
    for endpoint in ("fragment", "low_conf_correct"):
        h, r = (retained(labels[endpoint], policy[m])[mask] for m in ("hal", "rms"))
        result.append(dict(endpoint=endpoint, **cells(np.ones(len(h), bool), h, r)))
    return result


def main(action):
    if action == "smoke":
        row = cells(np.array([0, 1, 1, 1, 1], bool), np.array([1, 0, 1, 0, 1]), np.array([1, 1, 0, 0, 1]))
        require(row["opposite"] == 4 and row["shared_fail"] == row["both_fail"] == row["both_pass"] ==
                row["hal_only_pass"] == row["rms_only_pass"] == 1, "Opposite-pick fixture failed.")
        intervals(np.zeros((3, 10, 2, 2)), 10)
        print("Opposite-pick smoke passed.")
        return
    config = record(__file__, "python -m scripts.final_checks.opposite save", INPUTS)
    config.update(smoke="python -m scripts.final_checks.opposite smoke", settings=CFG, overlap=[])
    all_rows, by_digit = [], []
    for name, prepare in (("step201", at201), ("calls781", at781)):
        policy, labels = prepare()
        totals, detail, judges = analyze(name, policy, labels, CFG["repeats"])
        if name == "step201":
            config["post_hoc_both_lenet_correct_opposing_picks"] = correct_pairs(policy, labels)
        all_rows.extend(totals)
        by_digit.extend(detail)
        config["overlap"].append(judges)
    emit("opposite.csv", all_rows, action)
    emit("opposite_detail.csv", by_digit, action)
    emit("opposite.json", config, action)
    print("Verified", len(all_rows), "comparisons and", len(by_digit), "model-digit cells.")


if __name__ == "__main__":
    cli(__doc__, main)
