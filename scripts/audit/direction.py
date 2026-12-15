"""Separate RMS direction, observation time and case mix on archived matched pairs."""
import argparse

import numpy as np

from .common import CONT, MN, RGB, emit, groups, hits, manifest, pick, policy_seeds, read, require, rows, visual


def budget():
    log = read(MN / "complete.json")
    p = read(MN / "protocol.json")
    picks = rows(MN / "confirmation_choices.csv", log["choices_sha256"])
    labels = rows(MN / "confirmation_outcomes.csv", log["outcomes_sha256"])
    first, n = p["confirmation"]
    g = groups(n, 2)
    by_judge = {"lenet": [], "resnet": []}
    tie = np.random.default_rng(p["tie_seed"]).integers(2, size=g.shape[:2])
    for model in p["model_seeds"]:
        c = [r for r in picks if int(r["model"]) == model]
        labs = [r for r in labels if int(r["model"]) == model]
        require([(int(r["seed"]), int(r["digit"])) for r in labs] ==
                [(s, s % 10) for s in range(first, first+n)], "Invalid outcome identities.")
        ids = np.array([[int(r["seed_a"]), int(r["seed_b"])] for r in c])
        np.testing.assert_array_equal(ids.reshape(g.shape), first+g)
        scores = np.array([[float(r["rms_a"]), float(r["rms_b"])] for r in c]).reshape(g.shape)
        chosen = np.array([int(r["rms_pick"]) for r in c]).reshape(g.shape[:2])
        delta = scores[..., 1] - scores[..., 0]
        np.testing.assert_array_equal(chosen, np.where(delta == 0, tie, delta < 0))
        for key in by_judge:
            correct = np.array([int(r[key] == r["digit"]) for r in labs])
            pair = correct[g]
            low = np.take_along_axis(pair, chosen[..., None], axis=-1)[..., 0]
            by_judge[key].append(np.stack((low, pair.sum(axis=-1)-low), axis=-1))
    return {k: np.array(v) for k, v in by_judge.items()}


def mnist():
    log = read(CONT / "evaluation.json")
    source = rows(CONT / "evaluation.csv", log["csv_sha256"])
    cfg = read(CONT / "protocol.json")["evaluation"]
    start, n = cfg["start"], cfg["count"]
    scores, siblings, outcomes = {}, {}, {}
    for step in (201, 279):
        panel = [r for r in source if int(r["step"]) == step]
        require([(int(r["seed"]), int(r["digit"])) for r in panel] ==
                [(s, s % 10) for s in range(start, start+n)], "Invalid MNIST parent order.")
        scores[step] = np.array([float(r["rms"]) for r in panel])
        for key in ("lenet", "resnet"):
            original = np.array([int(r[key] == r["digit"]) for r in panel])
            np.testing.assert_array_equal(original, outcomes.setdefault(key, original))
            require(all(len(r[key+"_siblings"]) == cfg["siblings"] for r in panel), "Missing siblings.")
            siblings[key, step] = np.array([r[key+"_siblings"].count(r["digit"])/cfg["siblings"]
                                             for r in panel])
    return scores, outcomes, siblings


def rgb():
    log = read(RGB / "confirmation_airbench.json")
    images = visual(RGB, "confirmation", "trained")
    table = rows(RGB / "confirmation_scores.csv", read(RGB / "confirmation_suffix.json")["scores_sha256"])
    require([r["seed"] for r in table] == [r["seed"] for r in images], "Misaligned RGB scores.")
    preds = rows(RGB / "confirmation_airbench.csv", log["csv_sha256"])
    classes = {r["image_id"]: r["predicted"] for r in preds}
    require(len(classes) == len(preds), "Duplicate classifier key.")
    air = np.array([int(classes[r["image_id"]] == r["target"]) for r in images])
    scores = {t: np.array([float(r[f"rms{t}"]) for r in table]) for t in (201, 279)}
    g = groups(len(images), 2)
    chosen = policy_seeds(RGB, 2)
    np.testing.assert_array_equal(chosen["low279"], pick(-scores[279], g))
    np.testing.assert_array_equal(chosen["high201"], pick(scores[201], g))
    return scores, {"masked_AI": hits(images), "airbench": air}, {}


def decompose(pair):
    low, high = pair[..., 0], pair[..., 1]
    require(np.isin(pair, [0, 1]).all(), "Outcomes must be binary.")
    n, mixed = low.size, int((low != high).sum())
    wins = int((low > high).sum())
    effect = 100 * (wins - 0.5 * mixed) / n
    np.testing.assert_allclose(effect, 50 * (low-high).mean())
    return dict(pairs=n, mixed=mixed, low_wins=wins, high_wins=mixed-wins,
                low_hits=int(low.sum()), high_hits=int(high.sum()), uniform=float(pair.sum()/2),
                low_pp=effect, high_pp=-effect)


def analyze():
    summary, detail, timing = [], [], []
    for judge, pair in budget().items():
        summary.append(dict(panel="MNIST_budget", judge=judge, step=279, **decompose(pair)))
    for name, (scores, outcomes, siblings) in (("MNIST_parent", mnist()), ("CIFAR10", rgb())):
        g = groups(len(scores[201]), 2)
        lo = {t: pick(-v, g) for t, v in scores.items()}
        hi = {t: pick(v, g) for t, v in scores.items()}
        for judge, y in outcomes.items():
            for step in scores:
                require((lo[step] != hi[step]).all(), "Resolve tied scores before using complements.")
                pair = np.stack([y[lo[step]], y[hi[step]]], axis=-1)
                row = dict(panel=name, judge=judge, step=step, **decompose(pair))
                summary.append(row)
                for cls in range(10):
                    detail.append(dict(panel=name, judge=judge, step=step, label=cls, **decompose(pair[cls])))
            change = y[lo[201]] - y[lo[279]]
            check = {}
            for step in scores:
                if (judge, step) in siblings:
                    z = siblings[judge, step]
                    check[f"sibling_low{step}_pp"] = float(50*(z[lo[step]]-z[hi[step]]).mean())
            timing.append(dict(panel=name, judge=judge, changed=int((lo[201] != lo[279]).sum()),
                               low201_gains=int((change > 0).sum()), low201_losses=int((change < 0).sum()),
                               low201_minus_low279_pp=float(100*change.mean()), **check))
    return summary, detail, timing


def main(action):
    if action == "smoke":
        sample = np.array([[1, 0], [0, 0], [1, 1], [1, 0]])
        require(decompose(sample)["low_pp"] == 25, "Pair identity failed.")
        print("Pair decomposition smoke passed.")
        return
    summary, detail, timing = analyze()
    check = action == "check"
    inputs = [MN / "confirmation_choices.csv", MN / "confirmation_outcomes.csv", CONT / "evaluation.csv",
              RGB / "confirmation_scores.csv", RGB / "confirmation_airbench.csv",
              RGB / "confirmation_visual.csv", RGB / "choices.csv"]
    emit("direction.csv", summary, check)
    emit("direction_classes.csv", detail, check)
    emit("direction.json", dict(**manifest(__file__, "save", inputs), timing=timing,
         smoke="python -m scripts.audit.direction smoke", source_runs=["mnist_equal_budget/complete.json",
         "mnist_continuations/evaluation.json", "cifar_rms/confirmation_suffix.json"]), check)
    print("Verified", len(summary), "RMS comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "save", "check"])
    main(parser.parse_args().action)
