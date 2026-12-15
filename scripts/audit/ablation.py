"""Ablate nine causal feature sets without allowing confirmation labels into the fit."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from scripts import cifar_probe_rank as parent
from .common import CFG, OUT, PROBE, RGB, emit, groups, manifest, pick, policy_seeds, read, require, sha

ARMS = CFG["ablation"]["arms"]
LOCK = OUT / "ablation_lock.json"


def subsets(x):
    require(x.shape[1] == 264, "Expected 8 signals and two 128-channel representations.")
    cond, null = x[:, 8:136], x[:, 136:]
    return dict(last_rms=x[:, 6:7], hal=x[:, 7:8], rms_history=x[:, :7], signals=x[:, :8],
                conditional=cond, null=null, contrast=cond-null, bottleneck=x[:, 8:], combined=x)


def select(grid):
    return max(grid, key=lambda r: (r["matches"], -1 if r["macro"] is None else r["macro"], -r["C"]))


def fit(smoke=False):
    require(parent.SIGNALS[-2:] == ["rms201", "hal201"], "Signal order mismatch.")
    x, y = parent.features("fit"), parent.labels("fit")
    vx, vy = parent.features("validation"), parent.labels("validation", "trained")
    train, val = subsets(x), subsets(vx)
    require(list(train) == ARMS, "Arm mismatch.")
    grid, selected = [], {}
    cfg = parent.R
    for arm in ARMS:
        pairs, target, w, scale, support = parent.differences(train[arm], y)
        weights = {}
        for c in cfg["C"][:1] if smoke else cfg["C"]:
            model = LogisticRegression(C=c, fit_intercept=False, solver="lbfgs", random_state=cfg["seed"],
                                       max_iter=1000, tol=1e-8)
            model.fit(pairs, target, sample_weight=w)
            require(model.n_iter_[0] < model.max_iter, "Nonconvergence.")
            coef = model.coef_[0] / scale
            weights[c] = coef
            score = val[arm] @ coef
            matches = int(vy[pick(score, groups(len(vy), 4))].sum())
            grid.append(dict(arm=arm, width=len(scale), C=c, matches=matches,
                             macro=parent.aucs(score, vy)["macro"], iterations=int(model.n_iter_[0])))
        choice = select([r for r in grid if r["arm"] == arm])
        selected[arm] = dict(**choice, weights=weights[choice["C"]].tolist())
    meta = manifest(__file__, "fit", [PROBE / "fit_features.csv", PROBE / "fit_visual.csv",
        PROBE / "validation_features.csv", RGB / "validation_visual.csv", PROBE / "protocol.json",
        Path(parent.__file__)])
    if not smoke:
        locked = read(parent.SELECTED)
        require(selected["bottleneck"]["C"] == locked["selected"]["C"], "Different validation choice.")
        np.testing.assert_allclose(selected["bottleneck"]["weights"], locked["coefficients"][8:],
                                   rtol=1e-5, atol=1e-7)
    return grid, dict(**meta, seed=cfg["seed"], fit_pairs=support, selected=selected,
                      smoke="python -m scripts.audit.ablation smoke", n_fit=len(y), n_validation=len(vy))


def evaluate(check):
    lock = read(LOCK)
    if check:
        grid, refit = fit()
        emit("ablation_grid.csv", grid, True)
        for arm in ARMS:
            np.testing.assert_allclose(refit["selected"][arm]["weights"], lock["selected"][arm]["weights"],
                                       rtol=1e-6, atol=1e-7)
            for key in ("C", "matches", "macro", "width"):
                require(refit["selected"][arm][key] == lock["selected"][arm][key], "Refit changed.")
        require(refit["sha256"] == lock["sha256"], "Input hashes changed.")
    parent.verify_lock(choices=True)
    x = subsets(parent.features("confirmation"))
    y = parent.labels("confirmation")
    g = groups(len(y), 4)
    frozen = policy_seeds(PROBE, 4)
    base = y[frozen["high201"]]
    table, decisions, aucs = [], {}, {}
    for arm in ARMS:
        sel = lock["selected"][arm]
        score = x[arm] @ np.array(sel["weights"])
        idx = pick(score, g)
        if arm == "bottleneck":
            np.testing.assert_array_equal(idx, frozen["probe"])
        decisions[arm] = idx.ravel()
        keep = y[idx]
        aucs[arm] = parent.aucs(score, y)
        table.append(dict(arm=arm, width=sel["width"], C=sel["C"], validation=sel["matches"],
                          hits=int(keep.sum()), gains=int((keep > base).sum()), losses=int((keep < base).sum()),
                          net=int((keep-base).sum()), macro_auc=aucs[arm]["macro"]))
    start = parent.Q["confirmation"][0]
    record = [dict(first=int(start+first), **{k: int(start+v[i]) for k, v in decisions.items()})
              for i, first in enumerate(g[:, :, 0].ravel())]
    info = manifest(__file__, "score", [LOCK, PROBE / "confirmation_features.csv",
                    PROBE / "confirmation_visual.csv", PROBE / "choices.csv"])
    emit("ablation.csv", table, check)
    emit("ablation_choices.csv", record, check)
    emit("ablation.json", dict(**info, auc=aucs, reference=int(base.sum()), n=int(base.size)), check)
    print("Verified all nine arms and exact replay of the original probe choices.")


def main(action):
    with threadpool_limits(limits=1):
        if action == "smoke":
            grid, _ = fit(smoke=True)
            print(len(grid), "smoke fits passed.")
        elif action == "fit":
            grid, lock = fit()
            emit("ablation_grid.csv", grid, False)
            emit(LOCK.name, lock, False)
            print(len(grid), "validation fits locked", sha(LOCK))
        else:
            evaluate(action == "check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "fit", "score", "check"])
    main(parser.parse_args().action)
