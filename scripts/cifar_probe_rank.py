"""Fit within-class preference probes and lock test choices without accessing final images."""
import argparse
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from scripts.cifar_probe_sample import HIDDEN, SIGNALS, rows
from scripts.cifar_probe_train import OUT, P, PLAN, PRIOR, Q, read, save, sha
from scripts.cifar_rms_sample import write

CLASSES = P["classes"]
R = Q["ranker"]
K_VALUES = (2, 4, 8)
SELECTED = OUT / "selected.json"
CHOICES = OUT / "choices.csv"


def features(phase):
    path = OUT / f"{phase}_features.csv"
    log = read(OUT / (phase + ("_prefix.json" if phase == "confirmation" else "_both.json")))
    if log["features_sha256"] != sha(path) or log["protocol_sha256"] != sha(PLAN):
        raise ValueError("Feature provenance mismatch.")
    if phase == "validation" and log["exact_validation_pixels_and_rms"] != Q[phase][1]:
        raise ValueError("Validation replay failed.")
    first, n = Q[phase]
    with path.open(encoding="utf-8-sig") as f:
        if f.readline().strip().split(",") != ["seed", *SIGNALS, *HIDDEN]:
            raise ValueError("Feature order changed.")
    raw = np.loadtxt(path, delimiter=",", skiprows=1, encoding="utf-8-sig")
    np.testing.assert_array_equal(raw[:, 0], first + np.arange(n))
    x = raw[:, 1:].astype(np.float32).astype(float)
    if not np.isfinite(x).all() or (x[:, :len(SIGNALS)] <= 0).any():
        raise ValueError("Missing or invalid feature.")
    x[:, :len(SIGNALS)] = np.log(x[:, :len(SIGNALS)])
    return x


def labels(phase, arm="baseline"):
    folder = PRIOR if phase == "validation" else OUT
    log = read(folder / f"{phase}_ballot.json")
    path = folder / f"{phase}_visual.csv"
    if sha(path) != log["visual_sha256"] or sha(folder / f"{phase}_ai.txt") != log["ai_sha256"]:
        raise ValueError("Unverified ballot.")
    records = [r for r in rows(path) if r["arm"] == arm]
    first, count = Q[phase]
    if [(int(r["seed"]), r["target"]) for r in records] != [
            (s, CLASSES[s % 10]) for s in range(first, first + count)]:
        raise ValueError("Incomplete label sequence.")
    return np.array([int(r["target"] == r["visual"]) for r in records])


def columns(model):
    return {"signals": slice(None, len(SIGNALS)), "bottleneck": slice(len(SIGNALS), None),
            "combined": slice(None)}[model]


def differences(x, hit):
    """Every unordered positive/negative pair contributes two opposite signed examples."""
    if len(hit) % 10 or len(hit) != len(x):
        raise ValueError("Unbalanced fit set.")
    by_class = x.reshape(-1, 10, x.shape[1])
    scale = (by_class - by_class.mean(axis=0)).reshape(x.shape).std(axis=0)
    scale[scale == 0] = 1
    parts, weights, support = [], [], []
    for y in range(10):
        h = hit[y::10].astype(bool)
        z = x[y::10] / scale
        diff = (z[h, None, :] - z[~h][None, :, :]).reshape(-1, x.shape[1])
        support.append(len(diff))
        if len(diff):
            parts.append(diff)
            weights.append(np.full(len(diff), 1 / len(diff)))
    if not parts:
        raise ValueError("No within-class preference pairs.")
    pairs = np.vstack(parts)
    target = np.r_[np.ones(len(pairs)), np.zeros(len(pairs))]
    w = np.tile(np.concatenate(weights), 2)
    return np.vstack([pairs, -pairs]), target, w * (len(hit) / w.sum()), scale, support


def aucs(scores, hit):
    by_class = {}
    for y, name in enumerate(CLASSES):
        truth = hit[y::10]
        if min(truth.sum(), len(truth) - truth.sum()) >= 5:
            by_class[name] = float(roc_auc_score(truth, scores[y::10]))
    return dict(by_class=by_class, macro=float(np.mean(list(by_class.values()))) if by_class else None)


def groups(n, k):
    if n % (10 * k):
        raise ValueError("Incomplete pool.")
    return np.arange(n).reshape(-1, 10).T.reshape(-1, k)


def pick(scores, pools):
    if not np.isfinite(scores).all():
        raise ValueError("Invalid ranking.")
    return pools[np.arange(len(pools)), scores[pools].argmax(axis=1)]


def fit_grid(x, y, val_x, val_y, smoke=False):
    pairs, target, weights, scale, support = differences(x, y)
    grid, coefs = [], []
    for name in R["models"]:
        cols = columns(name)
        for c in (R["C"][:1] if smoke else R["C"]):
            model = LogisticRegression(C=c, fit_intercept=False, solver="lbfgs", random_state=R["seed"],
                                       max_iter=1000, tol=1e-8)
            model.fit(pairs[:, cols], target, sample_weight=weights)
            if model.n_iter_[0] >= model.max_iter:
                raise ValueError("Ranker failed to converge.")
            coef = np.zeros(x.shape[1])
            coef[cols] = model.coef_[0] / scale[cols]
            coefs.append(coef)
            score = val_x @ coef
            acc = int(val_y[pick(score, groups(len(val_y), 4))].sum())
            grid.append(dict(model=name, C=c, matches=acc, macro=aucs(score, val_y)["macro"],
                             iterations=int(model.n_iter_[0])))
    best = max(range(len(grid)), key=lambda i: (grid[i]["matches"],
               -1 if grid[i]["macro"] is None else grid[i]["macro"]))
    return dict(grid=grid, selected=grid[best], coefficients=coefs[best].tolist(), fit_pairs=support)


def provenance():
    files = [OUT / f"{p}_features.csv" for p in ("fit", "validation")]
    files += [OUT / "fit_visual.csv", PRIOR / "validation_visual.csv", PLAN, Path(__file__)]
    return {p.name: sha(p) for p in files}


def train(smoke):
    info = dict(inputs=provenance(), seed=R["seed"], sklearn=sklearn.__version__, numpy=np.__version__)
    if not smoke and read(OUT / "rank_smoke.json")["inputs"] != info["inputs"]:
        raise ValueError("Need a matching probe smoke test.")
    x, y = features("fit"), labels("fit")
    vx, vy = features("validation"), labels("validation", "trained")
    first = 80 if smoke else len(x)
    result = fit_grid(x[:first], y[:first], vx, vy, smoke)
    result.update(info, n_fit=first, n_validation=len(vy), validation_pools=len(vy)//4,
                  command="python -m scripts.cifar_probe_rank " + ("smoke" if smoke else "train"))
    save(OUT / "rank_smoke.json" if smoke else SELECTED, result)
    print("fit", first, "pairs", sum(result["fit_pairs"]), "validation", result["selected"])


def scores(phase):
    x = features(phase)
    return dict(probe=x @ np.array(read(SELECTED)["coefficients"]),
                rms=x[:, SIGNALS.index("rms201")], hal=-x[:, SIGNALS.index("hal201")])


def choices_for(values):
    first, n = Q["confirmation"]
    records = []
    for k in K_VALUES:
        pools = groups(n, k)
        ids = {key: pick(v, pools) for key, v in values.items()}
        for i, pool in enumerate(pools):
            records.append(dict(k=k, target=CLASSES[pool[0] % 10], first=first+int(pool[0]),
                                **{name: first+int(idx[i]) for name, idx in ids.items()}))
    return records


def verify_lock(choices=False):
    if read(SELECTED)["inputs"] != provenance():
        raise ValueError("Selection lock changed.")
    if choices:
        log = read(OUT / "choices.json")
        if (sha(SELECTED) != log["selected_sha256"] or sha(CHOICES) != log["choices_sha256"]
                or sha(OUT / "confirmation_features.csv") != log["features_sha256"]):
            raise ValueError("Choices changed.")
        expected = [{k: str(v) for k, v in r.items()} for r in choices_for(scores("confirmation"))]
        if expected != rows(CHOICES):
            raise ValueError("Locked choices do not match the model.")


def choose():
    verify_lock()
    if read(OUT / "confirmation_prefix.json")["selected_sha256"] != sha(SELECTED):
        raise ValueError("Selection changed before confirmation.")
    write(CHOICES, choices_for(scores("confirmation")))
    save(OUT / "choices.json", dict(command="python -m scripts.cifar_probe_rank choose",
         selected_sha256=sha(SELECTED), choices_sha256=sha(CHOICES),
         features_sha256=sha(OUT / "confirmation_features.csv")))
    verify_lock(choices=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "train", "choose"])
    action = parser.parse_args().action
    choose() if action == "choose" else train(action == "smoke")
