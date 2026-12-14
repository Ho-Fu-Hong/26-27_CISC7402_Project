"""Replay the pre-review comparisons from versioned CPU inputs, with paired intervals."""
import argparse
from pathlib import Path

import numpy as np

from scripts.cifar_probe_rank import (
    CLASSES, K_VALUES, SELECTED, aucs, features, fit_grid, groups, labels, pick, scores, verify_lock,
)
from scripts.cifar_probe_sample import rows
from scripts.cifar_probe_train import OUT, PLAN, PRIOR, Q, read, save, sha
from scripts.cifar_rms_sample import write


def compare(a, b):
    """Class-major balanced binary outcomes or exact within-pool reference expectations."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 1 or len(a) % 10:
        raise ValueError("Expected aligned, class-balanced outcomes.")
    delta = (a.astype(float) - b).reshape(10, -1)
    rng = np.random.default_rng(Q["bootstrap"]["seed"])
    indices = rng.integers(delta.shape[1], size=(Q["bootstrap"]["repeats"], *delta.shape))
    draws = delta[np.arange(10)[:, None], indices].mean(axis=(1, 2)) * 100
    lo, hi = np.percentile(draws, [2.5, 97.5])
    result = dict(n=len(a), hits=int(a.sum()), reference=float(b.sum()), difference_pp=100*float(delta.mean()),
                  interval_pp=[float(lo), float(hi)])
    if np.isin(b, [0, 1]).all():
        result.update(gains=int((a > b).sum()), losses=int((a < b).sum()), net=int(a.sum()-b.sum()))
    return result


def readings(phase):
    visual = rows(OUT / f"{phase}_visual.csv")
    info = read(OUT / f"{phase}_ballot.json")
    if (sha(OUT / f"{phase}_packet.json") != info["packet_sha256"]
            or sha(OUT / f"{phase}_visual.csv") != info["visual_sha256"]
            or sha(OUT / f"{phase}_ai.txt") != info["ai_sha256"]):
        raise ValueError("Changed ballot.")
    order = np.random.default_rng(read(OUT / f"{phase}_packet.json")["shuffle"]).permutation(len(visual))
    codes = "".join((OUT / f"{phase}_ai.txt").read_text().splitlines())
    if len(codes) != len(visual):
        raise ValueError("Incomplete ballot.")
    for i, (idx, code) in enumerate(zip(order, codes), 1):
        r = visual[idx]
        if int(r["number"]) != i or r["visual"] != ("unrecognizable" if code == "?" else CLASSES[int(code)]):
            raise ValueError("Ballot order mismatch.")
    classifier = OUT / f"{phase}_airbench.csv"
    log = read(classifier.with_suffix(".json"))
    if sha(classifier) != log["csv_sha256"] or info["visual_sha256"] != log["visual_sha256"]:
        raise ValueError("Changed classifier run.")
    air = rows(classifier)
    if [(r["arm"], r["seed"]) for r in visual] != [(r["arm"], r["seed"]) for r in air]:
        raise ValueError("Image identities disagree.")
    return [dict(v, **{k: a[k] for k in ("predicted", "confidence")}) for v, a in zip(visual, air)]


def summary(records):
    return dict(n=len(records), visual=sum(r["target"] == r["visual"] for r in records),
                unclear=sum(r["visual"] == "unrecognizable" for r in records),
                airbench=sum(r["target"] == r["predicted"] for r in records),
                mean_confidence=float(np.mean([float(r["confidence"]) for r in records])))


def results():
    verify_lock(choices=True)
    run = read(OUT / "confirmation_suffix.json")
    if run["choices_sha256"] != sha(OUT / "choices.csv") or run["selected_sha256"] != sha(SELECTED):
        raise ValueError("Unfrozen suffixes.")
    full, table = {}, []
    for phase in Q["reading"]["real_per_class"]:
        data = readings(phase)
        full[phase] = {}
        for arm in dict.fromkeys(r["arm"] for r in data):
            part = [r for r in data if r["arm"] == arm]
            full[phase][arm] = summary(part)
            for name in CLASSES:
                table.append(dict(phase=phase, arm=arm, target=name,
                                  **summary([r for r in part if r["target"] == name])))
        if phase == "confirmation":
            confirm = [r for r in data if r["arm"] == "baseline"]
    hit = labels("confirmation")
    values = scores("confirmation")
    auc = {name: aucs(v, hit) for name, v in values.items()}
    retention, classes = {}, []
    for k in K_VALUES:
        pools = groups(len(hit), k)
        kept = {name: pick(v, pools) for name, v in values.items()}
        kept["first"] = pools[:, 0]
        selected = {name: hit[idx] for name, idx in kept.items()}
        stats = {name: summary([confirm[i] for i in idx]) for name, idx in kept.items()}
        references = dict(first=selected["first"], rms=selected["rms"], hal=selected["hal"],
                          uniform=hit[pools].mean(axis=1))
        retention[str(k)] = dict(returns=len(pools), oracle=int(hit[pools].max(axis=1).sum()),
            policy=stats, probe_vs={name: compare(selected["probe"], v) for name, v in references.items()},
            rms_vs_uniform=compare(selected["rms"], references["uniform"]))
        for y, name in enumerate(CLASSES):
            idx = pools[:, 0] % 10 == y
            a, b = selected["probe"][idx], selected["rms"][idx]
            classes.append(dict(k=k, target=name, n=len(a), **{z: int(v[idx].sum()) for z, v in selected.items()},
                                gains=int((a > b).sum()), losses=int((a < b).sum()), net=int(a.sum()-b.sum())))
    a, b = [labels("paired", arm).reshape(-1, 10).T for arm in ("flip", "baseline")]
    paired = compare(a.ravel(), b.ravel())
    paired["classes"] = {name: dict(baseline=int(y.sum()), flip=int(x.sum()), gains=int((x > y).sum()),
                         losses=int((x < y).sum()), net=int(x.sum()-y.sum()))
                         for name, x, y in zip(CLASSES, a, b)}
    primary = retention["4"]["probe_vs"]["rms"]
    report = dict(command="python -m scripts.cifar_probe_report save", protocol_sha256=sha(PLAN),
                  script_sha256=sha(Path(__file__)), selected=read(SELECTED)["selected"],
                  primary=primary, primary_pass=primary["interval_pp"][0] > 0,
                  all_images=full, auc=auc, retention=retention, augmentation=paired,
                  augmentation_pass=paired["interval_pp"][0] > 0)
    return report, table, classes


def reproduce():
    locked = read(SELECTED)
    again = fit_grid(features("fit"), labels("fit"), features("validation"), labels("validation", "trained"))
    np.testing.assert_allclose(again["coefficients"], locked["coefficients"], rtol=1e-5, atol=1e-7)
    for a, b in zip(again["grid"], locked["grid"]):
        for key in ("model", "C", "matches", "macro"):
            if a[key] != b[key]:
                raise ValueError("Probe refit changed the validation results.")
    if again["selected"]["model"] != locked["selected"]["model"] or again["selected"]["C"] != locked["selected"]["C"]:
        raise ValueError("Refit changed the selected model.")
    return results()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["save", "check"])
    action = parser.parse_args().action
    report, table, classes = reproduce()
    path = OUT / "report.json"
    files = [(OUT / "recognition.csv", table), (OUT / "per_class.csv", classes)]
    if action == "save":
        page = PRIOR / "local/share/review.html"
        if sha(page) != Q["protected_page_sha256"]:
            raise ValueError("Original review changed.")
        save(path, report)
        for dest, records in files:
            write(dest, records)
    else:
        if report != read(path) or any(rows(f) != [{k: str(v) for k, v in r.items()} for r in records]
                                      for f, records in files):
            raise ValueError("Saved comparison differs from CPU replay.")
    print(action, report["primary"], "paired", {k: v for k, v in report["augmentation"].items() if k != "classes"})
