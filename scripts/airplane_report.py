"""Recompute paired outcome tables from the archived masked ratings and Airbench scores."""
import argparse
import csv
import json
from statistics import mean

import numpy as np

from scripts.airplane_sample import (ARMS, CFG, OUT, PLAN, REF, chosen, layout,
                                     name, read, sha)
from scripts.cifar_rms_review import LABELS, csv_rows


def recover(phase):
    path = OUT / f"{phase}_airbench.csv"
    log = read(path.with_suffix(".json"))
    record = read(OUT / f"{phase}_ballot.json")
    gen = read(OUT / f"{phase}_generation.json")
    if (log["table_sha256"] != sha(path) or log["protocol_sha256"] != sha(PLAN)
            or gen["protocol_sha256"] != sha(PLAN)
            or record["visual_sha256"] != sha(OUT / f"{phase}_visual.csv")
            or record["ai_sha256"] != sha(OUT / f"{phase}_ai.txt")
            or log["visual_sha256"] != record["visual_sha256"]):
        raise ValueError("Input file changed")
    if phase == "confirmation" and gen["lock_sha256"] != sha(OUT / "locked.json"):
        raise ValueError("Choice changed after confirmation")
    rows = csv_rows(path)
    votes = "".join((OUT / f"{phase}_ai.txt").read_text().splitlines())
    order = np.random.default_rng(CFG[phase]["shuffle"]).permutation(len(rows))
    if len(votes) != len(rows) or len(votes) != gen["count"]:
        raise ValueError("Missing votes")
    for i, pos in enumerate(order):
        row = rows[pos]
        if int(row["tile"]) != i + 1 or row["visual"] != LABELS[-1 if votes[i] == "?" else int(votes[i])]:
            raise ValueError("Wrong pairing of vote and image")
    expected = [(name(a), str(s), str(c)) for a, pairs in layout(phase).items() for s, c in pairs]
    if expected != [(r["arm"], r["seed"], r["target"]) for r in rows]:
        raise ValueError("Seed or class mismatch")
    for r in rows:
        if not (0 <= float(r["target_probability"]) <= float(r["confidence"]) <= 1
                and r["predicted"] in LABELS[:10]):
            raise ValueError("Invalid classifier record")
    return {(r["arm"], int(r["seed"])): r for r in rows}


def group(rows, arm, label):
    return {seed: r for (a, seed), r in rows.items() if a == name(arm) and int(r["target"]) == label}


def totals(g, label):
    rows = list(g.values())
    hits = sum(r["visual"] == LABELS[label] for r in rows)
    unclear = sum(r["visual"] == LABELS[-1] for r in rows)
    return dict(n=len(g), visual=hits, unclear=unclear, wrong=len(g)-hits-unclear,
                classifier=sum(r["predicted"] == LABELS[label] for r in rows),
                mean_top1=round(mean(float(r["confidence"]) for r in rows), 6),
                mean_target=round(mean(float(r["target_probability"]) for r in rows), 6))


def paired(before, after):
    if before.keys() != after.keys() or not before:
        raise ValueError("Incomplete paired comparison")
    gains = losses = 0
    for seed in before:
        a, b = before[seed], after[seed]
        if a["target"] != b["target"]:
            raise ValueError("Unmatched target")
        target = LABELS[int(a["target"])]
        gains += a["visual"] != target and b["visual"] == target
        losses += a["visual"] == target and b["visual"] != target
    net = gains - losses
    return dict(n=len(before), gains=gains, losses=losses, ties=len(before)-gains-losses,
                net=net, pp=round(100 * net/len(before), 4))


def interval(result):
    n, a, b = result["n"], result["gains"], result["losses"]
    values = np.repeat([1, -1, 0], [a, b, n-a-b])
    draws = np.random.default_rng(CFG["bootstrap_seed"]).choice(values, size=(CFG["draws"], n))
    return np.round(np.percentile(draws.mean(axis=1)*100, [2.5, 97.5]), 4).tolist()


def summary():
    val = recover("validation")
    conf = recover("confirmation")
    if {s for a, s in val} & {s for a, s in conf}:
        raise ValueError("Cohort leakage")
    locked = chosen()
    matched = (0, locked[1])
    v = {name(a): totals(group(val, a, 0), 0) for a in ARMS}
    winner = min((a for a in ARMS if a[0]), key=lambda a: (-v[name(a)]["visual"], *a))
    if winner != locked:
        raise ValueError("Selection mismatch")
    comparisons = {}
    stats = []
    for c in range(10):
        before, after = [group(conf, a, c) for a in [REF, locked]]
        for a, g in [(REF, before), (locked, after)]:
            stats.append(dict(target=LABELS[c], arm=name(a), **totals(g, c)))
        comparisons[LABELS[c]] = paired(before, after)
    if matched != REF:
        stats.append(dict(target="airplane", arm=name(matched), **totals(group(conf, matched, 0), 0)))
    air = comparisons["airplane"]
    air["ci95_pp"] = interval(air)
    same = paired(group(conf, matched, 0), group(conf, locked, 0))
    same["ci95_pp"] = interval(same)
    others = paired(*[{s: r for (a, s), r in conf.items() if a == name(arm) and r["target"] != "0"}
                      for arm in (REF, locked)])
    return dict(command="python -u -m scripts.airplane_report save",
                validation=v, selected=name(locked), baseline=name(REF),
                confirmation=comparisons, other_classes=others, fixed_scale_control=name(matched),
                fixed_scale_change=same, airplane_pass=air["net"] >= 8 and air["ci95_pp"][0] > 0,
                other_classes_flag=others["pp"] < -5), stats


def main(action):
    result, rows = summary()
    path = OUT / "summary.json"
    table = OUT / "per_class.csv"
    if action == "save":
        with path.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        with table.open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    if read(path) != result or csv_rows(table) != [{k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError("Saved summary does not match the replay")
    print("Verified", result["selected"], result["confirmation"]["airplane"],
          "at same scale", result["fixed_scale_change"], "other classes", result["other_classes"])
    print(*[r for r in rows if r["target"] == "airplane"], sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["save", "check"])
    main(parser.parse_args().action)
