"""Rebuild the frozen K=2 transfer test, nested K contrasts and judge disagreement from tables."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from results.cifar10_pilot.airbench_predict import load_packet
from results.cifar10_pilot.blind_hal import read_human_reviews
from scripts.cifar_rms_review import CLASSES, LABELS, PILOT, csv_rows, packet, verified
from scripts.cifar_rms_sample import OUT, P, PLAN, S, read, save, sha, write

DIRECT = "low279"
RULES = [f"{side}{s}" for s in S["rms_steps"] for side in ("low", "high")]
POLICIES = ["direct", "validated", "hal"]
KS = P["pools"]


def scores(phase, arm="trained"):
    path = OUT / f"{phase}_scores.csv"
    frozen = read(OUT / f"{phase}_freeze.json")
    if frozen["scores_sha256"] != sha(path) or frozen["protocol_sha256"] != sha(PLAN):
        raise ValueError("Unverified scores.")
    rows = [r for r in csv_rows(path) if r["arm"] == arm]
    start, n = P[phase]
    if arm == "base":
        n = 80
    if n % 80 or len(rows) != n:
        raise ValueError("Incomplete balanced octets.")
    np.testing.assert_array_equal([int(r["seed"]) for r in rows], start + np.arange(n))
    np.testing.assert_array_equal([int(r["target"]) for r in rows], np.arange(n) % 10)
    return rows


def vector(rows, rule):
    if rule not in [*RULES, "hal279"]:
        raise ValueError("Unexpected rule.")
    key = rule if rule == "hal279" else "rms" + rule[-3:]
    risk = np.array([float(r[key]) for r in rows])
    if not np.isfinite(risk).all():
        raise ValueError("Non-finite risk.")
    return -risk if rule.startswith("high") else risk


def pools(n, k):
    if k not in KS or n % 80:
        raise ValueError("The common unit must be an eight-image same-class pool.")
    return np.arange(n).reshape(-1, 10).T.reshape(-1, k)


def pick(risk, idx):
    return idx[np.arange(len(idx)), risk[idx].argmin(axis=1)]


def join_visual(phase, rows, arm):
    labels = [r for r in verified(phase) if r["arm"] == arm]
    if len(rows) != len(labels):
        raise ValueError("Missing visual outcomes.")
    for s, r in zip(rows, labels):
        if s["seed"] != r["seed"] or r["target"] != CLASSES[int(s["target"])] or r["visual"] not in LABELS:
            raise ValueError("Unmatched visual seed, class or rating.")
    return labels


def correct(labels, column="visual"):
    return np.array([int(r[column] == r["target"]) for r in labels])


def changes(reference, candidate):
    diff = np.asarray(candidate, int) - np.asarray(reference, int)
    return dict(gains=int((diff > 0).sum()), losses=int((diff < 0).sum()), net=int(diff.sum()))


def choose():
    rows = scores("validation")
    labels = join_visual("validation", rows, "trained")
    a = correct(labels)
    before = correct(join_visual("validation", scores("validation", "base"), "base"))
    idx = pools(len(a), 2)
    hits = {k: int(a[pick(vector(rows, k), idx)].sum()) for k in RULES}
    primary = a[pick(vector(rows, DIRECT), idx)]
    return dict(command="python -m scripts.cifar_rms_analysis validation", protocol_sha256=sha(PLAN),
                scores_sha256=sha(OUT / "validation_scores.csv"), ballot_sha256=sha(OUT / "validation_ballot.json"),
                same_seeds=dict(count=len(before), base=int(before.sum()), trained=int(a[:len(before)].sum()),
                                **changes(before, a[:len(before)])),
                pairs=len(idx), first=int(a[idx[:, 0]].sum()), uniform=float(a.sum() / 2),
                primary=DIRECT, primary_changes=changes(a[idx[:, 0]], primary), validation_hits=hits,
                secondary=max(RULES, key=hits.get))


def validate_lock():
    result = choose()
    if read(OUT / "selected.json") != result:
        raise ValueError("Validation lock mismatch.")
    return result["secondary"]


def decisions():
    selected = validate_lock()
    rows = scores("confirmation")
    out = []
    for k in KS:
        idx = pools(len(rows), k)
        rules = dict(direct=DIRECT, validated=selected, hal="hal279")
        choices = {key: pick(vector(rows, rule), idx) for key, rule in rules.items()}
        for i, group in enumerate(idx):
            left = rows[group[0]]
            result = dict(k=k, target=CLASSES[int(left["target"])], first=left["seed"],
                          last=rows[group[-1]]["seed"], octet=i // (8 // k))
            result.update({name: rows[c[i]]["seed"] for name, c in choices.items()})
            out.append(result)
    return out


def check_decisions():
    path = OUT / "choices.csv"
    frozen = read(OUT / "choices.json")
    expected = [{k: str(v) for k, v in r.items()} for r in decisions()]
    if (csv_rows(path) != expected or frozen["choices_sha256"] != sha(path)
            or frozen["selected_sha256"] != sha(OUT / "selected.json")):
        raise ValueError("Selection mismatch.")
    return expected


def freeze_decisions():
    if (OUT / "confirmation_suffix.json").exists():
        raise ValueError("Freeze choices before confirmation labels exist.")
    path = OUT / "choices.csv"
    rows = decisions()
    write(path, rows)
    save(OUT / "choices.json", dict(command="python -m scripts.cifar_rms_analysis choices",
         choices_sha256=sha(path), selected_sha256=sha(OUT / "selected.json"), count=len(rows)))
    check_decisions()


def bootstrap(values):
    """Resample intact eight-image pools independently within each class."""
    cfg = P["bootstrap"]
    groups = values.reshape(10, -1)
    if groups.shape[1] == 1:
        return dict(gain_pp=float(values.mean() * 100), low=None, high=None)
    rng = np.random.default_rng(cfg["seed"])
    order = rng.integers(groups.shape[1], size=(cfg["repeats"], *groups.shape))
    means = groups[np.arange(10)[None, :, None], order].mean((1, 2))
    return dict(gain_pp=float(values.mean() * 100), low=float(np.quantile(means, 0.025) * 100),
                high=float(np.quantile(means, 0.975) * 100))


def collapse(values, k):
    return np.asarray(values).reshape(-1, 8 // k).mean(axis=1)


def effects(success, choices, policies=POLICIES, sizes=KS):
    if not np.isin(success, [0, 1]).all():
        raise ValueError("Expected binary successes.")
    selected = validate_lock()
    start = P["confirmation"][0]
    steps = dict(direct=279, validated=int(selected[-3:]), hal=279)
    out, saved = [], {}
    for k in sizes:
        idx = pools(len(success), k)
        groups = [r for r in choices if int(r["k"]) == k]
        first = success[idx[:, 0]]
        uniform = success[idx].mean(axis=1)
        for name in policies:
            chosen = np.array([int(r[name]) - start for r in groups])
            if not (chosen[:, None] == idx).any(axis=1).all():
                raise ValueError("Selection crosses pool boundaries.")
            yes = success[chosen]
            per_block = collapse(yes, k)
            saved[name, k] = per_block
            item = dict(policy=name, k=k, step=steps[name], nfe=2 * (500 + (k - 1) * steps[name]),
                        n=len(idx), first=int(first.sum()), retained=int(yes.sum()), uniform=float(uniform.sum()),
                        oracle=int(success[idx].max(1).sum()), **changes(first, yes),
                        vs_uniform=bootstrap(per_block - collapse(uniform, k)),
                        vs_first=bootstrap(per_block - collapse(first, k)))
            if k > 2:
                item["vs_two"] = bootstrap(per_block - saved[name, 2])
                if k == 8:
                    item["vs_four"] = bootstrap(per_block - saved[name, 4])
            out.append(item)
    return out


def main_test():
    choices = check_decisions()
    labels = join_visual("confirmation", scores("confirmation"), "trained")
    result = effects(correct(labels), choices, ["direct"], [2])[0]
    result["passed"] = result["vs_uniform"]["low"] > 0
    result["command"] = "python -m scripts.cifar_rms_analysis transfer"
    return result


def summary_table(labels):
    result = []
    for name in [*CLASSES, "all"]:
        subset = [r for r in labels if r["target"] == name or name == "all"]
        if not subset:
            continue
        visual = correct(subset).astype(bool)
        machine = correct(subset, "predicted").astype(bool)
        confidence = np.array([float(r["confidence"]) for r in subset])
        if not np.all((confidence >= 0) & (confidence <= 1)):
            raise ValueError("Invalid Airbench confidence.")
        unclear = np.array([r["visual"] == LABELS[-1] for r in subset])
        disagree = np.array([r["visual"] == "disagreement" for r in subset])
        result.append(dict(target=name, n=len(subset), visual=int(visual.sum()), unclear=int(unclear.sum()),
                           visual_wrong=int((~visual & ~unclear & ~disagree).sum()), disagreement=int(disagree.sum()),
                           airbench=int(machine.sum()),
                           both=int((visual & machine).sum()), visual_only=int((visual & ~machine).sum()),
                           airbench_only=int((machine & ~visual).sum()), neither=int((~machine & ~visual).sum()),
                           confident_airbench_only=int((machine & ~visual & (confidence >= 0.9)).sum()),
                           mean_top1=float(confidence.mean())))
    return result


def classifier_rows(phase):
    choices = verified(phase)
    path = OUT / f"{phase}_airbench.csv"
    log = read(path.with_suffix(".json"))
    if (log["csv_sha256"] != sha(path) or log["visual_sha256"] != sha(OUT / f"{phase}_visual.csv")
            or log["checkpoint_sha256"] != P["airbench_sha256"]
            or log["packet_id"] != read(OUT / f"{phase}_ballot.json")["packet_id"]):
        raise ValueError("Unexpected classifier record.")
    machine = csv_rows(path)
    if [r["image_id"] for r in choices] != [r["image_id"] for r in machine]:
        raise ValueError("Image ID mismatch.")
    return [{**r, **p} for r, p in zip(choices, machine)]


def historical():
    folder = PILOT / "blind_hal_seed753000"
    key = read(folder / "private_key.json")
    ballot = read(folder / "cifar10-review-A.json")
    path = folder / "airbench96_upstream-local_predictions.csv"
    log = read(path.with_suffix(".json"))
    digest, ids, _ = load_packet(folder)
    machine = csv_rows(path)
    if (any(obj["packet_id"] != digest for obj in [key, ballot, log, *machine]) or len(ids) != 90
            or set(ids) != set(ballot["ratings"]) or ballot["reviewer"] != "A"
            or not set(ballot["ratings"].values()).issubset(LABELS)
            or log["checkpoint_sha256"] != P["airbench_sha256"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != log["predictions_sha256"]
            or Counter(ids) != Counter(r["image_id"] for r in machine)
            or Counter(ids) != Counter(r["id"] for r in key["rows"])):
        raise ValueError("Historical review identity mismatch.")
    by_id = {r["image_id"]: r for r in machine}
    rows = [dict(target=r["requested"], visual=ballot["ratings"][r["id"]],
                 predicted=by_id[r["id"]]["predicted_class"], confidence=by_id[r["id"]]["top1_confidence"])
            for r in key["rows"]]
    return dict(packet_id=digest, role="one human", checkpoint=read(folder / "run.json")["checkpoint_sha256"],
                counts=summary_table(rows))


def comparison():
    result = dict(command="python -m scripts.cifar_rms_analysis disagreement")
    for phase in ("validation", "confirmation"):
        rows = classifier_rows(phase)
        result[phase] = {arm: summary_table([r for r in rows if r["arm"] == arm])
                         for arm in sorted({r["arm"] for r in rows})}
    generated = [r for r in rows if r["arm"] == "trained"]
    decisions_ = check_decisions()
    result["airbench_retention"] = effects(correct(generated, "predicted"), decisions_)
    result["retention_by_class"] = {}
    for k in KS:
        groups = [g for g in decisions_ if int(g["k"]) == k]
        for rule in ["first", *POLICIES]:
            subset = [generated[int(g[rule]) - P["confirmation"][0]] for g in groups]
            result["retention_by_class"][f"{rule}_{k}"] = summary_table(subset)
    return result


def compare_humans(paths):
    key, _, _ = packet("confirmation", human=True)
    votes = read_human_reviews(paths, key)
    data = {(r["arm"], int(r["seed"])): r for r in classifier_rows("confirmation")}
    pairs = []
    for r in key["rows"]:
        row = data[r["arm"], r["seed"]]
        if row["pixel_sha256"] != r["pixel_sha256"]:
            raise ValueError("Review image mismatch.")
        pairs.append(dict(row, A=votes["A"][r["id"]], B=votes["B"][r["id"]]))
    by_seed = {int(r["seed"]): r for r in pairs if r["arm"] == "trained"}
    choices = [g for g in check_decisions() if int(g["first"]) in by_seed]
    stats = {}
    for role in ("A", "B", "joint"):
        cases = []
        for r in pairs:
            value = (r[role] if role != "joint" else r["A"] if r["A"] == r["B"] else "disagreement")
            cases.append(dict(r, visual=value))
        generated = [r for r in cases if r["arm"] == "trained"]
        stats[role] = dict(generated=summary_table(generated), controls=summary_table(
            [r for r in cases if r["arm"] == "real"]), retention=effects(correct(generated), choices))
    stats["disagreements"] = sum(r["A"] != r["B"] for r in pairs)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validation", "choices", "transfer", "pools", "disagreement", "human"])
    parser.add_argument("--reviews", nargs=2, type=Path)
    args = parser.parse_args()
    if args.stage == "validation":
        if (OUT / "confirmation_freeze.json").exists():
            raise ValueError("No reselection after confirmation.")
        result = choose()
        save(OUT / "selected.json", result)
        print(result)
    elif args.stage == "choices":
        freeze_decisions()
    elif args.stage == "transfer":
        result = main_test()
        save(OUT / "transfer.json", result)
        print(result)
    elif args.stage == "pools":
        if read(OUT / "transfer.json") != main_test():
            raise ValueError("Recheck the direct comparison.")
        outcome = correct(join_visual("confirmation", scores("confirmation"), "trained"))
        result = effects(outcome, check_decisions())
        save(OUT / "pools.json", dict(command="python -m scripts.cifar_rms_analysis pools", results=result))
        for row in result:
            print(row["policy"], row["k"], row["retained"], row["n"], row["vs_uniform"])
    elif args.stage == "disagreement":
        result = comparison()
        result["historical"] = historical()
        save(OUT / "disagreement.json", result)
        print(result["confirmation"]["trained"][-1], result["historical"]["counts"][-1])
    else:
        if not args.reviews:
            parser.error("Two independent exports required.")
        save(OUT / "local/human_summary.json", compare_humans(args.reviews))
