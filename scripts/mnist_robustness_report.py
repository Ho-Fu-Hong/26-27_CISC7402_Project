"""Evaluate the matched study with fixed methods and no pooling across trained denoisers."""
import argparse
import csv
import json
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.mnist_matched_metrics import auc_draws, bounds, fit_probes, rank_correlation, selection, warning
from scripts.mnist_robustness import GRID, INDEX, OUT, P, PLAN, SEEDS, require_run, save, sha
from scripts.mnist_robustness_sample import archive, outcome_masks


def write_table(name, rows):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze_endpoint(seed, endpoint, bad, data, methods, mlp, tables, smoke):
    digits = data["digits"]
    if endpoint in ("reject", "fragment"):
        methods = {k: methods[k] for k in ("hal", "rms", "weak", "perturb")}
    scores = np.column_stack(list(methods.values()))
    if endpoint in ("wrong", "second_judge"):
        scores = np.column_stack([scores, mlp])
    draws, eligible = auc_draws(scores, digits, bad, 20 if smoke else P["bootstrap_repeats"])
    if eligible == 0:
        raise ValueError(f"Insufficient support for {endpoint} on seed {seed}")
    point = {method: matrix[:, INDEX] for method, matrix in methods.items()}
    if scores.shape[1] % len(GRID):
        point["mlp"] = mlp
    prefix = dict(training_seed=seed, outcome=endpoint)
    for digit in range(10):
        idx = digits == digit
        labels = bad[idx]
        tables["digits"].append(dict(**prefix, digit=digit, n=len(labels), failures=int(labels.sum())))
    for i, (key, score) in enumerate(point.items()):
        if key == "mlp":
            step_runs = draws[:, -1]
            onset, width = None, None
        else:
            runs = draws[:, i * len(GRID):(i + 1) * len(GRID)]
            step_runs = runs[:, INDEX]
            onset, width = warning(runs)
            for j in np.flatnonzero(np.isfinite(runs[0])):
                tables["grid"].append(dict(**prefix, method=key, step=GRID[j], t=P["timesteps"] - GRID[j],
                                           auc=runs[0, j], simultaneous_low=runs[0, j] - width,
                                           simultaneous_high=runs[0, j] + width))
        # Check against independently ranked within-digit pairs at the primary step.
        aucs = [roc_auc_score(bad[digits == d], score[digits == d]) for d in range(10)
                if np.unique(bad[digits == d]).size == 2]
        np.testing.assert_allclose(step_runs[0], np.mean(aucs), atol=1e-12)
        lo, hi = bounds(step_runs[1:])
        diff = step_runs - draws[:, INDEX]
        dl, dh = bounds(diff[1:])
        rho, used = None, None
        if endpoint in ("wrong", "second_judge"):
            target = data["lenet_p" if endpoint == "wrong" else "resnet_p"]
            rho, used = rank_correlation(score, -target, digits)
        tables["estimates"].append(dict(**prefix, method=key, n=len(bad), failures=int(bad.sum()),
                                        eligible=eligible, auc_201=step_runs[0], low=lo, high=hi,
                                        minus_hal=diff[0], diff_low=dl, diff_high=dh, onset=onset,
                                        width=width, spearman=rho, spearman_digits=used))
        if endpoint in ("wrong", "second_judge") and key in ("hal", "rms"):
            rates = selection(data["seeds"], digits, score, bad, 50 if smoke else P["policy_repeats"])
            tables["policy"].append(dict(**prefix, method=key, null_calls=2 if key == "rms" else 0, **rates))


def evaluate(seed, fit, test, tables, smoke):
    logistic, mlp = fit_probes(fit, test)
    methods = dict(hal=test["hal"], rms=test["rms"], weak=-test["rms"], perturb=test["perturb"],
                   logistic=logistic, preview=test["preview"])
    labels = outcome_masks(test)
    for name, bad in labels.items():
        if smoke and np.unique(bad).size < 2:
            continue
        analyze_endpoint(seed, name, bad, test, methods, mlp, tables, smoke)
    for i, s in enumerate(test["seeds"]):
        tables["step201"].append(dict(training_seed=seed, seed=s, digit=test["digits"][i],
                                      **{k: test[k][i] for k in ("lenet_pred", "resnet_pred", "lenet_p", "resnet_p", "area")},
                                      **{k: int(v[i]) for k, v in labels.items()},
                                      **{k: matrix[i, INDEX] for k, matrix in methods.items()}, mlp=mlp[i]))
    a, b = labels["wrong"], labels["second_judge"]
    return dict(fit_wrong=int((fit["digits"] != fit["lenet_pred"]).sum()), evaluation_n=len(a),
                lenet_wrong=int(a.sum()), resnet_wrong=int(b.sum()), both_wrong=int((a & b).sum()),
                lenet_only=int((a & ~b).sum()), resnet_only=int((b & ~a).sum()),
                identical_prediction=int((test["lenet_pred"] == test["resnet_pred"]).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    tables = {name: [] for name in ("digits", "grid", "estimates", "policy", "step201")}
    report = dict(command="python -m scripts.mnist_robustness_report" + (" --smoke" if args.smoke else ""),
                  protocol_sha256=sha(PLAN), results={})
    with threadpool_limits(limits=1):
        if args.smoke:
            # The smoke uses only fitting seeds and never opens a formal evaluation archive.
            raw = archive(SEEDS[0], "fit")
            fit = {k: v[:1000] for k, v in raw.items()}
            test = {k: v[1000:] for k, v in raw.items()}
            report["results"]["smoke"] = evaluate(SEEDS[0], fit, test, tables, True)
        else:
            require_run("analysis_smoke")
            for seed in SEEDS:
                fit, test = archive(seed, "fit"), archive(seed, "evaluation")
                result = evaluate(seed, fit, test, tables, False)
                report["results"][str(seed)] = result
                print(seed, result, flush=True)
            for name, rows in tables.items():
                write_table(name, rows)
    report["seconds"] = perf_counter() - start
    save(OUT / ("analysis_smoke.json" if args.smoke else "analysis.json"), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
