"""Fit a per-step logistic probe on one generated split and score a separate validation split."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.mnist_validation import RISK_DIRECTIONS, bad_outcomes, paired_ranking_metrics, ranking_metrics
from src.config import RESULTS_DIR, ROOT, SEED
from src.utils import write_json


PROBE_PARAMETERS = {"solver": "lbfgs", "C": 1.0, "max_iter": 1_000, "random_state": SEED}


def read_run(path, *, validation):
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    keys = ["steps", "features", "digit", "predicted_digit", "p_requested"]
    if validation:
        keys.extend(RISK_DIRECTIONS)
        if "cloning" in summary:
            keys.append("clone_bad_count")
    with np.load(path / "samples.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in keys}

    digits = arrays["digit"]
    steps, features = arrays["steps"], arrays["features"]
    if digits.ndim != 1 or steps.ndim != 1 or features.ndim != 3 or (
        features.shape[:2] != (len(digits), len(steps)) or features.shape[2] == 0
    ):
        raise ValueError("Feature arrays must align with the sample rows and recorded DDPM steps.")
    n = len(digits)
    for key in ("digit", "predicted_digit", "p_requested"):
        if arrays[key].shape != (n,):
            raise ValueError(f"{key} must have one value per sample.")
    if not np.isfinite(arrays["p_requested"]).all():
        raise ValueError("The final judge probabilities must be finite.")
    if validation:
        for key in RISK_DIRECTIONS:
            if arrays[key].shape != (n, len(steps)):
                raise ValueError(f"{key} must have one score per sample and recorded step.")
        if "clone_bad_count" in arrays and arrays["clone_bad_count"].shape != (n,):
            raise ValueError("Clone counts must align with the original samples.")
    return summary, arrays


def check_run_pair(train_info, validation_info, train, validation):
    if train_info["coverage"] != "generated_probe_train" or validation_info["coverage"] != "generated_validation":
        raise ValueError("Supply one --split probe-train archive and one validation archive.")
    train_seeds = {seed["trajectory"] for seed in train_info["batch_seeds"].values()}
    validation_seeds = {seed["trajectory"] for seed in validation_info["batch_seeds"].values()}
    if train_seeds & validation_seeds:
        raise ValueError("Probe fitting and validation must use disjoint trajectory seeds.")
    for key in ("ddpm_checkpoint", "judge_checkpoint"):
        if train_info[key]["sha256"] != validation_info[key]["sha256"]:
            raise ValueError(f"The runs must use the same {key}.")
    if train_info["guidance"] != validation_info["guidance"]:
        raise ValueError("The runs must use the same sampling guidance.")
    if not np.array_equal(train["steps"], validation["steps"]) or (
        train["features"].shape[2] != validation["features"].shape[2]
    ):
        raise ValueError("The runs must record the same DDPM steps and feature dimensions.")


def score_probe(train, validation, threshold, cloning=None):
    train_bad = bad_outcomes(train["predicted_digit"], train["digit"], train["p_requested"], threshold)
    validation_bad = bad_outcomes(
        validation["predicted_digit"], validation["digit"], validation["p_requested"], threshold,
    )
    targets = validation_bad, validation["digit"], validation["p_requested"]
    risks = np.full(validation["features"].shape[:2], np.nan)
    metrics = []

    for i, t in enumerate(validation["steps"]):
        train_features, validation_features = train["features"][:, i], validation["features"][:, i]
        train_valid = np.isfinite(train_features).all(axis=1)
        validation_valid = np.isfinite(validation_features).all(axis=1)
        fit_labels = train_bad[train_valid]
        fitted = np.unique(fit_labels).size == 2 and validation_valid.any()
        if fitted:
            probe = make_pipeline(StandardScaler(), LogisticRegression(**PROBE_PARAMETERS))
            probe.fit(train_features[train_valid], fit_labels)
            risks[validation_valid, i] = probe.predict_proba(validation_features[validation_valid])[:, 1]

        risk = risks[:, i]
        comparisons = {}
        for key, direction in RISK_DIRECTIONS.items():
            baseline = direction * validation[key][:, i]
            probe_score, baseline_score = paired_ranking_metrics(risk, baseline, *targets)
            comparisons[key] = {"probe": probe_score, "baseline": baseline_score}
        if cloning is not None and t == cloning["t"]:
            counts = validation["clone_bad_count"]
            reference = np.where(counts >= 0, counts / cloning["clones_per_parent"], np.nan)
            probe_score, baseline_score = paired_ranking_metrics(risk, reference, *targets)
            comparisons["cloning"] = {"probe": probe_score, "baseline": baseline_score}

        metrics.append({
            "t": int(t),
            "is_early": bool(t > 0),
            "fitted": bool(fitted),
            "train_samples": int(train_valid.sum()),
            "train_bad": int(fit_labels.sum()),
            "probe": ranking_metrics(risk, *targets),
            "paired_comparisons": comparisons,
        })
    return metrics, risks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Run directory generated with --split probe-train.")
    parser.add_argument("--validation", type=Path, required=True, help="Separate generated-validation run directory.")
    parser.add_argument("--output-dir", type=Path, help="New directory under results/mnist_validation.")
    args = parser.parse_args()
    started = datetime.now().astimezone()
    output_root = RESULTS_DIR / "mnist_validation"
    output = (args.output_dir or output_root / started.strftime("probe_%Y%m%d_%H%M%S_%f")).resolve()
    if not output.is_relative_to(output_root) or output == output_root or output.exists():
        parser.error("--output-dir must be a new directory under results/mnist_validation.")
    train_path, validation_path = args.train.resolve(), args.validation.resolve()
    for path in (train_path, validation_path):
        if not path.is_relative_to(output_root) or not path.is_dir():
            parser.error(f"Expected an existing run directory under results/mnist_validation: {path}")
    try:
        train_info, train = read_run(train_path, validation=False)
        validation_info, validation = read_run(validation_path, validation=True)
        check_run_pair(train_info, validation_info, train, validation)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))

    threshold = validation_info["tau"]
    metrics, risks = score_probe(train, validation, threshold, validation_info.get("cloning"))
    train_name, validation_name = train_path.relative_to(ROOT).as_posix(), validation_path.relative_to(ROOT).as_posix()
    command = ["python", "-m", "scripts.mnist_probe", "--train", train_name, "--validation", validation_name,
               "--output-dir", output.relative_to(ROOT).as_posix()]
    summary = {
        "command": subprocess.list2cmdline(command),
        "started": started.isoformat(timespec="seconds"),
        "probe": {"kind": "standardized_logistic_regression", "scikit_learn": sklearn_version, **PROBE_PARAMETERS},
        "train_run": train_name,
        "validation_run": validation_name,
        "train_batch_seeds": train_info["batch_seeds"],
        "validation_batch_seeds": validation_info["batch_seeds"],
        "ddpm_checkpoint": validation_info["ddpm_checkpoint"],
        "judge_checkpoint": validation_info["judge_checkpoint"],
        "tau": threshold,
        "per_step": metrics,
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "probe_scores.npz", steps=validation["steps"], probe_risk=risks)
    pending = output / "summary.partial.json"
    write_json(pending, summary)
    pending.replace(output / "summary.json")
    fitted = sum(row["fitted"] for row in metrics)
    print(f"Fitted {fitted} probes across {len(metrics)} recorded checkpoints.")
    print(f"Wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
