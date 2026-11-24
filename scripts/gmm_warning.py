"""Find the first sustained Hal warning on the fixed Gaussian-mixture seed grid."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
import subprocess

from scipy.stats import binomtest

from scripts.gmm_pilot import PilotConfig
from src.config import RESULTS_DIR, ROOT
from src.utils import write_json


TRAINING_SEEDS = tuple(range(2, 14))
CHECKPOINTS = tuple(range(90, -1, -10))
AUC_FLOOR = 0.60
FAMILY_ALPHA = 0.05
MINIMUM_SUPPORT = 11
OUTPUT_ROOT = RESULTS_DIR / "gmm_pilot"


def read_run(runs_dir, seed):
    expected = PilotConfig.for_seed(seed)
    path = runs_dir / f"validation_seed{expected.validation_seed}" / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["mode"] != "validation" or data["config"] != asdict(expected)
            or data["reverse_noise_seed"] != expected.validation_seed + 1
            or data["sampler"]["paired_reverse_noise"] is not True):
        raise ValueError(f"Run does not match the fixed protocol: {path.relative_to(ROOT)}")
    mlp = data["methods"]["MLP"]
    rows = {row["t"]: row for row in mlp["hal"]}
    scores = [rows[t]["auc"] for t in CHECKPOINTS]
    if any(rows[t]["count"] != expected.samples for t in CHECKPOINTS):
        raise ValueError(f"Run has incomplete validation scores: {path.relative_to(ROOT)}")
    if any(score is not None and not 0 <= score <= 1 for score in scores):
        raise ValueError(f"Run has an invalid AUC: {path.relative_to(ROOT)}")
    return {"training_seed": seed, "validation_seed": expected.validation_seed,
            "reverse_noise_seed": data["reverse_noise_seed"], "command": data["command"],
            "direct_gap_count": data["clean_mixture"]["gap_count"],
            "analytic_gap_count": data["methods"]["Analytic score"]["gap_count"],
            "mlp_gap_count": mlp["gap_count"], "mlp_auc": scores,
            "training_seconds": data["training_seconds"], "sampling_seconds": data["sampling_seconds"]}


def evidence_by_pair(runs):
    evidence = []
    for index, (first, second) in enumerate(zip(CHECKPOINTS, CHECKPOINTS[1:])):
        passing = []
        for run in runs:
            scores = run["mlp_auc"][index:index + 2]
            if all(score is not None and score > AUC_FLOOR for score in scores):
                passing.append(run["training_seed"])
        pvalue = float(binomtest(len(passing), len(runs), p=0.5, alternative="greater").pvalue)
        corrected = min(1.0, pvalue * (len(CHECKPOINTS) - 1))
        evidence.append({"first_t": first, "confirming_t": second, "seeds_above_floor": passing,
                         "bonferroni_p": corrected, "qualifies": corrected <= FAMILY_ALPHA})
    return evidence


def save_figure(path, runs, medians, pairs, onset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (auc_ax, count_ax) = plt.subplots(2, 1, sharex=True, figsize=(8.5, 6.2), layout="constrained")
    for index, run in enumerate(runs):
        auc_ax.plot(CHECKPOINTS, run["mlp_auc"], color="#a0aec0", alpha=0.65,
                    label="Individual seeds" if index == 0 else None)
    auc_ax.plot(CHECKPOINTS, medians, "o-", color="#174a7e", label="Median AUC")
    auc_ax.axhline(AUC_FLOOR, color="#915a26", linestyle="--", label="AUC floor (0.60)")
    auc_ax.set(ylabel="MLP Hal ROC AUC", ylim=(0.35, 1))
    auc_ax.legend(loc="upper left", frameon=False)

    counts = [len(pair["seeds_above_floor"]) for pair in pairs]
    bars = count_ax.bar(CHECKPOINTS[:-1], counts, width=6,
                       color=["#174a7e" if pair["qualifies"] else "#a0aec0" for pair in pairs])
    count_ax.bar_label(bars, padding=2, fontsize=9)
    count_ax.axhline(MINIMUM_SUPPORT, color="#915a26", linestyle="--", label="11 seeds required")
    count_ax.set(xticks=CHECKPOINTS, xlabel="DDPM step t (decreasing during generation)",
                 ylabel="Seeds above 0.60\nat t and t - 10", yticks=[0, 4, 8, 11], ylim=(0, 13.5))
    count_ax.legend(loc="upper left", frameon=False)
    count_ax.invert_xaxis()
    if onset is not None:
        for ax in (auc_ax, count_ax):
            ax.axvspan(onset["confirming_t"], onset["first_t"], color="#e1edf9", alpha=0.65, zorder=-1)
    fig.suptitle("Sustained Hal warning across twelve training seeds")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=OUTPUT_ROOT / "warning_runs")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "hal_warning")
    args = parser.parse_args()
    runs_dir, output = args.runs_dir.resolve(), args.output_dir.resolve()
    if not runs_dir.is_relative_to(OUTPUT_ROOT) or not output.is_relative_to(OUTPUT_ROOT) or output.exists():
        parser.error("Use run directories and a new output directory under results/gmm_pilot.")
    runs = [read_run(runs_dir, seed) for seed in TRAINING_SEEDS]
    pairs = evidence_by_pair(runs)
    onset = next((pair for pair in pairs if pair["qualifies"]), None)
    medians = []
    for values in zip(*(run["mlp_auc"] for run in runs)):
        available = [value for value in values if value is not None]
        medians.append(median(available) if available else None)
    command = ["python", "-m", "scripts.gmm_warning", "--runs-dir", runs_dir.relative_to(ROOT).as_posix(),
               "--output-dir", output.relative_to(ROOT).as_posix()]
    output.mkdir(parents=True, exist_ok=False)
    save_figure(output / "hal_reliability.png", runs, medians, pairs, onset)
    write_json(output / "summary.json", {
        "command": subprocess.list2cmdline(command), "checkpoints": CHECKPOINTS, "auc_floor": AUC_FLOOR,
        "family_alpha": FAMILY_ALPHA, "minimum_support": MINIMUM_SUPPORT, "median_auc": medians,
        "first_qualifying_pair": onset, "pair_evidence": pairs, "runs": runs,
    })
    for row in pairs:
        print(f"t={row['first_t']:2} to {row['confirming_t']:2}: {len(row['seeds_above_floor'])}/{len(runs)} seeds, "
              f"adjusted p={row['bonferroni_p']:.4f}")
    print(f"First qualifying pair: {onset['first_t']} to {onset['confirming_t']}" if onset else "No qualifying pair.")


if __name__ == "__main__":
    main()
