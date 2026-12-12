"""Replay the frozen Gaussian paths and distinguish first crossings from lasting confidence."""
import argparse
import csv
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from scripts.gmm_pilot import NoiseMLP, PilotConfig, ancestral_sample, exact_epsilon, gap_labels
from scripts.gmm_speciation import POSTERIOR_FLOOR
from scripts.gmm_warning import OUTPUT_ROOT, TRAINING_SEEDS, read_run
from src.config import DiffusionConfig
from src.diffusion import Diffusion

OUT = OUTPUT_ROOT / "commitment"
MILESTONES = (48, 60, 70)
CUT = np.log(POSTERIOR_FLOOR / (1 - POSTERIOR_FLOOR))


def crossings(log_odds):
    """Last row is the output check. T+1 marks absence on the pre-update grid."""
    confident = np.abs(log_odds) > CUT
    side = np.where(confident, np.sign(log_odds), 0).astype(np.int8)
    steps = len(side) - 1
    first = np.where(confident[:-1].any(0), confident[:-1].argmax(0) + 1, steps + 1)
    # Last step with a missing or different sign, including the terminal check.
    matches = (side == side[-1]) & confident
    stable = np.logical_and.accumulate(matches[::-1], axis=0)[::-1][:-1]
    persistent = steps + 1 - stable.sum(0)
    switched = (side.max(0) == 1) & (side.min(0) == -1)
    return first, persistent, switched, confident[:-1]


def half_step(events, total):
    eligible = np.flatnonzero(events * 2 >= total)
    return int(eligible[0] + 1) if len(eligible) else None


def summarize(log_odds, mask, name, seed):
    odds = log_odds[:, mask]
    first, stable, switched, confident = crossings(odds)
    steps, paths = confident.shape
    x = np.arange(1, steps + 1)[:, None]
    seen = (first <= x).sum(1)
    lasting = (stable <= x).sum(1)
    now = confident.sum(1)
    counts = dict(training_seed=seed, group=name, n=paths, no_crossing=int((first > steps).sum()),
                  no_persistent_start=int((stable > steps).sum()), switched=int(switched.sum()),
                  first_not_persistent=int((first < stable).sum()),
                  half_first=half_step(seen, paths), half_persistent=half_step(lasting, paths))
    for k in MILESTONES:
        for key, values in (("seen", seen), ("current", now), ("persistent", lasting)):
            counts[f"{key}_{k}"] = int(values[k - 1])
    curves = np.column_stack([seen, now, lasting])
    return counts, curves


def replay(folder, config, run):
    model = NoiseMLP(config.mlp_width)
    model.load_state_dict(torch.load(folder / "gmm_mlp.pt", map_location="cpu", weights_only=True))
    model.eval()
    d = Diffusion(DiffusionConfig(timesteps=config.timesteps, beta_start=config.beta_start,
                                  beta_end=config.beta_end), torch.device("cpu"))
    with np.load(folder / "samples.npz") as archive:
        initial = torch.from_numpy(archive["initial"])
        for name in ("analytic", "learned"):
            states = []

            def observed(x, b):
                states.append(x[:, 0].clone().numpy())
                if name == "analytic":
                    return exact_epsilon(x, b, config)
                return model.predict(x, b)

            points, hal = ancestral_sample(observed, initial, d,
                                          torch.Generator().manual_seed(run["reverse_noise_seed"]), config.hal_window)
            np.testing.assert_array_equal(points, archive[name])
            np.testing.assert_array_equal(hal, archive[name + "_hal"])
            b = np.r_[d.abar.numpy()[::-1].astype(float), 1.0][:, None]
            x = np.vstack([*states, points[:, 0]])
            odds = 2 * np.sqrt(b) * config.center_offset * x / (1 - b + b * config.cluster_std**2)
            yield name, odds, gap_labels(points, config), hal


def export(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(curves, comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.4, 4.5), layout="constrained",
                                 gridspec_kw={"width_ratios": (1.35, 1)})
    x = np.arange(1, 101)
    for group, measure, label, color, style in [
        ("learned", "seen", "First crossing by this step", "#b2691e", "--"),
        ("learned", "current", "Confident now", "#44639e", "-."),
        ("learned", "persistent", "Persistent from this step", "#006961", "-"),
        ("learned_gap", "persistent", "Persistent, final gap only", "#aa3b52", "-")]:
        y = np.array([c[measure] / c["n"] for c in curves if c["group"] == group])
        ax.plot(x, y, style, color=color, label=label, lw=2)
    for k in MILESTONES:
        ax.axvline(k, ls=":", color="#6c7786", lw=1)
    ax.set(ylim=(0, 1.02), xlim=(1, 100), xticks=[1, 20, 35, *MILESTONES, 85, 100],
           xlabel="Denoising step", ylabel="Fraction of paths", title="A   Mode confidence on learned paths")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    for i, item in enumerate(comparisons):
        bx.plot([item["hal_auc"], item["ambiguity_auc"]], [i, i], color="#a9b6c0", lw=1.6)
    for key, color, marker, title in [("hal_auc", "#006961", "o", "Hal"),
                                      ("ambiguity_auc", "#b2691e", "D", "Mode ambiguity")]:
        bx.scatter([d[key] for d in comparisons], np.arange(len(comparisons)), color=color,
                   marker=marker, s=36, label=title, zorder=3)
    bx.set(yticks=np.arange(len(comparisons)), yticklabels=[d["training_seed"] for d in comparisons],
           xlabel="Gap AUROC", ylabel="MLP training seed", title="B   Matched predictions at step 60")
    bx.legend(loc="lower center", ncol=2, frameon=False, fontsize=9)
    bx.set_ylim(-2.2, len(comparisons) - 0.3)
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.grid(alpha=0.14)
        a.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "paths.png", dpi=180)
    fig.savefig(OUT / "paths.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(PilotConfig.cpu_threads)
    seeds = TRAINING_SEEDS[:1] if args.smoke else TRAINING_SEEDS
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.smoke and not (OUT / "smoke.json").exists():
        raise ValueError("Run the smoke replay first.")
    summaries, comparisons, totals = [], [], {}
    for seed in seeds:
        cfg = PilotConfig.for_seed(seed)
        folder = OUTPUT_ROOT / "warning_runs"
        run = read_run(folder, seed)
        for name, odds, bad, hal in replay(folder / f"validation_seed{cfg.validation_seed}", cfg, run):
            groups = {name: np.ones(len(bad), bool)}
            if name == "learned":
                groups.update(learned_gap=bad, learned_outside=~bad)
                hal_auc = roc_auc_score(bad, hal[cfg.timesteps - 60])
                ambiguity_auc = roc_auc_score(bad, -np.abs(odds[59]))
                np.testing.assert_allclose(hal_auc, run["mlp_auc"][5])
                comparisons.append(dict(training_seed=seed, validation_seed=cfg.validation_seed,
                                        noise_seed=run["reverse_noise_seed"], gaps=int(bad.sum()),
                                        hal_auc=hal_auc, ambiguity_auc=ambiguity_auc,
                                        ambiguity_minus_hal=ambiguity_auc - hal_auc))
            for group, mask in groups.items():
                summary, curves = summarize(odds, mask, group, seed)
                summaries.append(summary)
                totals[group] = totals.get(group, 0) + curves

    paths = []
    summary = dict(command="python -m scripts.gmm_commitment" + (" --smoke" if args.smoke else ""),
                   replayed_seeds=seeds, matched_endpoints_and_hal=True, threshold=POSTERIOR_FLOOR)
    for group, values in totals.items():
        group_rows = [row for row in summaries if row["group"] == group]
        n = sum(r["n"] for r in group_rows)
        summary[group] = {key: sum(r[key] for r in group_rows) for key in group_rows[0]
                          if key not in ("group", "training_seed", "half_first", "half_persistent")}
        summary[group].update(half_first=half_step(values[:, 0], n), half_persistent=half_step(values[:, 2], n))
        for j, (seen, current, stable) in enumerate(values, 1):
            paths.append(dict(group=group, reverse_step=j, n=n, seen=seen, current=current, persistent=stable))
    summary["step_60"] = {key: float(np.median([r[key] for r in comparisons]))
                          for key in ("hal_auc", "ambiguity_auc", "ambiguity_minus_hal")}
    summary["step_60"]["ambiguity_wins"] = int(sum(r["ambiguity_minus_hal"] > 0 for r in comparisons))
    if not args.smoke:
        export(OUT / "per_seed.csv", summaries)
        export(OUT / "curves.csv", paths)
        export(OUT / "ambiguity.csv", comparisons)
        plot(paths, comparisons)
    output = OUT / ("smoke.json" if args.smoke else "summary.json")
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary["learned"], summary["step_60"])


if __name__ == "__main__":
    main()
