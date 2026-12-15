"""Within-class comparisons on held-out parent seeds and a time-aligned theory check."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.evaluate import macro_auc, write_rows
from src.proposal_measurements import outcomes
from src.config import OBJECT_DATASETS

METHODS = ("x0_window_variance", "weak_condition", "perturbation_variance", "internal_probe")


def load_parents(folder):
    parts = []
    for file in sorted((folder / "parents").glob("*.npz")):
        with np.load(file) as archive:
            parts.append({k: archive[k] for k in archive.files if k not in ("states", "clone_ids")})
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def point_auc(scores, digits, bad):
    """Rank all steps/methods at once. Average over digits with both outcomes."""
    aucs = []
    for digit in np.unique(digits):
        mask = digits == digit
        positive = bad[mask]
        p, n = positive.sum(), (~positive).sum()
        if p and n:
            ranks = rankdata(scores[mask], axis=0)
            aucs.append((ranks[positive].sum(axis=0) - p * (p+1)/2) / (p*n))
    if not aucs:
        return np.full(scores.shape[1:], np.nan), 0
    return np.mean(aucs, axis=0), len(aucs)


def bootstrap_grid(scores, digits, bad, indices, repeats):
    # macro_auc fixes the RNG, giving identical parent resamples at every time.
    runs = []
    for j in indices:
        values, _ = macro_auc(scores[:, j], digits, bad, repeats)
        if values is None:
            values = np.full((repeats+1, scores.shape[-1]), np.nan)
        runs.append(values)
    return np.stack(runs, axis=1)


def onset_row(outcome, name, steps, runs, theory):
    valid = np.isfinite(runs[0])
    if not valid.any():
        return outcome, name, None, theory, None, "insufficient_data"
    observed = runs[0, valid]
    # One simultaneous band for this method/outcome across its time grid.
    width = np.quantile(np.abs(runs[1:, valid] - observed).max(axis=1), 0.95)
    above = np.zeros(len(steps), dtype=bool)
    above[valid] = observed - width > 0.5
    candidates = np.flatnonzero(above[:-1] & above[1:])
    onset = int(steps[candidates[0]]) if len(candidates) else None
    distance = onset-theory if onset is not None and theory is not None else None
    return outcome, name, onset, theory, distance, "detected" if onset is not None else "not_detected"


def write_audit(data, fit, folder, dataset):
    labels = outcomes(dataset)
    names = ["seed", "target_class" if dataset in OBJECT_DATASETS else "digit", "split", "final_class", "p_target"]
    if "area" in data:
        names.append("off_component_pixels")

    def rows():
        for i, seed in enumerate(data["seeds"]):
            area = [data["area"][i]] if "area" in data else []
            yield (seed, data["digits"][i], "fit" if fit[i] else "test", data["pred"][i],
                   data["probability"][i], *area, *data["labels"][i].astype(int))

    write_rows(folder / "labels.csv", [*names, *labels], rows())
    # Seed-blind selection within each stratum; labels.csv makes every example traceable.
    rng = np.random.default_rng(7402)
    fig, axes = plt.subplots(len(labels), 6, figsize=(10, len(labels) * 1.7))
    for k, name in enumerate(labels):
        pool = np.flatnonzero(~fit & data["labels"][:, k])
        take = rng.choice(pool, min(6, len(pool)), replace=False)
        for j, ax in enumerate(axes[k]):
            ax.set(xticks=[], yticks=[])
            if j < len(take):
                i = take[j]
                ax.imshow(data["images"][i], cmap="gray", vmin=0, vmax=255)
                ax.set_title(f'{data["digits"][i]} to {data["pred"][i]}\n#{data["seeds"][i]}', fontsize=8)
            if j == 0:
                ax.set_ylabel(name.replace("_", "\n"))
    fig.tight_layout()
    fig.savefig(folder / "label_audit.png", dpi=140)
    plt.close(fig)


def report(folder, cfg, ref, repeats=500):
    data = load_parents(folder)
    ids = data["ids"]
    if not np.array_equal(ids, np.arange(10*cfg.per_digit)):
        raise ValueError("Incomplete or duplicate parent trajectories.")
    fit = ids // 10 % 2 == 0
    digits = data["digits"][~fit]
    if cfg.clone_steps:
        chosen = (ids[~fit] // 10 < 2*cfg.clone_per_digit)
        clone_ids, clone_counts = [], []
        for path in sorted((folder / "clones").glob("*.npz")):
            with np.load(path) as z:
                clone_ids.append(z["ids"])
                clone_counts.append(z["counts"])
        if not np.array_equal(np.concatenate(clone_ids), ids[~fit][chosen]):
            raise ValueError("Clones must align with the held-out parent seeds.")
        clone_rates = np.concatenate(clone_counts) / cfg.clones
    time = np.arange(1, cfg.timesteps+1)
    grid = np.unique(np.rint(np.linspace(1, cfg.timesteps, 21)).astype(int))
    theoretical = ref["speciation_reverse_step"]
    write_audit(data, fit, folder, cfg.dataset)
    unit = "class" if cfg.dataset in OBJECT_DATASETS else "digit"
    eligible_column = "eligible_classes" if cfg.dataset in OBJECT_DATASETS else "eligible_digits"
    curves, intervals, onsets, counts, differences = [], [], [], [], []
    for k, outcome in enumerate(outcomes(cfg.dataset)):
        all_bad = data["labels"][:, k]
        bad = all_bad[~fit]
        train_bad = all_bad[fit]
        for split, mask in [("fit", fit), ("test", ~fit)]:
            for digit in range(10):
                group = mask & (data["digits"] == digit)
                counts.append((outcome, split, digit, group.sum(), all_bad[group].sum()))
        print(f"{outcome}: fitting {cfg.timesteps} probes; test failures {bad.sum()}/{len(bad)}", flush=True)
        scores = np.full((len(bad), cfg.timesteps, 4), np.nan)
        scores[:, :, :3] = data["signals"][~fit]
        scores[:, :, 1] *= -1  # Prespecified direction: weaker condition predicts higher risk.
        if np.unique(train_bad).size == 2:
            with threadpool_limits(limits=1):
                for j in range(cfg.timesteps):
                    probe = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
                    feat = data["features"][:, j]
                    probe.fit(feat[fit], train_bad)
                    scores[:, j, 3] = probe.decision_function(feat[~fit])
        points, eligible = point_auc(scores, digits, bad)
        for j, step in enumerate(time):
            for m, name in enumerate(METHODS):
                curves.append((outcome, "all_test", step, name, points[j,m], eligible))
        runs = bootstrap_grid(scores, digits, bad, grid-1, repeats)
        if cfg.clone_steps:
            fig, (ax, pair_ax) = plt.subplots(1, 2, figsize=(13, 4.7), sharey=True)
        else:
            fig, ax = plt.subplots(figsize=(8, 4.7))
        for m, name in enumerate(METHODS):
            onsets.append(onset_row(outcome, name, grid, runs[:,:,m], theoretical))
            valid = np.isfinite(runs[0,:,m])
            if not valid.any():
                continue
            boot = runs[1:,:,m][:, valid]
            obs = runs[0,valid,m]
            low, high = np.quantile(boot, [0.025, 0.975], axis=0)
            for step, estimate, lo, hi in zip(grid[valid], obs, low, high):
                intervals.append((outcome, "all_test", step, name, estimate, lo, hi, eligible))
            if name != "internal_probe":
                delta = runs[:,:,m] - runs[:,:,3]
                for j, step in enumerate(grid):
                    lo, hi = np.quantile(delta[1:, j], [0.025, 0.975])
                    differences.append((outcome, "all_test", step, name, "internal_probe", delta[0,j], lo, hi))
            line, = ax.plot(time, points[:,m], label=name, linewidth=1.3)
            ax.fill_between(grid[valid], low, high, color=line.get_color(), alpha=0.12)

        panels = [(ax, "All held-out seeds")]
        if cfg.clone_steps:
            panels.append((pair_ax, "Matched cloning subset"))
            # Every comparator and the cloning estimate use exactly the same parent seeds and labels.
            steps = np.asarray(cfg.clone_steps)
            common = scores[chosen][:,steps-1]
            common = np.concatenate((common, clone_rates[:,:,k,None]), axis=2)
            common_points, n_digits = point_auc(common, digits[chosen], bad[chosen])
            paired = bootstrap_grid(common, digits[chosen], bad[chosen], range(len(steps)), repeats)
            onsets.append(onset_row(outcome, "clone_bad_fraction", steps, paired[:,:,-1], theoretical))
            for m, name in enumerate((*METHODS, "clone_bad_fraction")):
                pair_ax.plot(steps, common_points[:,m], marker=".", label=name)
                for j, step in enumerate(steps):
                    lo, hi = np.quantile(paired[1:,j,m], [0.025, 0.975])
                    curves.append((outcome, "clone_subset", step, name, common_points[j,m], n_digits))
                    intervals.append((outcome, "clone_subset", step, name, common_points[j,m], lo, hi, n_digits))
                    if m < len(METHODS):
                        delta = paired[:,j,m] - paired[:,j,-1]
                        lo, hi = np.quantile(delta[1:], [0.025, 0.975])
                        differences.append((outcome, "clone_subset", step, name, "clone_bad_fraction",
                                            delta[0], lo, hi))
        for axis, title in panels:
            axis.axhline(0.5, color="gray", linestyle=":", label="Chance")
            if theoretical is not None:
                axis.axvline(theoretical, color="black", linestyle="--", label="Theory reference")
            axis.set(xlabel="Reverse step (early to late)", ylim=(0,1), title=title)
            axis.legend(fontsize=7)
        ax.set_ylabel(f"Within-{unit} macro AUROC")
        fig.suptitle(outcome)
        fig.tight_layout()
        fig.savefig(folder / f"{outcome}.png", dpi=150)
        plt.close(fig)
    header = ["outcome", "population", "reverse_step", "method", "auc"]
    write_rows(folder / "curves.csv", [*header, eligible_column], curves)
    write_rows(folder / "intervals.csv", [*header, "pointwise_ci_low", "pointwise_ci_high", eligible_column], intervals)
    write_rows(folder / "onsets.csv", ["outcome", "method", "first_sustained_step", "theory_step",
               "observed_minus_theory_steps", "status"], onsets)
    write_rows(folder / "counts.csv", ["outcome", "split", unit, "total", "positive"], counts)
    write_rows(folder / "paired_auc.csv", ["outcome", "population", "reverse_step", "method",
               "comparison", "auc_minus_comparison", "ci_low", "ci_high"], differences)
