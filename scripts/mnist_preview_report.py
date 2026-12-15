"""Evaluate competing class errors on the prespecified preview checkpoints."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.mnist_matched_metrics import auc_draws, bounds, selection
from scripts.mnist_preview_check import PLAN, Q, STEPS, load_preview
from scripts.mnist_robustness import GRID, OUT, P, SEEDS, save, sha
from scripts.mnist_robustness_report import write_table
from scripts.mnist_robustness_sample import archive


def evaluate(seed, data, preview, tables):
    digits, seeds = data["digits"], data["seeds"]
    for i, s in enumerate(seeds):
        row = dict(training_seed=seed, seed=s, digit=digits[i], posthoc=preview["posthoc"][i])
        for step in STEPS:
            j = int(np.flatnonzero(GRID == step)[0])
            for key in ("target", "margin", "rival"):
                row[f"{key}_{step}"] = preview[f"{key}_{step}"][i]
            for key in ("hal", "rms", "preview"):
                row[f"{key}_{step}"] = data[key][i, j]
        tables["preview_scores"].append(row)
    for judge in ("lenet", "resnet"):
        pred = data[judge + "_pred"]
        bad = pred != digits
        for step in STEPS:
            j = int(np.flatnonzero(GRID == step)[0])
            margin = preview[f"margin_{step}"]
            methods = dict(margin=margin, target=preview[f"target_{step}"], hal=data["hal"][:, j],
                           rms=data["rms"][:, j], external=data["preview"][:, j])
            if step == STEPS[0]:
                methods["posthoc"] = preview["posthoc"]
            runs, used = auc_draws(np.column_stack(list(methods.values())), digits, bad, P["bootstrap_repeats"])
            if not used:
                raise ValueError("Both outcomes required.")
            prefix = dict(training_seed=seed, judge=judge)
            for k, key in enumerate(methods):
                low, high = bounds(runs[1:, k])
                difference = runs[:, 0] - runs[:, k]
                dl, dh = bounds(difference[1:])
                early = key != "posthoc"
                tables["preview_auc"].append(dict(
                    **prefix, step=step if early else "final", method=key, n=len(bad), wrong=int(bad.sum()),
                    eligible=used, auc=runs[0, k], low=low, high=high,
                    margin_minus_method=difference[0] if early else None,
                    diff_low=dl if early else None, diff_high=dh if early else None))
            policy = selection(seeds, digits, margin, bad, P["policy_repeats"], step)
            extra = 2 * Q["candidates"] * Q["repeats"] * len(Q["noise_steps"])
            policy["conditional_calls"] += extra
            rival = preview[f"rival_{step}"]
            if (rival == digits).any():
                raise ValueError("A rival must be a different digit.")
            tables["preview_policy"].append(dict(**prefix, step=step, **policy, failures=int(bad.sum()),
                                                 rival_hits=int((bad & (rival == pred)).sum())))


@threadpool_limits.wrap(limits=1)
def main():
    tables = {k: [] for k in ("preview_scores", "preview_auc", "preview_policy")}
    for seed in SEEDS:
        data = archive(seed, "evaluation")
        evaluate(seed, data, load_preview(seed, data), tables)
    for name, rows in tables.items():
        write_table(name, rows)
    meta = dict(command="python -m scripts.mnist_preview_report", preview_protocol_sha256=sha(PLAN),
                rows={name: len(rows) for name, rows in tables.items()})
    save(OUT / "preview_analysis.json", meta)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
