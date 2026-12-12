"""Exploratory panel-size sensitivity after the primary 3,000-path analysis."""
import argparse

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.mnist_matched_metrics import auc_draws, bounds, warning
from scripts.mnist_robustness import INDEX, OUT, P, SEEDS, read, save
from scripts.mnist_robustness_report import write_table
from scripts.mnist_robustness_sample import archive


@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    table = []
    split = "fit" if smoke else "evaluation"
    if not smoke:
        read(OUT / "panels_smoke.json")
    for seed in SEEDS[:1] if smoke else SEEDS:
        data = archive(seed, split)
        for j, idx in enumerate(np.split(np.arange(P[split][1]), P[split][1] // 1000)):
            y = data["digits"][idx]
            np.testing.assert_array_equal(np.bincount(y), np.full(10, 100))
            for judge in ("lenet", "resnet"):
                bad = data[judge + "_pred"][idx] != y
                draws, used = auc_draws(data["hal"][idx], y, bad, P["bootstrap_repeats"])
                onset, width = warning(draws)
                low, high = bounds(draws[1:, INDEX])
                table.append(dict(training_seed=seed, judge=judge, panel=j + 1, first_seed=data["seeds"][idx[0]],
                                  last_seed=data["seeds"][idx[-1]], wrong=int(bad.sum()), eligible=used,
                                  auc_201=draws[0, INDEX], point_low=low, point_high=high,
                                  half_width=width, onset=onset))
    if smoke:
        save(OUT / "panels_smoke.json", dict(command="python -m scripts.mnist_onset_panels --smoke",
                                             split=split, checked_panels=len(table)))
    else:
        write_table("panels", table)
    print(f"Checked {len(table)} generator, judge and seed-panel combinations.")


if __name__ == "__main__":
    main()
