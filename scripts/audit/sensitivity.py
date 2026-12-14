"""Class, model and simultaneous uncertainty checks for four previously reported contrasts."""
import argparse
from pathlib import Path

import numpy as np

from . import direction
from .common import CFG, NAMES, OUT, PROBE, RGB, emit, groups, hits, manifest, policy_seeds, read, require, visual

PARAMS = CFG["robustness"]
KEYS = PARAMS["contrasts"]


def blocks():
    # MNIST shares each pair of generation seeds across the three fitted DDPMs.
    a = direction.budget()["lenet"]
    effects = (a[..., 0]-a[..., 1]) / 2
    mn = effects.mean(axis=0)
    # Reuse one draw for both comparisons on each original RGB octet.
    y = direction.rgb()[1]["masked_AI"]
    ref = y[groups(len(y), 2)].mean(axis=-1)
    idx = policy_seeds(RGB, 2)
    rgb = [(y[idx[k]]-ref).reshape(10, -1, 4).mean(axis=-1) for k in ("low279", "high201")]
    z = hits(visual(PROBE, "confirmation", "baseline"))
    keep = policy_seeds(PROBE, 4)
    probe = z[keep["probe"]] - z[keep["high201"]]
    panels = [mn[None], np.stack(rgb), probe[None]]
    np.testing.assert_array_equal([p.shape for p in panels], [[1, 10, 250], [2, 10, 8], [1, 10, 10]])
    return panels, effects


def resample(panels, seed, repeats):
    """Centered maximum absolute deviation in percentage points, across all four effects."""
    rng = np.random.default_rng(seed)
    estimates, sampled = [], []
    for p in panels:
        d, c, n = p.shape
        require(c == 10 and n > 1 and np.isfinite(p).all(), "Invalid balanced panel.")
        estimates.extend(100*p.mean(axis=(1, 2)))
        chunk = []
        for start in range(0, repeats, 100):
            idx = rng.integers(n, size=(min(100, repeats-start), c, n))
            draw = p[:, np.arange(c)[:, None], idx]
            chunk.append(100*draw.mean(axis=(2, 3)))
        sampled.append(np.concatenate(chunk, axis=1))
    est = np.asarray(estimates)
    draws = np.concatenate(sampled, axis=0)
    radius = np.percentile(np.max(np.abs(draws-est[:, None]), axis=0), 95)
    return est, np.percentile(draws, [2.5, 97.5], axis=1), float(radius)


def omit(means):
    require(len(means) > 1, "Need two or more strata.")
    return (np.sum(means)-means)/(len(means)-1)


def run(smoke):
    panels, effects = blocks()
    rep = 50 if smoke else PARAMS["repeats"]
    est, bounds, radius = resample(panels, PARAMS["seed"], rep)
    detail, summary, models = [], [], []
    strata = np.concatenate([100*p.mean(axis=-1) for p in panels])
    np.testing.assert_allclose(strata.mean(axis=1), est)
    for i, key in enumerate(KEYS):
        deleted = omit(strata[i])
        labels = list(map(str, range(10))) if i == 0 else NAMES
        for j, name in enumerate(labels):
            detail.append(dict(contrast=key, omitted=name, class_effect_pp=round(float(strata[i, j]), 8),
                               remaining_pp=round(float(deleted[j]), 8)))
        summary.append(dict(contrast=key, pp=est[i], point_low=bounds[0, i], point_high=bounds[1, i],
                            joint_low=est[i]-radius, joint_high=est[i]+radius,
                            omission_min=deleted.min(), omission_max=deleted.max()))
    individual = 100*effects.mean(axis=(1, 2))
    for model, effect, remaining in zip(read(direction.MN / "protocol.json")["model_seeds"],
                                        individual, omit(individual)):
        models.append(dict(omitted=model, model_pp=float(effect), remaining_pp=float(remaining)))
    return summary, detail, models, radius


def main(action):
    smoke = action == "smoke"
    summary, detail, models, radius = run(smoke)
    if smoke:
        print("50-draw smoke passed.")
        return
    inputs = [OUT / "direction.json", RGB / "choices.csv", PROBE / "choices.csv",
              PROBE / "confirmation_visual.csv", Path(direction.__file__)]
    meta = manifest(__file__, "save", inputs)
    check = action == "check"
    emit("sensitivity.csv", summary, check)
    emit("omissions.csv", detail, check)
    emit("sensitivity.json", dict(**meta, seed=PARAMS["seed"], repeats=PARAMS["repeats"],
         simultaneous_radius_pp=radius, model_omissions=models, smoke="python -m scripts.audit.sensitivity smoke",
         blocks_per_class=dict(shared_mnist_pairs=250, rgb_octets=8, probe_quartets=10)), check)
    print("Four contrasts verified. Simultaneous radius in pp", radius)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "save", "check"])
    main(parser.parse_args().action)
