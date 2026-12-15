"""Record matched stochastic trajectories and evaluate both judges on the very same pixels."""
import argparse
from collections import deque
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
import torch

from scripts.mnist_robustness import (DC, GRID, OLD, OUT, P, SEEDS, finish, manifest, networks,
                                      read, require_run, sha, verify_inputs)
from src.config import NULL_CLASS, ROOT
from src.diffusion import Diffusion
from src.signals import condition_strength, hal_variance, perturbation_sensitivity
from src.utils import gpu_lock


def fragment_area(image):
    labels, n = ndimage.label(image > 0, structure=np.ones((3, 3)))
    if n < 2:
        return 0
    counts = np.bincount(labels.ravel())[1:]
    return int(counts.sum() - counts.max())


def outcome_masks(data):
    ref = read(OLD / "reference.json")
    y = data["digits"]
    wrong = data["lenet_pred"] != y
    return dict(wrong=wrong, second_judge=data["resnet_pred"] != y,
                reject=wrong | (data["lenet_p"] < np.asarray(ref["confidence_floor"])[y]),
                fragment=~wrong & (data["area"] > np.asarray(ref["fragment_area_floor"])[y]))


@torch.inference_mode()
def record(models, diffusion, seeds, digits, measure=True):
    model, judge, second = models
    dev = diffusion.device
    streams = [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds]
    auxiliary = torch.Generator(device=dev).manual_seed(P["perturb_seed"] + int(seeds[0]))
    y = torch.as_tensor(digits, device=dev, dtype=torch.long)

    def draw():
        return torch.stack([torch.randn((1, 28, 28), device=dev, generator=rng) for rng in streams])

    x = draw()
    window = deque(maxlen=P["hal_window"])
    measurements = {name: [] for name in ("hal", "rms", "perturb", "features", "preview")}
    for t in reversed(range(diffusion.T)):
        tt = torch.full_like(y, t)
        if measure:
            eps, features = model(x, tt, y, return_features=True)
            window.append(diffusion.x0_from_eps(x, t, eps))
            if diffusion.T - t in GRID:
                uncond = model(x, tt, torch.full_like(y, NULL_CLASS))
                hal = (hal_variance(list(window)) if len(window) == window.maxlen
                       else torch.full_like(y, torch.nan, dtype=x.dtype))

                def predict(z):
                    return diffusion.x0_from_eps(z, t, model(z, tt, y))

                perturb = perturbation_sensitivity(predict, x, P["perturbations"], P["perturb_scale"], auxiliary)
                preview = judge(window[-1].clamp(-1, 1)).softmax(1).gather(1, y[:, None]).squeeze(1)
                measurements["hal"].append(hal)
                measurements["rms"].append(condition_strength(eps, uncond))
                measurements["perturb"].append(perturb)
                measurements["features"].append(features)
                measurements["preview"].append(-preview)
        else:
            eps = model(x, tt, y)
        mean = (x - diffusion.betas[t] / diffusion.sqrt_1m_abar[t] * eps) / diffusion.alphas[t].sqrt()
        x = mean + diffusion.betas[t].sqrt() * draw() if t else mean

    final = x.clamp(-1, 1)
    if not measure:
        return final[:, 0].cpu().numpy()
    data = {key: torch.stack(values, dim=1).cpu().numpy() for key, values in measurements.items()}
    data.update(seeds=seeds, digits=digits, images=final[:, 0].cpu().numpy())
    for name, net in (("lenet", judge), ("resnet", second)):
        probs = net(final).softmax(1)
        data[name + "_pred"] = probs.argmax(1).cpu().numpy()
        data[name + "_p"] = probs.gather(1, y[:, None]).squeeze(1).cpu().numpy()
    data["area"] = np.asarray([fragment_area(im) for im in data["images"]])
    return data


def cohort(split):
    if split == "smoke":
        return P["smoke"]["first_seed"], P["sampling_batch"]
    return P[split]


def validate(data, split):
    start, count = cohort(split)
    np.testing.assert_array_equal(data["seeds"], start + np.arange(count))
    np.testing.assert_array_equal(data["digits"], np.arange(count) % 10)
    if data["features"].shape != (count, len(GRID), P["base"] * 2) or data["images"].shape != (count, 28, 28):
        raise ValueError("Truncated features or images.")
    for key, values in data.items():
        if key == "hal":
            if not np.isnan(values[:, GRID < P["hal_window"]]).all():
                raise ValueError("Incomplete Hal windows must be undefined.")
            values = values[:, GRID >= P["hal_window"]]
        if len(values) != count or not np.isfinite(values).all():
            raise ValueError(f"Incomplete {key}")


def archive(seed, split):
    stem = f"seed{seed}_{split}"
    run = require_run(stem)
    path = OUT / f"{stem}.npz"
    if run["archive_sha256"] != sha(path):
        raise ValueError(f"Changed archive {stem}")
    with np.load(path) as raw:
        data = dict(raw)
    validate(data, split)
    return data


def sample(seed, split):
    verify_inputs()
    stem = f"seed{seed}_{split}"
    path, log = OUT / f"{stem}.npz", OUT / f"{stem}.json"
    if path.exists() or log.exists():
        raise FileExistsError(stem)
    if split != "smoke":
        smoke = require_run(f"seed{SEEDS[0]}_smoke")
        if not smoke["identical_uninstrumented"] or smoke["sampler_sha256"] != sha(Path(__file__)):
            raise ValueError("Smoke verification required for this sampler.")
    if split == "evaluation":
        require_run(f"seed{seed}_fit")
    first, count = cohort(split)
    with gpu_lock("MNIST matched sampling " + stem):
        start = time.perf_counter()
        info = manifest(f"python -u -m scripts.mnist_robustness_sample {seed} {split}")
        models = networks(seed)
        original = read(ROOT / P["baseline_sha_source"])["sha256"]
        info.update(training_seed=seed, count=count, first=first, last=first + count - 1,
                    ddpm_sha256=original["ddpm.pt"] if seed == SEEDS[0] else require_run(f"ddpm_{seed}")["checkpoint_sha256"],
                    lenet_sha256=original["judge.pt"], resnet_sha256=require_run("resnet18")["checkpoint_sha256"],
                    sampler_sha256=sha(Path(__file__)), reference_sha256=sha(OLD / "reference.json"))
        diffusion = Diffusion(DC, torch.device("cuda"))
        blocks = []
        for offset in range(0, count, P["sampling_batch"]):
            idx = np.arange(offset, min(offset + P["sampling_batch"], count))
            block = record(models, diffusion, first + idx, idx % 10)
            if split == "smoke":
                plain = record(models, diffusion, first + idx, idx % 10, measure=False)
                np.testing.assert_array_equal(block["images"], plain)
                info["identical_uninstrumented"] = True
            blocks.append(block)
            done = offset + len(idx)
            if done % 500 == 0 or done == count:
                print(f"{stem} {done}/{count} in {time.perf_counter()-start:.2f}s", flush=True)
        data = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
        validate(data, split)
        np.savez_compressed(path, **data)
        info.update(archive_sha256=sha(path), archive_bytes=path.stat().st_size)
        finish(info, log, start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("split", choices=["smoke", "fit", "evaluation"])
    args = parser.parse_args()
    sample(args.seed, args.split)
