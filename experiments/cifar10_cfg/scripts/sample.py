"""Generate trajectories for the MNIST early-failure experiment."""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.config import CHECKPOINT_DIR, RESULTS_DIR, DiffusionConfig
from src.diffusion import Diffusion
from src.models import ConditionalUNet, LeNet5
from src.utils import device, gpu_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ddpm", type=Path, required=True)
    parser.add_argument("--judge", type=Path, default=CHECKPOINT_DIR / "lenet5_seed0.pt")
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "mnist" / "samples.npz")
    args = parser.parse_args()
    if args.per_class < 2 or args.batch_size < 1 or args.seed < 0:
        parser.error("Use at least two seeds per class, a positive batch size and a nonnegative seed.")
    for path in (args.ddpm, args.judge):
        if not path.is_file():
            parser.error(f"Missing checkpoint: {path}. Run the training command first.")

    dev = device()
    checkpoint = torch.load(args.ddpm, map_location="cpu", weights_only=True)
    cfg = DiffusionConfig(**checkpoint["config"])
    model = ConditionalUNet(base=cfg.base_channels).to(dev).eval()
    model.load_state_dict(checkpoint["state_dict"])
    judge = LeNet5().to(dev).eval()
    judge.load_state_dict(torch.load(args.judge, map_location="cpu", weights_only=True))
    sampler = Diffusion(cfg, dev)
    # Each block contains one independent seed per class. Split entire trajectories
    # before looking at their outcomes; extending per-class preserves the old split.
    index = np.arange(10 * args.per_class)
    labels = index % 10
    seeds = args.seed + index
    fit = (index // 10) % 2 == 0
    batches = {key: [] for key in ("a", "b", "images", "predicted")}
    with gpu_lock("sample"):
        for start in range(0, len(index), args.batch_size):
            batch = slice(start, start + args.batch_size)
            y = torch.as_tensor(labels[batch], dtype=torch.long, device=dev)
            outputs = sampler.sample(model, judge, y, seeds[batch])
            for key, tensor in outputs.items():
                batches[key].append(tensor.cpu().numpy())
            print(f"Sampled {start + len(y)}/{len(index)} on {dev}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.out.with_suffix(".partial.npz")
        np.savez_compressed(temporary, target=labels, seed=seeds, fit=fit,
                            progress=[20, 40, 60, 80], ddpm=str(args.ddpm), judge=str(args.judge),
                            **{key: np.concatenate(parts) for key, parts in batches.items()})
        temporary.replace(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
