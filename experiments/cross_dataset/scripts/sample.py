"""Generate trajectories for the early-failure experiment using the DDPM's dataset."""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.judges import RELEASES, pretrained_judge
from src.config import CHECKPOINT_DIR, MNIST_RGB, RESULTS_DIR
from src.diffusion import Diffusion
from src.models import LeNet5, RGBDigitJudge, load_ddpm
from src.utils import device, gpu_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ddpm", type=Path, required=True)
    parser.add_argument("--judge", type=Path, help="MNIST or Fashion-MNIST LeNet checkpoint")
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.per_class < 2 or args.batch_size < 1 or args.seed < 0:
        parser.error("Use at least two seeds per class, a positive batch size and a nonnegative seed.")
    if not args.ddpm.is_file():
        parser.error(f"Missing checkpoint: {args.ddpm}. Run the training command first.")

    dev = device()
    model, cfg = load_ddpm(args.ddpm, dev)
    args.out = args.out or RESULTS_DIR / cfg.dataset / "samples.npz"
    if cfg.dataset in RELEASES:
        if args.judge:
            parser.error(f"{cfg.dataset} uses a pretrained judge. Omit --judge.")
        judge = pretrained_judge(cfg.dataset, dev)
        judge_name = RELEASES[cfg.dataset].filename
    else:
        path = args.judge
        if path is None and cfg.dataset in MNIST_RGB:
            path = (args.ddpm.with_name("judge.pt") if args.ddpm.name == "ddpm.pt"
                    else RESULTS_DIR / "proposal" / "judge.pt")
        if path is None and cfg.dataset == "fashionmnist":
            path = (args.ddpm.with_name("judge.pt") if args.ddpm.name == "ddpm.pt"
                    else CHECKPOINT_DIR / "fashionmnist_lenet5_seed0.pt")
        path = path or CHECKPOINT_DIR / "lenet5_seed0.pt"
        if not path.is_file():
            parser.error(f"Missing LeNet checkpoint: {path}.")
        judge = LeNet5().to(dev).eval()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        allowed = (cfg.dataset, "mnist") if cfg.dataset in MNIST_RGB else (cfg.dataset,)
        if "config" in payload and payload["config"].get("dataset", "mnist") not in allowed:
            parser.error("Judge and DDPM datasets differ.")
        judge.load_state_dict(payload.get("weights", payload))
        if cfg.dataset in MNIST_RGB:
            judge = RGBDigitJudge(judge).eval()
        judge_name = str(path)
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
                            progress=[20, 40, 60, 80], ddpm=str(args.ddpm), judge=judge_name, dataset=cfg.dataset,
                            **{key: np.concatenate(parts) for key, parts in batches.items()})
        temporary.replace(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
