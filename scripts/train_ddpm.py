"""Train the class-conditional DDPM (EMA weights are saved) on MNIST or local CIFAR-10.

    python -m scripts.train_ddpm --steps 30000
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from src.config import CHECKPOINT_DIR, RESULTS_DIR, ROOT, DiffusionConfig
from src.data import load_cifar10
from src.train import train_ddpm
from src.utils import device, gpu_lock, run_info, seed_everything, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base-channels", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    ap.add_argument("--cifar-root", type=Path, default=ROOT,
                    help="Directory containing cifar-10-batches-py")
    args = ap.parse_args()
    max_batch_size = 50000 if args.dataset == "cifar10" else 55000
    if args.steps < 1 or not 1 <= args.batch_size <= max_batch_size or args.lr <= 0:
        ap.error(f"Use positive steps and learning rate, and batch size between 1 and {max_batch_size}.")
    if args.base_channels < 8 or args.base_channels % 8:
        ap.error("--base-channels must be a positive multiple of 8.")

    seed_everything(args.seed)
    dev = device()
    is_cifar = args.dataset == "cifar10"
    cfg = DiffusionConfig(base_channels=args.base_channels, image_channels=3 if is_cifar else 1)
    info = run_info({"args": {**vars(args), "cifar_root": str(args.cifar_root)}, "diffusion_config": asdict(cfg)})
    with gpu_lock("train_ddpm"):
        train_set = load_cifar10(args.cifar_root) if is_cifar else None
        ema, _, metrics = train_ddpm(cfg, dev, steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                                     seed=args.seed, train_set=train_set)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"ddpm_base{args.base_channels}_steps{args.steps}_seed{args.seed}"
    if is_cifar:
        name = f"cifar10_{name}"
    torch.save({"state_dict": ema.state_dict(), "config": asdict(cfg)}, CHECKPOINT_DIR / f"{name}.pt")
    info["metrics"] = metrics
    write_json(RESULTS_DIR / "ddpm" / f"{name}.json", info)
    print(f"saved {name}; final logged loss={metrics['loss_log'][-1]['loss']:.4f}; "
          f"{metrics['train_seconds']:.0f}s total")


if __name__ == "__main__":
    main()
