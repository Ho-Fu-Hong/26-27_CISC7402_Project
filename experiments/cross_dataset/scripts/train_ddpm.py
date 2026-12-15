"""Train a class-conditional DDPM (EMA weights are saved).

    python -m scripts.train_ddpm --steps 30000
"""
import argparse
from dataclasses import asdict

import torch

from src.config import CHECKPOINT_DIR, IMAGE_SHAPES, RESULTS_DIR, DiffusionConfig
from src.train import train_ddpm
from src.utils import device, gpu_lock, run_info, seed_everything, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=IMAGE_SHAPES, default="mnist")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base-channels", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    max_batch = {"cifar10": 50000, "svhn": 73257}.get(args.dataset, 55000)
    if args.steps < 1 or not 1 <= args.batch_size <= max_batch or args.lr <= 0:
        ap.error(f"Use positive steps and learning rate, and batch size between 1 and {max_batch}.")
    if args.base_channels < 8 or args.base_channels % 8:
        ap.error("--base-channels must be a positive multiple of 8.")

    seed_everything(args.seed)
    dev = device()
    cfg = DiffusionConfig(base_channels=args.base_channels, dataset=args.dataset)
    info = run_info({"args": vars(args), "diffusion_config": asdict(cfg)})
    with gpu_lock("train_ddpm"):
        ema, _, metrics = train_ddpm(cfg, dev, steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                                     seed=args.seed)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"ddpm_base{args.base_channels}_steps{args.steps}_seed{args.seed}"
    if args.dataset != "mnist":
        name = f"{args.dataset}_{name}"
    torch.save({"state_dict": ema.state_dict(), "config": asdict(cfg)}, CHECKPOINT_DIR / f"{name}.pt")
    info["metrics"] = metrics
    write_json(RESULTS_DIR / "ddpm" / f"{name}.json", info)
    print(f"saved {name}; final logged loss={metrics['loss_log'][-1]['loss']:.4f}; "
          f"{metrics['train_seconds']:.0f}s total")


if __name__ == "__main__":
    main()
