"""Train a grayscale judge and log validation/test accuracy.

    python -m scripts.train_classifier --name lenet5 --epochs 5
"""
import argparse

import torch

from src.config import CHECKPOINT_DIR, RESULTS_DIR
from src.train import train_classifier
from src.utils import device, gpu_lock, run_info, seed_everything, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mnist", "fashionmnist"], default="mnist")
    ap.add_argument("--name", choices=["lenet5", "resnet18"], required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.epochs < 1 or not 1 <= args.batch_size <= 55000 or args.lr <= 0:
        ap.error("Use positive epochs and learning rate, and batch size between 1 and 55000.")

    seed_everything(args.seed)
    dev = device()
    info = run_info({"args": vars(args)})
    with gpu_lock(f"train_classifier:{args.name}"):
        model, metrics = train_classifier(args.name, dev, epochs=args.epochs, batch_size=args.batch_size,
                                          lr=args.lr, seed=args.seed, dataset=args.dataset)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    name = ("" if args.dataset == "mnist" else f"{args.dataset}_") + f"{args.name}_seed{args.seed}"
    torch.save(model.state_dict(), CHECKPOINT_DIR / f"{name}.pt")
    info["metrics"] = metrics
    write_json(RESULTS_DIR / "classifiers" / f"{name}.json", info)
    print(f"{args.name}: val_acc={metrics['val_acc']:.4f} test_acc={metrics['test_acc']:.4f}")


if __name__ == "__main__":
    main()
