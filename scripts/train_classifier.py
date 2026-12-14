"""Train a judge classifier on the fixed MNIST train split and log accuracy.

    . .\\env.ps1
    python -m scripts.train_classifier --name lenet5 --epochs 5 --validation-only
"""
import argparse

import torch

from src.config import CHECKPOINT_DIR, RESULTS_DIR
from src.train import train_classifier
from src.utils import device, gpu_lock, run_info, seed_everything, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", choices=["lenet5", "resnet18"], required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validation-only", action="store_true", help="Skip loading and evaluating the test set.")
    args = ap.parse_args()

    def print_epoch(record):
        print(f"Epoch {record['epoch']}/{args.epochs} | "
              f"train_loss={record['train_loss']:.4f} | val_acc={record['val_acc']:.4f}", flush=True)

    with gpu_lock(f"train_classifier:{args.name}"):
        seed_everything(args.seed)
        dev = device()
        info = run_info({"args": vars(args)})
        print(f"Training {args.name} for {args.epochs} epochs on {dev}.", flush=True)
        model, metrics = train_classifier(args.name, dev, epochs=args.epochs, batch_size=args.batch_size,
                                          lr=args.lr, seed=args.seed, evaluate_test=not args.validation_only,
                                          on_epoch=print_epoch)
        weights = model.cpu().state_dict()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(weights, CHECKPOINT_DIR / f"{args.name}_seed{args.seed}.pt")
    info["metrics"] = metrics
    write_json(RESULTS_DIR / "classifiers" / f"{args.name}_seed{args.seed}.json", info)
    summary = f"{args.name}: best_epoch={metrics['best_epoch']} val_acc={metrics['val_acc']:.4f}"
    if "test_acc" in metrics:
        summary += f" test_acc={metrics['test_acc']:.4f}"
    print(summary)


if __name__ == "__main__":
    main()
