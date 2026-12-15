"""Run the Group 33 MNIST proposal from random weights through both research questions."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.config import RESULTS_DIR, DiffusionConfig
from src.diffusion import Diffusion
from src.models import ConditionalUNet, LeNet5
from src.proposal_measurements import reference
from src.proposal_report import report
from src.proposal_sampling import observe, continue_clones
from src.train import train_classifier, train_ddpm
from src.utils import device, run_info, seed_everything


@dataclass(frozen=True)
class Protocol:
    seed: int = 33
    timesteps: int = 500
    base: int = 32
    train_steps: int = 5000
    classifier_epochs: int = 5
    classifier_max_steps: int | None = None
    per_digit: int = 200
    clone_per_digit: int = 40
    clones: int = 8
    clone_steps: tuple = (25, 50, 100, 150, 200, 250, 300, 350, 400, 450, 475)
    window: int = 10
    perturb_scale: float = 0.05
    perturbations: int = 2
    batch: int = 32
    bootstrap: int = 500


def save(path, value):
    """Only completed stage/shard files are considered reusable."""
    tmp = path.with_suffix(path.suffix + ".partial")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    elif path.suffix == ".pt":
        torch.save(value, tmp)
    else:
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **value)
    tmp.replace(path)


def training(folder, cfg, dev):
    dc = DiffusionConfig(timesteps=cfg.timesteps, base_channels=cfg.base)
    for name in ("judge", "ddpm"):
        path = folder / f"{name}.pt"
        if path.exists():
            print(f"Resume: {path.name}", flush=True)
        else:
            seed_everything(cfg.seed)
            print(f"Training {name} from random initialization", flush=True)
            if name == "judge":
                model, metrics = train_classifier("lenet5", dev, epochs=cfg.classifier_epochs,
                                                  max_steps=cfg.classifier_max_steps, seed=cfg.seed)
            else:
                model, _, metrics = train_ddpm(dc, dev, steps=cfg.train_steps, batch_size=64, seed=cfg.seed)
            save(path, {"weights": model.state_dict(), "metrics": metrics})
        payload = torch.load(path, map_location="cpu", weights_only=True)
        network = LeNet5() if name == "judge" else ConditionalUNet(base=dc.base_channels)
        network.load_state_dict(payload["weights"])
        save(folder / f"{name}_training.json", payload["metrics"])
        if name == "judge":
            judge = network.to(dev).eval()
        else:
            denoiser = network.to(dev).eval()
    return denoiser, judge, Diffusion(dc, dev)


def run(folder, cfg):
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / "run.lock"), timeout=0):
        protocol = json.loads(json.dumps(asdict(cfg)))
        manifest = folder / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise ValueError("This directory belongs to another configuration. Select a fresh --out directory.")
        save(manifest, protocol)
        dev = device()
        print(f"{dev} | {10 * cfg.per_digit} parents | outputs {folder}", flush=True)
        model, judge, diffusion = training(folder, cfg, dev)
        ref_path = folder / "reference.json"
        if not ref_path.exists():
            print("Calibrating outcome rules and computing the training covariance ...", flush=True)
            with threadpool_limits(limits=4):
                save(ref_path, reference(judge, diffusion))
        ref = json.loads(ref_path.read_text())
        parents, clones = folder / "parents", folder / "clones"
        parents.mkdir(exist_ok=True)
        clones.mkdir(exist_ok=True)
        for start in range(0, 10*cfg.per_digit, cfg.batch):
            path = parents / f"{start:07}.npz"
            if not path.exists():
                ids = np.arange(start, min(start + cfg.batch, 10*cfg.per_digit), dtype=np.int64)
                save(path, observe(model, judge, diffusion, ids, cfg, ref))
                print(f"Recorded all {cfg.timesteps} steps for parents through {ids[-1]+1}", flush=True)
        # Save each expensive fork separately; resume after the last completed checkpoint.
        partial = folder / "clone_steps"
        partial.mkdir(exist_ok=True)
        for parent_path in sorted(parents.glob("*.npz")):
            dest = clones / parent_path.name
            if dest.exists():
                continue
            with np.load(parent_path) as parent:
                ids = parent["clone_ids"]
                if not len(ids):
                    continue
                states = parent["states"]
            results = []
            for j, step in enumerate(cfg.clone_steps):
                piece = partial / f"{parent_path.stem}_step{step}.npz"
                if not piece.exists():
                    print(f"Forking {len(ids)} parents x {cfg.clones} at step {step}/{cfg.timesteps}"
                          f" (shard {parent_path.stem})", flush=True)
                    counts = continue_clones(model, judge, diffusion, states[j], ids, step, cfg, ref)
                    save(piece, {"counts": counts})
                with np.load(piece) as saved:
                    results.append(saved["counts"])
            save(dest, {"ids": ids, "counts": np.stack(results, axis=1)})
            print(f"Finished forks for parent shard {parent_path.stem}", flush=True)
        report(folder, cfg, ref, cfg.bootstrap)
        save(folder / "completed.json", run_info({"protocol": protocol, "results": str(folder)}))
        print(f"Complete. Open {folder / 'onsets.csv'} and the outcome plots.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="Separate small integration run with undertrained models")
    p.add_argument("--out", type=Path, help="New directory, or a compatible run to resume")
    p.add_argument("--per-digit", type=int, help="Even number of independent parents per requested digit")
    p.add_argument("--clone-per-digit", type=int, help="Held-out parents forked per requested digit")
    p.add_argument("--clones", type=int, help="Independent continuations per parent/checkpoint")
    args = p.parse_args()
    cfg = Protocol()
    if args.smoke:
        cfg = replace(cfg, timesteps=12, base=8, train_steps=3, classifier_epochs=1,
                      classifier_max_steps=120, per_digit=4, clone_per_digit=2, clones=2,
                      clone_steps=(2, 6, 10), window=3, batch=16, bootstrap=20)
    changes = {k: getattr(args, k) for k in ("per_digit", "clone_per_digit", "clones")
               if getattr(args, k) is not None}
    cfg = replace(cfg, **changes)
    if cfg.per_digit < 2 or cfg.per_digit % 2 or not 1 <= cfg.clone_per_digit <= cfg.per_digit//2 or cfg.clones < 2:
        p.error("Use an even --per-digit, 1..per-digit/2 clone parents per digit, and at least 2 clones.")
    folder = args.out or RESULTS_DIR / ("proposal_smoke" if args.smoke else "proposal")
    run(folder, cfg)


if __name__ == "__main__":
    main()
