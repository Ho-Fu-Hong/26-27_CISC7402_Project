"""Run the Group 33 proposal, including matched RGB controls for MNIST."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.judges import RELEASES, pretrained_judge
from src.config import IMAGE_SHAPES, MNIST_RGB, RESULTS_DIR, DiffusionConfig
from src.data import load_mnist, rgb_test_split, loader
from src.diffusion import Diffusion
from src.models import ConditionalUNet, LeNet5, RGBDigitJudge
from src.proposal_measurements import reference
from src.proposal_report import report
from src.proposal_sampling import observe, continue_clones
from src.train import accuracy, train_classifier, train_ddpm
from src.utils import device, run_info, seed_everything


@dataclass(frozen=True)
class Protocol:
    dataset: str = "mnist"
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


def digit_judge(folder, cfg, dev):
    """Snapshot the original MNIST judge for reproducible retries of either RGB run."""
    path = folder / "judge.pt"
    if not path.exists():
        source = RESULTS_DIR / "proposal" / "judge.pt"
        if source.is_file():
            payload = torch.load(source, map_location="cpu", weights_only=True)
            weights = payload["weights"]
            origin = "results/proposal/judge.pt"
        else:
            print("MNIST judge absent. Training the grayscale baseline with seed 33.", flush=True)
            seed_everything(33)
            model, _ = train_classifier("lenet5", dev, epochs=5, seed=33)
            weights = model.state_dict()
            origin = "mnist_seed33_epochs5"
        net = LeNet5()
        net.load_state_dict(weights)
        judge = RGBDigitJudge(net).to(dev).eval()
        test = load_mnist(False, cfg.dataset)
        acc = accuracy(judge, loader(test, 256, shuffle=False), dev)
        metrics = dict(name="lenet5", source=origin, reduction="channel_max",
                       test_images=len(test), test_acc=acc)
        save(path, dict(weights=weights, metrics=metrics, config={"dataset": cfg.dataset}))
    payload = torch.load(path, map_location="cpu", weights_only=True)
    net = LeNet5()
    net.load_state_dict(payload["weights"])
    save(folder / "judge_training.json", payload["metrics"])
    print(f"MNIST judge accuracy: {payload['metrics']['test_acc']:.2%}", flush=True)
    return RGBDigitJudge(net).to(dev).requires_grad_(False).eval()


def training(folder, cfg, dev):
    dc = DiffusionConfig(timesteps=cfg.timesteps, base_channels=cfg.base, dataset=cfg.dataset)
    for name in ("judge", "ddpm"):
        if name == "judge" and cfg.dataset in MNIST_RGB:
            judge = digit_judge(folder, cfg, dev)
            continue
        if name == "judge" and cfg.dataset in RELEASES:
            release = RELEASES[cfg.dataset]
            print(f"Loading frozen {release.name}", flush=True)
            judge = pretrained_judge(cfg.dataset, dev)
            metrics_path = folder / "judge_training.json"
            if not metrics_path.exists():
                _, test = rgb_test_split(cfg.dataset)
                acc = accuracy(judge, loader(test, 128, shuffle=False), dev)
                save(metrics_path, dict(name=release.name, pretrained=True, steps=0,
                                        url=release.url, sha256=release.sha256, test_images=len(test), test_acc=acc))
            print(f"Judge accuracy: {json.loads(metrics_path.read_text())['test_acc']:.2%}", flush=True)
            continue
        path = folder / f"{name}.pt"
        if path.exists():
            print(f"Resume: {path.name}", flush=True)
        else:
            seed_everything(cfg.seed)
            print(f"Training {name} from random initialization", flush=True)
            if name == "judge":
                model, metrics = train_classifier("lenet5", dev, epochs=cfg.classifier_epochs,
                                                  max_steps=cfg.classifier_max_steps, seed=cfg.seed,
                                                  dataset=cfg.dataset)
            else:
                model, _, metrics = train_ddpm(dc, dev, steps=cfg.train_steps, batch_size=64, seed=cfg.seed)
            save(path, {"weights": model.state_dict(), "metrics": metrics, "config": asdict(dc)})
            del model
        payload = torch.load(path, map_location="cpu", weights_only=True)
        network = LeNet5() if name == "judge" else ConditionalUNet.from_config(dc)
        network.load_state_dict(payload["weights"])
        save(folder / f"{name}_training.json", payload["metrics"])
        if name == "judge":
            judge = network.to(dev).eval()
        else:
            denoiser = network.to(dev).eval()
    return denoiser, judge, Diffusion(dc, dev)


def preview(folder, model, judge, diffusion, cfg):
    """Pilot on separate seeds without running probes or continuations."""
    from torchvision.utils import save_image
    ids = np.arange(200)
    seeds = cfg.seed + 500000 + ids
    targets = ids % 10
    images, predictions = [], []
    for start in range(0, len(ids), cfg.batch):
        batch = slice(start, start + cfg.batch)
        y = torch.as_tensor(targets[batch], device=diffusion.device, dtype=torch.long)
        result = diffusion.sample(model, judge, y, seeds[batch])
        images.append(result["images"][:, -1].cpu())
        predictions.append(result["predicted"].cpu())
    pixels = torch.cat(images)
    pixels = pixels.unsqueeze(1) if pixels.ndim == 3 else pixels.movedim(-1, 1)
    save_image(pixels.float() / 255, folder / "preview.png", nrow=10, pad_value=0.4)
    pred = torch.cat(predictions).numpy()
    hits = (pred == targets).reshape(-1, 10)
    save(folder / "preview.json", dict(seeds=seeds.tolist(), target=targets.tolist(),
                                      predicted=pred.tolist(), hit_rate=float(hits.mean()),
                                      per_class=hits.mean(0).tolist()))
    print(f"Preview: {hits.sum()}/{hits.size} matched. Open {folder / 'preview.png'}", flush=True)


def run(folder, cfg, preview_only=False):
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / "run.lock"), timeout=0):
        protocol = json.loads(json.dumps(asdict(cfg)))
        manifest = folder / "protocol.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            previous.setdefault("dataset", "mnist")  # Pre-CIFAR manifests
            if previous != protocol:
                raise ValueError("This directory belongs to another configuration. Select a fresh --out directory.")
        save(manifest, protocol)
        dev = device()
        mode = "200 preview images" if preview_only else f"{10 * cfg.per_digit} parents"
        print(f"{dev} | {mode} | outputs {folder}", flush=True)
        model, judge, diffusion = training(folder, cfg, dev)
        if preview_only:
            preview(folder, model, judge, diffusion, cfg)
            return
        ref_path = folder / "reference.json"
        if not ref_path.exists():
            print("Calibrating outcome rules and computing the training covariance ...", flush=True)
            with threadpool_limits(limits=4):
                save(ref_path, reference(judge, diffusion))
        ref = json.loads(ref_path.read_text())
        parents = folder / "parents"
        parents.mkdir(exist_ok=True)
        for start in range(0, 10*cfg.per_digit, cfg.batch):
            path = parents / f"{start:07}.npz"
            if not path.exists():
                ids = np.arange(start, min(start + cfg.batch, 10*cfg.per_digit), dtype=np.int64)
                save(path, observe(model, judge, diffusion, ids, cfg, ref))
                print(f"Recorded all {cfg.timesteps} steps for parents through {ids[-1]+1}", flush=True)
        if cfg.clone_steps:
            clones = folder / "clones"
            clones.mkdir(exist_ok=True)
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
    p.add_argument("--preview-only", action="store_true", help="Train or reuse models, sample 200 images and stop")
    p.add_argument("--smoke", action="store_true", help="Separate small integration run with undertrained models")
    p.add_argument("--out", type=Path, help="New directory, or a compatible run to resume")
    p.add_argument("--dataset", choices=IMAGE_SHAPES, default="mnist")
    p.add_argument("--cloning", action=argparse.BooleanOptionalAction, default=None,
                   help="Off by default for mnist_rgb and mnist_color. Use --no-cloning to skip forks.")
    p.add_argument("--train-steps", type=int, help="DDPM training updates (default 5000)")
    p.add_argument("--base", type=int, help="U-Net base channels (default 32)")
    p.add_argument("--per-digit", "--per-class", type=int, help="Even number of parents per class")
    p.add_argument("--clone-per-digit", "--clone-per-class", type=int, help="Held-out parents forked per class")
    p.add_argument("--clones", type=int, help="Independent continuations per parent/checkpoint")
    args = p.parse_args()
    cfg = Protocol(dataset=args.dataset)
    if args.smoke:
        cfg = replace(cfg, timesteps=12, base=8, train_steps=3, classifier_epochs=1,
                      classifier_max_steps=120, per_digit=4, clone_per_digit=2, clones=2,
                      clone_steps=(2, 6, 10), window=3, batch=16, bootstrap=20)
    if cfg.dataset in RELEASES or cfg.dataset in MNIST_RGB:
        cfg = replace(cfg, classifier_epochs=0, classifier_max_steps=None)
    changes = {k: getattr(args, k) for k in ("per_digit", "clone_per_digit", "clones", "train_steps", "base")
               if getattr(args, k) is not None}
    cfg = replace(cfg, **changes)
    cloning = args.cloning if args.cloning is not None else cfg.dataset not in MNIST_RGB
    if not cloning:
        if args.clone_per_digit is not None or args.clones is not None:
            p.error("Pass --cloning to use --clone-per-digit or --clones.")
        cfg = replace(cfg, clone_per_digit=0, clones=0, clone_steps=())
    if cfg.per_digit < 2 or cfg.per_digit % 2 or (cloning and (
            not 1 <= cfg.clone_per_digit <= cfg.per_digit//2 or cfg.clones < 2)):
        p.error("Use an even --per-digit, 1..per-digit/2 clone parents per digit, and at least 2 clones.")
    if cfg.train_steps < 1 or cfg.base < 8 or cfg.base % 8:
        p.error("Use positive --train-steps and a positive multiple of 8 for --base.")
    name = "proposal" if cfg.dataset == "mnist" else f"proposal_{cfg.dataset}"
    folder = args.out or RESULTS_DIR / (name + "_smoke" if args.smoke else name)
    run(folder, cfg, args.preview_only)


if __name__ == "__main__":
    main()
