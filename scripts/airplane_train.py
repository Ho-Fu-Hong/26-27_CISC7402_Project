"""Continue the CIFAR-10 transfer EMA with extra airplane exposures."""
import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch
from scripts.cifar_rms_train import (P, ROOT, SPLIT, finish, pinned, read, restore,
                                     sha, start_log)

OUT = ROOT / "results/airplane"
PLAN = OUT / "protocol.json"
CFG = read(PLAN)
BASE = ROOT / CFG["base"]
LOCAL = OUT / "local"


def log_start(module, args):
    info = start_log(f"python -u -m scripts.{module} {args}")
    info.update(protocol_sha256=sha(PLAN), base_sha256=CFG["sha256"],
                script_sha256=sha(ROOT / "scripts" / (module + ".py")))
    return info


def require_smoke(info, path):
    trial = read(path)
    for name in ["protocol_sha256", "base_sha256", "script_sha256", "split_sha256", "source"]:
        if info[name] != trial[name]:
            raise ValueError("Repeat smoke with matching inputs: " + name)


def checkpoint(n):
    if n == 0:
        return BASE, CFG["sha256"]
    log = read(OUT / "train_full.json")
    if log["protocol_sha256"] != sha(PLAN) or log["split_sha256"] != sha(SPLIT):
        raise ValueError("Training provenance mismatch")
    return OUT / f"ema_{n}.pt", log["weights"][str(n)]


def train(mode):
    utils = pinned()
    from src.data import load_cifar10
    from src.diffusion import Diffusion
    params = CFG["training"]
    targets = params["updates"] if mode == "full" else [params["smoke"]]
    dest = OUT / f"train_{mode}.json"
    if dest.exists() or any((OUT / f"ema_{n}.pt").exists() for n in targets):
        raise FileExistsError(dest)
    ancestor = read(BASE.with_suffix(".json"))
    if ancestor["split_sha256"] != sha(SPLIT) or ancestor["checkpoint_sha256"] != CFG["sha256"]:
        raise ValueError("Baseline provenance mismatch")
    cfg, net, config = restore(BASE, CFG["sha256"])
    dataset = load_cifar10(ROOT / "data/raw")
    labels = np.array(dataset.targets)
    if (len(labels) != read(SPLIT)["ddpm_train"]["count"] or dataset.classes != P["classes"]
            or not np.all(np.bincount(labels) == 5000)):
        raise ValueError("Wrong training data")
    weights = np.where(labels == 0, params["airplane_weight"], 1).astype(float)
    schedule = np.random.default_rng(params["seed"]).choice(
        len(labels), size=(targets[-1], params["batch"]), p=weights / weights.sum())
    with utils.gpu_lock("Airplane weighted continuation " + mode):
        info = log_start("airplane_train", mode)
        if mode == "full":
            require_smoke(info, OUT / "train_smoke.json")
        start = time.perf_counter()
        utils.seed_everything(params["seed"])
        net.cuda().train()
        ema = copy.deepcopy(net).eval()
        d = Diffusion(cfg, torch.device("cuda"))
        optimizer = torch.optim.Adam(net.parameters(), lr=params["lr"])
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, params["updates"][-1], eta_min=params["end_lr"])
        counts = np.zeros(10, dtype=int)
        info.update(weights={}, training=params, exposures={}, trace=[])
        for n, ids in enumerate(schedule, 1):
            counts += np.bincount(labels[ids], minlength=10)
            x = torch.from_numpy(dataset.data[ids]).permute(0, 3, 1, 2).contiguous().float()
            x = (x / 255 - 0.5) / 0.5
            y = torch.from_numpy(labels[ids]).long()
            loss = d.loss(net, x.cuda(), y.cuda())
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            decay.step()
            with torch.no_grad():
                for a, b in zip(ema.parameters(), net.parameters()):
                    a.lerp_(b, 1 - params["ema"])
            if n % 250 == 0 or n == params["smoke"]:
                info["trace"].append(dict(step=n, loss=loss.item(), next_lr=decay.get_last_lr()[0]))
                if n % 1000 == 0 or n == params["smoke"]:
                    print(mode, n, loss.item(), flush=True)
            if n in targets:
                file = OUT / f"ema_{n}.pt"
                torch.save(dict(config=config, state_dict={k: v.cpu() for k, v in ema.state_dict().items()}), file)
                digest = sha(file)
                _, restored, _ = restore(file, digest)
                with torch.no_grad():
                    z = restored.eval()(x[:4], torch.zeros_like(y[:4]), y[:4])
                    if z.shape != x[:4].shape or not torch.isfinite(z).all():
                        raise ValueError("Invalid restored EMA")
                info["weights"][str(n)] = digest
                info["exposures"][str(n)] = counts.tolist()
        if mode == "full" and info["trace"][0] != read(OUT / "train_smoke.json")["trace"][0]:
            print("Check first loss for non-deterministic kernels", flush=True)
        finish(info, start, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "full"])
    train(parser.parse_args().mode)
