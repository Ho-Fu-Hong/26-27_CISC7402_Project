"""Run a separate horizontal-flip continuation from the verified CIFAR-10 45k EMA."""
import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch

from scripts.cifar_rms_train import (
    OUT as PRIOR, P, PLAN as PARENT, ROOT, SPLIT, finish, pinned, read, restore, save, sha, start_log,
)

OUT = ROOT / "results/cifar_probe"
PLAN = OUT / "protocol.json"
Q = read(PLAN)
LOCAL = OUT / "local"


def check_source():
    if (sha(PARENT) != Q["parent_protocol_sha256"]
            or read(PRIOR / "train_full.json")["checkpoint_sha256"] != Q["source_sha256"]
            or sha(ROOT / Q["source"]) != Q["source_sha256"]
            or sha(PRIOR / "local/share/review.html") != Q["protected_page_sha256"]):
        raise ValueError("Parent run or protected review changed.")


def log_start(command, script):
    record = start_log(command)
    record["parent_protocol_sha256"] = record["protocol_sha256"]
    record.update(protocol_sha256=sha(PLAN), script_sha256=sha(Path(script)),
                  protected_page_sha256=Q["protected_page_sha256"], base_sha256=Q["source_sha256"])
    return record


def train(stage):
    check_source()
    utils = pinned()
    from src.data import load_cifar10, loader
    from src.diffusion import Diffusion
    c = Q["continuation"]
    steps = c["smoke"] if stage == "smoke" else c["updates"]
    path = OUT / f"flip_{stage}.pt"
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    if stage == "full":
        trial = read(OUT / "flip_smoke.json")
        if (trial["script_sha256"] != sha(Path(__file__)) or trial["protocol_sha256"] != sha(PLAN)
                or not trial["restored"] or trial["split_sha256"] != sha(SPLIT)):
            raise ValueError("Smoke test missing for these inputs.")
    cfg, net, config = restore(ROOT / Q["source"], Q["source_sha256"])
    data = load_cifar10(ROOT / "data/raw")
    if (len(data) != read(SPLIT)["ddpm_train"]["count"] or data.classes != P["classes"]
            or not np.all(np.bincount(data.targets) == 5000)):
        raise ValueError("Unexpected training split.")
    with utils.gpu_lock("CIFAR-10 flip continuation " + stage):
        start = time.perf_counter()
        log = log_start("python -u -m scripts.cifar_probe_train " + stage, __file__)
        utils.seed_everything(c["seed"])
        net.cuda().train()
        ema = copy.deepcopy(net).eval().requires_grad_(False)
        diffusion = Diffusion(cfg, torch.device("cuda"))
        opt = torch.optim.Adam(net.parameters(), lr=c["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["updates"], eta_min=c["end_lr"])
        stream = torch.Generator().manual_seed(c["seed"])
        losses, visits = [], np.zeros(10, dtype=int)
        i = epoch = flipped = 0
        while i < steps:
            for x, y in loader(data, c["batch"], shuffle=True, seed=c["seed"] + epoch):
                visits += np.bincount(y.numpy(), minlength=10)
                mask = torch.rand(len(x), generator=stream) < c["flip"]
                flipped += int(mask.sum())
                x[mask] = x[mask].flip(-1)
                loss = diffusion.loss(net, x.cuda(), y.cuda())
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss.")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                with torch.no_grad():
                    for dst, src in zip(ema.parameters(), net.parameters()):
                        dst.lerp_(src, 1 - c["ema"])
                i += 1
                if i in (c["smoke"], steps) or i % 250 == 0:
                    losses.append(dict(step=i, loss=float(loss.detach()), next_lr=sched.get_last_lr()[0]))
                    if i == steps or i % 1000 == 0:
                        print(i, losses[-1]["loss"], flush=True)
                if i == steps:
                    break
            epoch += 1
        torch.save(dict(config=config, state_dict=ema.cpu().state_dict()), path)
        digest = sha(path)
        _, loaded, _ = restore(path, digest)
        with torch.inference_mode():
            pred = loaded.eval()(x[:4], torch.zeros_like(y[:4]), y[:4])
            if pred.shape != x[:4].shape or not torch.isfinite(pred).all():
                raise ValueError("Invalid checkpoint replay.")
        log.update(updates=i, seed=c["seed"], flipped=flipped, visits=visits.tolist(), losses=losses,
                   checkpoint_sha256=digest, restored=True, config=config)
        finish(log, start, path.with_suffix(".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "full"])
    train(parser.parse_args().stage)
