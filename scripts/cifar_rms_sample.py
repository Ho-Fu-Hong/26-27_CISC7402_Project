"""Sample RGB DDPM paths, freezing the entire causal score table before completing suffixes."""
import argparse
from collections import deque
import csv
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import torch

from scripts.cifar_rms_train import OUT, P, PLAN, ROOT, SPLIT, finish, pinned, read, restore, save, sha, start_log

S = P["sampling"]
STOP = max(S["rms_steps"])
LOCAL = OUT / "local"


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def streams(seeds, dev):
    return [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds]


def draw(rng, dev):
    return torch.stack([torch.randn((3, 32, 32), generator=g, device=dev) for g in rng])


def step(net, d, x, y, t, rng, record=None):
    from src.config import NULL_CLASS
    from src.proposal_sampling import advance
    tt = torch.full_like(y, t)
    cond = net(x, tt, y)
    null = net(x, tt, torch.full_like(y, NULL_CLASS))
    eps = null + S["cfg"] * (cond - null)
    s = d.T - t
    if record is not None:
        scores, window = record
        if s in S["rms_steps"]:
            scores[f"rms{s}"] = (cond - null).square().flatten(1).mean(1).sqrt().cpu().numpy()
        if 279 - S["hal_window"] < s <= 279:
            window.append(d.x0_from_eps(x, t, eps))
            if s == 279:
                scores["hal279"] = torch.stack(tuple(window)).var(0, unbiased=False).flatten(1).mean(1).cpu().numpy()
    return advance(d, x, t, eps, draw(rng, d.device) if t else None)


@torch.inference_mode()
def prefix(net, d, seeds, labels):
    rng = streams(seeds, d.device)
    x = draw(rng, d.device)
    y = torch.as_tensor(labels, device=d.device)
    scores, window = {}, deque(maxlen=S["hal_window"])
    for t in reversed(range(d.T - STOP, d.T)):
        x = step(net, d, x, y, t, rng, (scores, window))
    if len(scores) != 4 or not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Missing score.")
    return dict(seeds=seeds, labels=labels, state=x.cpu().numpy(),
                rng=np.stack([g.get_state().cpu().numpy() for g in rng]), **scores)


@torch.inference_mode()
def suffix(net, d, part):
    y = torch.as_tensor(part["labels"], device=d.device)
    rng = [torch.Generator(device=d.device).set_state(torch.from_numpy(v)) for v in part["rng"]]
    x = torch.as_tensor(part["state"], device=d.device)
    for t in reversed(range(d.T - STOP)):
        x = step(net, d, x, y, t, rng)
    if not torch.isfinite(x).all():
        raise ValueError("Invalid image.")
    return ((x.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()


def model_for(arm):
    from src.diffusion import Diffusion
    if arm == "base":
        path, digest = ROOT / P["base"], P["base_sha256"]
    else:
        record = read(OUT / "train_full.json")
        if (record["protocol_sha256"] != sha(PLAN) or record["split_sha256"] != sha(SPLIT)
                or not record["restored"] or record["updates"] != P["train"]["updates"]):
            raise ValueError("Unknown training run.")
        path, digest = OUT / "train_full.pt", record["checkpoint_sha256"]
    cfg, net, _ = restore(path, digest)
    return net.cuda().eval(), Diffusion(cfg, torch.device("cuda")), digest


def sample(phase, action):
    utils = pinned()
    from results.cifar10_pilot.run_pilot import sample as plain
    if (phase == "confirmation") == (action == "both"):
        raise ValueError("Use prefix then suffix for confirmation, both for other stages.")
    start_seed, count = P[phase]
    sizes = {"trained": count}
    if phase == "validation":
        sizes["base"] = 80
    freeze = OUT / f"{phase}_freeze.json"
    csv_path = OUT / f"{phase}_scores.csv"
    result = OUT / f"{phase}_{action}.json"
    folder = LOCAL / phase
    if result.exists() or (action != "suffix" and (freeze.exists() or folder.exists())):
        raise FileExistsError(result)
    if phase != "smoke":
        smoke = read(OUT / "smoke_both.json")
        if not smoke.get("exact_replay") or smoke["script_sha256"] != sha(Path(__file__)) or smoke["protocol_sha256"] != sha(PLAN):
            raise ValueError("Sampling smoke prerequisite failed.")
    if phase == "confirmation":
        from scripts.cifar_rms_analysis import check_decisions, validate_lock
        validate_lock()
        if action == "suffix":
            check_decisions()
    folder.mkdir(parents=True, exist_ok=True)
    with utils.gpu_lock(f"CIFAR-10 RMS {phase} {action}"):
        start = time.perf_counter()
        info = start_log(f"python -u -m scripts.cifar_rms_sample {phase} {action}")
        info.update(script_sha256=sha(Path(__file__)), seed_start=start_seed, counts=sizes)
        if phase == "confirmation":
            info["selection_sha256"] = sha(OUT / "selected.json")
        models = {arm: model_for(arm) for arm in sizes}
        info["weights"] = {arm: v[2] for arm, v in models.items()}
        if action != "suffix":
            rows, hashes = [], {}
            for arm, (net, d, _) in models.items():
                parts = []
                for offset in range(0, sizes[arm], S["batch"]):
                    ids = np.arange(offset, offset + S["batch"])
                    part = prefix(net, d, start_seed + ids, ids % 10)
                    parts.append(part)
                    for j, seed in enumerate(part["seeds"]):
                        row = dict(arm=arm, seed=seed, target=part["labels"][j])
                        row.update({k: float(part[k][j]) for k in part if k.startswith(("rms", "hal"))})
                        rows.append(row)
                    print(f"{arm} saved scores through {offset + len(ids)}", flush=True)
                file = folder / f"{arm}_prefix.npz"
                np.savez_compressed(file, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
                hashes[arm] = sha(file)
            write(csv_path, rows)
            info.update(scores_sha256=sha(csv_path), prefixes=hashes,
                        frozen=datetime.now().isoformat(timespec="seconds"))
            save(freeze, info)
        if action != "prefix":
            frozen = read(freeze)
            if any(info.get(k) != frozen.get(k) for k in ("weights", "selection_sha256", "script_sha256", "protocol_sha256")):
                raise ValueError("Unexpected sampling provenance.")
            if frozen["scores_sha256"] != sha(csv_path):
                raise ValueError("Scores changed after freezing.")
            info.update(suffix_start=datetime.now().isoformat(timespec="seconds"),
                        scores_sha256=sha(csv_path), outputs={})
            for arm, (net, d, _) in models.items():
                file = folder / f"{arm}_prefix.npz"
                if frozen["prefixes"][arm] != sha(file):
                    raise ValueError("State changed after freezing.")
                with np.load(file) as data:
                    archive = dict(data)
                batches = []
                for offset in range(0, sizes[arm], S["batch"]):
                    part = {k: a[offset:offset + S["batch"]] for k, a in archive.items()}
                    images = suffix(net, d, part)
                    if phase == "smoke":
                        reference = plain(net, d, part["seeds"], S["cfg"], class_ids=part["labels"])
                        np.testing.assert_array_equal(images, reference)
                        info["exact_replay"] = True
                    batches.append(images)
                path = folder / f"{arm}_images.npz"
                rgb = np.concatenate(batches)
                np.savez_compressed(path, rgb=rgb, pixels=np.rint(255 * rgb).astype(np.uint8),
                                    seeds=archive["seeds"], labels=archive["labels"])
                info["outputs"][arm] = sha(path)
                print(arm, len(rgb), "images completed", flush=True)
        finish(info, start, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["smoke", "validation", "confirmation"])
    parser.add_argument("action", choices=["both", "prefix", "suffix"])
    args = parser.parse_args()
    sample(args.phase, args.action)
