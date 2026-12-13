"""Collect causal features, freezing confirmation choices before sampling any remaining steps."""
import argparse
import csv
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from scripts.cifar_probe_train import (
    LOCAL, OUT, P, PLAN, PRIOR, Q, check_source, finish, log_start, pinned, read, restore, sha,
)
from scripts.cifar_rms_sample import S, draw, model_for, step, streams

F = Q["features"]
STOP = F["time"]
SIGNALS = [f"rms{i}" for i in F["rms"]] + [f"hal{STOP}"]
HIDDEN = [f"{branch}{i}" for branch in ("cond", "null") for i in range(128)]
BATCH = S["batch"]


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pixel_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


@torch.inference_mode()
def prefix(net, d, seeds):
    from src.config import NULL_CLASS
    from src.proposal_sampling import advance
    rng = streams(seeds, d.device)
    x = draw(rng, d.device)
    y = torch.as_tensor(seeds % 10, device=d.device)
    null = torch.full_like(y, NULL_CLASS)
    rms, window = [], []
    for s in range(1, STOP + 1):
        t = d.T - s
        tt = torch.full_like(y, t)
        if s == STOP:
            cond, hc = net(x, tt, y, return_features=True)
            uncond, hu = net(x, tt, null, return_features=True)
        else:
            cond, uncond = net(x, tt, y), net(x, tt, null)
        diff = cond - uncond
        if s in F["rms"]:
            rms.append(diff.square().flatten(1).mean(1).sqrt())
        eps = uncond + S["cfg"] * diff
        if s > STOP - F["window"]:
            window.append(d.x0_from_eps(x, t, eps))
        x = advance(d, x, t, eps, draw(rng, d.device))
    hal = torch.stack(window).var(0, unbiased=False).flatten(1).mean(1)
    features = torch.cat([torch.stack([*rms, hal], dim=1), hc, hu], dim=1)
    if (features.shape != (len(seeds), len(SIGNALS + HIDDEN)) or not torch.isfinite(features).all()
            or (features[:, :len(SIGNALS)] <= 0).any()):
        raise ValueError("Invalid feature table.")
    return dict(seeds=seeds, states=x.cpu().numpy(), features=features.cpu().numpy(),
                rng=np.stack([g.get_state().cpu().numpy() for g in rng]))


@torch.inference_mode()
def suffix(net, d, part):
    x = torch.as_tensor(part["states"], device=d.device)
    y = torch.as_tensor(part["seeds"] % 10, device=d.device)
    rng = [torch.Generator(device=d.device).set_state(torch.from_numpy(v)) for v in part["rng"]]
    for t in reversed(range(d.T - STOP)):
        x = step(net, d, x, y, t, rng)
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite RGB output.")
    return ((x.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()


def check_validation(seeds, pixels, features):
    visual = PRIOR / "validation_visual.csv"
    scores = PRIOR / "validation_scores.csv"
    if (sha(visual) != read(PRIOR / "validation_ballot.json")["visual_sha256"]
            or sha(scores) != read(PRIOR / "validation_both.json")["scores_sha256"]):
        raise ValueError("Prior validation inputs changed.")
    old = [r for r in rows(visual) if r["arm"] == "trained"]
    expected = [r for r in rows(scores) if r["arm"] == "trained"]
    if [(int(r["seed"]), r["pixel_sha256"]) for r in old] != list(zip(seeds, map(pixel_hash, pixels))):
        raise ValueError("Validation image replay failed.")
    np.testing.assert_array_equal([float(r["rms201"]) for r in expected], features[:, SIGNALS.index("rms201")])


def sample(phase, action):
    if (phase == "confirmation") == (action == "both"):
        raise ValueError("Split confirmation into prefix and suffix, otherwise use both.")
    check_source()
    utils = pinned()
    from results.cifar10_pilot.run_pilot import sample as plain
    folder = LOCAL / phase
    path = OUT / f"{phase}_{action}.json"
    table = OUT / f"{phase}_features.csv"
    archive = folder / "prefix.npz"
    if path.exists() or (action != "suffix" and folder.exists()):
        raise FileExistsError(folder)
    if phase != "smoke":
        trial = read(OUT / "smoke_both.json")
        if (not trial["exact_replay"] or trial["script_sha256"] != sha(Path(__file__))
                or trial["protocol_sha256"] != sha(PLAN)):
            raise ValueError("Missing sampler smoke test.")
    if phase == "confirmation":
        from scripts.cifar_probe_rank import verify_lock
        verify_lock(choices=action == "suffix")
    start_seed, count = Q[phase]
    seeds = start_seed + np.arange(count)
    if count % BATCH:
        raise ValueError("Incomplete batch.")
    folder.mkdir(parents=True, exist_ok=True)
    with utils.gpu_lock(f"CIFAR-10 probe {phase} {action}"):
        start = time.perf_counter()
        log = log_start(f"python -u -m scripts.cifar_probe_sample {phase} {action}", __file__)
        log.update(seed_start=start_seed, count=count, stop=STOP, outputs={})
        net, d, _ = model_for("trained")
        if phase == "confirmation":
            log["selected_sha256"] = sha(OUT / "selected.json")
        if action != "suffix" and phase != "paired":
            chunks = [prefix(net, d, seeds[i:i+BATCH]) for i in range(0, count, BATCH)]
            data = {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
            np.savez_compressed(archive, **data)
            with table.open("x", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["seed", *SIGNALS, *HIDDEN])
                for seed, v in zip(seeds, data["features"]):
                    writer.writerow([int(seed), *(format(z, ".9g") for z in v)])
            log.update(features_sha256=sha(table), archive_sha256=sha(archive))
            print("Collected", len(seeds), "prefixes", flush=True)
        elif action == "suffix":
            prior = read(OUT / "confirmation_prefix.json")
            if (prior["archive_sha256"] != sha(archive) or prior["features_sha256"] != sha(table)
                    or prior["selected_sha256"] != log["selected_sha256"]
                    or prior["script_sha256"] != log["script_sha256"]):
                raise ValueError("Confirmation inputs changed after selection.")
            log.update(choices_sha256=sha(OUT / "choices.csv"), prefix_sha256=sha(OUT / "confirmation_prefix.json"))
            with np.load(archive) as record:
                data = dict(record)
            np.testing.assert_array_equal(data["seeds"], seeds)
        if action != "prefix":
            models = {"baseline": net}
            if phase == "paired":
                run = read(OUT / "flip_full.json")
                if (run["updates"] != Q["continuation"]["updates"] or not run["restored"]
                        or run["protocol_sha256"] != sha(PLAN)):
                    raise ValueError("Unknown continuation.")
                cfg, flip, _ = restore(OUT / "flip_full.pt", run["checkpoint_sha256"])
                if run["config"] != read(PRIOR / "train_full.json")["config"]:
                    raise ValueError("Sampler mismatch.")
                models["flip"] = flip.cuda().eval()
                log["flip_sha256"] = run["checkpoint_sha256"]
            for arm, model in models.items():
                outputs = []
                for i in range(0, count, BATCH):
                    ids = seeds[i:i+BATCH]
                    if phase == "paired":
                        images = plain(model, d, ids, S["cfg"], class_ids=ids % 10)
                    else:
                        images = suffix(model, d, {k: v[i:i+BATCH] for k, v in data.items()})
                    if phase == "smoke":
                        hal = {STOP: None}
                        reference = plain(model, d, ids, S["cfg"], class_ids=ids % 10, hal_records=hal)
                        np.testing.assert_array_equal(reference, images)
                        np.testing.assert_array_equal(hal[STOP].cpu().numpy(), data["features"][:, len(SIGNALS)-1])
                        log["exact_replay"] = True
                    outputs.append(images)
                rgb = np.concatenate(outputs)
                pixels = np.rint(rgb * 255).astype(np.uint8)
                if phase == "validation":
                    check_validation(seeds, pixels, data["features"])
                    log["exact_validation_pixels_and_rms"] = len(seeds)
                dest = folder / f"{arm}.npz"
                np.savez_compressed(dest, seeds=seeds, rgb=rgb, pixels=pixels)
                log["outputs"][arm] = sha(dest)
                print(arm, len(rgb), "images complete", flush=True)
        finish(log, start, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["smoke", "fit", "validation", "paired", "confirmation"])
    parser.add_argument("action", choices=["prefix", "suffix", "both"])
    args = parser.parse_args()
    sample(args.phase, args.action)
