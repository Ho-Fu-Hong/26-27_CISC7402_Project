"""Paired airplane sampling with frozen settings and disjoint confirmation seeds."""
import argparse
import hashlib
import time

import numpy as np
import torch

from scripts.airplane_train import (CFG, LOCAL, OUT, PLAN, checkpoint, finish, log_start,
                                    pinned, read, require_smoke, restore, sha)
from scripts.cifar_rms_sample import write

REF = tuple(CFG["reference"])
ARMS = [(n, s) for n in [0, *CFG["training"]["updates"]] for s in CFG["guidance"]]


def name(arm):
    n, s = arm
    return f"{45+n//1000}k_{s:g}"


def chosen():
    record = read(OUT / "locked.json")
    if record["protocol_sha256"] != sha(PLAN) or record["labels_sha256"] != sha(OUT / "validation_ai.txt"):
        raise ValueError("Validation lock mismatch")
    arm = tuple(record["arm"])
    if arm not in ARMS or arm[0] == 0:
        raise ValueError("Invalid validation choice")
    return arm


def layout(phase):
    """Return an ordered mapping of (updates, scale) to lists of (seed, class)."""
    plan = CFG[phase]
    air = [(plan["start"] + i, 0) for i in range(plan["count"])]
    if phase == "smoke":
        return {REF: [(s, i) for i, (s, _) in enumerate(air)]}
    others = [(plan["other_start"] + i, 1 + i % 9) for i in range(9 * plan["per_other"])]
    if phase == "validation":
        return {arm: air + others if arm == REF else air for arm in ARMS}
    arm = chosen()
    result = {REF: air + others, arm: air + others}
    if arm[1] != REF[1]:
        result[(0, arm[1])] = air
    return result


def digest(pixels):
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def manifest(phase, images):
    rows = []
    for arm, pairs in layout(phase).items():
        for seed, target in pairs:
            rows.append(dict(arm=name(arm), seed=seed, target=target))
    if images.shape != (len(rows), 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Unexpected image array")
    for row, pixels in zip(rows, images):
        row["pixel_sha256"] = digest(pixels)
    return rows


def checked(phase):
    log = read(OUT / f"{phase}_generation.json")
    path = LOCAL / f"{phase}.npz"
    if (log["protocol_sha256"] != sha(PLAN) or sha(path) != log["archive_sha256"]
            or log["manifest_sha256"] != sha(OUT / f"{phase}_manifest.csv")):
        raise ValueError("Unverified packet")
    with np.load(path, allow_pickle=False) as f:
        pixels = f["pixels"]
        np.testing.assert_array_equal(pixels, np.rint(f["rgb"] * 255).astype(np.uint8))
    return pixels


def generate(phase):
    utils = pinned()
    from src.diffusion import Diffusion
    from results.cifar10_pilot.run_pilot import sample
    LOCAL.mkdir(exist_ok=True)
    archive = LOCAL / f"{phase}.npz"
    table = OUT / f"{phase}_manifest.csv"
    log = OUT / f"{phase}_generation.json"
    if any(p.exists() for p in (archive, table, log)):
        raise FileExistsError(log)
    jobs = layout(phase)
    with utils.gpu_lock("Airplane matched sampling " + phase):
        start = time.perf_counter()
        info = log_start("airplane_sample", phase)
        if phase != "smoke":
            require_smoke(info, OUT / "smoke_generation.json")
        if phase == "confirmation":
            info["lock_sha256"] = sha(OUT / "locked.json")
        info.update(weights={}, plan=CFG[phase], batch=CFG["batch"])
        outputs = []
        models = {}
        for (n, scale), pairs in jobs.items():
            if n not in models:
                path, checksum = checkpoint(n)
                cfg, net, _ = restore(path, checksum)
                models[n] = net.cuda().eval(), Diffusion(cfg, torch.device("cuda"))
                info["weights"][str(n)] = checksum
            model, diffusion = models[n]
            if diffusion.T != CFG["timesteps"]:
                raise ValueError("Sampler schedule mismatch")
            for pos in range(0, len(pairs), CFG["batch"]):
                seeds, labels = zip(*pairs[pos:pos + CFG["batch"]])
                images = sample(model, diffusion, seeds, scale, class_ids=labels)
                outputs.append(images)
                if phase == "smoke":
                    from scripts.cifar_rms_sample import prefix, suffix, S
                    if scale != S["cfg"]:
                        raise ValueError("Reference scale changed")
                    replay = suffix(model, diffusion, prefix(model, diffusion, seeds, labels))
                    np.testing.assert_array_equal(images, replay)
                    info["matched_main_sampler"] = True
            print("Generated", len(pairs), "for", name((n, scale)), flush=True)
        rgb = np.concatenate(outputs)
        pixels = np.rint(rgb * 255).astype(np.uint8)
        rows = manifest(phase, pixels)
        np.savez_compressed(archive, rgb=rgb, pixels=pixels)
        write(table, rows)
        info.update(count=len(rows), archive_sha256=sha(archive), manifest_sha256=sha(table))
        finish(info, start, log)
    checked(phase)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["smoke", "validation", "confirmation"])
    generate(parser.parse_args().phase)
