"""Prospective matched-cost MNIST retention. Freeze choices before sampling the final suffixes."""
import argparse
from collections import deque
import csv
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import torch

from scripts.mnist_matched_metrics import pair_indices
from scripts.mnist_preview_check import Q
from scripts.mnist_robustness import DC, P, SEEDS, networks, read, require_run, save, sha, verify_inputs
from scripts.mnist_robustness_sample import record
from src.config import NULL_CLASS, RESULTS_DIR
from src.diffusion import Diffusion
from src.diffusion_classifier import class_errors, competition
from src.signals import condition_strength, hal_variance
from src.utils import gpu_lock

OUT = RESULTS_DIR / "mnist_equal_budget"
PLAN = OUT / "protocol.json"
B = read(PLAN)
POLICIES = tuple(B["policies"])
STOP = max(s for s, _ in B["policies"].values())


def validate_plan():
    verify_inputs()
    assert B["timesteps"] == DC.timesteps and B["model_seeds"] == SEEDS
    assert B["batch"] == P["sampling_batch"]
    levels = Q["repeats"] * len(Q["noise_steps"])
    for name, extra in dict(hal=0, rms=1, target=levels, margin=10 * levels).items():
        step, k = B["policies"][name]
        if k != extra or B["timesteps"] + step + 2 * k != B["nfe_budget"]:
            raise ValueError("Unequal policy budgets.")
    seen = set()
    for start, n in [P["fit"], P["evaluation"], B["smoke"], B["validation"], B["confirmation"]]:
        if start < 830000 or n % B["batch"] or seen.intersection(range(start, start + n)):
            raise ValueError("Mismatched or repeated generation seeds.")
        seen.update(range(start, start + n))


def now():
    return datetime.now().isoformat(timespec="seconds")


def write(name, rows):
    with (OUT / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select(data):
    """Apply each policy separately, using only its own scalar score and label-free tie break."""
    seeds, y = data["seeds"], data["digits"]
    a, b = pair_indices(seeds, y)
    tie = np.random.default_rng(B["tie_seed"]).integers(2, size=len(a))
    choices = {"random": np.random.default_rng(B["random_seed"]).integers(2, size=len(a))}
    for key in POLICIES:
        x = data[key]
        if not np.isfinite(x).all():
            raise ValueError(f"Invalid {key} score.")
        choices[key] = np.where(x[a] == x[b], tie, (x[b] < x[a]).astype(int))
    return a, b, choices


def decisions(data, seed):
    a, b, choices = select(data)
    for i, (left, right) in enumerate(zip(a, b)):
        row = dict(model=seed, digit=data["digits"][left], seed_a=data["seeds"][left], seed_b=data["seeds"][right])
        for key in POLICIES:
            row[key + "_a"], row[key + "_b"] = data[key][left], data[key][right]
        for key, values in choices.items():
            row[key + "_pick"] = values[i]
        yield row


def noise(streams, dev):
    return torch.stack([torch.randn((1, 28, 28), generator=g, device=dev) for g in streams])


def advance(d, x, t, eps, streams):
    mean = (x - d.betas[t] / d.sqrt_1m_abar[t] * eps) / d.alphas[t].sqrt()
    return mean + d.betas[t].sqrt() * noise(streams, d.device) if t else mean


def target_error(model, d, pixels, seeds, y):
    """Four target-label queries only, with exactly the rival protocol's shared corruptions."""
    clean = torch.as_tensor(pixels[:, None], device=d.device).float() / 127.5 - 1
    rngs = [np.random.default_rng([Q["noise_seed"], int(s)]) for s in seeds]
    total = torch.zeros(len(y), device=d.device)
    for step in Q["noise_steps"]:
        tt = torch.full_like(y, step)
        for _ in range(Q["repeats"]):
            draw = np.stack([r.standard_normal((1, 28, 28), dtype=np.float32) for r in rngs])
            z = torch.as_tensor(draw, device=d.device)
            residual = model(d.q_sample(clean, tt, z), tt, y) - z
            total += residual.square().mean((1, 2, 3))
    return (total / (len(Q["noise_steps"]) * Q["repeats"])).cpu().numpy()


@torch.inference_mode()
def prefix(model, d, seeds, digits, smoke=False):
    streams = [torch.Generator(device=d.device).manual_seed(int(s)) for s in seeds]
    x = noise(streams, d.device)
    y = torch.as_tensor(digits, dtype=torch.long, device=d.device)
    window = deque(maxlen=P["hal_window"])
    data = dict(seeds=seeds, digits=digits)
    steps = {name: rule[0] for name, rule in B["policies"].items()}
    for step in range(1, STOP + 1):
        t = d.T - step
        tt = torch.full_like(y, t)
        eps = model(x, tt, y)
        window.append(d.x0_from_eps(x, t, eps))
        if step in (steps["margin"], steps["target"]):
            pixels = ((window[-1][:, 0].clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
            if step == steps["margin"]:
                errors = class_errors(model, d, pixels, seeds, Q["noise_steps"], Q["repeats"],
                                      Q["batch"], Q["noise_seed"])
                data["margin"] = competition(errors, digits)[1]
            if step == steps["target"]:
                data["target"] = target_error(model, d, pixels, seeds, y)
                if smoke:
                    # Match the CUDA forward batch shape for the numeric parity test.
                    reference = class_errors(model, d, pixels, seeds, Q["noise_steps"], Q["repeats"],
                                             len(y) // Q["candidates"], Q["noise_seed"])
                    np.testing.assert_allclose(data["target"], reference[np.arange(len(y)), digits],
                                               rtol=1e-4, atol=1e-6)
        if step == steps["rms"]:
            data["rms"] = condition_strength(eps, model(x, tt, torch.full_like(y, NULL_CLASS))).cpu().numpy()
        if step == steps["hal"]:
            data["hal"] = hal_variance(list(window)).cpu().numpy()
        x = advance(d, x, t, eps, streams)
    data.update(state=x.cpu().numpy(), rng=np.stack([g.get_state().cpu().numpy() for g in streams]))
    return data


@torch.inference_mode()
def suffix(models, d, part):
    model, lenet, resnet = models
    x = torch.as_tensor(part["state"], device=d.device)
    streams = [torch.Generator(device=d.device).set_state(torch.from_numpy(state)) for state in part["rng"]]
    y = torch.as_tensor(part["digits"], device=d.device, dtype=torch.long)
    for t in reversed(range(d.T - STOP)):
        eps = model(x, torch.full_like(y, t), y)
        x = advance(d, x, t, eps, streams)
    images = x.clamp(-1, 1)
    return dict(images=images[:, 0].cpu().numpy(), lenet=lenet(images).argmax(1).cpu().numpy(),
                resnet=resnet(images).argmax(1).cpu().numpy(), seeds=part["seeds"], digits=part["digits"])


def combine(parts):
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def file_name(split, seed, stage):
    return OUT / f"{split}_{seed}_{stage}.npz"


def freeze(split, models, d, info):
    first, count = B[split]
    choices = []
    for seed, networks_ in models.items():
        start = time.perf_counter()
        blocks = []
        for offset in range(0, count, B["batch"]):
            ids = np.arange(offset, offset + B["batch"])
            blocks.append(prefix(networks_[0], d, first + ids, ids % 10, smoke=split == "smoke"))
        data = combine(blocks)
        choices.extend(decisions(data, seed))
        path = file_name(split, seed, "prefix")
        np.savez_compressed(path, **data)
        info[f"prefix_{seed}_sha256"] = sha(path)
        print(f"{split} {seed} froze {count} prefixes in {time.perf_counter()-start:.2f}s", flush=True)
    write(split + "_choices", choices)
    info.update(choices_sha256=sha(OUT / f"{split}_choices.csv"), choices_saved_at=now())
    save(OUT / f"{split}_freeze.json", info)


def complete(split, models, d, info):
    frozen = read(OUT / f"{split}_freeze.json")
    for key in ("protocol_sha256", "script_sha256", "model_hashes", "selected_sha256"):
        if info[key] != frozen[key]:
            raise ValueError(f"Changed {key} since policy decisions.")
    if sha(OUT / f"{split}_choices.csv") != frozen["choices_sha256"]:
        raise ValueError("Choices changed after freezing.")
    rows = []
    info.update(choices_sha256=frozen["choices_sha256"], suffix_started_at=now())
    for seed, networks_ in models.items():
        start = time.perf_counter()
        path = file_name(split, seed, "prefix")
        if sha(path) != frozen[f"prefix_{seed}_sha256"]:
            raise ValueError("Saved prefix or RNG changed.")
        with np.load(path) as f:
            data = dict(f)
        outputs = []
        for offset in range(0, len(data["seeds"]), B["batch"]):
            part = {k: v[offset:offset + B["batch"]] for k, v in data.items()}
            outputs.append(suffix(networks_, d, part))
        final = combine(outputs)
        if split == "smoke":
            plain = record(networks_, d, data["seeds"], data["digits"], measure=False)
            np.testing.assert_array_equal(plain, final["images"])
            info["uninterrupted_equal"] = True
            info["target_only_matches_reference"] = True
        dest = file_name(split, seed, "final")
        np.savez_compressed(dest, **final)
        info[f"final_{seed}_sha256"] = sha(dest)
        rows.extend(dict(model=seed, seed=s, digit=y, lenet=l, resnet=r)
                    for s, y, l, r in zip(final["seeds"], final["digits"], final["lenet"], final["resnet"]))
        print(f"{split} {seed} completed {len(final['seeds'])} suffixes in {time.perf_counter()-start:.2f}s", flush=True)
    write(split + "_outcomes", rows)
    info["outcomes_sha256"] = sha(OUT / f"{split}_outcomes.csv")


def gate():
    if (OUT / "confirmation_freeze.json").exists() or (OUT / "selected.json").exists():
        raise FileExistsError("The validation choice must be unique and precede confirmation.")
    labels = {(r["model"], r["seed"]): r["lenet"] for r in read_rows("validation_outcomes")}
    choices = read_rows("validation_choices")
    wrong = {key: sum(labels[r["model"], r["seed_b" if int(r[key + "_pick"]) else "seed_a"]] != r["digit"]
                      for r in choices) for key in POLICIES}
    chosen = min(POLICIES, key=wrong.get)
    lock = dict(frozen_at=now(), selected=chosen, validation_pairs=len(choices), wrong=wrong,
                protocol_sha256=sha(PLAN), validation_sha256=sha(OUT / "validation.json"))
    save(OUT / "selected.json", lock)
    print(lock, flush=True)


def run(action):
    validate_plan()
    split = "confirmation" if action in ("prefix", "complete") else action
    if (OUT / f"{action}.json").exists() or (OUT / f"{split}_outcomes.csv").exists():
        raise FileExistsError(action)
    if action != "complete" and (OUT / f"{split}_freeze.json").exists():
        raise FileExistsError("A decision record already exists.")
    if action != "smoke":
        smoke = read(OUT / "smoke.json")
        if (smoke["protocol_sha256"] != sha(PLAN) or smoke["script_sha256"] != sha(Path(__file__))
                or not smoke["uninterrupted_equal"]):
            raise ValueError("Recheck smoke.")
    if split == "confirmation":
        decision = read(OUT / "selected.json")
        if decision["protocol_sha256"] != sha(PLAN) or sha(OUT / "validation.json") != decision["validation_sha256"]:
            raise ValueError("Validation lock mismatch.")
    with gpu_lock("MNIST budget " + action):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required.")
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        seeds = SEEDS[:1] if split == "smoke" else SEEDS
        d = Diffusion(DC, torch.device("cuda"))
        models = {seed: networks(seed) for seed in seeds}
        info = dict(command=f"python -u -m scripts.mnist_budget {action}", started=now(),
                    protocol_sha256=sha(PLAN), script_sha256=sha(Path(__file__)),
                    model_hashes={str(seed): require_run(f"seed{seed}_evaluation")["ddpm_sha256"] for seed in seeds},
                    selected_sha256=sha(OUT / "selected.json") if split == "confirmation" else None,
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0))
        if action != "complete":
            freeze(split, models, d, info)
        if action != "prefix":
            complete(split, models, d, info)
        info.update(finished=now(), elapsed_seconds=time.perf_counter() - start,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
        save(OUT / f"{action}.json", info)
    if action == "validation":
        gate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "validation", "prefix", "complete"))
    run(parser.parse_args().action)
