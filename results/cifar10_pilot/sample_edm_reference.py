"""Sample the pinned NVIDIA CIFAR-10 DDPM++ VP checkpoint for a blind quality comparison."""

import argparse
import ast
import hashlib
import pickle
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from results.cifar10_pilot.blind_hal import encode_review_packet, read_json, write_json
from src.utils import gpu_lock, run_info


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "results/cifar10_pilot"


def upstream_sampler(upstream, revision):
    actual = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise ValueError("The official EDM source revision differs from the comparison protocol.")
    overlay = ROOT / ".cache/edm-offline/dnnlib"
    overlay.mkdir(parents=True, exist_ok=True)
    (overlay / "__init__.py").write_bytes((upstream / "dnnlib/__init__.py").read_bytes())
    util = (upstream / "dnnlib/util.py").read_text(encoding="utf-8")
    # This runner opens only an already downloaded local file. HTTP dependencies are optional here.
    util = util.replace("import requests\n", "try:\n    import requests\nexcept ModuleNotFoundError:\n    requests = None\n", 1)
    (overlay / "util.py").write_text(util, encoding="utf-8")
    sys.path[:0] = [str(overlay.parent), str(upstream)]

    source = upstream / "generate.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    names = {"edm_sampler", "StackedRandomGenerator"}
    definitions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in definitions} != names:
        raise ValueError("The official sampler definitions were not found.")
    # Load the original sampler and RNG without importing the upstream command-line dependencies.
    scope = {"torch": torch, "np": np}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), scope)
    return scope["edm_sampler"], scope["StackedRandomGenerator"]


def load_denoiser(filename, checksum, label_dim, device):
    checkpoint = ROOT / "checkpoints/edm_reference" / filename
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"The checkpoint does not match the recorded SHA-256: {filename}.")
    with checkpoint.open("rb") as stream:
        model = pickle.load(stream)["ema"].to(device).eval()
    if (model.img_resolution, model.img_channels, model.label_dim) != (32, 3, label_dim):
        raise ValueError(f"Unexpected network dimensions or conditioning: {filename}.")
    return model


class GuidedDenoiser:
    """Combine separate conditional and unconditional VP denoisers at the same noise level."""

    def __init__(self, conditional, unconditional, scale, sigma_range=None):
        if (conditional.sigma_min, conditional.sigma_max) != (unconditional.sigma_min, unconditional.sigma_max):
            raise ValueError("The two CFG networks must accept the same noise range.")
        self.conditional = conditional
        self.unconditional = unconditional
        self.scale = scale
        self.sigma_range = sigma_range
        self.guide_calls = 0
        self.sigma_min = conditional.sigma_min
        self.sigma_max = conditional.sigma_max
        self.round_sigma = conditional.round_sigma

    def __call__(self, x, sigma, labels):
        cond = self.conditional(x, sigma, labels)
        if self.sigma_range is not None and not self.sigma_range[0] < float(sigma) <= self.sigma_range[1]:
            return cond
        self.guide_calls += 1
        return cond + (self.scale - 1) * (cond - self.unconditional(x, sigma))


class HalRecorder:
    """Observe the first denoiser evaluation of each stochastic EDM step."""

    def __init__(self, model, steps, window):
        self.model = model
        self.sigma_min = model.sigma_min
        self.sigma_max = model.sigma_max
        self.round_sigma = model.round_sigma
        self.window = deque(maxlen=window)
        self.scores = dict.fromkeys(steps)
        self.evaluations = 0

    def __call__(self, x, sigma, labels):
        predicted_clean = self.model(x, sigma, labels)
        # The upstream Heun sampler makes two calls per step, except the last step.
        if self.evaluations % 2 == 0:
            self.window.append(predicted_clean)
            step = self.evaluations // 2 + 1
            if step in self.scores:
                variance = torch.stack(tuple(self.window)).var(dim=0, unbiased=False)
                self.scores[step] = variance.flatten(1).mean(1)
        self.evaluations += 1
        return predicted_clean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "validation", "review", "control"))
    parser.add_argument("--protocol", default="quality_protocol_edm.json")
    parser.add_argument("--variant", help="Name of an EDM variant for smoke or validation")
    args = parser.parse_args()
    settings = read_json(PILOT / args.protocol)
    work = PILOT / settings["work_dir"]
    smoke = args.phase == "smoke"
    holdout = args.phase in {"review", "control"}
    baseline = settings["variants"][0]["name"]
    name = args.variant or "edm_cond_vp"
    if holdout:
        if args.variant:
            parser.error("Holdout variants are fixed by validation and the protocol.")
        summary = read_json(work / "validation_summary.json")
        if not summary.get("quality_gate", {"passed": summary["chosen_variant"] != baseline})["passed"]:
            raise ValueError("A candidate must pass the frozen validation rule before sampling the holdout.")
        name = baseline if args.phase == "control" else summary["chosen_variant"]
    variants = {item["name"]: item for item in settings["variants"]
                if item["name"] == "edm_cond_vp" or "edm_sampler" in item}
    if name not in variants:
        parser.error(f"The selected arm is not an EDM variant: {name}")
    variant = variants[name]
    sampler_settings = {**settings["edm_sampler"], **variant.get("edm_sampler", {})}
    guidance_scale = variant.get("guidance_scale", 1.0)
    sigma_range = variant.get("guidance_sigma_range")
    if sampler_settings["S_churn"] <= 0 or not np.isfinite(guidance_scale) or guidance_scale < 1:
        raise ValueError("Expected a stochastic sampler and a finite guidance scale of at least one.")
    if sigma_range is not None and (len(sigma_range) != 2 or not np.isfinite(sigma_range).all()
                                    or not 0 <= sigma_range[0] < sigma_range[1] or guidance_scale <= 1):
        raise ValueError("Expected an increasing guidance noise interval with an active guidance scale.")
    smoke_path = f"smoke/{name}" if args.variant else "edm_smoke"
    out = work / (smoke_path if smoke else args.phase if holdout else f"validation/{name}")
    if out.exists():
        raise FileExistsError(f"A packet already exists at {out}.")
    sample, random_streams = upstream_sampler(ROOT / ".cache/edm-upstream", settings["checkpoint_source_commit"])
    classes = settings["classes"]
    class_cycle = [classes.index(name) for name in settings["requested_classes"]]
    per_class = (settings.get("smoke_samples_per_class", 1) if smoke
                 else settings["review_samples_per_class" if holdout else "validation_samples_per_class"])
    conditions = class_cycle * per_class
    seed_start = settings["smoke_seed_start" if smoke else "review_seed_start" if holdout else "validation_seed_start"]
    seeds = list(range(seed_start, seed_start + len(conditions)))
    order_seed = (settings["review_packet_order_seed"] + (args.phase == "control") if holdout
                  else settings["review_order_seed"] + 1)
    batch_size = settings["sampling_batch_size"]
    hal_steps = settings.get("hal_steps", [])
    hal_window = settings.get("hal_window", 10)
    if hal_steps and (sorted(set(hal_steps)) != hal_steps or hal_window < 2
                      or hal_steps[0] < hal_window or hal_steps[-1] > sampler_settings["num_steps"]):
        raise ValueError("Hal requires ordered unique checkpoints with a full denoising window.")
    device = torch.device("cuda")
    checkpoint_file = "edm-cifar10-32x32-cond-vp.pkl"
    guide_record = {}
    with gpu_lock("NVIDIA EDM CIFAR-10 blind quality reference"), torch.inference_mode():
        if not torch.cuda.is_available():
            raise RuntimeError("The reference image comparison requires CUDA.")
        started = time.perf_counter()
        info = run_info()
        info["cuda_free_start_mib"] = torch.cuda.mem_get_info()[0] // 2**20
        model = load_denoiser(checkpoint_file, settings["checkpoint_sha256"], len(classes), device)
        if guidance_scale > 1:
            guide_record = settings["unconditional_checkpoint"]
            guide = load_denoiser(guide_record["filename"], guide_record["sha256"], 0, device)
            model = GuidedDenoiser(model, guide, guidance_scale, sigma_range)
        batches = []
        hal_batches = []
        for start in range(0, len(seeds), batch_size):
            batch_seeds = seeds[start:start + batch_size]
            batch_classes = conditions[start:start + len(batch_seeds)]
            streams = random_streams(device, batch_seeds)
            latents = streams.randn((len(batch_seeds), 3, 32, 32), device=device)
            one_hot = torch.eye(len(classes), device=device)[batch_classes]
            observed = HalRecorder(model, hal_steps, hal_window) if hal_steps else model
            draw = sample(observed, latents, one_hot, randn_like=streams.randn_like, **sampler_settings)
            if not torch.isfinite(draw).all():
                raise RuntimeError("The reference sampler produced non-finite RGB images.")
            if hal_steps:
                scores = torch.stack(tuple(observed.scores.values()), dim=1)
                if observed.evaluations != 2 * sampler_settings["num_steps"] - 1 or not torch.isfinite(scores).all():
                    raise RuntimeError("The Hal observations do not match the stochastic EDM sampling schedule.")
                hal_batches.append(scores.cpu().numpy())
                if smoke:
                    repeat = random_streams(device, batch_seeds)
                    repeat_latents = repeat.randn(latents.shape, device=device)
                    plain = sample(model, repeat_latents, one_hot, randn_like=repeat.randn_like, **sampler_settings)
                    if not torch.equal(((draw.clamp(-1, 1) + 1) * 127.5).round(),
                                       ((plain.clamp(-1, 1) + 1) * 127.5).round()):
                        raise RuntimeError("Recording Hal changed the smoke packet pixels.")
            batches.append(((draw.clamp(-1, 1) + 1) / 2).float().permute(0, 2, 3, 1).cpu().numpy())
            print(f"{name}: sampled {start + len(batch_seeds)}/{len(seeds)} RGB images.", flush=True)
        torch.cuda.synchronize()
        info["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        info["cuda_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 2)
        info["cuda_free_end_mib"] = torch.cuda.mem_get_info()[0] // 2**20

    rgb = np.concatenate(batches)
    if rgb.shape != (len(seeds), 32, 32, 3):
        raise ValueError("The reference images do not match the expected packet dimensions.")
    template = (PILOT / "blind_review_template.html").read_text(encoding="utf-8")
    key, html = encode_review_packet(template, rgb, classes, conditions, seeds, order_seed)
    info.update(packet_id=key["packet_id"], sample_count=len(seeds), sample_seeds=seeds,
                samples_per_requested_class=per_class, checkpoint_sha256=settings["checkpoint_sha256"],
                checkpoint=f"checkpoints/edm_reference/{checkpoint_file}", source_commit=settings["checkpoint_source_commit"],
                checkpoint_url=settings["checkpoint_url"],
                protocol={"name": name, "sampler": sampler_settings, "guidance_scale": guidance_scale},
                protocol_file=args.protocol, phase=args.phase, elapsed_seconds=round(time.perf_counter() - started, 2))
    if guide_record:
        info["unconditional_checkpoint"] = guide_record
        info["guidance_calls"] = model.guide_calls
    if sigma_range is not None:
        info["protocol"]["guidance_sigma_range"] = sigma_range
    if hal_steps:
        info.update(hal_steps=hal_steps, hal_window=hal_window, hal_smoke_pixels_equal=True if smoke else None)
    out.mkdir(parents=True)
    if hal_steps:
        np.savez_compressed(out / "hal_scores.npz", seeds=seeds, steps=hal_steps, hal=np.concatenate(hal_batches))
    write_json(out / "private_key.json", key)
    write_json(out / "run.json", info)
    (out / "review.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
