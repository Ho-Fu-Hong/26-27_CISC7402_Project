"""Sample the pinned NVIDIA CIFAR-10 DDPM++ VP checkpoint for a blind quality comparison."""

import argparse
import ast
import hashlib
import pickle
import subprocess
import sys
import time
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "validation", "review"))
    parser.add_argument("--protocol", default="quality_protocol_edm.json")
    args = parser.parse_args()
    settings = read_json(PILOT / args.protocol)
    work = PILOT / settings["work_dir"]
    smoke = args.phase == "smoke"
    review = args.phase == "review"
    if review and read_json(work / "validation_summary.json")["chosen_variant"] != "edm_cond_vp":
        raise ValueError("The EDM arm must pass the frozen validation rule before sampling the holdout.")
    out = work / ("edm_smoke" if smoke else "review" if review else "validation/edm_cond_vp")
    if out.exists():
        raise FileExistsError(f"A packet already exists at {out}.")
    checkpoint = ROOT / "checkpoints/edm_reference/edm-cifar10-32x32-cond-vp.pkl"
    sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if sha256 != settings["checkpoint_sha256"]:
        raise ValueError("The official checkpoint does not match the recorded SHA-256.")
    sample, random_streams = upstream_sampler(ROOT / ".cache/edm-upstream", settings["checkpoint_source_commit"])
    classes = settings["classes"]
    class_cycle = [classes.index(name) for name in settings["requested_classes"]]
    per_class = (settings.get("smoke_samples_per_class", 1) if smoke
                 else settings["review_samples_per_class" if review else "validation_samples_per_class"])
    conditions = class_cycle * per_class
    seed_start = settings["smoke_seed_start" if smoke else "review_seed_start" if review else "validation_seed_start"]
    seeds = list(range(seed_start, seed_start + len(conditions)))
    order_seed = settings["review_packet_order_seed"] if review else settings["review_order_seed"] + 1
    batch_size = settings["sampling_batch_size"]
    if not torch.cuda.is_available():
        raise RuntimeError("The reference image comparison requires CUDA.")

    device = torch.device("cuda")
    with gpu_lock("NVIDIA EDM CIFAR-10 blind quality reference"), torch.inference_mode():
        started = time.perf_counter()
        info = run_info()
        with checkpoint.open("rb") as stream:
            model = pickle.load(stream)["ema"].to(device).eval()
        if (model.img_resolution, model.img_channels, model.label_dim) != (32, 3, len(classes)):
            raise ValueError("Expected the class-conditional 32 × 32 RGB network.")
        batches = []
        for start in range(0, len(seeds), batch_size):
            batch_seeds = seeds[start:start + batch_size]
            batch_classes = conditions[start:start + len(batch_seeds)]
            streams = random_streams(device, batch_seeds)
            latents = streams.randn((len(batch_seeds), 3, 32, 32), device=device)
            one_hot = torch.eye(len(classes), device=device)[batch_classes]
            draw = sample(model, latents, one_hot, randn_like=streams.randn_like, **settings["edm_sampler"])
            if not torch.isfinite(draw).all():
                raise RuntimeError("The reference sampler produced non-finite RGB images.")
            batches.append(((draw.clamp(-1, 1) + 1) / 2).float().permute(0, 2, 3, 1).cpu().numpy())
            print(f"Sampled {start + len(batch_seeds)}/{len(seeds)} reference RGB images.", flush=True)
        torch.cuda.synchronize()

    rgb = np.concatenate(batches)
    if rgb.shape != (len(seeds), 32, 32, 3):
        raise ValueError("The reference images do not match the expected packet dimensions.")
    template = (PILOT / "blind_review_template.html").read_text(encoding="utf-8")
    key, html = encode_review_packet(template, rgb, classes, conditions, seeds, order_seed)
    info.update(packet_id=key["packet_id"], sample_count=len(seeds), sample_seeds=seeds,
                samples_per_requested_class=per_class, checkpoint_sha256=sha256,
                checkpoint=checkpoint.relative_to(ROOT).as_posix(), source_commit=settings["checkpoint_source_commit"],
                checkpoint_url=settings["checkpoint_url"],
                protocol={"name": "edm_cond_vp", "sampler": settings["edm_sampler"]},
                protocol_file=args.protocol, phase=args.phase, elapsed_seconds=round(time.perf_counter() - started, 2))
    out.mkdir(parents=True)
    write_json(out / "private_key.json", key)
    write_json(out / "run.json", info)
    (out / "review.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
