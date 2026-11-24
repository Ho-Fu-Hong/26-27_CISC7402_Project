"""Score the first generated-validation trajectories from saved MNIST checkpoints."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime
import hashlib
import io
import json
from math import ceil
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from src.config import (
    NUM_CLASSES, PROBE_TRAIN_SEED, RESULTS_DIR, ROOT, VALIDATION_CLONE_SEED, VALIDATION_SEED,
    DiffusionConfig, SignalConfig,
)
from src.diffusion import Diffusion
from src.metrics import auc_pooled, auc_within, spearman_within
from src.models import CLASSIFIERS, ConditionalUNet
from src.utils import Timer, device, gpu_lock, write_json


RISK_DIRECTIONS = {"hal": 1, "cond": -1, "pert": 1, "judge_x0": -1}
AUDIT_SAMPLE_LIMIT = 40
CLONE_PARENTS_PER_DIGIT = 4
DEFAULT_CLONES = 8
SIGNAL_LABELS = {"hal": "Hal", "cond": "Condition strength", "pert": "Perturbation", "judge_x0": "Early judge"}


def read_checkpoint(path):
    contents = path.read_bytes()
    weights = torch.load(io.BytesIO(contents), map_location="cpu", weights_only=True)
    return weights, hashlib.sha256(contents).hexdigest()


def proposal_diffusion_config(contents):
    protocol = json.loads(contents)
    timesteps, base_channels = protocol["timesteps"], protocol["base"]
    if type(timesteps) is not int or timesteps < 2:
        raise ValueError("Proposal timesteps must be an integer of at least 2.")
    if type(base_channels) is not int or base_channels < 8 or base_channels % 8:
        raise ValueError("Proposal base channels must be a positive multiple of 8.")
    # The proposal runner specifies T and width and uses this fixed schedule and dropout.
    return DiffusionConfig(timesteps=timesteps, base_channels=base_channels,
                           beta_start=1e-4, beta_end=0.02, p_uncond=0.1)


def judge_final(judge, images, digits):
    probabilities = judge(images).softmax(dim=1)
    if not torch.isfinite(probabilities).all():
        raise ValueError("The judge returned a nonfinite final probability.")
    return probabilities.argmax(dim=1), probabilities.gather(1, digits[:, None]).squeeze(1)


def bad_outcomes(predicted, requested, probability, tau):
    wrong = predicted != requested
    return wrong if tau is None else wrong | (probability < tau)


@torch.no_grad()
def count_bad_continuations(model, judge, diffusion, x_t, digits, step, num_clones, rng, tau):
    """Count failed completions from one saved state per parent with fresh suffix noise."""
    bad_counts = torch.zeros_like(digits)
    for _ in range(num_clones):
        continuation = diffusion.sample(model, digits, rng, x_start=x_t, t_start=step)
        predicted, probability = judge_final(judge, continuation["x0"], digits)
        bad_counts += bad_outcomes(predicted, digits, probability, tau)
    return bad_counts


@torch.no_grad()
def collect_samples(model, judge, diffusion, signals, seeds_per_class, *, seed=VALIDATION_SEED, clone_step=None,
                    num_clones=DEFAULT_CLONES, tau=None):
    batches = []
    seed_log = {}
    dev = diffusion.device
    for digit in range(NUM_CLASSES):
        trajectory_seed = seed + 2 * digit
        perturbation_seed = trajectory_seed + 1
        seed_log[str(digit)] = {"trajectory": trajectory_seed, "perturbation": perturbation_seed}
        labels = torch.full((seeds_per_class,), digit, device=dev)
        trajectory_rng = torch.Generator(device=dev).manual_seed(trajectory_seed)
        perturbation_rng = torch.Generator(device=dev).manual_seed(perturbation_seed)
        sampled = diffusion.sample(
            model, labels, trajectory_rng, sig=signals, judge=judge, perturb_generator=perturbation_rng,
            capture_step=clone_step,
        )
        predicted, probability = judge_final(judge, sampled["x0"], labels)
        batch = {
            "digit": labels,
            "within_digit_index": torch.arange(seeds_per_class),
            "predicted_digit": predicted,
            "p_requested": probability,
            "images": sampled["x0"],
            "features": sampled["feat"].transpose(0, 1),
        }
        batch.update({key: sampled[key].transpose(0, 1) for key in RISK_DIRECTIONS})
        if clone_step is not None:
            num_parents = min(CLONE_PARENTS_PER_DIGIT, seeds_per_class)
            cloning_seed = VALIDATION_CLONE_SEED + digit
            seed_log[str(digit)]["cloning"] = cloning_seed
            cloning_rng = torch.Generator(device=dev).manual_seed(cloning_seed)
            clone_bad = torch.full_like(labels, -1)
            clone_bad[:num_parents] = count_bad_continuations(
                model, judge, diffusion, sampled["captured_xt"][:num_parents], labels[:num_parents],
                clone_step, num_clones, cloning_rng, tau,
            )
            batch["clone_bad_count"] = clone_bad
        batches.append({key: values.cpu().numpy() for key, values in batch.items()})

    samples = {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
    steps = sampled["step"]
    full_hal_window = diffusion.T - steps >= signals.hal_window
    samples["hal"][:, ~full_hal_window] = np.nan
    return steps, samples, seed_log


def finite_value(value):
    return float(value) if np.isfinite(value) else None


def ranking_metrics(risk, bad, digits, probability):
    valid = np.isfinite(risk)
    score, outcome, groups = risk[valid], bad[valid], digits[valid]
    auc, auc_classes = auc_within(score, outcome, groups)
    rho, spearman_classes = spearman_within(score, -probability[valid], groups)
    return {
        "valid_samples": int(valid.sum()),
        "auc_within": finite_value(auc),
        "auc_classes": auc_classes,
        "auc_pooled": finite_value(auc_pooled(score, outcome)),
        "spearman_within": finite_value(rho),
        "spearman_classes": spearman_classes,
    }


def paired_ranking_metrics(first, second, bad, digits, probability):
    common = np.isfinite(first) & np.isfinite(second)
    targets = bad[common], digits[common], probability[common]
    return ranking_metrics(first[common], *targets), ranking_metrics(second[common], *targets)


def label_samples(samples, tau):
    digits = samples["digit"]
    probability = samples["p_requested"]
    wrong = samples["predicted_digit"] != digits
    bad = bad_outcomes(samples["predicted_digit"], digits, probability, tau)
    low = bad & ~wrong
    samples.update(wrong_class=wrong, low_confidence=low, bad=bad)
    counts = {}
    for digit in range(NUM_CLASSES):
        mask = digits == digit
        counts[str(digit)] = {
            "total": int(mask.sum()),
            "wrong_class": int(wrong[mask].sum()),
            "low_confidence": int(low[mask].sum()),
            "bad": int(bad[mask].sum()),
        }
    return counts


def summarize_scores(steps, samples, alpha_bar, tau):
    counts = label_samples(samples, tau)
    targets = samples["bad"], samples["digit"], samples["p_requested"]
    per_step = []
    for i, t in enumerate(steps):
        checkpoint = {"t": int(t), "alpha_bar": float(alpha_bar[t]), "is_early": bool(t > 0), "signals": {}}
        for key, direction in RISK_DIRECTIONS.items():
            checkpoint["signals"][key] = ranking_metrics(direction * samples[key][:, i], *targets)
        per_step.append(checkpoint)
    return counts, per_step


def summarize_cloning(steps, samples, step, num_clones):
    parent = samples["clone_bad_count"] >= 0
    risk = samples["clone_bad_count"][parent] / num_clones
    digits = samples["digit"][parent]
    original_bad = samples["bad"][parent]
    original_probability = samples["p_requested"][parent]
    step_index = np.flatnonzero(steps == step).item()

    paired = {}
    for key, direction in RISK_DIRECTIONS.items():
        signal = direction * samples[key][parent, step_index]
        signal_metrics, clone_metrics = paired_ranking_metrics(signal, risk, original_bad, digits, original_probability)
        paired[key] = {"signal": signal_metrics, "cloning": clone_metrics}
    per_digit = {}
    for digit in range(NUM_CLASSES):
        mask = digits == digit
        per_digit[str(digit)] = {"parents": int(mask.sum()), "original_bad": int(original_bad[mask].sum())}
    return {
        "t": step,
        "clones_per_parent": num_clones,
        "parents": len(risk),
        "continuations": len(risk) * num_clones,
        "per_digit": per_digit,
        "metrics": ranking_metrics(risk, original_bad, digits, original_probability),
        "paired_comparisons": paired,
    }


def save_blind_audit(path, images, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    selected = rng.choice(len(images), size=min(AUDIT_SAMPLE_LIMIT, len(images)), replace=False)
    columns = min(8, len(selected))
    rows = ceil(len(selected) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(1.1 * columns, 1.45 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for idx, (ax, sample_index) in enumerate(zip(axes.flat, selected), start=1):
        ax.imshow(images[sample_index, 0], cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(f"A{idx:03}", fontsize=9)
    fig.tight_layout(pad=0.8, h_pad=1.5, w_pad=0.5)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return selected


def matching_reference_step(config):
    path = RESULTS_DIR / "speciation" / "mnist_train.json"
    if not path.is_file():
        return None
    reference = json.loads(path.read_text(encoding="utf-8"))
    schedule = {key: getattr(config, key) for key in ("timesteps", "beta_start", "beta_end")}
    if reference["schedule"] == schedule:
        return reference["pooled"]["ddpm_t"]
    return None


def save_auc_plot(path, per_step, reference_t):
    from matplotlib import pyplot as plt

    early = [row for row in per_step if row["is_early"]]
    steps = [row["t"] for row in early]
    series = {
        key: [row["signals"][key]["auc_within"] for row in early]
        for key in RISK_DIRECTIONS
    }
    available = {key: scores for key, scores in series.items() if any(value is not None for value in scores)}
    if not available:
        return None
    coverage = [
        row["signals"][key]["auc_classes"] for row in early for key in available
        if row["signals"][key]["auc_within"] is not None
    ]
    low, high = min(coverage), max(coverage)
    digit_count = str(low) if low == high else f"{low}–{high}"

    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    for key, scores in available.items():
        ax.plot(steps, np.asarray(scores, dtype=float), marker=".", linewidth=1.5, label=SIGNAL_LABELS[key])
    ax.axhline(0.5, color="0.6", linestyle=":", label="Chance")
    if reference_t is not None:
        ax.axvline(reference_t, color="0.3", linestyle="--", label=f"Covariance reference (t={reference_t})")
    ax.set(xlabel="DDPM step t (decreasing during generation)", ylabel="Mean within-digit ROC AUC", ylim=(0, 1))
    ax.set_title(f"Early signals on generated validation samples\n"
                 f"Contributing digits per plotted point: {digit_count} of {NUM_CLASSES}", fontsize=11)
    ax.invert_xaxis()
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ddpm", type=Path, required=True, help="Path to the saved DDPM EMA checkpoint.")
    parser.add_argument("--judge", type=Path, required=True, help="Path to the saved classifier checkpoint.")
    parser.add_argument("--proposal-protocol", type=Path,
                        help="Matching protocol.json when --ddpm uses the teammate's proposal checkpoint format.")
    parser.add_argument("--judge-name", choices=CLASSIFIERS, default="lenet5")
    parser.add_argument("--seeds-per-class", type=int, default=8)
    parser.add_argument("--split", choices=("validation", "probe-train"), default="validation",
                        help="Use a separate seed range for fitting the supervised probe.")
    parser.add_argument("--tau", type=float, help="Optional validation-only cutoff for low confidence.")
    parser.add_argument("--clone-step", type=int, help="Optional recorded DDPM step above zero for stochastic cloning.")
    parser.add_argument("--clones", type=int, help=f"Independent continuations per parent (default {DEFAULT_CLONES}).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, help="New directory under results/mnist_validation.")
    args = parser.parse_args()

    if args.seeds_per_class < 2:
        parser.error("--seeds-per-class must be at least 2.")
    if args.tau is not None and not 0 <= args.tau <= 1:
        parser.error("--tau must be between 0 and 1.")
    if args.clones is not None and (args.clone_step is None or args.clones < 2):
        parser.error("--clones requires --clone-step and must be at least 2.")
    validation = args.split == "validation"
    if not validation and args.clone_step is not None:
        parser.error("--clone-step is available only on the validation split.")
    generation_seed = VALIDATION_SEED if validation else PROBE_TRAIN_SEED
    num_clones = args.clones if args.clones is not None else DEFAULT_CLONES
    started = datetime.now().astimezone()
    output_root = RESULTS_DIR / "mnist_validation"
    output = (args.output_dir or output_root / started.strftime("run_%Y%m%d_%H%M%S_%f")).resolve()
    if not output.is_relative_to(output_root) or output == output_root or output.exists():
        parser.error("--output-dir must be a new directory under results/mnist_validation.")
    ddpm_path, judge_path = args.ddpm.resolve(), args.judge.resolve()
    for path in (ddpm_path, judge_path):
        if not path.is_relative_to(ROOT) or not path.is_file():
            parser.error(f"Checkpoint must be an existing file under the project root: {path}")

    checkpoint, ddpm_hash = read_checkpoint(ddpm_path)
    judge_weights, judge_hash = read_checkpoint(judge_path)
    proposal_source = None
    if args.proposal_protocol is not None:
        protocol_path = args.proposal_protocol.resolve()
        if not protocol_path.is_relative_to(ROOT) or not protocol_path.is_file():
            parser.error(f"Proposal protocol must be an existing file under the project root: {protocol_path}")
        if "weights" not in checkpoint:
            parser.error("--proposal-protocol requires a DDPM checkpoint saved by the proposal runner.")
        contents = protocol_path.read_bytes()
        try:
            config = proposal_diffusion_config(contents)
        except (KeyError, TypeError, ValueError) as exc:
            parser.error(f"Invalid proposal protocol: {exc}")
        ddpm_weights = checkpoint["weights"]
        proposal_source = {
            "path": protocol_path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(contents).hexdigest(),
        }
    else:
        if "weights" in checkpoint:
            parser.error("DDPM checkpoint from the proposal runner requires the matching --proposal-protocol.")
        config = DiffusionConfig(**checkpoint["config"])
        ddpm_weights = checkpoint["state_dict"]
    signals = SignalConfig()
    if args.clone_step is not None and (
        not 0 < args.clone_step < config.timesteps or args.clone_step % signals.checkpoint_every
    ):
        parser.error(f"--clone-step must be above zero, below {config.timesteps}, "
                     f"and a multiple of {signals.checkpoint_every}.")
    model = ConditionalUNet(base=config.base_channels).eval()
    model.load_state_dict(ddpm_weights)
    judge = CLASSIFIERS[args.judge_name]().eval()
    judge.load_state_dict(judge_weights.get("weights", judge_weights))
    dev = device() if args.device == "auto" else torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select --device cpu or use a CUDA-enabled environment.")

    lock = gpu_lock("mnist_validation") if dev.type == "cuda" else nullcontext()
    with lock, Timer() as timer:
        if dev.type == "cuda":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True)
        diffusion = Diffusion(config, dev)
        steps, samples, seeds = collect_samples(
            model.to(dev), judge.to(dev), diffusion, signals, args.seeds_per_class,
            seed=generation_seed, clone_step=args.clone_step, num_clones=num_clones, tau=args.tau,
        )
        alpha_bar = diffusion.abar.cpu().numpy()
        model.cpu()
        judge.cpu()
        del diffusion
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if validation:
        counts, per_step = summarize_scores(steps, samples, alpha_bar, args.tau)
        reference_t = matching_reference_step(config)
    else:
        counts, per_step = label_samples(samples, args.tau), []
        reference_t = None
    relative_ddpm, relative_judge = ddpm_path.relative_to(ROOT).as_posix(), judge_path.relative_to(ROOT).as_posix()
    command = [
        "python", "-m", "scripts.mnist_validation", "--ddpm", relative_ddpm, "--judge", relative_judge,
        "--judge-name", args.judge_name, "--device", dev.type, "--seeds-per-class", str(args.seeds_per_class),
        "--output-dir", output.relative_to(ROOT).as_posix(),
    ]
    if proposal_source is not None:
        command.extend(("--proposal-protocol", proposal_source["path"]))
    if args.tau is not None:
        command.extend(("--tau", str(args.tau)))
    if args.clone_step is not None:
        command.extend(("--clone-step", str(args.clone_step), "--clones", str(num_clones)))
    if not validation:
        command.extend(("--split", args.split))
    summary = {
        "command": subprocess.list2cmdline(command),
        "started": started.isoformat(timespec="seconds"),
        "device": str(dev),
        "torch": str(torch.__version__),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "coverage": "generated_validation" if validation else "generated_probe_train",
        "batch_seeds": seeds,
        "seeds_per_class": args.seeds_per_class,
        "ddpm_checkpoint": {"path": relative_ddpm, "sha256": ddpm_hash},
        "judge_checkpoint": {"name": args.judge_name, "path": relative_judge, "sha256": judge_hash},
        "diffusion": asdict(config),
        "signals": asdict(signals),
        "guidance": 0.0,
        "tau": args.tau,
        "risk_directions": RISK_DIRECTIONS,
        "covariance_reference_t": reference_t,
        "sampling_seconds": timer.seconds,
        "per_digit": counts,
        "per_step": per_step,
    }
    summary["validation_seed" if validation else "probe_train_seed"] = generation_seed
    if proposal_source is not None:
        summary["proposal_protocol"] = proposal_source
    if args.clone_step is not None:
        summary["cloning"] = summarize_cloning(steps, samples, args.clone_step, num_clones)
    output.mkdir(parents=True, exist_ok=False)
    if validation:
        audit_seed = generation_seed + 2 * NUM_CLASSES
        audit_indices = save_blind_audit(output / "blind_audit.png", samples["images"], audit_seed)
        samples["audit_indices"] = audit_indices
        summary["blind_audit"] = {"seed": audit_seed, "n_images": len(audit_indices), "file": "blind_audit.png"}
        summary["auc_plot"] = save_auc_plot(output / "within_class_auc.png", per_step, reference_t)
    np.savez_compressed(output / "samples.npz", steps=steps, **samples)
    pending = output / "summary.partial.json"
    write_json(pending, summary)
    pending.replace(output / "summary.json")
    if validation:
        print(f"Scored {len(samples['digit'])} generated validation samples at {len(steps)} checkpoints.")
    else:
        print(f"Recorded {len(samples['digit'])} probe-training samples at {len(steps)} checkpoints.")
    if args.clone_step is not None:
        cloning = summary["cloning"]
        print(f"Cloning at t={cloning['t']}: {cloning['parents']} parents, {cloning['continuations']} continuations.")
    print(f"Wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
