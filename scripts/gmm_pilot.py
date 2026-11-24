"""Compare analytic-score and learned DDPM sampling on a two-cluster mixture."""
import argparse
from collections import deque
from dataclasses import asdict, dataclass, replace
from math import erf, sqrt
from pathlib import Path
import subprocess

import matplotlib
import numpy as np
import torch
from torch import nn

from src.config import RESULTS_DIR, ROOT, SEED, VALIDATION_SEED, DiffusionConfig
from src.diffusion import Diffusion
from src.metrics import auc_pooled
from src.signals import hal_variance
from src.utils import Timer, write_json


@dataclass(frozen=True)
class PilotConfig:
    center_offset: float = 2.0
    cluster_std: float = 0.5
    gap_half_width: float = 0.5
    gap_half_height: float = 1.0
    training_seed: int = SEED
    validation_seed: int = VALIDATION_SEED
    training_steps: int = 2000
    batch_size: int = 256
    learning_rate: float = 0.001
    mlp_width: int = 64
    samples: int = 5000
    timesteps: int = 100
    beta_start: float = 0.0005
    beta_end: float = 0.1
    hal_window: int = 10
    cpu_threads: int = 2

    @classmethod
    def for_seed(cls, seed):
        defaults = cls()
        validation_seed = defaults.validation_seed + 2 * (seed - defaults.training_seed)
        if seed < 0 or not 0 <= validation_seed < 2**64 - 1:
            raise ValueError("--seed must give nonnegative training and sampling seeds within the CPU generator's range.")
        return replace(defaults, training_seed=seed, validation_seed=validation_seed)


def draw_mixture(count, config, rng):
    """Draw an equally weighted mixture at (-offset, 0) and (+offset, 0)."""
    points = config.cluster_std * torch.randn(count, 2, generator=rng)
    side = 2 * torch.randint(2, (count,), generator=rng) - 1
    points[:, 0] += config.center_offset * side
    return points


def exact_epsilon(x, alpha_bar, config):
    """Convert the gradient of log p_t(x) to its equivalent noise prediction."""
    centers = x.new_tensor([[-config.center_offset, 0], [config.center_offset, 0]])
    residual = x[:, None, :] - alpha_bar.sqrt() * centers
    variance = 1.0 - alpha_bar + alpha_bar * config.cluster_std**2
    weights = (-residual.square().sum(dim=2) / (2 * variance)).softmax(dim=1)
    return (1.0 - alpha_bar).sqrt() / variance * (weights[:, :, None] * residual).sum(dim=1)


class NoiseMLP(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def predict(self, x, alpha_bar):
        retention = alpha_bar.reshape(-1, 1).expand(x.shape[0], 1)
        return self(torch.cat((x, retention), dim=1))


def train_mlp(config, diffusion):
    torch.manual_seed(config.training_seed)
    rng = torch.Generator().manual_seed(config.training_seed)
    model = NoiseMLP(config.mlp_width)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_log = []
    for step in range(1, config.training_steps + 1):
        clean = draw_mixture(config.batch_size, config, rng)
        t = torch.randint(diffusion.T, (config.batch_size,), generator=rng)
        noise = torch.randn(clean.shape, generator=rng)
        noisy = diffusion.sqrt_abar[t, None] * clean + diffusion.sqrt_1m_abar[t, None] * noise
        loss = nn.functional.mse_loss(model.predict(noisy, diffusion.abar[t]), noise)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 500 == 0 or step == config.training_steps:
            loss_log.append({"step": step, "noise_mse": float(loss.detach())})
            print(f"MLP update {step}/{config.training_steps}, batch noise MSE={loss.detach():.4f}", flush=True)
    return model.eval(), loss_log


@torch.no_grad()
def ancestral_sample(predict_epsilon, initial, diffusion, rng, hal_window):
    x = initial.clone()
    history = deque(maxlen=hal_window)
    hal = torch.full((diffusion.T, len(x)), float("nan"), dtype=x.dtype)
    for t in range(diffusion.T - 1, -1, -1):
        eps = predict_epsilon(x, diffusion.abar[t])
        history.append(diffusion.x0_from_eps(x, t, eps))
        if len(history) == hal_window:
            hal[t] = hal_variance(list(history))
        mean = (x - diffusion.betas[t] * eps / diffusion.sqrt_1m_abar[t]) / diffusion.alphas[t].sqrt()
        x = mean + diffusion.betas[t].sqrt() * torch.randn(x.shape, generator=rng) if t > 0 else mean
    return x.numpy(), hal.numpy()


def gap_labels(points, config):
    return (np.abs(points[:, 0]) < config.gap_half_width) & (np.abs(points[:, 1]) < config.gap_half_height)


def true_gap_probability(config):
    def standard_cdf(x):
        return (1 + erf(x / sqrt(2))) / 2

    lo = (-config.gap_half_width - config.center_offset) / config.cluster_std
    hi = (config.gap_half_width - config.center_offset) / config.cluster_std
    y_limit = config.gap_half_height / config.cluster_std
    return (standard_cdf(hi) - standard_cdf(lo)) * (2 * standard_cdf(y_limit) - 1)


def summarize(points, scores, config):
    if not np.isfinite(points).all() or not np.isfinite(scores[:config.timesteps - config.hal_window + 1]).all():
        raise ValueError("Sampling produced a nonfinite coordinate or a nonfinite full-window Hal score.")
    bad = gap_labels(points, config)
    per_step = []
    for t in range(config.timesteps - 1, -1, -1):
        valid = np.isfinite(scores[t])
        auc = auc_pooled(scores[t, valid], bad[valid])
        per_step.append({"t": t, "count": int(valid.sum()), "auc": float(auc) if np.isfinite(auc) else None})
    return {"gap_count": int(bad.sum()), "total": len(bad), "gap_rate": float(bad.mean()), "hal": per_step}


def save_figures(output, datasets, metrics, config):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, len(datasets), figsize=(11, 3.25), sharex=True, sharey=True, layout="constrained")
    for ax, (name, points) in zip(axes, datasets.items()):
        gap = gap_labels(points, config)
        ax.scatter(*points[~gap].T, s=4, alpha=0.22, color="#225ea8", linewidths=0)
        ax.scatter(*points[gap].T, s=10, alpha=0.8, color="#b73535", linewidths=0)
        w, h = config.gap_half_width, config.gap_half_height
        ax.add_patch(Rectangle((-w, -h), 2 * w, 2 * h, fill=False, linestyle="--", edgecolor="#b73535"))
        ax.set(title=f"{name}\n{gap.sum():,} of {len(points):,} in the gap", xlabel="x", aspect="equal")
    axes[0].set_ylabel("y")
    fig.suptitle("2D Gaussian mixture samples", fontsize=14)
    fig.savefig(output / "sample_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.3, 4.6), layout="constrained")
    for (name, entry), color in zip(metrics.items(), ("#225ea8", "#b73535")):
        points = entry["hal"]
        auc = [row["auc"] if row["auc"] is not None else np.nan for row in points]
        ax.plot([row["t"] for row in points], auc, color=color, label=f"{name} ({entry['gap_count']:,} gap samples)")
    ax.axhline(0.5, linestyle="--", linewidth=1, color="0.5", label="Chance")
    ax.set(xlabel="DDPM step t (decreasing during generation)", ylabel="ROC AUC", ylim=(0, 1),
           title=f"Causal Hal on the last {config.hal_window} available predictions")
    ax.invert_xaxis()
    ax.legend(loc="best")
    fig.savefig(output / "hal_auc.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=PilotConfig.training_seed,
                        help="MLP training seed. Each increment shifts both sampling seeds by two.")
    parser.add_argument("--smoke", action="store_true", help="Run a short CPU check with fewer steps and points.")
    parser.add_argument("--output-dir", type=Path, help="New run folder under results/gmm_pilot.")
    args = parser.parse_args()
    try:
        config = PilotConfig.for_seed(args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if args.smoke:
        config = replace(config, samples=64, timesteps=16, training_steps=30)
    root = RESULTS_DIR / "gmm_pilot"
    name = "smoke" if args.smoke else "validation"
    output = (args.output_dir or root / f"{name}_seed{config.validation_seed}").resolve()
    if output == root or not output.is_relative_to(root) or output.exists():
        parser.error("--output-dir must be a new directory under results/gmm_pilot.")

    torch.set_num_threads(config.cpu_threads)
    diffusion = Diffusion(DiffusionConfig(timesteps=config.timesteps, beta_start=config.beta_start,
                                          beta_end=config.beta_end), torch.device("cpu"))
    with Timer() as training:
        model, loss_log = train_mlp(config, diffusion)
    validation_rng = torch.Generator().manual_seed(config.validation_seed)
    clean = draw_mixture(config.samples, config, validation_rng)
    initial_noise = torch.randn(clean.shape, generator=validation_rng)
    initial = diffusion.sqrt_abar[-1] * clean + diffusion.sqrt_1m_abar[-1] * initial_noise
    sampling_seed = config.validation_seed + 1

    def analytic_predictor(x, alpha_bar):
        return exact_epsilon(x, alpha_bar, config)

    with Timer() as sampling:
        analytic, analytic_hal = ancestral_sample(analytic_predictor, initial, diffusion,
                                                  torch.Generator().manual_seed(sampling_seed), config.hal_window)
        learned, learned_hal = ancestral_sample(model.predict, initial, diffusion,
                                                torch.Generator().manual_seed(sampling_seed), config.hal_window)
    clean = clean.numpy()
    metrics = {"Analytic score": summarize(analytic, analytic_hal, config),
               "MLP": summarize(learned, learned_hal, config)}
    clean_count = int(gap_labels(clean, config).sum())
    command = ["python", "-m", "scripts.gmm_pilot", "--seed", str(config.training_seed),
               "--output-dir", output.relative_to(ROOT).as_posix()]
    if args.smoke:
        command.append("--smoke")
    summary = {
        "command": subprocess.list2cmdline(command),
        "mode": name,
        "device": "cpu",
        "torch": str(torch.__version__),
        "config": asdict(config),
        "reverse_noise_seed": sampling_seed,
        "sampler": {"initial_distribution": "exact noisy mixture at the terminal step",
                    "reverse_variance": "beta_t for t > 0", "paired_reverse_noise": True},
        "training_seconds": training.seconds,
        "sampling_seconds": sampling.seconds,
        "training_loss": loss_log,
        "clean_mixture": {"gap_count": clean_count, "total": len(clean),
                          "gap_rate": clean_count / len(clean), "theoretical_gap_rate": true_gap_probability(config)},
        "methods": metrics,
    }
    output.mkdir(parents=True, exist_ok=False)
    save_figures(output, {"Direct mixture": clean, "Analytic score": analytic, "MLP": learned}, metrics, config)
    np.savez_compressed(output / "samples.npz", initial=initial.numpy(), clean=clean, analytic=analytic, learned=learned,
                        analytic_hal=analytic_hal, learned_hal=learned_hal, hal_t=np.arange(config.timesteps))
    torch.save(model.state_dict(), output / "gmm_mlp.pt")
    write_json(output / "summary.json", summary)
    for method, entry in metrics.items():
        print(f"{method}: {entry['gap_count']}/{entry['total']} points in the gap ({entry['gap_rate']:.2%}).")
    print(f"CPU training {training.seconds:.2f}s, sampling {sampling.seconds:.2f}s.")
    print(f"Wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
