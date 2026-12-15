"""Compare the Gaussian covariance reference, mode posterior, and measured Hal warning."""
from dataclasses import asdict
import json

import numpy as np
from scipy.stats import norm
import torch

from scripts.gmm_pilot import PilotConfig
from scripts.gmm_warning import CHECKPOINTS, TRAINING_SEEDS
from src.config import RESULTS_DIR, ROOT, DiffusionConfig
from src.diffusion import Diffusion
from src.utils import write_json


GMM_RESULTS = RESULTS_DIR / "gmm_pilot"
POSTERIOR_FLOOR = 0.90
PAPER = "https://arxiv.org/html/2402.18491"


def mode_confident_fraction(alpha_bar, config):
    """Probability that an exact noisy mixture draw has a mode posterior above the floor."""
    mean = np.sqrt(alpha_bar) * config.center_offset
    variance = 1.0 - alpha_bar + alpha_bar * config.cluster_std**2
    # For the symmetric mixture the posterior odds are exp(2 * mean * x / variance).
    log_odds = np.log(POSTERIOR_FLOOR / (1 - POSTERIOR_FLOOR))
    cutoff = variance * log_odds / (2 * mean)
    scale = np.sqrt(variance)
    # The two-sided tail has the same probability under either Gaussian component.
    return norm.cdf(-cutoff, loc=mean, scale=scale) + norm.sf(cutoff, loc=mean, scale=scale)


def save_plot(path, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    theory = report["speciation"]
    hal = report["hal_warning"]
    fig, (mode_ax, hal_ax) = plt.subplots(2, 1, figsize=(8.8, 6.0), sharex=True, layout="constrained")
    mode_ax.plot(report["ddpm_t"], report["mode_confident_fraction"], color="#00746e", linewidth=2,
                 label="Exact noisy mixture")
    mode_ax.set(ylabel="Share with mode\nposterior > 0.90", ylim=(0, 1.05))
    hal_ax.plot(hal["checkpoints"], hal["median_auc"], "o-", color="#174a7e", label="MLP median across 12 seeds")
    hal_ax.axhline(hal["auc_floor"], color="#915a26", linestyle="--", label="AUC floor (0.60)")
    hal_ax.set(xlabel="DDPM step t (decreasing during generation)", ylabel="Hal ROC AUC", ylim=(0.45, 1))
    for ax in (mode_ax, hal_ax):
        ax.axvline(theory["ddpm_t"], color="#19746d", linestyle=":",
                   label=f"Covariance reference (t={theory['ddpm_t']})")
        ax.axvspan(hal["confirming_ddpm_t"], hal["first_ddpm_t"], color="#e1edf9", alpha=0.8,
                   label="First qualifying Hal pair" if ax is hal_ax else None, zorder=0)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    hal_ax.set_xlim(report["timesteps"] - 1, 0)
    fig.suptitle("Mode confidence and sustained Hal warning on the same schedule")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    config = PilotConfig()
    pilot_path = GMM_RESULTS / "validation_seed1000" / "summary.json"
    warning_path = GMM_RESULTS / "hal_warning" / "summary.json"
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    warning = json.loads(warning_path.read_text(encoding="utf-8"))
    if (pilot["config"] != asdict(config) or warning["checkpoints"] != list(CHECKPOINTS)
            or [run["training_seed"] for run in warning["runs"]] != list(TRAINING_SEEDS)):
        raise ValueError("The saved experiments must match the fixed Gaussian protocol.")
    if warning["first_qualifying_pair"] is None:
        raise ValueError("The saved Hal analysis has no qualifying checkpoint pair.")

    schedule = DiffusionConfig(timesteps=config.timesteps, beta_start=config.beta_start, beta_end=config.beta_end)
    alpha_bar = Diffusion(schedule, torch.device("cpu")).abar.double().numpy()
    covariance = [config.center_offset**2 + config.cluster_std**2, config.cluster_std**2]
    lambda_max = max(covariance)
    product = lambda_max * alpha_bar
    crossings = np.flatnonzero((product[:-1] >= 1.0) & (product[1:] < 1.0))
    if crossings.size != 1:
        raise ValueError("Expected exactly one covariance crossing within the pilot schedule.")
    t = int(crossings[0])
    first = warning["first_qualifying_pair"]["first_t"]
    confirming = warning["first_qualifying_pair"]["confirming_t"]
    confident = mode_confident_fraction(alpha_bar, config)
    report = {
        "command": ". .\\env.ps1\npython -m scripts.gmm_speciation",
        "inputs": {"pilot_settings": pilot_path.relative_to(ROOT).as_posix(),
                   "hal_warning": warning_path.relative_to(ROOT).as_posix()},
        "timesteps": config.timesteps,
        "schedule": {"beta_start": config.beta_start, "beta_end": config.beta_end},
        "speciation": {"source": PAPER, "criterion": "First reverse step with lambda_max * alpha_bar >= 1",
                       "covariance_diagonal": covariance, "lambda_max": lambda_max,
                       "ddpm_t": t, "reverse_step": config.timesteps - t,
                       "alpha_bar": float(alpha_bar[t]), "lambda_times_alpha_bar": float(product[t]),
                       "lambda_times_alpha_bar_at_next_noisier_step": float(product[t + 1])},
        "mode_posterior_floor": POSTERIOR_FLOOR,
        "ddpm_t": list(range(config.timesteps)),
        "mode_confident_fraction": confident.tolist(),
        "hal_warning": {"first_ddpm_t": first, "confirming_ddpm_t": confirming,
                        "first_reverse_step": config.timesteps - first,
                        "confirming_reverse_step": config.timesteps - confirming,
                        "first_minus_speciation_steps": t - first,
                        "confirming_minus_speciation_steps": t - confirming,
                        "checkpoints": warning["checkpoints"], "median_auc": warning["median_auc"],
                        "auc_floor": warning["auc_floor"]},
    }
    output = GMM_RESULTS / "speciation"
    output.mkdir(parents=True, exist_ok=True)
    save_plot(output / "comparison.png", report)
    write_json(output / "summary.json", report)
    print(f"Covariance reference: lambda={lambda_max:.3f}, t={t} (reverse step {config.timesteps - t}).")
    print(f"First Hal checkpoint: t={first} ({t - first} steps later), confirmed at t={confirming}.")
    for checkpoint in (t, first, confirming):
        print(f"Exact-mixture mode posterior above {POSTERIOR_FLOOR:.2f} at t={checkpoint}: {confident[checkpoint]:.2%}.")
    print(f"Wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
