"""Compute a CPU-only covariance reference for MNIST DDPM speciation."""
from datetime import datetime

import torch

from src.config import NUM_CLASSES, RESULTS_DIR, DiffusionConfig
from src.data import get_subsets, loader, make_split
from src.diffusion import Diffusion
from src.utils import write_json


def covariance_reference(pixels: torch.Tensor, alpha_bar: torch.Tensor) -> dict:
    """Return the first reverse step satisfying alpha_bar[t] * lambda_max >= 1."""
    centered = pixels.to(torch.float64, copy=True)
    centered -= centered.mean(dim=0)
    covariance = centered.T @ centered / len(centered)
    lambda_max = torch.linalg.eigvalsh(covariance)[-1].item()

    eligible = torch.where(alpha_bar.double() * lambda_max >= 1.0)[0]
    t = eligible[-1].item() if eligible.numel() else None
    return {
        "n_images": len(pixels),
        "lambda_max": lambda_max,
        "alpha_bar_target": 1.0 / lambda_max if lambda_max > 0 else None,
        "ddpm_t": t,
        "alpha_bar_at_t": alpha_bar[t].item() if t is not None else None,
        "updates_completed_before_t": len(alpha_bar) - 1 - t if t is not None else None,
    }


def main():
    cfg = DiffusionConfig()
    alpha_bar = Diffusion(cfg, torch.device("cpu")).abar
    train, _, _ = get_subsets(include_test=False)
    image_batches, label_batches = zip(*loader(train, batch_size=512, shuffle=False))
    pixels = torch.cat(image_batches).flatten(1)
    digits = torch.cat(label_batches)
    del image_batches, label_batches

    pooled = covariance_reference(pixels, alpha_bar)
    per_digit = {
        str(digit): covariance_reference(pixels[digits == digit], alpha_bar)
        for digit in range(NUM_CLASSES)
    }
    output = RESULTS_DIR / "speciation" / "mnist_train.json"
    write_json(output, {
        "command": ". .\\env.ps1\npython -m scripts.mnist_speciation",
        "computed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "device": "cpu",
        "torch": torch.__version__,
        "data_split": "data/splits/mnist_split.json:train",
        "split_seed": make_split()["seed"],
        "pixel_scale": "[-1, 1]",
        "covariance_divisor": "N",
        "criterion": "First reverse step with alpha_bar[t] * lambda_max >= 1",
        "source": "https://arxiv.org/html/2402.18491",
        "schedule": {
            "timesteps": cfg.timesteps,
            "beta_start": cfg.beta_start,
            "beta_end": cfg.beta_end,
        },
        "pooled": pooled,
        "per_digit_diagnostics": per_digit,
    })
    print(f"Pooled MNIST training reference: lambda_max={pooled['lambda_max']:.6f}, t={pooled['ddpm_t']}")
    print(f"Wrote {output.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
