"""Training-free signals computed from the denoiser's own predictions at step t."""
import torch


def hal_variance(x0_window):
    """Aithal et al. (2024), Eq. 4: variance of x0-hat over a window of steps.

    `x0_window` is a list of [B, C, H, W] tensors that ends at the current step, so the
    value only uses information available at that step. Variance is taken per pixel over
    the window and then averaged over pixels.
    """
    if len(x0_window) < 2:
        return torch.full((x0_window[0].shape[0],), float("nan"), device=x0_window[0].device)
    stack = torch.stack(x0_window, dim=0)
    return stack.var(dim=0, unbiased=False).flatten(1).mean(dim=1)


def condition_strength(eps_cond, eps_uncond):
    """RMS difference between conditional and unconditional noise predictions."""
    return (eps_cond - eps_uncond).flatten(1).pow(2).mean(dim=1).sqrt()


def perturbation_sensitivity(predict_x0, x_t, count: int, scale: float, generator):
    """Variance of x0-hat when x_t is perturbed by small Gaussian noise (cf. De Vita & Belagiannis, 2025).

    `predict_x0` maps a [B, C, H, W] batch to its x0-hat; the perturbations come from a
    separate generator so the sampling trajectory itself is unchanged.
    """
    outs = []
    for _ in range(count):
        noise = torch.randn(x_t.shape, generator=generator, device=x_t.device)
        outs.append(predict_x0(x_t + scale * noise))
    return torch.stack(outs, dim=0).var(dim=0, unbiased=False).flatten(1).mean(dim=1)
