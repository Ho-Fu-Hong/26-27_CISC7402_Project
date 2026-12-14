"""DDPM with condition dropout, and an ancestral sampler that records per-step signals."""
from collections import deque

import torch
import torch.nn.functional as F

from .config import NULL_CLASS, DiffusionConfig


def to_pixels(images):
    """Store clipped images as uint8, with trailing H,W (grayscale) or H,W,3 (RGB)."""
    pixels = ((images + 1) * 127.5).round().byte()
    return pixels.movedim(-3, -1).squeeze(-1)


class Diffusion:
    def __init__(self, cfg: DiffusionConfig, device):
        self.cfg = cfg
        self.T = cfg.timesteps
        self.device = device
        betas = torch.linspace(cfg.beta_start, cfg.beta_end, self.T, dtype=torch.float64)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        as_dev = lambda v: v.to(device=device, dtype=torch.float32)
        self.betas, self.alphas, self.abar = as_dev(betas), as_dev(alphas), as_dev(abar)
        self.sqrt_abar = as_dev(abar.sqrt())
        self.sqrt_1m_abar = as_dev((1.0 - abar).sqrt())

    # ------------------------------------------------------------ training
    def q_sample(self, x0, t, noise):
        return self.sqrt_abar[t].view(-1, 1, 1, 1) * x0 + self.sqrt_1m_abar[t].view(-1, 1, 1, 1) * noise

    def loss(self, model, x0, y):
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        drop = torch.rand(b, device=x0.device) < self.cfg.p_uncond
        y_in = torch.where(drop, torch.full_like(y, NULL_CLASS), y)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t, y_in), noise)

    # ------------------------------------------------------------ sampling
    def x0_from_eps(self, x_t, t: int, eps):
        return (x_t - self.sqrt_1m_abar[t] * eps) / self.sqrt_abar[t]

    @torch.inference_mode()
    def sample(self, model, judge, labels, seeds):
        """Sample conditional trajectories with an independent RNG per trajectory."""
        generators = [torch.Generator(device=self.device).manual_seed(int(s)) for s in seeds]

        def noise():
            return torch.stack([torch.randn(self.cfg.image_shape, generator=g, device=self.device)
                                for g in generators])

        x = noise()
        window = deque(maxlen=10)
        checkpoints = {round(self.T * p / 100) for p in (20, 40, 60, 80)}
        a, b, images = [], [], []
        for t in reversed(range(self.T)):
            eps = model(x, torch.full_like(labels, t), labels)
            estimate = self.x0_from_eps(x, t, eps)
            window.append(estimate)
            if self.T - t in checkpoints:
                variance = torch.stack(list(window)).var(dim=0, unbiased=False)
                a.append(variance.flatten(1).mean(1))
                preview = estimate.clamp(-1, 1)
                probs = judge(preview).softmax(1)
                b.append(1 - probs.gather(1, labels[:, None]).squeeze(1).double())
                images.append(preview)
            x = (x - self.betas[t] / self.sqrt_1m_abar[t] * eps) / self.alphas[t].sqrt()
            if t:
                x = x + self.betas[t].sqrt() * noise()
        final = x.clamp(-1, 1)
        images.append(final)
        pixels = to_pixels(torch.stack(images, dim=1))
        return {"a": torch.stack(a, 1), "b": torch.stack(b, 1),
                "images": pixels, "predicted": judge(final).argmax(1)}
