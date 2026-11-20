"""DDPM with condition dropout, and an ancestral sampler that records per-step signals."""
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from .config import NULL_CLASS, DiffusionConfig, SignalConfig
from .signals import condition_strength, hal_variance, perturbation_sensitivity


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

    def _eps(self, model, x, t: int, y, guidance: float):
        """One batched forward for the conditional and unconditional branches."""
        b = x.shape[0]
        tt = torch.full((2 * b,), t, device=x.device, dtype=torch.long)
        yy = torch.cat([y, torch.full_like(y, NULL_CLASS)])
        eps2, feat2 = model(torch.cat([x, x]), tt, yy, return_features=True)
        eps_c, eps_u = eps2[:b], eps2[b:]
        return eps_c + guidance * (eps_c - eps_u), eps_c, eps_u, feat2[:b]

    @torch.no_grad()
    def sample(self, model, y, generator, guidance: float = 0.0, sig: SignalConfig | None = None,
               x_start=None, t_start: int | None = None, judge=None, keep_xt: bool = False,
               perturb_generator=None, *, capture_step: int | None = None):
        """Ancestral DDPM sampling (stochastic). With `sig`, record signals every `sig.checkpoint_every` steps.

        Records are indexed by DDPM step t (larger t = noisier). `judge`, if given, is a classifier
        whose probability of the requested class is recorded on x0-hat at each checkpoint.
        `capture_step` returns one state at its original precision, before that step's update.
        """
        b = y.shape[0]
        t_start = self.T - 1 if t_start is None else t_start
        if capture_step is not None and not 0 <= capture_step <= t_start:
            raise ValueError("The capture step must be part of the reverse trajectory.")
        x = x_start if x_start is not None else torch.randn((b, 1, 28, 28), generator=generator, device=self.device)
        rec = {"step": [], "hal": [], "cond": [], "pert": [], "feat": [], "judge_x0": [], "x_t": []}
        window = deque(maxlen=sig.hal_window if sig else 1)
        captured_xt = None

        for t in range(t_start, -1, -1):
            if t == capture_step:
                captured_xt = x.clone()
            eps, eps_c, eps_u, feat = self._eps(model, x, t, y, guidance)
            x0 = self.x0_from_eps(x, t, eps)
            if sig is not None:
                window.append(x0)
                if t % sig.checkpoint_every == 0:
                    rec["step"].append(t)
                    rec["hal"].append(hal_variance(list(window)))
                    rec["cond"].append(condition_strength(eps_c, eps_u))
                    pred = lambda xx, t=t: self.x0_from_eps(xx, t, self._eps(model, xx, t, y, guidance)[0])
                    rec["pert"].append(perturbation_sensitivity(pred, x, sig.perturb_count, sig.perturb_scale,
                                                                perturb_generator))
                    rec["feat"].append(feat)
                    if judge is not None:
                        probs = judge(x0.clamp(-1, 1)).softmax(dim=1)
                        rec["judge_x0"].append(probs.gather(1, y[:, None]).squeeze(1))
                    if keep_xt:
                        rec["x_t"].append(x.half())
            mean = (x - self.betas[t] / self.sqrt_1m_abar[t] * eps) / self.alphas[t].sqrt()
            if t > 0:
                x = mean + self.betas[t].sqrt() * torch.randn(x.shape, generator=generator, device=self.device)
            else:
                x = mean

        out = {"x0": x.clamp(-1, 1)}
        if captured_xt is not None:
            out["captured_xt"] = captured_xt
        if sig is not None:
            out["step"] = np.asarray(rec["step"])
            for k in ("hal", "cond", "pert", "feat", "judge_x0", "x_t"):
                if rec[k]:
                    out[k] = torch.stack(rec[k], dim=0)  # [n_checkpoints, B, ...]
        return out
