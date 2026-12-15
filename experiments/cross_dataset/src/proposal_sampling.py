"""Observe every reverse step and fork independent continuations from saved pre-update states."""
from collections import deque

import numpy as np
import torch

from src.config import NULL_CLASS
from src.diffusion import to_pixels
from src.proposal_measurements import measure, outcomes


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(int(seed))


def advance(d, x, t, eps, noise):
    mean = (x - d.betas[t] / d.sqrt_1m_abar[t] * eps) / d.alphas[t].sqrt()
    return mean if t == 0 else mean + d.betas[t].sqrt() * noise


@torch.inference_mode()
def observe(model, judge, d, ids, cfg, ref):
    dev = d.device
    y = torch.as_tensor(ids % 10, device=dev, dtype=torch.long)
    seeds = cfg.seed + 100000 + ids
    streams = [generator(dev, s) for s in seeds]
    # Each trajectory has its own sampling RNG. Probe noise never advances it.
    def draw():
        return torch.stack([torch.randn(d.cfg.image_shape, device=dev, generator=g) for g in streams])

    x = draw()
    auxiliary = generator(dev, cfg.seed + 200000000 + int(ids[0]))
    window = deque(maxlen=cfg.window)
    archived = (ids // 10 % 2 == 1) & (ids // 10 < 2 * cfg.clone_per_digit)
    selected = torch.as_tensor(archived, device=dev)
    states, signals, features = [], [], []
    for t in reversed(range(d.T)):
        tt = torch.full_like(y, t)
        eps, hidden = model(x, tt, y, return_features=True)
        clean = d.x0_from_eps(x, t, eps)
        window.append(clean)
        variance = (torch.stack(tuple(window)).var(0, unbiased=False).flatten(1).mean(1)
                    if len(window) == cfg.window else torch.full_like(y, torch.nan, dtype=x.dtype))
        uncond = model(x, tt, torch.full_like(y, NULL_CLASS))
        strength = (eps - uncond).square().flatten(1).mean(1).sqrt()
        draws = torch.randn((cfg.perturbations, *x.shape), device=dev, generator=auxiliary)
        perturbed = (x.unsqueeze(0) + cfg.perturb_scale * draws).flatten(0, 1)
        pert_eps = model(perturbed, tt.repeat(cfg.perturbations), y.repeat(cfg.perturbations))
        guesses = d.x0_from_eps(perturbed, t, pert_eps).reshape_as(draws)
        sensitivity = guesses.var(0, unbiased=False).flatten(1).mean(1)
        signals.append(torch.stack((variance, strength, sensitivity), dim=1))
        features.append(hidden)
        if d.T - t in cfg.clone_steps:
            states.append(x[selected].cpu().numpy())
        x = advance(d, x, t, eps, draw() if t else None)
    final = x.clamp(-1, 1)
    labels, pred, probability, area = measure(judge, final, y, ref)
    return dict(ids=ids, seeds=seeds, digits=ids % 10, labels=labels, pred=pred,
                probability=probability, images=to_pixels(final).cpu().numpy(),
                **({"area": area} if area is not None else {}),
                signals=torch.stack(signals, dim=1).cpu().numpy(),
                features=torch.stack(features, dim=1).cpu().numpy(),
                **(dict(clone_ids=ids[archived], states=np.stack(states)) if states else {}))


@torch.inference_mode()
def continue_clones(model, judge, d, states, ids, step, cfg, ref):
    """Redo the update at this state with new random noise, independent of the original outcome."""
    totals = np.zeros((len(ids), len(outcomes(cfg.dataset))), dtype=int)
    parents = np.repeat(np.arange(len(ids)), cfg.clones)
    for start in range(0, len(parents), cfg.batch):
        selected = parents[start:start + cfg.batch]
        x = torch.as_tensor(states[selected], device=d.device)
        y = torch.as_tensor(ids[selected] % 10, device=d.device, dtype=torch.long)
        # Separate stream for each (parent, checkpoint, clone), even across shards.
        streams = [generator(d.device, np.random.SeedSequence(
            [cfg.seed, 7402, int(ids[parent]), step, (start+i) % cfg.clones]
        ).generate_state(1, dtype=np.uint64)[0]) for i, parent in enumerate(selected)]
        for t in reversed(range(d.T - step + 1)):
            eps = model(x, torch.full_like(y, t), y)
            noise = (torch.stack([torch.randn(d.cfg.image_shape, device=d.device, generator=g)
                                  for g in streams]) if t else None)
            x = advance(d, x, t, eps, noise)
        labels, _, _, _ = measure(judge, x.clamp(-1, 1), y, ref)
        np.add.at(totals, selected, labels.astype(int))
    return totals
