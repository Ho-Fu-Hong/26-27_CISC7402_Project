"""Classify a preview by comparing conditional denoising errors of a frozen DDPM."""
import numpy as np
import torch

from .config import NUM_CLASSES


@torch.inference_mode()
def class_errors(model, diffusion, pixels, sample_ids, steps, repeats, batch_size, seed):
    """Return mean noise-prediction MSE per image and candidate class, shape [N, 10].

    Use the same noisy input for all candidate labels in each trial. Key the
    probe noise by image ID so changing batch size or split preserves each draw.
    """
    device = diffusion.device
    errors = np.empty((len(pixels), NUM_CLASSES), dtype=np.float32)
    digits = torch.arange(NUM_CLASSES, device=device)
    for start in range(0, len(pixels), batch_size):
        batch = slice(start, start + batch_size)
        clean = torch.as_tensor(pixels[batch], device=device).float() / 127.5 - 1
        clean = clean.unsqueeze(1) if clean.ndim == 3 else clean.movedim(-1, 1)
        if clean.shape[1:] != diffusion.cfg.image_shape:
            raise ValueError("Image dimensions do not match the DDPM checkpoint.")
        generators = [np.random.default_rng([seed, int(i)]) for i in sample_ids[batch]]
        size = len(clean)
        candidate = digits.repeat(size)
        total = torch.zeros(size, NUM_CLASSES, device=device)
        for step in steps:
            t = torch.full((size,), step, device=device, dtype=torch.long)
            for _ in range(repeats):
                draw = np.stack([g.standard_normal(clean.shape[1:], dtype=np.float32) for g in generators])
                noise = torch.as_tensor(draw, device=device)
                noisy = diffusion.q_sample(clean, t, noise)
                prediction = model(noisy.repeat_interleave(NUM_CLASSES, dim=0),
                                   t.repeat_interleave(NUM_CLASSES), candidate)
                residual = prediction.reshape(size, NUM_CLASSES, *clean.shape[1:]) - noise[:, None]
                total += residual.square().mean(dim=(2, 3, 4))
        errors[batch] = (total / (len(steps) * repeats)).cpu().numpy()
    return errors


def competition(errors, target):
    """Return target error, target-minus-best-rival error and best rival digit."""
    rows = np.arange(len(target))
    target_error = errors[rows, target]
    alternatives = errors.copy()
    alternatives[rows, target] = np.inf
    rival = alternatives.argmin(axis=1)
    return target_error, target_error - alternatives[rows, rival], rival
