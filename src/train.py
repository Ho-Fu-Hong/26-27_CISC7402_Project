"""Training loops for the classifiers (judges) and the conditional DDPM."""
import copy

import torch
import torch.nn.functional as F

from .config import DiffusionConfig
from .data import get_subsets, loader
from .diffusion import Diffusion
from .models import CLASSIFIERS, ConditionalUNet
from .utils import Timer


@torch.no_grad()
def accuracy(model, data_loader, dev):
    model.eval()
    correct = total = 0
    for x, y in data_loader:
        pred = model(x.to(dev)).argmax(dim=1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total


def train_classifier(name: str, dev, epochs: int = 5, batch_size: int = 128, lr: float = 1e-3,
                     max_steps: int | None = None, seed: int = 0):
    train_set, val_set, test_set = get_subsets()
    model = CLASSIFIERS[name]().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = 0
    best_acc = -1.0
    best_state = None
    with Timer() as tm:
        for epoch in range(epochs):
            model.train()
            for x, y in loader(train_set, batch_size, shuffle=True, seed=seed + epoch):
                loss = F.cross_entropy(model(x.to(dev)), y.to(dev))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                steps += 1
                if max_steps and steps >= max_steps:
                    break
            val_acc = accuracy(model, loader(val_set, 512, shuffle=False), dev)
            print(f"epoch {epoch + 1}/{epochs}: validation accuracy={val_acc:.4f}", flush=True)
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = copy.deepcopy(model.state_dict())
            if max_steps and steps >= max_steps:
                break
    model.load_state_dict(best_state)
    metrics = {
        "name": name, "steps": steps, "train_seconds": tm.seconds,
        "val_acc": best_acc,
        "test_acc": accuracy(model, loader(test_set, 512, shuffle=False), dev),
    }
    model.eval()
    return model, metrics


def train_ddpm(cfg: DiffusionConfig, dev, steps: int, batch_size: int = 128, lr: float = 2e-4,
               ema_decay: float = 0.999, seed: int = 0, log_every: int = 100, *, train_set=None):
    if train_set is None:
        train_set, _, _ = get_subsets()
    if not 1 <= batch_size <= len(train_set):
        raise ValueError(f"Batch size must be between 1 and {len(train_set)}.")
    model = ConditionalUNet(base=cfg.base_channels, image_channels=cfg.image_channels).to(dev)
    ema = copy.deepcopy(model).eval()
    diffusion = Diffusion(cfg, dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses, step, epoch = [], 0, 0
    with Timer() as tm:
        while step < steps:
            for x, y in loader(train_set, batch_size, shuffle=True, seed=seed + epoch):
                model.train()
                loss = diffusion.loss(model, x.to(dev), y.to(dev))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                # EMA warmup: early on the average follows the weights closely instead of the random init.
                decay = min(ema_decay, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.lerp_(p, 1.0 - decay)
                step += 1
                if step % log_every == 0 or step == steps:
                    loss_value = loss.detach().item()
                    losses.append({"step": step, "loss": loss_value})
                    print(f"DDPM {step}/{steps}, loss={loss_value:.4f}", flush=True)
                if step >= steps:
                    break
            epoch += 1
    metrics = {"steps": steps, "batch_size": batch_size, "train_seconds": tm.seconds, "loss_log": losses}
    return ema, diffusion, metrics
