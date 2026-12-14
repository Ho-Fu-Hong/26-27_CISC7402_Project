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
                     max_steps: int | None = None, seed: int = 0, *, evaluate_test: bool = True,
                     on_epoch=None):
    train_set, val_set, test_set = get_subsets(include_test=evaluate_test)
    model = CLASSIFIERS[name]().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = 0
    epoch_history = []
    best_acc, best_epoch, best_state = -1.0, None, None
    val_loader = loader(val_set, 512, shuffle=False)
    with Timer() as tm:
        for epoch in range(epochs):
            model.train()
            loss_sum = torch.zeros((), device=dev) if on_epoch is not None else None
            examples = 0
            for x, y in loader(train_set, batch_size, shuffle=True, seed=seed + epoch):
                loss = F.cross_entropy(model(x.to(dev)), y.to(dev))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                steps += 1
                if loss_sum is not None:
                    loss_sum += loss.detach() * y.numel()
                    examples += y.numel()
                if max_steps and steps >= max_steps:
                    break
            val_acc = accuracy(model, val_loader, dev)
            if val_acc > best_acc:
                best_acc, best_epoch = val_acc, epoch + 1
                best_state = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}
            if loss_sum is not None and examples:
                record = {
                    "epoch": epoch + 1, "steps": steps,
                    "train_loss": float(loss_sum / examples),
                    "val_acc": val_acc,
                }
                epoch_history.append(record)
                on_epoch(record)
            if max_steps and steps >= max_steps:
                break
    if best_state is None:
        raise ValueError("Training requires at least one epoch.")
    model.load_state_dict(best_state)
    metrics = {
        "name": name, "steps": steps, "train_seconds": tm.seconds, "val_acc": best_acc,
        "best_epoch": best_epoch,
    }
    if on_epoch is not None:
        metrics["epoch_history"] = epoch_history
    if test_set is not None:
        metrics["test_acc"] = accuracy(model, loader(test_set, 512, shuffle=False), dev)
    model.eval()
    return model, metrics


def train_ddpm(cfg: DiffusionConfig, dev, steps: int, batch_size: int = 128, lr: float = 2e-4,
               ema_decay: float = 0.999, seed: int = 0, log_every: int = 100):
    train_set, _, _ = get_subsets(include_test=False)
    model = ConditionalUNet(base=cfg.base_channels).to(dev)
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
                    losses.append({"step": step, "loss": float(loss)})
                if step >= steps:
                    break
            epoch += 1
    metrics = {"steps": steps, "batch_size": batch_size, "train_seconds": tm.seconds, "loss_log": losses}
    return ema, diffusion, metrics
