"""Networks: two MNIST classifiers used as judges, and a small class-conditional U-Net denoiser."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from .config import NUM_CLASSES, DiffusionConfig


# ---------------------------------------------------------------- classifiers

class LeNet5(nn.Module):
    """LeNet-5 with ReLU; `features` returns the 84-d penultimate layer."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.fc1(x.flatten(1)))
        return F.relu(self.fc2(x))

    def forward(self, x):
        return self.fc3(self.features(x))


def digit_intensity(images):
    """Invert both RGB digit encodings without using the target or source color."""
    return images.amax(dim=1, keepdim=True)


class RGBDigitJudge(nn.Module):
    def __init__(self, lenet):
        super().__init__()
        self.lenet = lenet

    def forward(self, images):
        return self.lenet(digit_intensity(images))


class ResNet18MNIST(nn.Module):
    """ResNet-18 adapted to 1x28x28 inputs; `features` returns the 512-d pooled layer."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        net = resnet18(weights=None, num_classes=num_classes)
        net.conv1 = nn.Conv2d(1, 64, 3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        self.net = net

    def features(self, x):
        n = self.net
        x = n.relu(n.bn1(n.conv1(x)))
        x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        return torch.flatten(n.avgpool(x), 1)

    def forward(self, x):
        return self.net.fc(self.features(x))


CLASSIFIERS = {"lenet5": LeNet5, "resnet18": ResNet18MNIST}


# ---------------------------------------------------------------- denoiser

def timestep_embedding(t, dim: int):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class ConditionalUNet(nn.Module):
    """Two spatial halvings for 28x28 or 32x32. Class NUM_CLASSES means 'no condition'."""

    def __init__(self, base: int = 64, num_classes: int = NUM_CLASSES, channels: int = 1):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 2
        emb_dim = base * 4
        self.base = base
        self.time_mlp = nn.Sequential(nn.Linear(base, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim)
        self.inp = nn.Conv2d(channels, c1, 3, padding=1)
        self.down1 = ResBlock(c1, c1, emb_dim)
        self.pool1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.down2 = ResBlock(c2, c2, emb_dim)
        self.pool2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.mid1 = ResBlock(c3, c3, emb_dim)
        self.mid2 = ResBlock(c3, c3, emb_dim)
        self.up2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)
        self.dec2 = ResBlock(c2 * 2, c2, emb_dim)
        self.up1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.dec1 = ResBlock(c1 * 2, c1, emb_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, channels, 3, padding=1))

    @classmethod
    def from_config(cls, cfg):
        return cls(base=cfg.base_channels, channels=cfg.image_shape[0])

    def forward(self, x, t, y, return_features: bool = False):
        emb = self.time_mlp(timestep_embedding(t, self.base)) + self.class_emb(y)
        h1 = self.down1(self.inp(x), emb)
        h2 = self.down2(self.pool1(h1), emb)
        mid = self.mid2(self.mid1(self.pool2(h2), emb), emb)
        d2 = self.dec2(torch.cat([self.up2(mid), h2], dim=1), emb)
        d1 = self.dec1(torch.cat([self.up1(d2), h1], dim=1), emb)
        eps = self.out(d1)
        if return_features:
            # Mean-pooled bottleneck activation: the input of the per-step probe.
            return eps, mid.mean(dim=(2, 3))
        return eps


def load_ddpm(path, dev):
    """Accept both the standalone trainer and proposal EMA checkpoint formats."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = DiffusionConfig(**checkpoint["config"])
    model = ConditionalUNet.from_config(cfg)
    model.load_state_dict(checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint["weights"])
    return model.to(dev).eval(), cfg
