"""Frozen RGB classifiers. Validate the pinned weights before deserialization."""
from dataclasses import dataclass
import hashlib

import torch
from torch import nn
from torchvision.models import resnet18

from .cifar_judge import CifarJudge
from .config import ROOT


@dataclass(frozen=True)
class Release:
    name: str
    filename: str
    url: str
    sha256: str


RELEASES = {
    "cifar10": Release(
        "cifar10_resnet56", "cifar10_resnet56-187c023a.pt",
        "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet56-187c023a.pt",
        "187c023aee0c9cf3093a682d9447a538cbaf5489f7ae78a7df4edf2246ce380b"),
    "svhn": Release(
        "resnet18_svhn", "resnet18_svhn.bin",
        "https://huggingface.co/edadaltocg/resnet18_svhn/resolve/28bf8db2c4f1829fefd58d9fae811d57fe45b2d1/pytorch_model.bin",
        "b2bdb072775845a515784eecbce09de9f610db8ab04ab232bb158d39d05d3451"),
}


class SVHNJudge(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.net = resnet18(weights=None, num_classes=10)
        self.net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.net.maxpool = nn.Identity()
        self.net.load_state_dict(weights)
        self.register_buffer("mean", torch.tensor([0.4377, 0.4438, 0.4728])[:, None, None])
        self.register_buffer("std", torch.tensor([0.198, 0.201, 0.197])[:, None, None])

    def forward(self, x):
        return self.net(((x + 1) * 0.5 - self.mean) / self.std)


def pretrained_judge(dataset, dev):
    release = RELEASES[dataset]
    path = ROOT / ".cache" / release.filename
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        try:
            torch.hub.download_url_to_file(release.url, str(path), hash_prefix=release.sha256)
        except OSError:
            if dataset != "svhn":
                raise
            mirror = release.url.replace("huggingface.co", "hf-mirror.com")
            torch.hub.download_url_to_file(mirror, str(path), hash_prefix=release.sha256)
    if hashlib.sha256(path.read_bytes()).hexdigest() != release.sha256:
        raise ValueError(f"Invalid weights. Replace {path} with the release from {release.url}.")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if dataset == "svhn":
        model = SVHNJudge(weights)
    else:
        model = CifarJudge()
        model.load_state_dict(weights)
    return model.to(dev).requires_grad_(False).eval()
