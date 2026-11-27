"""MNIST loading with a fixed train/validation split stored in data/splits/."""
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .config import RAW_DIR, SEED, SPLIT_DIR, VAL_SIZE

SPLIT_FILE = SPLIT_DIR / "mnist_split.json"

# Diffusion works on [-1, 1]; classifiers see the same scaling so they can score samples directly.
TO_TENSOR = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])


def load_mnist(train: bool):
    return datasets.MNIST(RAW_DIR, train=train, download=True, transform=TO_TENSOR)


def load_cifar10(root):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    return datasets.CIFAR10(root, train=True, download=False, transform=transform)


def make_split(force: bool = False) -> dict:
    """Create (once) a fixed permutation of the 60k training images into train and validation."""
    if SPLIT_FILE.exists() and not force:
        return json.loads(SPLIT_FILE.read_text())
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    perm = np.random.default_rng(SEED).permutation(60000).tolist()
    split = {"seed": SEED, "val": sorted(perm[:VAL_SIZE]), "train": sorted(perm[VAL_SIZE:])}
    SPLIT_FILE.write_text(json.dumps(split))
    return split


def get_subsets():
    split = make_split()
    full = load_mnist(train=True)
    return Subset(full, split["train"]), Subset(full, split["val"]), load_mnist(train=False)


def loader(dataset, batch_size: int, shuffle: bool, seed: int = SEED, num_workers: int = 0):
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=gen,
                      num_workers=num_workers, drop_last=shuffle)
