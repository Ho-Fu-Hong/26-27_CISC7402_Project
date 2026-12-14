"""Real images for the generator and fixed evaluation splits for the judges."""
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.datasets.utils import check_integrity, download_url

from .config import MNIST_RGB, RAW_DIR, SEED, SPLIT_DIR, VAL_SIZE

SPLIT_FILE = SPLIT_DIR / "mnist_split.json"

# All inputs use [-1, 1]. RGB judges apply their own normalization inside forward.
TO_TENSOR = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])


class RGBDigits(Dataset):
    """Keep one color per original index, independent of labels, epoch and loader order."""

    def __init__(self, source, colored, train):
        self.source = source
        self.targets = source.targets
        self.colors = None
        if colored:
            rng = np.random.default_rng([SEED, 7402, int(train)])
            # Uniform hue, HSV saturation 0.8 and value 1. One channel always
            # retains the exact grayscale foreground, including antialiased edges.
            hue = rng.uniform(0, 6, size=(len(source), 1))
            k = (hue + np.array([0, 4, 2])) % 6
            rgb = 1 - 0.8 * np.clip(np.minimum(k, 4 - k), 0, 1)
            self.colors = torch.tensor(rgb, dtype=torch.float32)[:, :, None, None]

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        gray, label = self.source[index]
        if self.colors is None:
            return gray.expand(3, -1, -1), label
        return (gray + 1) * self.colors[index] - 1, label


def load_mnist(train: bool, dataset="mnist"):
    if dataset in MNIST_RGB:
        return RGBDigits(load_mnist(train), dataset == "mnist_color", train)
    cls = {"mnist": datasets.MNIST, "fashionmnist": datasets.FashionMNIST}[dataset]
    if dataset == "fashionmnist":
        raw = RAW_DIR / "FashionMNIST" / "raw"
        for filename, md5 in cls.resources:
            if not (raw / filename.removesuffix(".gz")).exists():
                download_url("https://storage.googleapis.com/tensorflow/tf-keras-datasets/" + filename,
                             raw, filename, md5)
    return cls(RAW_DIR, train=train, download=True, transform=TO_TENSOR)


def make_split(force: bool = False) -> dict:
    """Create (once) a fixed permutation of the 60k training images into train and validation."""
    if SPLIT_FILE.exists() and not force:
        return json.loads(SPLIT_FILE.read_text())
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    perm = np.random.default_rng(SEED).permutation(60000).tolist()
    split = {"seed": SEED, "val": sorted(perm[:VAL_SIZE]), "train": sorted(perm[VAL_SIZE:])}
    SPLIT_FILE.write_text(json.dumps(split))
    return split


def load_cifar10(train: bool):
    return datasets.CIFAR10(RAW_DIR, train=train, download=True, transform=TO_TENSOR)


def load_svhn(train: bool):
    split = "train" if train else "test"
    url, filename, md5 = datasets.SVHN.split_list[split]
    if not check_integrity(RAW_DIR / filename, md5):
        download_url(url.replace("http:", "https:"), RAW_DIR, filename, md5)
    # torchvision maps the original label 10 to 0 and stores RGB pixels as NCHW.
    return datasets.SVHN(RAW_DIR, split=split, transform=TO_TENSOR)


def rgb_test_split(dataset):
    """Reserve 500 examples per class for calibration, even for unbalanced SVHN."""
    test = {"cifar10": load_cifar10, "svhn": load_svhn}[dataset](train=False)
    labels = np.asarray(test.labels if dataset == "svhn" else test.targets)
    rng = np.random.default_rng(SEED)
    groups = [rng.permutation(np.flatnonzero(labels == c)) for c in range(10)]
    cut = VAL_SIZE // 10
    calibration = np.sort(np.concatenate([group[:cut] for group in groups]))
    held_out = np.setdiff1d(np.arange(len(labels)), calibration)
    return Subset(test, calibration.tolist()), Subset(test, held_out.tolist())


def get_subsets(dataset="mnist"):
    if dataset in ("cifar10", "svhn"):
        load = load_svhn if dataset == "svhn" else load_cifar10
        return load(train=True), *rgb_test_split(dataset)
    # All 28x28 variants use the same fixed 60k permutation.
    split = make_split()
    full = load_mnist(True, dataset)
    return Subset(full, split["train"]), Subset(full, split["val"]), load_mnist(False, dataset)


def loader(dataset, batch_size: int, shuffle: bool, seed: int = SEED, num_workers: int = 0):
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=gen,
                      num_workers=num_workers, drop_last=shuffle)
