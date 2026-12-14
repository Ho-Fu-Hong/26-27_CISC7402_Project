"""Paths, seeds and default hyperparameters shared by all scripts."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLIT_DIR = DATA_DIR / "splits"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
GPU_LOCK = RESULTS_DIR / "GPU.lock"

SEED = 0
NUM_CLASSES = 10
NULL_CLASS = NUM_CLASSES  # label used for the unconditional branch
VAL_SIZE = 5000
MNIST_RGB = ("mnist_rgb", "mnist_color")
IMAGE_SHAPES = {"mnist": (1, 28, 28), "fashionmnist": (1, 28, 28),
                **{name: (3, 28, 28) for name in MNIST_RGB},
                "cifar10": (3, 32, 32), "svhn": (3, 32, 32)}
OBJECT_DATASETS = ("cifar10", "fashionmnist")


@dataclass
class DiffusionConfig:
    # T = 500 and a linear schedule follow the MNIST setup of Aithal et al. (2024), Appendix A.3.
    timesteps: int = 500
    beta_start: float = 1e-4
    beta_end: float = 0.02
    p_uncond: float = 0.1  # condition dropout for classifier-free guidance
    base_channels: int = 64
    dataset: str = "mnist"

    @property
    def image_shape(self):
        return IMAGE_SHAPES[self.dataset]
