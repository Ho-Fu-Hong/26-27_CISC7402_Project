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
VALIDATION_SEED = SEED + 1_000
PROBE_TRAIN_SEED = SEED + 2_000
NUM_CLASSES = 10
VALIDATION_CLONE_SEED = VALIDATION_SEED + 2 * NUM_CLASSES + 1
NULL_CLASS = NUM_CLASSES  # label used for the unconditional branch
VAL_SIZE = 5000


@dataclass
class DiffusionConfig:
    # Appendix A.3 of the mode interpolation paper specifies T = 500 for MNIST.
    # The linear beta schedule is a project setting.
    timesteps: int = 500
    beta_start: float = 1e-4
    beta_end: float = 0.02
    p_uncond: float = 0.1  # condition dropout for classifier-free guidance
    base_channels: int = 64


@dataclass
class SignalConfig:
    hal_window: int = 10           # x0-hat variance window that ends at the current step
    checkpoint_every: int = 10     # record signals and features every N steps
    perturb_count: int = 4         # copies of x_t for perturbation sensitivity
    perturb_scale: float = 0.05    # std of the perturbation added to x_t
