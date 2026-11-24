"""Small helpers: seeding, the shared GPU lock, and run logs under results/."""
import contextlib
import json
import platform
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch

from .config import GPU_LOCK


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@contextlib.contextmanager
def gpu_lock(owner: str):
    """Only one agent trains on the GPU at a time (see AGENTS.md)."""
    if GPU_LOCK.exists():
        raise RuntimeError(f"{GPU_LOCK} exists: another run holds the GPU. Content: {GPU_LOCK.read_text()}")
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    GPU_LOCK.write_text(f"{owner} {datetime.now().isoformat(timespec='seconds')}\n")
    try:
        yield
    finally:
        GPU_LOCK.unlink(missing_ok=True)


def run_info(extra: dict | None = None) -> dict:
    info = {
        "command": " ".join(sys.argv),
        "started": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    if extra:
        info.update(extra)
    return info


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
