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
    """Acquire the shared GPU lock before allocating GPU resources."""
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_file = GPU_LOCK.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise RuntimeError(f"{GPU_LOCK} exists: another run holds the GPU.") from exc
    try:
        with lock_file:
            lock_file.write(f"{owner} {datetime.now().isoformat(timespec='seconds')}\n")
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
