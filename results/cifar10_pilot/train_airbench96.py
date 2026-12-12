"""Train a fallback Airbench96 judge from the pinned upstream source."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torchvision.datasets import CIFAR10

from results.cifar10_pilot.blind_hal import read_json
from src.utils import Timer, gpu_lock, run_info, seed_everything, write_json


UPSTREAM_COMMIT = "4c1b6d1e3889b037efadcfd5c0ea65b246592362"
ROOT = Path(__file__).resolve().parents[2]


class Judge(nn.Module):
    def __init__(self, net, infer, mean, std):
        super().__init__()
        self.net = net
        self.infer = infer
        self.register_buffer("mean", mean.reshape(1, 3, 1, 1).half().cuda())
        self.register_buffer("std", std.reshape(1, 3, 1, 1).half().cuda())

    def forward(self, rgb):
        images = rgb.half().contiguous(memory_format=torch.channels_last)
        inputs = SimpleNamespace(images=images, normalize=lambda x: (x - self.mean) / self.std)
        return self.infer(self.net, inputs, tta_level=2).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    upstream = ROOT / ".cache" / "cifar10-airbench-upstream"
    actual = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if actual != UPSTREAM_COMMIT:
        raise ValueError("The Airbench source revision does not match the training protocol.")
    sys.path.insert(0, str(upstream))
    import airbench
    from airbench.lib_airbench96 import hyp
    from airbench.utils import CIFAR_MEAN, CIFAR_STD

    split = read_json(ROOT / "data/splits/cifar10_split.json")["airbench96"]
    work = ROOT / ".cache" / "cifar10-airbench-local"
    data = work / "cifar10"
    data.mkdir(parents=True, exist_ok=True)
    dataset = CIFAR10(ROOT / "data/raw", train=True, download=False)
    for cache_name, partition in [("train.pt", "train_indices"), ("test.pt", "validation_indices")]:
        start, stop = split[partition]
        # The upstream loader looks for the external validation data under the filename test.pt.
        torch.save({"images": torch.from_numpy(dataset.data[start:stop]),
                    "labels": torch.tensor(dataset.targets[start:stop]), "classes": dataset.classes}, data / cache_name)

    dest = work / "airbench96_smoke.pt" if args.smoke else ROOT / "checkpoints/cifar10_airbench96_upstream_seed0.pt"
    if dest.exists():
        raise FileExistsError(f"The destination already has a checkpoint: {dest}")
    if not torch.cuda.is_available():
        raise RuntimeError("The upstream Airbench96 training recipe requires CUDA.")

    epochs = 0.1 if args.smoke else hyp["opt"]["train_epochs"]
    os.chdir(work)  # Resolve the upstream relative validation loader path inside the project cache.
    try:
        with gpu_lock("Upstream Airbench96 classifier training"), Timer() as timer:
            seed_everything(split["training_seed"])
            info = run_info()
            train = airbench.CifarLoader("cifar10", train=True, batch_size=args.batch_size, aug=hyp["aug"], altflip=True)
            net = airbench.train96(train_loader=train, epochs=epochs)
            val = airbench.CifarLoader("cifar10", train=False, batch_size=2000)
            val_logits = airbench.infer(net, val, tta_level=2).float()
            if not torch.isfinite(val_logits).all():
                raise RuntimeError("Airbench produced non-finite validation logits.")
            accuracy = (val_logits.argmax(1) == val.labels).float().mean().item()
            judge = Judge(net.eval(), airbench.infer, CIFAR_MEAN, CIFAR_STD).eval()
            traced = torch.jit.trace(judge, val.images[:4].float())
            torch.testing.assert_close(traced(val.images[:7].float()), val_logits[:7], rtol=2e-3, atol=2e-3)
            dest.parent.mkdir(parents=True, exist_ok=True)
            traced.save(str(dest))
            info["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
    finally:
        os.chdir(ROOT)

    info.update(upstream_commit=UPSTREAM_COMMIT, split=split, batch_size=args.batch_size, epochs=epochs,
                tta_level=2, normalization_mean=CIFAR_MEAN.tolist(), normalization_std=CIFAR_STD.tolist(),
                validation_accuracy=accuracy, total_seconds=timer.seconds, smoke=args.smoke,
                checkpoint=dest.relative_to(ROOT).as_posix(), checkpoint_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    write_json(dest.with_suffix(".json"), info)
    print(f"Saved Airbench96 judge with validation accuracy {accuracy:.4f} in {timer.seconds:.2f}s.")


if __name__ == "__main__":
    main()
