"""Score the final RGB images in a blind packet with a trusted Airbench96 export."""

import argparse
import base64
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from results.cifar10_pilot.blind_hal import read_json, write_csv, write_json
from src.utils import gpu_lock, run_info


CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def load_packet(folder):
    html = (folder / "review.html").read_text(encoding="utf-8")
    encoded = re.search(r'<script id="packet" type="application/json">(.*?)</script>', html, flags=re.S)
    if not encoded:
        raise ValueError("The review HTML does not contain the image packet.")
    packet = json.loads(encoded[1])
    run = read_json(folder / "run.json")
    images = packet["images"]
    digest = hashlib.sha256(json.dumps(images).encode()).hexdigest()[:16]
    if (packet["packet_id"] != digest or run["packet_id"] != digest or len(images) != run["sample_count"]
            or len({item["id"] for item in images}) != len(images) or packet["labels"][:-1] != CIFAR10_CLASSES):
        raise ValueError("The image packet does not match its generation record or class order.")
    pixels = []
    for item in images:
        raw = base64.b64decode(item["png"], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if image.mode != "RGB" or image.size != (32, 32):
                raise ValueError(f"Expected a 32 × 32 RGB PNG: {item['id']}")
            pixels.append(np.asarray(image))
    return digest, [item["id"] for item in images], torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).float() / 255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet_dir", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--source", required=True, choices=("team", "upstream-local"))
    parser.add_argument("--outputs", choices=("logits", "probabilities"), default="logits")
    args = parser.parse_args()
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    training = None
    if args.source == "upstream-local":
        training = read_json(args.checkpoint.with_suffix(".json"))
        if training["smoke"] or training["checkpoint_sha256"] != checkpoint_hash or args.outputs != "logits":
            raise ValueError("The upstream source requires its verified formal checkpoint and logits output.")
    packet_id, ids, pixels = load_packet(args.packet_dir)
    with gpu_lock("Airbench96 blind RGB inference"), torch.inference_mode():
        if not torch.cuda.is_available():
            raise RuntimeError("The Airbench96 export requires CUDA for its FP16 inference.")
        started = time.perf_counter()
        info = run_info()
        info["cuda_free_start_mib"] = torch.cuda.mem_get_info()[0] // 2**20
        model = torch.jit.load(str(args.checkpoint), map_location="cuda").eval()
        batches = []
        for batch in pixels.split(32):
            scores = model(batch.cuda()).float()
            if scores.shape != (len(batch), len(CIFAR10_CLASSES)) or not torch.isfinite(scores).all():
                raise RuntimeError("Airbench96 returned invalid class scores.")
            if args.outputs == "probabilities":
                if not torch.all((scores >= 0) & (scores <= 1)) or not torch.allclose(
                        scores.sum(1), torch.ones(len(batch), device=scores.device), atol=1e-4, rtol=0):
                    raise RuntimeError("The probability output does not sum to one.")
            else:
                scores = scores.softmax(dim=1)
            batches.append(scores.cpu())
        confidence, top = torch.cat(batches).max(1)
        info["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        info["cuda_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 2)
        info["cuda_free_end_mib"] = torch.cuda.mem_get_info()[0] // 2**20
        info["elapsed_seconds"] = round(time.perf_counter() - started, 2)

    rows = [{"packet_id": packet_id, "image_id": image_id, "predicted_class": CIFAR10_CLASSES[index],
             "top1_confidence": value} for image_id, index, value in zip(ids, top.tolist(), confidence.tolist())]
    output = args.packet_dir / f"airbench96_{args.source}_predictions.csv"
    write_csv(output, rows)
    info.update(packet_id=packet_id, sample_count=len(rows), checkpoint=args.checkpoint.as_posix(),
                checkpoint_sha256=checkpoint_hash, model_source=args.source, model_outputs=args.outputs,
                input="float32 RGB NCHW 32x32 [0,1], from the blinded PNGs", training_record=training,
                predictions_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    write_json(output.with_suffix(".json"), info)
    print(f"Saved {len(rows)} predictions and their highest confidence to {output}.")


if __name__ == "__main__":
    main()
