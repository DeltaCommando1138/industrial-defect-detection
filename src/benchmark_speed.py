"""Measure real inference speed for the full model vs. the truncated layer2
probe baseline, and persist the result to JSON. No hardcoded timing numbers --
run this to regenerate results/speed_benchmark.json whenever the model,
probe, or hardware changes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from evaluate import load_model
from probe_encoder import extract_features
from report_probe_baseline import load_layer2_probe
from train import choose_device


def benchmark(fn, images: torch.Tensor, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn(images)
    start = time.perf_counter()
    for _ in range(iters):
        fn(images)
    return (time.perf_counter() - start) / iters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--probe-checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", default="results/speed_benchmark.json")
    args = parser.parse_args()

    device = choose_device()
    print(f"device={device}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = load_model(checkpoint, device)
    probe = load_layer2_probe(Path(args.probe_checkpoint), device)

    images = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=device)

    def full_model_forward(x: torch.Tensor):
        with torch.inference_mode():
            return model(x)

    def truncated_layer2_forward(x: torch.Tensor):
        with torch.inference_mode():
            stem = model.stem(x)
            layer1 = model.layer1(model.maxpool(stem))
            layer2 = model.layer2(layer1)
            return probe(layer2, (args.image_size, args.image_size))

    full_model_ms = benchmark(full_model_forward, images, args.iters, args.warmup) * 1000
    baseline_ms = benchmark(truncated_layer2_forward, images, args.iters, args.warmup) * 1000

    results = {
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "device": str(device),
        "full_model_ms_per_batch": full_model_ms,
        "baseline_ms_per_batch": baseline_ms,
        "speedup": full_model_ms / baseline_ms,
    }
    print(f"full_model_ms_per_batch={full_model_ms:.2f}")
    print(f"baseline_ms_per_batch={baseline_ms:.2f}")
    print(f"speedup={results['speedup']:.2f}x")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {output_path}")


if __name__ == "__main__":
    main()
