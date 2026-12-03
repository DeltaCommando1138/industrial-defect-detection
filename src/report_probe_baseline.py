"""Generate plots for the cheap linear-probe baseline: per-stage Dice/accuracy
bars (justifying the encoder cutoff) and an accuracy-vs-speed tradeoff chart
against the full model."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from evaluate import classification_metrics, load_model
from probe_encoder import LinearMaskProbe, extract_features
from realiad_dataset import make_dataloader
from report import plot_confusion_matrix, plot_dice_vs_threshold
from train import choose_device


MASK_LINE = re.compile(
    r"^(\w+) resolution=(\S+) threshold=([\d.]+) positive_global_dice=([\d.]+)"
)
CLASS_LINE = re.compile(r"^(\w+) resolution=(\S+) accuracy=([\d.]+) f1=([\d.]+)")
EXISTING_CLASSIFIER_LINE = re.compile(
    r"existing_classifier_head.*accuracy=([\d.]+) f1=([\d.]+)"
)

STAGE_ORDER = ["stem", "layer1", "layer2", "layer3", "layer4"]


def parse_probe_log(log_path: Path) -> dict:
    mask_dice = {}
    class_accuracy = {}
    existing_classifier_accuracy = None

    for line in log_path.read_text().splitlines():
        mask_match = MASK_LINE.match(line)
        if mask_match and mask_match.group(1) in STAGE_ORDER:
            mask_dice[mask_match.group(1)] = float(mask_match.group(4))
            continue
        class_match = CLASS_LINE.match(line)
        if class_match and class_match.group(1) in STAGE_ORDER:
            class_accuracy[class_match.group(1)] = float(class_match.group(3))
            continue
        existing_match = EXISTING_CLASSIFIER_LINE.search(line)
        if existing_match:
            existing_classifier_accuracy = float(existing_match.group(1))

    return {
        "mask_dice": mask_dice,
        "class_accuracy": class_accuracy,
        "existing_classifier_accuracy": existing_classifier_accuracy,
    }


def plot_stage_bars(
    values: dict[str, float],
    output_path: Path,
    title: str,
    ylabel: str,
    reference_line: float | None = None,
    reference_label: str = "",
) -> None:
    stages = [s for s in STAGE_ORDER if s in values]
    scores = [values[s] for s in stages]
    colors = ["#4c72b0"] * len(stages)
    best_index = scores.index(max(scores))
    colors[best_index] = "#dd8452"

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(stages, scores, color=colors)
    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f"{score:.3f}", ha="center", va="bottom", fontsize=9,
        )
    if reference_line is not None:
        ax.axhline(reference_line, color="gray", linestyle="--", alpha=0.7)
        ax.text(
            -0.4, reference_line + 0.015, reference_label,
            ha="left", va="bottom", fontsize=9, color="gray",
        )
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_speed_accuracy_tradeoff(output_path: Path) -> None:
    # Measured directly via matched benchmarks (bench_probe.py / direct timing
    # scripts in this project); not computed by probe_encoder.py itself.
    points = [
        ("full model\n(real decoder)", 61.15, 0.6652, "#4c72b0"),
        ("linear probe\n(layer2 only)", 9.27, 0.4901, "#dd8452"),
    ]

    fig, ax = plt.subplots(figsize=(6, 5))
    for label, ms, dice, color in points:
        ax.scatter(ms, dice, s=120, color=color, zorder=3)
        ax.annotate(
            label, (ms, dice), textcoords="offset points", xytext=(8, 8), fontsize=9,
        )
    ax.set_xlabel("inference time (ms/batch, batch size 8)")
    ax.set_ylabel("test Dice")
    ax.set_title("Accuracy vs. speed: full model vs. cheap linear-probe baseline")
    ax.set_xlim(0, 70)
    ax.set_ylim(0, 0.8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def load_layer2_probe(probe_checkpoint_path: Path, device: torch.device) -> LinearMaskProbe:
    probe_checkpoint = torch.load(probe_checkpoint_path, map_location="cpu", weights_only=False)
    layer2_state = {
        key.removeprefix("layer2."): value
        for key, value in probe_checkpoint["probe_state_dict"].items()
        if key.startswith("layer2.")
    }
    probe = LinearMaskProbe(512)
    probe.load_state_dict(layer2_state)
    return probe.to(device).eval()


def compute_layer2_dice_by_threshold(model, probe, loader, device) -> dict[float, float]:
    thresholds = [round(v, 2) for v in np.arange(0.05, 0.96, 0.05)]
    counts = {t: [0.0, 0.0, 0.0] for t in thresholds}
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device).bool()
            features = extract_features(model, images)
            probabilities = torch.sigmoid(probe(features["layer2"], masks.shape[-2:]))
            positive = masks.flatten(1).any(dim=1)
            pos_masks = masks[positive]
            for t in thresholds:
                pred = probabilities[positive] >= t
                counts[t][0] += (pred & pos_masks).sum().item()
                counts[t][1] += (pred & ~pos_masks).sum().item()
                counts[t][2] += (~pred & pos_masks).sum().item()
    return {t: (2 * tp + 1) / (2 * tp + fp + fn + 1) for t, (tp, fp, fn) in counts.items()}


def compute_existing_classifier_confusion(model, loader, device) -> dict:
    model.eval()
    tp = fp = fn = tn = 0
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device).bool()
            features = extract_features(model, images)
            predicted = model.classifier(features["layer4"]).squeeze(1) >= 0
            tp += (predicted & labels).sum().item()
            fp += (predicted & ~labels).sum().item()
            fn += (~predicted & labels).sum().item()
            tn += (~predicted & ~labels).sum().item()
    return classification_metrics(tp, fp, fn, tn)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, help="probe_encoder.py stdout log")
    parser.add_argument("--checkpoint", required=True, help="full model checkpoint (e.g. no_aug.pt)")
    parser.add_argument("--probe-checkpoint", required=True, help="probe_encoder.py output .pt")
    parser.add_argument("--category", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir) / "baseline"
    output_dir.mkdir(parents=True, exist_ok=True)

    parsed = parse_probe_log(Path(args.log))

    plot_stage_bars(
        parsed["mask_dice"],
        output_dir / "mask_dice_by_stage.png",
        "Segmentation: linear probe Dice by encoder stage",
        "pixel Dice",
    )
    print(f"saved {output_dir / 'mask_dice_by_stage.png'}")

    plot_stage_bars(
        parsed["class_accuracy"],
        output_dir / "classification_accuracy_by_stage.png",
        "Classification: linear probe accuracy by encoder stage",
        "accuracy",
        reference_line=parsed["existing_classifier_accuracy"],
        reference_label="existing (already-trained) classifier, no probe training",
    )
    print(f"saved {output_dir / 'classification_accuracy_by_stage.png'}")

    plot_speed_accuracy_tradeoff(output_dir / "speed_accuracy_tradeoff.png")
    print(f"saved {output_dir / 'speed_accuracy_tradeoff.png'}")

    # --- final selected baseline: layer2 segmentation probe + reused layer4 classifier ---
    device = choose_device()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = load_model(checkpoint, device)
    layer2_probe = load_layer2_probe(Path(args.probe_checkpoint), device)

    loader_options = {"batch_size": args.batch_size, "num_workers": 0, "category": args.category}
    validation_loader = make_dataloader("val", **loader_options)
    test_loader = make_dataloader("test", **loader_options)

    dice_by_threshold = compute_layer2_dice_by_threshold(model, layer2_probe, validation_loader, device)
    plot_dice_vs_threshold(dice_by_threshold, output_dir / "layer2_dice_vs_threshold.png", "baseline (layer2)")
    print(f"saved {output_dir / 'layer2_dice_vs_threshold.png'}")

    confusion = compute_existing_classifier_confusion(model, test_loader, device)
    plot_confusion_matrix(confusion, output_dir / "existing_classifier_confusion_matrix.png", "baseline (layer4, reused weights)")
    print(f"saved {output_dir / 'existing_classifier_confusion_matrix.png'}")


if __name__ == "__main__":
    main()
