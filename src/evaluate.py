"""Evaluate a saved single-view checkpoint without updating its weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from model import RealIADSingleViewModel
from realiad_dataset import make_dataloader
from train import choose_device


def load_model(checkpoint: dict, device: torch.device) -> RealIADSingleViewModel:
    """Rebuild the stable model architecture and load its saved parameters."""
    model = RealIADSingleViewModel(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


def classification_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | int]:
    """Return a confusion matrix and its standard binary metrics."""
    total = tp + fp + fn + tn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": (tp + tn) / max(total, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
    }


def evaluate_thresholds(
    model: RealIADSingleViewModel,
    loader,
    device: torch.device,
    mask_thresholds: list[float],
) -> tuple[dict[float, float], dict[str, float | int]]:
    """Measure pooled mask Dice and image classification at fixed thresholds."""
    mask_counts = {
        threshold: {"tp": 0, "fp": 0, "fn": 0}
        for threshold in mask_thresholds
    }
    classification_tp = classification_fp = 0
    classification_fn = classification_tn = 0

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device).bool()
            targets = batch["mask"].to(device) >= 0.5
            outputs = model(images)

            predicted_labels = outputs["classification_logits"] >= 0
            classification_tp += (predicted_labels & labels).sum().item()
            classification_fp += (predicted_labels & ~labels).sum().item()
            classification_fn += (~predicted_labels & labels).sum().item()
            classification_tn += (~predicted_labels & ~labels).sum().item()

            probabilities = torch.sigmoid(outputs["mask_logits"])
            for threshold in mask_thresholds:
                predicted_masks = probabilities >= threshold
                counts = mask_counts[threshold]
                counts["tp"] += (predicted_masks & targets).sum().item()
                counts["fp"] += (predicted_masks & ~targets).sum().item()
                counts["fn"] += (~predicted_masks & targets).sum().item()

    dice_by_threshold = {
        threshold: (2 * counts["tp"] + 1)
        / (2 * counts["tp"] + counts["fp"] + counts["fn"] + 1)
        for threshold, counts in mask_counts.items()
    }
    image_metrics = classification_metrics(
        classification_tp,
        classification_fp,
        classification_fn,
        classification_tn,
    )
    return dice_by_threshold, image_metrics


def print_classification(name: str, metrics: dict[str, float | int]) -> None:
    """Print a compact, machine-readable classification report."""
    print(
        f"{name}_confusion="
        f"TP:{metrics['tp']} FP:{metrics['fp']} "
        f"FN:{metrics['fn']} TN:{metrics['tn']}"
    )
    for metric in ("accuracy", "precision", "recall", "specificity", "f1"):
        print(f"{name}_{metric}={metrics[metric]:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--category", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument(
        "--results-json",
        default=None,
        help="If set, write this run's computed metrics to this path as JSON.",
    )
    parser.add_argument(
        "--method-name",
        default=None,
        help="Label to store alongside the results (for later table-building).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = choose_device()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = checkpoint.get("args", {})
    categories = args.category if args.category is not None else saved_args.get("category")
    data_root = args.data_root if args.data_root is not None else saved_args.get("data_root")
    image_size = (
        args.image_size
        if args.image_size is not None
        else saved_args.get("image_size", 256)
    )
    model = load_model(checkpoint, device)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "category": categories,
        "data_root": data_root,
        "image_size": image_size,
    }
    validation_loader = make_dataloader("val", **loader_options)
    test_loader = make_dataloader("test", **loader_options)
    thresholds = [round(value / 100, 2) for value in range(10, 91, 5)]
    thresholds += [0.925, 0.95, 0.975, 0.99, 0.995, 0.999]

    validation_dice, validation_classification = evaluate_thresholds(
        model, validation_loader, device, thresholds
    )
    best_threshold = max(validation_dice, key=validation_dice.get)
    test_dice, test_classification = evaluate_thresholds(
        model, test_loader, device, [best_threshold]
    )

    print(f"device={device}")
    print(f"validation_mask_threshold={best_threshold:.3f}")
    print(f"validation_dice={validation_dice[best_threshold]:.4f}")
    print_classification("validation_image", validation_classification)
    print(f"test_mask_threshold={best_threshold:.3f}")
    print(f"test_dice={test_dice[best_threshold]:.4f}")
    print_classification("test_image", test_classification)

    if args.results_json is not None:
        results = {
            "method_name": args.method_name or Path(args.checkpoint).stem,
            "checkpoint": str(args.checkpoint),
            "test_dice": test_dice[best_threshold],
            "test_accuracy": test_classification["accuracy"],
            "test_f1": test_classification["f1"],
            "test_precision": test_classification["precision"],
            "test_recall": test_classification["recall"],
            "test_tp": test_classification["tp"],
            "test_fp": test_classification["fp"],
            "test_fn": test_classification["fn"],
            "test_tn": test_classification["tn"],
        }
        results_path = Path(args.results_json)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(results, indent=2))
        print(f"\nsaved results to {results_path}")


if __name__ == "__main__":
    main()
