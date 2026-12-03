"""Generate training curves, a confusion matrix, and an ROC/PR report for one checkpoint."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import classification_metrics, evaluate_thresholds, load_model
from evaluate_product import choose_validation_threshold, collect_product_scores, product_metrics
from realiad_dataset import make_dataloader
from train import choose_device


EPOCH_LINE = re.compile(
    r"epoch=(\d+) split=(train|val)\s+loss=([\d.]+) accuracy=([\d.]+) dice=([\d.]+)"
)


def parse_training_log(log_path: Path) -> dict[str, dict[str, list[float]]]:
    """Pull per-epoch train/val loss, accuracy, and dice out of a train.py log file."""
    curves: dict[str, dict[str, list[float]]] = {
        "train": {"epoch": [], "loss": [], "accuracy": [], "dice": []},
        "val": {"epoch": [], "loss": [], "accuracy": [], "dice": []},
    }
    for line in log_path.read_text().splitlines():
        match = EPOCH_LINE.search(line)
        if not match:
            continue
        epoch, split, loss, accuracy, dice = match.groups()
        curves[split]["epoch"].append(int(epoch))
        curves[split]["loss"].append(float(loss))
        curves[split]["accuracy"].append(float(accuracy))
        curves[split]["dice"].append(float(dice))
    return curves


def parse_training_metrics_json(metrics_path: Path) -> dict[str, dict[str, list[float]]]:
    """Load per-epoch train/val metrics from train.py's --metrics-json output."""
    data = json.loads(metrics_path.read_text())
    curves: dict[str, dict[str, list[float]]] = {
        "train": {"epoch": [], "loss": [], "accuracy": [], "dice": []},
        "val": {"epoch": [], "loss": [], "accuracy": [], "dice": []},
    }
    for record in data["epochs"]:
        split = record["split"]
        curves[split]["epoch"].append(record["epoch"])
        curves[split]["loss"].append(record["loss"])
        curves[split]["accuracy"].append(record["accuracy"])
        curves[split]["dice"].append(record["dice"])
    return curves


def plot_training_curves(curves: dict, output_path: Path, name: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for metric, ax in zip(("loss", "accuracy", "dice"), axes):
        ax.plot(curves["train"]["epoch"], curves["train"][metric], label="train")
        ax.plot(curves["val"]["epoch"], curves["val"][metric], label="val")
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} over training")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(f"{name}: training curves")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def collect_classification_scores(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities, true_labels) for every test image."""
    all_probabilities = []
    all_labels = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            outputs = model(images)
            probabilities = torch.sigmoid(outputs["classification_logits"])
            all_probabilities.append(probabilities.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    return np.concatenate(all_probabilities), np.concatenate(all_labels)


def roc_and_pr_curves(
    probabilities: np.ndarray, labels: np.ndarray, thresholds: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute FPR/TPR/precision/recall at each threshold, plus AUC via trapezoid rule."""
    tpr = np.zeros_like(thresholds)
    fpr = np.zeros_like(thresholds)
    precision = np.zeros_like(thresholds)
    recall = np.zeros_like(thresholds)
    positives = labels.sum()
    negatives = len(labels) - positives

    for index, threshold in enumerate(thresholds):
        predicted = probabilities >= threshold
        tp = ((predicted == 1) & (labels == 1)).sum()
        fp = ((predicted == 1) & (labels == 0)).sum()
        fn = ((predicted == 0) & (labels == 1)).sum()
        tpr[index] = tp / max(positives, 1)
        fpr[index] = fp / max(negatives, 1)
        precision[index] = tp / max(tp + fp, 1)
        recall[index] = tpr[index]

    order = np.argsort(fpr)
    roc_auc = np.trapezoid(tpr[order], fpr[order])

    order_recall = np.argsort(recall)
    pr_auc = np.trapezoid(precision[order_recall], recall[order_recall])

    return {
        "thresholds": thresholds,
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "recall": recall,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def plot_roc_pr(
    curve_data: dict, output_path: Path, name: str, deployed_threshold: float = 0.5
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    deployed_index = int(np.argmin(np.abs(curve_data["thresholds"] - deployed_threshold)))
    deployed_fpr = curve_data["fpr"][deployed_index]
    deployed_tpr = curve_data["tpr"][deployed_index]
    deployed_precision = curve_data["precision"][deployed_index]
    deployed_recall = curve_data["recall"][deployed_index]

    order = np.argsort(curve_data["fpr"])
    axes[0].plot(curve_data["fpr"][order], curve_data["tpr"][order], marker="o", markersize=3)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.6)
    axes[0].scatter(
        [deployed_fpr], [deployed_tpr], color="red", zorder=5, s=30,
        label=f"deployed @ {deployed_threshold:g} (FPR={deployed_fpr:.3f}, TPR={deployed_tpr:.3f})",
    )
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[0].set_title(f"ROC curve (AUC={curve_data['roc_auc']:.4f})")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.3)

    order_r = np.argsort(curve_data["recall"])
    axes[1].plot(
        curve_data["recall"][order_r], curve_data["precision"][order_r], marker="o", markersize=3
    )
    axes[1].scatter(
        [deployed_recall], [deployed_precision], color="red", zorder=5, s=30,
        label=f"deployed @ {deployed_threshold:g} (recall={deployed_recall:.3f}, precision={deployed_precision:.3f})",
    )
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title(f"PR curve (AUC={curve_data['pr_auc']:.4f})")
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.suptitle(f"{name}: classification ROC / PR")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(metrics: dict, output_path: Path, name: str) -> None:
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, (ax_matrix, ax_table) = plt.subplots(
        1, 2, figsize=(9.5, 4.3), gridspec_kw={"width_ratios": [1, 0.85]}
    )

    im = ax_matrix.imshow(matrix, cmap="Blues")
    ax_matrix.set_xticks([0, 1])
    ax_matrix.set_yticks([0, 1])
    ax_matrix.set_xticklabels(["pred: OK", "pred: NG"])
    ax_matrix.set_yticklabels(["true: OK", "true: NG"])
    for i in range(2):
        for j in range(2):
            ax_matrix.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", fontsize=14)
    ax_matrix.set_title("Confusion matrix")
    fig.colorbar(im, ax=ax_matrix, fraction=0.046, pad=0.04)

    ax_table.axis("off")
    rows = [
        ("Accuracy", f"{metrics['accuracy']:.4f}"),
        ("Precision", f"{metrics['precision']:.4f}"),
        ("Recall", f"{metrics['recall']:.4f}"),
        ("F1", f"{metrics['f1']:.4f}"),
    ]
    table = ax_table.table(
        cellText=rows,
        colLabels=["Metric", "Value"],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.2)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#4c72b0")
            cell.set_text_props(color="white", weight="bold")
    ax_table.set_title("Test set metrics")

    fig.suptitle(f"{name}: test set performance", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_dice_vs_threshold(dice_by_threshold: dict[float, float], output_path: Path, name: str) -> None:
    thresholds = sorted(dice_by_threshold)
    dices = [dice_by_threshold[t] for t in thresholds]
    best_threshold = max(dice_by_threshold, key=dice_by_threshold.get)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(thresholds, dices, marker="o", markersize=3)
    ax.axvline(best_threshold, color="red", linestyle="--", alpha=0.6, label=f"best={best_threshold:.3f}")
    ax.set_xlabel("mask probability threshold")
    ax.set_ylabel("pixel Dice")
    ax.set_title(f"{name}: mask Dice vs. threshold (validation)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--metrics-json",
        default=None,
        help="Preferred: train.py's --metrics-json output (structured, no log-parsing).",
    )
    parser.add_argument(
        "--log",
        default=None,
        help="Fallback: train.py's stdout log, parsed with a regex. Used only if --metrics-json is not given.",
    )
    parser.add_argument("--name", required=True, help="Filename slug, e.g. full_model")
    parser.add_argument(
        "--display-name",
        default=None,
        help="Human-readable label for plot titles (defaults to --name).",
    )
    parser.add_argument("--category", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    display_name = args.display_name or args.name
    output_dir = Path(args.output_dir)
    training_dir = output_dir / "training"
    image_level_dir = output_dir / "image_level"
    product_level_dir = output_dir / "product_level"
    for directory in (training_dir, image_level_dir, product_level_dir):
        directory.mkdir(parents=True, exist_ok=True)

    if args.metrics_json is not None:
        curves = parse_training_metrics_json(Path(args.metrics_json))
    elif args.log is not None:
        curves = parse_training_log(Path(args.log))
    else:
        raise ValueError("Pass either --metrics-json (preferred) or --log (fallback).")
    plot_training_curves(curves, training_dir / f"{args.name}_training_curves.png", display_name)
    print(f"saved {training_dir / f'{args.name}_training_curves.png'}")

    device = choose_device()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = checkpoint.get("args", {})
    categories = args.category if args.category is not None else saved_args.get("category")
    model = load_model(checkpoint, device)

    loader_options = {"batch_size": args.batch_size, "num_workers": 0, "category": categories}
    validation_loader = make_dataloader("val", **loader_options)
    test_loader = make_dataloader("test", **loader_options)

    # --- image level (per camera view) ---
    mask_thresholds = [round(value / 100, 2) for value in range(5, 96, 5)]
    validation_dice, _ = evaluate_thresholds(model, validation_loader, device, mask_thresholds)
    plot_dice_vs_threshold(
        validation_dice, image_level_dir / f"{args.name}_dice_vs_threshold.png", display_name
    )
    print(f"saved {image_level_dir / f'{args.name}_dice_vs_threshold.png'}")

    best_mask_threshold = max(validation_dice, key=validation_dice.get)
    _, test_classification = evaluate_thresholds(model, test_loader, device, [best_mask_threshold])
    plot_confusion_matrix(
        test_classification, image_level_dir / f"{args.name}_confusion_matrix.png", display_name
    )
    print(f"saved {image_level_dir / f'{args.name}_confusion_matrix.png'}")

    image_probabilities, image_labels = collect_classification_scores(model, test_loader, device)
    sweep_thresholds = np.linspace(0.0, 1.0, 101)
    image_curve_data = roc_and_pr_curves(image_probabilities, image_labels, sweep_thresholds)
    plot_roc_pr(image_curve_data, image_level_dir / f"{args.name}_roc_pr.png", display_name)
    print(f"saved {image_level_dir / f'{args.name}_roc_pr.png'}")

    # --- product level (max of each product's camera views) ---
    validation_products = collect_product_scores(model, validation_loader, device)
    test_products = collect_product_scores(model, test_loader, device)

    best_product_threshold, _ = choose_validation_threshold(validation_products)
    test_product_metrics = product_metrics(test_products, best_product_threshold)
    plot_confusion_matrix(
        test_product_metrics, product_level_dir / f"{args.name}_confusion_matrix.png", display_name
    )
    print(f"saved {product_level_dir / f'{args.name}_confusion_matrix.png'}")

    print(f"\nimage_roc_auc={image_curve_data['roc_auc']:.4f}")
    print(f"image_pr_auc={image_curve_data['pr_auc']:.4f}")
    print(
        f"image_test_dice_at_best_threshold={validation_dice[best_mask_threshold]:.4f} "
        f"(threshold={best_mask_threshold:.3f})"
    )
    print(f"product_best_threshold={best_product_threshold:.6f}")


if __name__ == "__main__":
    main()
