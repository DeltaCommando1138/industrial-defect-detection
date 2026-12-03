"""Inspect whether segmentation boundary errors align with visible image edges,
and how much Dice/F1 improves once a few pixels of boundary tolerance are allowed."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from evaluate import load_model
from realiad_dataset import IMAGENET_MEAN, IMAGENET_STD, make_dataloader
from train import choose_device


def erode(mask: torch.Tensor, radius: int = 1) -> torch.Tensor:
    kernel = 2 * radius + 1
    return (-F.max_pool2d(-mask.float(), kernel, stride=1, padding=radius)).bool()


def boundary(mask: torch.Tensor) -> torch.Tensor:
    return mask & ~erode(mask)


def dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius == 0:
        return mask
    kernel = 2 * radius + 1
    return F.max_pool2d(mask.float(), kernel, stride=1, padding=radius).bool()


def matched_f1(prediction: torch.Tensor, target: torch.Tensor, radius: int) -> float:
    """F1 between two boundaries, counting a match within `radius` pixels as correct."""
    matched_prediction = (prediction & dilate(target, radius)).sum().item()
    matched_target = (target & dilate(prediction, radius)).sum().item()
    precision = matched_prediction / max(prediction.sum().item(), 1)
    recall = matched_target / max(target.sum().item(), 1)
    return 2 * precision * recall / max(precision + recall, 1e-12)


def dice_score(prediction: torch.Tensor, target: torch.Tensor) -> float:
    tp = (prediction & target).sum().item()
    fp = (prediction & ~target).sum().item()
    fn = (~prediction & target).sum().item()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def gradient_map(image: torch.Tensor) -> torch.Tensor:
    """Return normalized grayscale Sobel edge magnitude for one CHW image."""
    mean = IMAGENET_MEAN.to(image.device)
    std = IMAGENET_STD.to(image.device)
    rgb = image * std + mean
    gray = (0.2989 * rgb[0:1] + 0.5870 * rgb[1:2] + 0.1140 * rgb[2:3]).unsqueeze(0)
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=image.device,
    ).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(-1, -2)
    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    magnitude = torch.sqrt(gx.square() + gy.square())[0]
    return magnitude / magnitude.amax().clamp_min(1e-8)


def select_examples(records: list[dict], count: int) -> dict[str, list[dict]]:
    good = sorted(records, key=lambda row: row["boundary_exact"], reverse=True)
    one_pixel = sorted(
        records, key=lambda row: row["boundary_r1"] - row["boundary_exact"], reverse=True,
    )
    far = sorted(records, key=lambda row: (row["boundary_r4"], row["dice"]))
    return {
        "good exact boundary": good[:count],
        "mostly one-pixel off": one_pixel[:count],
        "far or wrong shape": far[:count],
    }


def save_montage(groups: dict[str, list[dict]], output_path: Path) -> None:
    columns = max(len(values) for values in groups.values())
    figure, axes = plt.subplots(len(groups), columns, figsize=(4 * columns, 4 * len(groups)))
    axes = np.atleast_2d(axes)
    for row_index, (label, records) in enumerate(groups.items()):
        for column_index in range(columns):
            axis = axes[row_index, column_index]
            axis.axis("off")
            if column_index >= len(records):
                continue
            record = records[column_index]
            image = record["image"]
            true_boundary = record["true_boundary"]
            predicted_boundary = record["predicted_boundary"]
            overlay = image.copy()
            overlay[true_boundary] = [0.0, 1.0, 0.0]
            overlay[predicted_boundary] = [1.0, 0.0, 0.0]
            both = true_boundary & predicted_boundary
            overlay[both] = [1.0, 1.0, 0.0]
            axis.imshow(overlay)
            axis.set_title(
                f"{label}\n"
                f"Dice={record['dice']:.2f} B0={record['boundary_exact']:.2f} "
                f"B1={record['boundary_r1']:.2f}\n"
                f"edge ratio={record['edge_ratio']:.2f}"
            )
    figure.suptitle("Green=true boundary, red=prediction, yellow=exact match", fontsize=14)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_boundary_f1_vs_radius(
    pooled_f1_by_radius: dict[int, float], output_path: Path
) -> None:
    radii = sorted(pooled_f1_by_radius)
    scores = [pooled_f1_by_radius[r] for r in radii]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(radii, scores, marker="o")
    for r, score in zip(radii, scores):
        ax.annotate(f"{score:.3f}", (r, score), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("boundary tolerance (pixels)")
    ax.set_ylabel("pooled boundary F1")
    ax.set_title("How much does boundary F1 improve with a few pixels of tolerance?")
    ax.set_xticks(radii)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def size_bucket(record: dict) -> str:
    pixels = record["mask_pixels"]
    if pixels <= 64:
        return "tiny_1_64"
    if pixels <= 128:
        return "small_65_128"
    if pixels <= 256:
        return "medium_129_256"
    return "large_257_plus"


def plot_dice_by_size(records: list[dict], output_path: Path) -> None:
    order = ["tiny_1_64", "small_65_128", "medium_129_256", "large_257_plus"]
    labels = ["tiny\n(1-64px)", "small\n(65-128px)", "medium\n(129-256px)", "large\n(257+px)"]
    buckets = {name: [] for name in order}
    for record in records:
        buckets[size_bucket(record)].append(record["dice"])
    means = [np.mean(buckets[name]) if buckets[name] else 0.0 for name in order]
    counts = [len(buckets[name]) for name in order]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, means, color="#4c72b0")
    for bar, mean, count in zip(bars, means, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
            f"{mean:.3f}\n(n={count})", ha="center", va="bottom", fontsize=9,
        )
    ax.set_ylabel("mean Dice")
    ax.set_title("Segmentation Dice by true defect size")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_error_breakdown(breakdown: dict[str, float], output_path: Path) -> None:
    labels = ["missed near\nboundary", "missed deep\ninterior", "false alarm near\nboundary", "false alarm\nelsewhere"]
    keys = ["fn_near", "fn_far", "fp_near", "fp_far"]
    values = [breakdown[key] for key in keys]
    colors = ["#4c72b0", "#c44e52", "#dd8452", "#8172b2"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, values, color=colors)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{value:.1%}", ha="center", va="bottom")
    ax.set_ylabel("fraction of all Dice-loss-driving error pixels")
    ax.set_title("What kind of mistake is the Dice loss actually penalizing?")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--category", nargs="+", default=None)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--examples-per-group", type=int, default=4)
    parser.add_argument("--max-radius", type=int, default=8, help="Sweep boundary tolerance from 0 to this many pixels.")
    parser.add_argument(
        "--error-radius", type=int, default=4,
        help="Pixels from the true boundary counted as a 'near-boundary' mistake.",
    )
    parser.add_argument("--output-dir", default="reports/boundary_inspection")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = choose_device()
    print(f"device={device}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = load_model(checkpoint, device)
    loader = make_dataloader(args.split, args.batch_size, category=args.category)
    records: list[dict] = []

    radii = list(range(0, args.max_radius + 1))
    # Per radius: [matched_prediction_pixels, total_prediction_pixels,
    #              matched_target_pixels, total_target_pixels]
    pooled_radius_counts = {r: [0.0, 0.0, 0.0, 0.0] for r in radii}
    error_breakdown = {"fn_near": 0.0, "fn_far": 0.0, "fp_near": 0.0, "fp_far": 0.0}

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["mask"].to(device).bool()
            outputs = model(images)
            probabilities = torch.sigmoid(outputs["mask_logits"])
            predictions = probabilities >= args.threshold

            for index in range(images.shape[0]):
                target = targets[index : index + 1]
                if not target.any():
                    continue
                prediction = predictions[index : index + 1]
                true_boundary = boundary(target)
                predicted_boundary = boundary(prediction)
                boundary_tp = (predicted_boundary & true_boundary).sum().item()
                boundary_fp = (predicted_boundary & ~true_boundary).sum().item()
                boundary_fn = (~predicted_boundary & true_boundary).sum().item()

                for r in radii:
                    counts = pooled_radius_counts[r]
                    dilated_true = dilate(true_boundary, r)
                    dilated_pred = dilate(predicted_boundary, r)
                    counts[0] += (predicted_boundary & dilated_true).sum().item()
                    counts[1] += predicted_boundary.sum().item()
                    counts[2] += (true_boundary & dilated_pred).sum().item()
                    counts[3] += true_boundary.sum().item()

                # Decompose the actual Dice-loss-driving pixels (FN + FP) by
                # whether they sit near the true boundary or somewhere else
                # entirely (a deep interior miss, or a hallucinated false alarm).
                near_true_boundary = dilate(true_boundary, args.error_radius)
                false_negatives = ~prediction & target
                false_positives = prediction & ~target
                error_breakdown["fn_near"] += (false_negatives & near_true_boundary).sum().item()
                error_breakdown["fn_far"] += (false_negatives & ~near_true_boundary).sum().item()
                error_breakdown["fp_near"] += (false_positives & near_true_boundary).sum().item()
                error_breakdown["fp_far"] += (false_positives & ~near_true_boundary).sum().item()

                gradient = gradient_map(images[index])
                nearby = dilate(true_boundary, 2) & ~true_boundary
                boundary_gradient = gradient[true_boundary[0]].mean().item()
                nearby_gradient = gradient[nearby[0]].mean().item()
                image = (
                    images[index].cpu() * IMAGENET_STD + IMAGENET_MEAN
                ).clamp(0, 1).permute(1, 2, 0).numpy()
                records.append(
                    {
                        "image_path": batch["image_path"][index],
                        "sample_id": batch["sample_id"][index],
                        "camera": batch["camera"][index],
                        "defect_type": batch["defect_type"][index],
                        "mask_pixels": target.sum().item(),
                        "boundary_tp": boundary_tp,
                        "boundary_fp": boundary_fp,
                        "boundary_fn": boundary_fn,
                        "predicted_pixels": prediction.sum().item(),
                        "overlap_pixels": (prediction & target).sum().item(),
                        "dice": dice_score(prediction, target),
                        "boundary_exact": matched_f1(predicted_boundary, true_boundary, 0),
                        "boundary_r1": matched_f1(predicted_boundary, true_boundary, 1),
                        "boundary_r2": matched_f1(predicted_boundary, true_boundary, 2),
                        "boundary_r4": matched_f1(predicted_boundary, true_boundary, 4),
                        "boundary_gradient": boundary_gradient,
                        "nearby_gradient": nearby_gradient,
                        "edge_ratio": boundary_gradient / max(nearby_gradient, 1e-8),
                        "image": image,
                        "true_boundary": true_boundary[0, 0].cpu().numpy(),
                        "predicted_boundary": predicted_boundary[0, 0].cpu().numpy(),
                    }
                )

    if not records:
        raise RuntimeError("No positive-mask examples found in this split/category.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = select_examples(records, args.examples_per_group)
    save_montage(groups, output_dir / "boundary_montage.png")

    pooled_f1_by_radius: dict[int, float] = {}
    for r, (matched_pred, total_pred, matched_target, total_target) in pooled_radius_counts.items():
        precision = matched_pred / max(total_pred, 1)
        recall = matched_target / max(total_target, 1)
        pooled_f1_by_radius[r] = 2 * precision * recall / max(precision + recall, 1e-12)
    plot_boundary_f1_vs_radius(pooled_f1_by_radius, output_dir / "boundary_f1_vs_radius.png")
    print("\nboundary_f1_vs_radius:")
    for r in radii:
        print(f"  radius={r} pooled_boundary_f1={pooled_f1_by_radius[r]:.4f}")

    total_errors = sum(error_breakdown.values())
    error_fractions = {key: value / max(total_errors, 1) for key, value in error_breakdown.items()}
    plot_error_breakdown(error_fractions, output_dir / "error_breakdown.png")
    print(f"\ndice_loss_error_breakdown (within {args.error_radius}px of the true boundary counts as 'near'):")
    print(f"  missed_near_boundary={error_fractions['fn_near']:.4f}")
    print(f"  missed_deep_interior={error_fractions['fn_far']:.4f}")
    print(f"  false_alarm_near_boundary={error_fractions['fp_near']:.4f}")
    print(f"  false_alarm_elsewhere={error_fractions['fp_far']:.4f}")
    print(
        f"  => {error_fractions['fn_near'] + error_fractions['fp_near']:.1%} of all "
        f"Dice-loss-driving error pixels are within {args.error_radius}px of the true boundary"
    )

    fieldnames = [
        "image_path", "sample_id", "camera", "dice", "boundary_exact",
        "boundary_r1", "boundary_r2", "boundary_r4", "boundary_gradient",
        "nearby_gradient", "edge_ratio",
    ]
    with (output_dir / "boundary_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({name: record[name] for name in fieldnames})

    exact = np.asarray([record["boundary_exact"] for record in records])
    radius_one = np.asarray([record["boundary_r1"] for record in records])
    radius_four = np.asarray([record["boundary_r4"] for record in records])
    edge_ratios = np.asarray([record["edge_ratio"] for record in records])
    print(f"positive_{args.split}_images={len(records)}")
    print(f"mean_per_image_boundary_exact={exact.mean():.4f}")
    print(f"mean_per_image_boundary_r1={radius_one.mean():.4f}")
    print(f"mean_per_image_boundary_r4={radius_four.mean():.4f}")
    print(f"median_true_boundary_edge_ratio={np.median(edge_ratios):.4f}")
    print(f"weak_visible_edge_ratio_lt_1={(edge_ratios < 1).mean():.4f}")

    def print_groups(name: str, key) -> None:
        values = sorted({key(record) for record in records})
        for value in values:
            group = [record for record in records if key(record) == value]
            tp = sum(record["boundary_tp"] for record in group)
            fp = sum(record["boundary_fp"] for record in group)
            fn = sum(record["boundary_fn"] for record in group)
            score = 2 * tp / max(2 * tp + fp + fn, 1)
            mean_dice = np.mean([record["dice"] for record in group])
            print(
                f"{name}={value} images={len(group)} "
                f"boundary_f1={score:.4f} mean_dice={mean_dice:.4f}"
            )

    print_groups("defect_type", lambda record: record["defect_type"])
    print_groups("camera", lambda record: record["camera"])
    print_groups("size", size_bucket)
    plot_dice_by_size(records, output_dir / "dice_by_defect_size.png")
    print(f"saved {output_dir / 'dice_by_defect_size.png'}")

    found = [record for record in records if record["overlap_pixels"] > 0]
    empty_predictions = [record for record in records if record["predicted_pixels"] == 0]
    wrong_location = [
        record for record in records
        if record["predicted_pixels"] > 0 and record["overlap_pixels"] == 0
    ]
    print(f"found_overlap={len(found)}/{len(records)} ({len(found)/len(records):.4f})")
    print(
        f"no_predicted_pixels={len(empty_predictions)}/{len(records)} "
        f"({len(empty_predictions)/len(records):.4f})"
    )
    print(
        f"prediction_but_no_overlap={len(wrong_location)}/{len(records)} "
        f"({len(wrong_location)/len(records):.4f})"
    )
    if found:
        print(f"found_mean_dice={np.mean([record['dice'] for record in found]):.4f}")
        print(f"found_mean_boundary_exact={np.mean([record['boundary_exact'] for record in found]):.4f}")
        print(f"found_mean_boundary_r1={np.mean([record['boundary_r1'] for record in found]):.4f}")
        print(f"found_mean_boundary_r4={np.mean([record['boundary_r4'] for record in found]):.4f}")
    print(f"saved={output_dir}")


if __name__ == "__main__":
    main()
