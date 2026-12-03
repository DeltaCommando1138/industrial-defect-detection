"""Demo: run the trained model on a handful of random real images and show
the actual photo with the predicted defect region highlighted, next to the
true label/mask, for a quick visual sanity check of what the model does."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import load_model
from realiad_dataset import IMAGENET_MEAN, IMAGENET_STD, RealIADSingleViewDataset
from train import choose_device


def unnormalize(image: torch.Tensor) -> np.ndarray:
    return (
        (image.cpu() * IMAGENET_STD + IMAGENET_MEAN)
        .clamp(0, 1)
        .permute(1, 2, 0)
        .numpy()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--category", nargs="+", default=None)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--mask-threshold", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=None, help="Omit for a different random sample each run.")
    parser.add_argument("--output", default="reports/demo.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    device = choose_device()
    print(f"device={device}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = load_model(checkpoint, device)

    dataset = RealIADSingleViewDataset(
        f"data/splits/{args.split}.csv", train=False, category=args.category
    )

    # Stratified sample: as even a mix of OK/NG as possible, rather than
    # leaving the OK/NG balance up to chance. NG samples are restricted to
    # views with an actual mask, so every NG example visibly shows a defect
    # (some NG camera angles have no visible defect and an empty mask).
    ok_indices = [i for i, row in enumerate(dataset.rows) if row["label"] != "NG"]
    ng_indices = [
        i for i, row in enumerate(dataset.rows)
        if row["label"] == "NG" and bool(row["mask_path"])
    ]
    half = args.num_samples // 2
    num_ok = min(half, len(ok_indices))
    num_ng = min(args.num_samples - num_ok, len(ng_indices))
    num_ok = min(args.num_samples - num_ng, len(ok_indices))  # top back up if one side was short
    indices = random.sample(ok_indices, num_ok) + random.sample(ng_indices, num_ng)
    random.shuffle(indices)
    batch = [dataset[i] for i in indices]
    images = torch.stack([item["image"] for item in batch]).to(device)
    true_masks = torch.stack([item["mask"] for item in batch])
    true_labels = [bool(item["label"]) for item in batch]

    with torch.inference_mode():
        outputs = model(images)
    classification_probabilities = torch.sigmoid(outputs["classification_logits"]).cpu()
    mask_probabilities = torch.sigmoid(outputs["mask_logits"]).cpu()

    columns = min(4, len(batch))
    rows = (len(batch) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.5 * columns, 4.5 * rows))
    axes = np.atleast_2d(axes).reshape(rows, columns)

    for position, item in enumerate(batch):
        row, col = divmod(position, columns)
        ax = axes[row][col]
        ax.axis("off")

        photo = unnormalize(images[position])
        predicted_mask = (mask_probabilities[position, 0] >= args.mask_threshold).numpy()
        true_mask = (true_masks[position, 0] >= 0.5).numpy()

        overlay = photo.copy()
        # Filled red = predicted defect region.
        red_layer = np.zeros_like(overlay)
        red_layer[predicted_mask] = [1.0, 0.0, 0.0]
        overlay = np.where(predicted_mask[..., None], 0.55 * overlay + 0.45 * red_layer, overlay)
        # Green outline = true defect region, for comparison.
        true_outline = true_mask & ~np.roll(true_mask, 1, axis=0) | (true_mask & ~np.roll(true_mask, 1, axis=1))
        overlay[true_outline] = [0.0, 1.0, 0.0]

        ax.imshow(overlay)

        true_label = "NG" if true_labels[position] else "OK"
        predicted_probability = classification_probabilities[position].item()
        predicted_label = "NG" if predicted_probability >= 0.5 else "OK"
        correct = "✓" if predicted_label == true_label else "✗"
        ax.set_title(
            f"true={true_label}  pred={predicted_label} ({predicted_probability:.2f}) {correct}",
            fontsize=11,
        )

    for position in range(len(batch), rows * columns):
        row, col = divmod(position, columns)
        axes[row][col].axis("off")

    fig.suptitle("Random sample predictions (red=predicted defect, green=true defect outline)", fontsize=13)
    fig.tight_layout()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"saved {output_path}")


if __name__ == "__main__":
    main()
