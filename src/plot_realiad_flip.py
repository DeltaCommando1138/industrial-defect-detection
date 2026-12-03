"""Illustrate the training loader's paired horizontal flip on a Real-IAD image."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_IMAGE = Path(
    "data/realiad_256/phone_battery/NG/HS/S0051/"
    "phone_battery_0051_NG_HS_C2_20230919154926.jpg"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=EXAMPLE_IMAGE)
    parser.add_argument(
        "--output", type=Path, default=Path("figures/realiad_horizontal_flip.png")
    )
    args = parser.parse_args()

    image_path = (REPO_ROOT / args.image).resolve()
    with (REPO_ROOT / "data/splits/train.csv").open(newline="") as file:
        rows = csv.DictReader(file)
        row = next((row for row in rows if REPO_ROOT / row["image_path"] == image_path), None)
    if row is None or not row["mask_path"]:
        parser.error("--image must be a training JPG with a mask PNG")

    with Image.open(REPO_ROOT / row["image_path"]) as source:
        image = source.convert("RGB")
    with Image.open(REPO_ROOT / row["mask_path"]) as source:
        mask = source.convert("L")

    horizontal_flip = Image.Transpose.FLIP_LEFT_RIGHT
    examples = [
        ("Original", image, mask),
        ("Flipped", image.transpose(horizontal_flip), mask.transpose(horizontal_flip)),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(6.75, 4.35), facecolor="white")
    figure.subplots_adjust(left=0.125, right=0.99, top=0.915, bottom=0.025, wspace=0.05, hspace=0.06)
    for panel, title in zip(axes[0], ("RGB image", "Ground-truth mask", "Mask overlay")):
        panel.set_title(title, fontsize=10, fontweight="bold", pad=5)

    for (label, rgb, target), (image_ax, mask_ax, overlay_ax) in zip(examples, axes):
        image_ax.imshow(rgb, interpolation="nearest")
        mask_ax.imshow(target, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        overlay_ax.imshow(rgb, interpolation="nearest")
        foreground = np.asarray(target) >= 128
        orange = np.zeros((*foreground.shape, 4), dtype=np.float32)
        orange[foreground] = (1.0, 0.32, 0.12, 0.93)
        overlay_ax.imshow(orange, interpolation="nearest")

        y, x = np.nonzero(foreground)
        if x.size:
            padding = 8
            for panel in (mask_ax, overlay_ax):
                panel.add_patch(Rectangle(
                    (int(x.min()) - padding, int(y.min()) - padding),
                    int(x.max() - x.min()) + 2 * padding,
                    int(y.max() - y.min()) + 2 * padding,
                    fill=False, edgecolor="#ff6e3c", linestyle="--", linewidth=0.9,
                ))
        bounds = image_ax.get_position()
        figure.text(
            bounds.x0 - 0.015, (bounds.y0 + bounds.y1) / 2, label,
            ha="right", va="center", fontsize=10,
        )
        for panel in (image_ax, mask_ax, overlay_ax):
            panel.set_axis_off()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=350, facecolor="white")
    plt.close(figure)
    print(f"Saved {args.output} using {row['sample_id']} ({row['camera']})")


if __name__ == "__main__":
    main()
