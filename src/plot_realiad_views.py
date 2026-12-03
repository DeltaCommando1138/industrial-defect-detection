"""Render the five camera views and ground-truth masks for a Real-IAD sample."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
CAMERAS = ["C1", "C2", "C3", "C4", "C5"]


def load_views(split: str, sample_dir: Path) -> list[dict[str, str]]:
    """Select a sample by its full directory path within the repository."""
    with (REPO_ROOT / "data" / "splits" / f"{split}.csv").open(newline="") as file:
        views = [
            row for row in csv.DictReader(file)
            if (REPO_ROOT / row["image_path"]).parent.resolve() == sample_dir
        ]
    views.sort(key=lambda row: row["camera"])
    if [row["camera"] for row in views] != CAMERAS:
        raise ValueError(f"Expected one image for each of C1–C5 in {split} for {sample_dir}")
    return views


def plot_views(views: list[dict[str, str]], output: Path) -> None:
    figure, axes = plt.subplots(2, 5, figsize=(8.4, 3.64), facecolor="white")
    figure.subplots_adjust(
        left=0.117, right=0.995, bottom=0.105, top=0.918, wspace=0.045, hspace=0.055
    )
    ink = "#202124"

    for column, row in enumerate(views):
        with Image.open(REPO_ROOT / row["image_path"]) as source:
            rgb = source.convert("RGB")
        original, overlay = axes[:, column]
        original.imshow(rgb, interpolation="nearest")
        overlay.imshow(rgb, interpolation="nearest")
        original.set_title(row["camera"], fontsize=11, fontweight="bold", color=ink, pad=4)

        label = "No mask PNG"
        if row["mask_path"]:
            with Image.open(REPO_ROOT / row["mask_path"]) as source:
                mask = np.asarray(source.convert("L")) >= 128
            if mask.shape != (rgb.height, rgb.width):
                raise ValueError(f"Image and mask sizes differ for {row['image_path']}")
            label = "Mask PNG"
            y, x = np.nonzero(mask)
            if x.size:
                rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
                rgba[mask] = (1.0, 0.32, 0.12, 0.93)
                overlay.imshow(rgba, interpolation="nearest")
                padding = 9
                overlay.add_patch(Rectangle(
                    (int(x.min()) - padding, int(y.min()) - padding),
                    int(x.max() - x.min()) + 2 * padding,
                    int(y.max() - y.min()) + 2 * padding,
                    fill=False, edgecolor="#ff6e3c", linestyle="--", linewidth=0.9,
                ))

        overlay.text(
            0.5, -0.048, label, ha="center", va="top",
            transform=overlay.transAxes, fontsize=8.5, color=ink,
        )
        original.set_axis_off()
        overlay.set_axis_off()

    for row_index, label in enumerate(("RGB image", "Mask overlay")):
        bounds = axes[row_index, 0].get_position()
        figure.text(
            bounds.x0 - 0.012, (bounds.y0 + bounds.y1) / 2, label,
            ha="right", va="center", fontsize=9, color=ink,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=350, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_dir", type=Path, help="Sample directory relative to the repo root")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sample_dir = (REPO_ROOT / args.sample_dir).resolve()
    try:
        plot_views(load_views(args.split, sample_dir), args.output)
    except ValueError as error:
        parser.error(str(error))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
