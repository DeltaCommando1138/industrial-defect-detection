"""Build one combined figure: two confusion matrices side by side, with a shared
metrics comparison table below. Reads purely from persisted results JSON files
(produced by evaluate.py / report_probe_baseline.py --results-json) --
no model loading, no recomputation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_one_confusion_matrix(ax, result: dict, vmax: float):
    matrix = np.array(
        [[result["test_tn"], result["test_fp"]], [result["test_fn"], result["test_tp"]]]
    )
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred: OK", "pred: NG"])
    ax.set_yticklabels(["true: OK", "true: NG"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", fontsize=13)
    ax.set_title(result["method_name"], fontsize=13)
    return im


def lookup_speed_ms(method_name: str, speed_results: dict | None) -> float | None:
    if speed_results is None:
        return None
    if "baseline" in method_name.lower():
        return speed_results.get("baseline_ms_per_batch")
    if "full model" in method_name.lower():
        return speed_results.get("full_model_ms_per_batch")
    return None


def plot_combined(results: list[dict], output_path: Path, speed_results: dict | None = None) -> None:
    fig = plt.figure(figsize=(13.5, 7.2))
    width_ratios = [1.0] * len(results) + [0.05]
    grid = fig.add_gridspec(
        2, len(results) + 1, height_ratios=[1.3, 0.7], width_ratios=width_ratios,
        hspace=0.1, wspace=0.5,
    )

    # Shared color scale so one colorbar is valid for every matrix shown.
    vmax = max(
        max(result["test_tn"], result["test_fp"], result["test_fn"], result["test_tp"])
        for result in results
    )

    im = None
    for index, result in enumerate(results):
        ax = fig.add_subplot(grid[0, index])
        im = plot_one_confusion_matrix(ax, result, vmax)

    cax = fig.add_subplot(grid[0, len(results)])
    fig.colorbar(im, cax=cax)

    table_ax = fig.add_subplot(grid[1, : len(results)])
    table_ax.axis("off")

    header = [
        "Method", "Accuracy", "Precision", "Recall", "F1", "Segmentation Dice",
        "Speed (ms/batch)",
    ]
    rows = []
    for result in results:
        speed_ms = lookup_speed_ms(result["method_name"], speed_results)
        speed_text = f"{speed_ms:.2f}" if speed_ms is not None else "-"
        rows.append(
            [
                result["method_name"],
                f"{result['test_accuracy']:.4f}",
                f"{result['test_precision']:.4f}",
                f"{result['test_recall']:.4f}",
                f"{result['test_f1']:.4f}",
                f"{result['test_dice']:.4f}",
                speed_text,
            ]
        )
    table = table_ax.table(
        cellText=rows, colLabels=header, cellLoc="center", loc="center",
        colWidths=[0.18, 0.11, 0.13, 0.11, 0.09, 0.22, 0.21],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11.5)
    table.scale(1, 2.6)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(color="white", weight="bold")
            cell.set_facecolor("#4c72b0")

    fig.suptitle("Test Set Performance: Method Comparison", fontsize=15)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        nargs="+",
        required=True,
        help="Results JSON files, e.g. results/baseline.json results/full_model.json",
    )
    parser.add_argument(
        "--speed-results",
        default=None,
        help="Optional results JSON from benchmark_speed.py, adds a speed column to the table.",
    )
    parser.add_argument("--output", default="reports/final_comparison.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = [json.loads(Path(path).read_text()) for path in args.results]
    speed_results = (
        json.loads(Path(args.speed_results).read_text()) if args.speed_results else None
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_combined(results, output_path, speed_results)
    print(f"saved {output_path}")


if __name__ == "__main__":
    main()
