"""Justify the MaskProbe depth choice (2 hidden layers): train 0/1/2/3 hidden
layers at layer2, evaluate test Dice (threshold selected on validation), and
persist the result -- so the depth choice is reproducible from the repo
alone, not just from a one-off experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from evaluate import load_model
from probe_encoder import MaskProbe, extract_features, make_positive_train_loader
from realiad_dataset import make_dataloader
from train import choose_device, dice_loss


def train_probe(model, probe, loader, device, epochs, lr):
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)
    model.eval()
    for _ in range(epochs):
        probe.train()
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            with torch.no_grad():
                features = extract_features(model, images)
            optimizer.zero_grad(set_to_none=True)
            logits = probe(features["layer2"], masks.shape[-2:])
            loss = F.binary_cross_entropy_with_logits(logits, masks) + dice_loss(logits, masks)
            loss.backward()
            optimizer.step()


def dice_by_threshold(model, probe, loader, device) -> dict[float, float]:
    thresholds = [round(v, 2) for v in np.arange(0.05, 0.96, 0.05)]
    counts = {t: [0.0, 0.0, 0.0] for t in thresholds}
    model.eval()
    probe.eval()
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


def plot_depth_sweep(results: list[dict], output_path: Path) -> None:
    depths = [r["num_hidden_layers"] for r in results]
    dices = [r["test_dice"] for r in results]
    colors = ["#4c72b0"] * len(depths)
    colors[dices.index(max(dices))] = "#dd8452"

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([str(d) for d in depths], dices, color=colors)
    for bar, dice in zip(bars, dices):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{dice:.4f}", ha="center", va="bottom")
    ax.set_xlabel("hidden layers (0 = plain linear)")
    ax.set_ylabel("test Dice")
    ax.set_title("MaskProbe depth sweep at layer2 (test Dice, threshold chosen on validation)")
    ax.set_ylim(0, max(dices) * 1.2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--category", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--depths", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--output", default="results/probe_depth_sweep.json")
    parser.add_argument("--plot", default="reports/baseline/probe_depth_sweep.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = choose_device()
    print(f"device={device}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    results = []
    for depth in args.depths:
        torch.manual_seed(args.seed)
        model = load_model(checkpoint, device)
        probe = MaskProbe(512, hidden=64, num_hidden_layers=depth).to(device)

        train_loader = make_positive_train_loader(args.category, args.batch_size)
        val_loader = make_dataloader("val", args.batch_size, category=args.category)
        test_loader = make_dataloader("test", args.batch_size, category=args.category)

        print(f"\n--- training depth={depth} ---")
        train_probe(model, probe, train_loader, device, args.epochs, args.learning_rate)

        val_dice = dice_by_threshold(model, probe, val_loader, device)
        best_threshold = max(val_dice, key=val_dice.get)
        test_dice = dice_by_threshold(model, probe, test_loader, device)[best_threshold]

        print(f"depth={depth} best_threshold={best_threshold:.2f} val_dice={val_dice[best_threshold]:.4f} test_dice={test_dice:.4f}")
        results.append(
            {
                "num_hidden_layers": depth,
                "best_threshold": best_threshold,
                "val_dice": val_dice[best_threshold],
                "test_dice": test_dice,
            }
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {output_path}")

    plot_path = Path(args.plot)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plot_depth_sweep(results, plot_path)
    print(f"saved {plot_path}")


if __name__ == "__main__":
    main()
