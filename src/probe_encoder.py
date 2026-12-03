"""Train linear mask probes to measure defect information at each encoder stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from model import RealIADSingleViewModel
from realiad_dataset import RealIADSingleViewDataset, make_dataloader
from train import choose_device, dice_loss


SIZE_BINS = [
    (0.0, 0.001, "<0.1%"),
    (0.001, 0.002, "0.1-0.2%"),
    (0.002, 0.005, "0.2-0.5%"),
    (0.005, 1.0, ">=0.5%"),
]

STAGE_CHANNELS = {
    "stem": 64,
    "layer1": 256,
    "layer2": 512,
    "layer3": 1024,
    "layer4": 2048,
}

STAGE_RESOLUTIONS = {
    "stem": "128x128",
    "layer1": "64x64",
    "layer2": "32x32",
    "layer3": "16x16",
    "layer4": "8x8",
}


class MaskProbe(nn.Module):
    """Per-pixel MLP (default 2 hidden layers) resized to mask resolution.

    A plain linear (0 hidden layer) probe was tested first; a small MLP
    recovers meaningfully more Dice at effectively no extra inference cost,
    since the truncated backbone dominates runtime either way.
    """

    def __init__(self, channels: int, hidden: int = 64, num_hidden_layers: int = 2) -> None:
        super().__init__()
        if num_hidden_layers == 0:
            layers = [nn.Conv2d(channels, 1, kernel_size=1)]
        else:
            layers = [nn.Conv2d(channels, hidden, kernel_size=1), nn.ReLU(inplace=True)]
            for _ in range(num_hidden_layers - 1):
                layers += [nn.Conv2d(hidden, hidden, kernel_size=1), nn.ReLU(inplace=True)]
            layers.append(nn.Conv2d(hidden, 1, kernel_size=1))
        self.predict = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        logits = self.predict(features)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class LinearClassProbe(nn.Module):
    """Pool one stage's feature map and predict a single defect logit."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.predict = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, 1)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.predict(features).squeeze(1)


def extract_features(model: RealIADSingleViewModel, images: torch.Tensor) -> dict[str, torch.Tensor]:
    stem = model.stem(images)
    layer1 = model.layer1(model.maxpool(stem))
    layer2 = model.layer2(layer1)
    layer3 = model.layer3(layer2)
    layer4 = model.layer4(layer3)
    return {
        "stem": stem,
        "layer1": layer1,
        "layer2": layer2,
        "layer3": layer3,
        "layer4": layer4,
    }


def make_positive_train_loader(category: str, batch_size: int) -> DataLoader:
    dataset = RealIADSingleViewDataset(
        "data/splits/train.csv", train=True, category=category
    )
    positive_indices = [
        index for index, row in enumerate(dataset.rows) if bool(row["mask_path"])
    ]
    return DataLoader(
        Subset(dataset, positive_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )


def train_probes(
    model: RealIADSingleViewModel,
    probes: nn.ModuleDict,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    max_batches: int | None,
) -> None:
    optimizer = torch.optim.AdamW(probes.parameters(), lr=learning_rate, weight_decay=1e-4)
    model.eval()

    for epoch in range(1, epochs + 1):
        probes.train()
        totals = {name: 0.0 for name in probes}
        batches = 0
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            with torch.no_grad():
                features = extract_features(model, images)

            optimizer.zero_grad(set_to_none=True)
            losses = []
            for name, probe in probes.items():
                logits = probe(features[name], masks.shape[-2:])
                loss = F.binary_cross_entropy_with_logits(logits, masks) + dice_loss(
                    logits, masks
                )
                totals[name] += loss.item()
                losses.append(loss)
            torch.stack(losses).mean().backward()
            optimizer.step()
            batches += 1

        summary = " ".join(
            f"{name}={totals[name] / batches:.4f}" for name in probes
        )
        print(f"epoch={epoch:02d} {summary}")


def train_classification_probes(
    model: RealIADSingleViewModel,
    probes: nn.ModuleDict,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    max_batches: int | None,
) -> None:
    """Train per-stage classification probes independently of the mask probes.

    Uses the full (unfiltered) train split, since classification needs both
    defective and clean examples, unlike the positive-only mask probe loader.
    """
    optimizer = torch.optim.AdamW(probes.parameters(), lr=learning_rate, weight_decay=1e-4)
    model.eval()

    for epoch in range(1, epochs + 1):
        probes.train()
        totals = {name: 0.0 for name in probes}
        batches = 0
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            with torch.no_grad():
                features = extract_features(model, images)

            optimizer.zero_grad(set_to_none=True)
            losses = []
            for name, probe in probes.items():
                logits = probe(features[name])
                loss = F.binary_cross_entropy_with_logits(logits, labels)
                totals[name] += loss.item()
                losses.append(loss)
            torch.stack(losses).mean().backward()
            optimizer.step()
            batches += 1

        summary = " ".join(
            f"{name}={totals[name] / batches:.4f}" for name in probes
        )
        print(f"epoch={epoch:02d} {summary}")


def evaluate_probes(
    model: RealIADSingleViewModel,
    probes: nn.ModuleDict,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    thresholds = [round(value, 2) for value in np.arange(0.05, 0.96, 0.05)]
    global_counts = {
        name: {threshold: [0.0, 0.0, 0.0] for threshold in thresholds}
        for name in probes
    }
    positive_examples: dict[str, list[tuple[float, torch.Tensor, torch.Tensor]]] = {
        name: [] for name in probes
    }
    model.eval()
    probes.eval()

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device).bool()
            features = extract_features(model, images)
            for name, probe in probes.items():
                probabilities = torch.sigmoid(probe(features[name], masks.shape[-2:]))
                positive = masks.flatten(1).any(dim=1)
                for threshold in thresholds:
                    predictions = probabilities[positive] >= threshold
                    positive_masks = masks[positive]
                    global_counts[name][threshold][0] += (predictions & positive_masks).sum().item()
                    global_counts[name][threshold][1] += (predictions & ~positive_masks).sum().item()
                    global_counts[name][threshold][2] += (~predictions & positive_masks).sum().item()
                for probability, mask in zip(probabilities.cpu(), masks.cpu()):
                    pixels = mask.sum().item()
                    if pixels:
                        positive_examples[name].append(
                            (pixels / mask.numel(), probability, mask)
                        )

    stage_summary: dict[str, float] = {}
    for name in probes:
        dice_by_threshold = {}
        for threshold, (tp, fp, fn) in global_counts[name].items():
            dice_by_threshold[threshold] = (2 * tp + 1) / (2 * tp + fp + fn + 1)
        best_threshold = max(dice_by_threshold, key=dice_by_threshold.get)
        stage_summary[name] = dice_by_threshold[best_threshold]
        print(
            f"\n{name} resolution={STAGE_RESOLUTIONS[name]} "
            f"threshold={best_threshold:.2f} positive_global_dice={dice_by_threshold[best_threshold]:.4f}"
        )

        sizes = []
        dices = []
        for size, probability, mask in positive_examples[name]:
            prediction = probability >= best_threshold
            tp = (prediction & mask).sum().item()
            fp = (prediction & ~mask).sum().item()
            fn = (~prediction & mask).sum().item()
            sizes.append(size)
            dices.append(2 * tp / max(2 * tp + fp + fn, 1))
        sizes_array = np.asarray(sizes)
        dice_array = np.asarray(dices)
        for low, high, label in SIZE_BINS:
            selected = (sizes_array >= low) & (sizes_array < high)
            values = dice_array[selected]
            print(
                f"  size={label} count={len(values)} mean_dice={values.mean():.4f} "
                f"zero_overlap={(values == 0).mean():.4f}"
            )

    ranked_stages = sorted(stage_summary.items(), key=lambda item: item[1], reverse=True)
    print("\nstage_ranking_by_global_dice:")
    for rank, (name, dice) in enumerate(ranked_stages, start=1):
        marker = " <- best" if rank == 1 else ""
        print(f"  {rank}. {name} dice={dice:.4f}{marker}")

    return stage_summary


def evaluate_classification_probes(
    model: RealIADSingleViewModel,
    probes: nn.ModuleDict,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    counts = {name: [0, 0, 0, 0] for name in probes}  # tp, fp, fn, tn
    model.eval()
    probes.eval()

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device).bool()
            features = extract_features(model, images)
            for name, probe in probes.items():
                predicted = probe(features[name]) >= 0
                counts[name][0] += (predicted & labels).sum().item()
                counts[name][1] += (predicted & ~labels).sum().item()
                counts[name][2] += (~predicted & labels).sum().item()
                counts[name][3] += (~predicted & ~labels).sum().item()

    print("\n=== classification probe results ===")
    stage_summary: dict[str, float] = {}
    stage_f1: dict[str, float] = {}
    for name in probes:
        tp, fp, fn, tn = counts[name]
        accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        stage_summary[name] = accuracy
        stage_f1[name] = f1
        print(
            f"{name} resolution={STAGE_RESOLUTIONS[name]} "
            f"accuracy={accuracy:.4f} f1={f1:.4f}"
        )

    ranked_stages = sorted(stage_summary.items(), key=lambda item: item[1], reverse=True)
    print("\nstage_ranking_by_classification_accuracy:")
    for rank, (name, accuracy) in enumerate(ranked_stages, start=1):
        marker = " <- best" if rank == 1 else ""
        print(f"  {rank}. {name} accuracy={accuracy:.4f}{marker}")

    return {"accuracy": stage_summary, "f1": stage_f1}


def evaluate_existing_classifier_head(
    model: RealIADSingleViewModel,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Score the model's own already-trained layer4 classifier: no new training.

    This is the free baseline a trained layer4 probe is implicitly competing
    against, since both read the same frozen layer4 feature map.
    """
    model.eval()
    tp = fp = fn = tn = 0

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device).bool()
            features = extract_features(model, images)
            logits = model.classifier(features["layer4"]).squeeze(1)
            predicted = logits >= 0
            tp += (predicted & labels).sum().item()
            fp += (predicted & ~labels).sum().item()
            fn += (~predicted & labels).sum().item()
            tn += (~predicted & ~labels).sum().item()

    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    print(
        f"\nexisting_classifier_head (no training, real model's own layer4 weights): "
        f"accuracy={accuracy:.4f} f1={f1:.4f}"
    )
    return {"accuracy": accuracy, "f1": f1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Mask probes need this many epochs for stable, seed-independent results.",
    )
    parser.add_argument(
        "--classification-epochs",
        type=int,
        default=15,
        help=(
            "Classification probes are logistic regression on fixed features and "
            "need more epochs than a short run to actually converge."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", default="checkpoints/encoder_probes.pt")
    parser.add_argument(
        "--metrics-json",
        default=None,
        help="If set, write per-stage mask/classification results to this path as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = choose_device()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = RealIADSingleViewModel(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False

    probes = nn.ModuleDict(
        {name: MaskProbe(channels) for name, channels in STAGE_CHANNELS.items()}
    ).to(device)
    class_probes = nn.ModuleDict(
        {name: LinearClassProbe(channels) for name, channels in STAGE_CHANNELS.items()}
    ).to(device)
    print(f"device={device}")
    train_loader = make_positive_train_loader(args.category, args.batch_size)
    full_train_loader = make_dataloader("train", args.batch_size, category=args.category)
    val_loader = make_dataloader("val", args.batch_size, category=args.category)

    print("\n--- training mask probes (positive-mask samples only) ---")
    train_probes(
        model,
        probes,
        train_loader,
        device,
        args.epochs,
        args.learning_rate,
        args.max_batches,
    )
    mask_dice = evaluate_probes(model, probes, val_loader, device)

    print("\n--- training classification probes (full train split) ---")
    train_classification_probes(
        model,
        class_probes,
        full_train_loader,
        device,
        args.classification_epochs,
        args.learning_rate,
        args.max_batches,
    )
    class_results = evaluate_classification_probes(model, class_probes, val_loader, device)
    existing_classifier_results = evaluate_existing_classifier_head(model, val_loader, device)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "probe_state_dict": probes.state_dict(),
            "class_probe_state_dict": class_probes.state_dict(),
            "args": vars(args),
        },
        output,
    )
    print(f"saved={output}")

    if args.metrics_json is not None:
        metrics = {
            "mask_dice": mask_dice,
            "class_accuracy": class_results["accuracy"],
            "class_f1": class_results["f1"],
            "existing_classifier_accuracy": existing_classifier_results["accuracy"],
            "existing_classifier_f1": existing_classifier_results["f1"],
        }
        metrics_path = Path(args.metrics_json)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2))
        print(f"saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
