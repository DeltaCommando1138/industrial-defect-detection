"""Train the single-view Real-IAD classification and segmentation model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from model import RealIADSingleViewModel
from realiad_dataset import make_dataloader


def choose_device() -> torch.device:
    """Use CUDA, then Apple Silicon MPS, and otherwise the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Measure mask overlap; zero is a perfect match."""
    probabilities = torch.sigmoid(logits)
    dimensions = (1, 2, 3)
    intersection = (probabilities * targets).sum(dim=dimensions)
    total = probabilities.sum(dim=dimensions) + targets.sum(dim=dimensions)
    dice = (2.0 * intersection + 1.0) / (total + 1.0)
    return 1.0 - dice.mean()


def positive_mask_dice_loss(
    logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Calculate Dice only for images containing positive mask pixels."""
    positive_items = targets.flatten(1).sum(dim=1) > 0
    if not positive_items.any():
        return logits.sum() * 0.0
    return dice_loss(logits[positive_items], targets[positive_items])


def positive_and_topk_empty_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    empty_top_k: int,
    empty_weight: float,
) -> torch.Tensor:
    """Use full BCE on positive masks and hard-negative BCE on empty masks."""
    if empty_top_k <= 0:
        raise ValueError("empty_top_k must be positive")
    if empty_weight < 0:
        raise ValueError("empty_weight must be non-negative")

    per_pixel = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    ).flatten(1)
    positive_items = targets.flatten(1).sum(dim=1) > 0
    zero = logits.sum() * 0.0
    positive_bce = (
        per_pixel[positive_items].mean(dim=1).mean()
        if positive_items.any()
        else zero
    )
    empty_losses = per_pixel[~positive_items]
    empty_bce = (
        empty_losses.topk(min(empty_top_k, empty_losses.shape[1]), dim=1)
        .values.mean(dim=1)
        .mean()
        if empty_losses.shape[0] > 0
        else zero
    )

    if positive_items.any() and empty_losses.shape[0] > 0:
        return (positive_bce + empty_weight * empty_bce) / (1.0 + empty_weight)
    if positive_items.any():
        return positive_bce
    return empty_weight * empty_bce


def calculate_loss(
    outputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    masks: torch.Tensor,
    mask_weight: float,
    positive_dice_only: bool = False,
    empty_top_k: int | None = None,
    empty_top_k_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine image classification loss with pixel-level mask loss."""
    classification_loss = nn.functional.binary_cross_entropy_with_logits(
        outputs["classification_logits"], labels
    )
    mask_logits = outputs["mask_logits"]
    mask_bce = (
        positive_and_topk_empty_bce(
            mask_logits, masks, empty_top_k, empty_top_k_weight
        )
        if empty_top_k is not None
        else nn.functional.binary_cross_entropy_with_logits(mask_logits, masks)
    )
    mask_dice = (
        positive_mask_dice_loss(mask_logits, masks)
        if positive_dice_only
        else dice_loss(mask_logits, masks)
    )
    segmentation_loss = mask_bce + mask_dice
    total_loss = classification_loss + mask_weight * segmentation_loss
    return total_loss, classification_loss, segmentation_loss


def set_training_stage(
    model: RealIADSingleViewModel,
    fine_tune: bool,
    fine_tune_all_encoder: bool = False,
) -> None:
    """Freeze the encoder, or unfreeze only its final two stages."""
    encoder_parts = [
        model.stem,
        model.layer1,
        model.layer2,
        model.layer3,
        model.layer4,
    ]
    for part in encoder_parts:
        for parameter in part.parameters():
            parameter.requires_grad = False

    if fine_tune:
        trainable_parts = (
            encoder_parts if fine_tune_all_encoder else (model.layer3, model.layer4)
        )
        for part in trainable_parts:
            for parameter in part.parameters():
                parameter.requires_grad = True


def make_optimizer(
    model: RealIADSingleViewModel,
    learning_rate: float,
    fine_tune: bool,
    fine_tune_all_encoder: bool = False,
    encoder_learning_rate_multiplier: float = 0.1,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """Give pretrained encoder parameters a smaller learning rate."""
    encoder_parts = (
        (model.stem, model.layer1, model.layer2, model.layer3, model.layer4)
        if fine_tune_all_encoder
        else (model.layer3, model.layer4)
    )
    encoder_parameters = [
        parameter for part in encoder_parts for parameter in part.parameters()
    ]
    encoder_ids = {id(parameter) for parameter in encoder_parameters}
    new_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in encoder_ids
    ]
    groups: list[dict] = [{"params": new_parameters, "lr": learning_rate}]
    if fine_tune:
        groups.append(
            {
                "params": encoder_parameters,
                "lr": learning_rate * encoder_learning_rate_multiplier,
            }
        )
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def run_epoch(
    model: RealIADSingleViewModel,
    loader,
    device: torch.device,
    mask_weight: float,
    optimizer: torch.optim.Optimizer | None = None,
    max_batches: int | None = None,
    positive_dice_only: bool = False,
    empty_top_k: int | None = None,
    empty_top_k_weight: float = 1.0,
) -> dict[str, float]:
    """Run one training or validation epoch and return averaged metrics."""
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "classification_loss": 0.0, "segmentation_loss": 0.0}
    correct = examples = batches = 0
    true_positive = false_positive = false_negative = 0.0

    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        masks = batch["mask"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss, classification_loss, segmentation_loss = calculate_loss(
                outputs,
                labels,
                masks,
                mask_weight,
                positive_dice_only,
                empty_top_k,
                empty_top_k_weight,
            )
            if training:
                loss.backward()
                optimizer.step()

        totals["loss"] += loss.item()
        totals["classification_loss"] += classification_loss.item()
        totals["segmentation_loss"] += segmentation_loss.item()
        batches += 1

        predicted_labels = outputs["classification_logits"] >= 0
        correct += (predicted_labels == labels.bool()).sum().item()
        examples += labels.numel()

        predicted_masks = outputs["mask_logits"] >= 0
        target_masks = masks >= 0.5
        true_positive += (predicted_masks & target_masks).sum().item()
        false_positive += (predicted_masks & ~target_masks).sum().item()
        false_negative += (~predicted_masks & target_masks).sum().item()

    if batches == 0:
        raise RuntimeError("The data loader did not produce any batches.")

    metrics = {name: value / batches for name, value in totals.items()}
    metrics["accuracy"] = correct / examples
    metrics["dice"] = (2 * true_positive + 1) / (
        2 * true_positive + false_positive + false_negative + 1
    )
    return metrics


def print_metrics(epoch: int, split: str, metrics: dict[str, float]) -> None:
    print(
        f"epoch={epoch:02d} split={split:<5} "
        f"loss={metrics['loss']:.4f} accuracy={metrics['accuracy']:.4f} "
        f"dice={metrics['dice']:.4f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--frozen-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--mask-weight", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--checkpoint", default="checkpoints/best_single_view.pt")
    parser.add_argument(
        "--category",
        nargs="+",
        default=None,
        help="Train on one or more categories, for example: phone_battery button_battery.",
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument(
        "--positive-dice-only",
        action="store_true",
        help="Apply Dice only to images containing positive mask pixels.",
    )
    parser.add_argument(
        "--empty-top-k",
        type=int,
        default=None,
        help="On empty masks, calculate BCE over only this many hardest pixels.",
    )
    parser.add_argument("--empty-top-k-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--select-by", choices=("loss", "dice"), default="loss"
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--translation-pixels", type=int, default=0)
    parser.add_argument("--photometric-augmentation", action="store_true")
    parser.add_argument("--fine-tune-all-encoder", action="store_true")
    parser.add_argument(
        "--encoder-learning-rate-multiplier", type=float, default=0.1
    )
    parser.add_argument(
        "--metrics-json",
        default=None,
        help="If set, write per-epoch train/val metrics to this path as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.weight_decay < 0:
        raise ValueError("--weight-decay must be non-negative")
    if args.empty_top_k is not None and args.empty_top_k <= 0:
        raise ValueError("--empty-top-k must be positive")
    if args.empty_top_k_weight < 0:
        raise ValueError("--empty-top-k-weight must be non-negative")
    if args.translation_pixels < 0:
        raise ValueError("--translation-pixels must be non-negative")
    if args.image_size <= 0:
        raise ValueError("--image-size must be positive")
    if args.encoder_learning_rate_multiplier <= 0:
        raise ValueError("--encoder-learning-rate-multiplier must be positive")
    torch.manual_seed(args.seed)
    device = choose_device()
    print(f"device={device}")

    train_loader = make_dataloader(
        "train",
        args.batch_size,
        args.num_workers,
        args.category,
        augment_train=not args.no_augmentation,
        translation_pixels=args.translation_pixels,
        photometric_augmentation=args.photometric_augmentation,
        data_root=args.data_root,
        image_size=args.image_size,
    )
    val_loader = make_dataloader(
        "val",
        args.batch_size,
        args.num_workers,
        args.category,
        data_root=args.data_root,
        image_size=args.image_size,
    )
    model = RealIADSingleViewModel(pretrained=not args.no_pretrained).to(device)

    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_score = float("inf") if args.select_by == "loss" else -float("inf")
    fine_tune = False
    set_training_stage(
        model, fine_tune=False, fine_tune_all_encoder=args.fine_tune_all_encoder
    )
    optimizer = make_optimizer(
        model,
        args.learning_rate,
        fine_tune=False,
        fine_tune_all_encoder=args.fine_tune_all_encoder,
        encoder_learning_rate_multiplier=args.encoder_learning_rate_multiplier,
        weight_decay=args.weight_decay,
    )

    epoch_records: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        should_fine_tune = epoch > args.frozen_epochs
        if should_fine_tune != fine_tune:
            fine_tune = should_fine_tune
            set_training_stage(
                model,
                fine_tune=True,
                fine_tune_all_encoder=args.fine_tune_all_encoder,
            )
            optimizer = make_optimizer(
                model,
                args.learning_rate,
                fine_tune=True,
                fine_tune_all_encoder=args.fine_tune_all_encoder,
                encoder_learning_rate_multiplier=args.encoder_learning_rate_multiplier,
                weight_decay=args.weight_decay,
            )
            print(
                "unfroze all ResNet encoder stages"
                if args.fine_tune_all_encoder
                else "unfroze ResNet layer3 and layer4"
            )

        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            args.mask_weight,
            optimizer,
            args.max_batches,
            args.positive_dice_only,
            args.empty_top_k,
            args.empty_top_k_weight,
        )
        validation_metrics = run_epoch(
            model,
            val_loader,
            device,
            args.mask_weight,
            max_batches=args.max_batches,
            positive_dice_only=args.positive_dice_only,
            empty_top_k=args.empty_top_k,
            empty_top_k_weight=args.empty_top_k_weight,
        )
        print_metrics(epoch, "train", train_metrics)
        print_metrics(epoch, "val", validation_metrics)
        epoch_records.append({"epoch": epoch, "split": "train", **train_metrics})
        epoch_records.append({"epoch": epoch, "split": "val", **validation_metrics})

        validation_score = validation_metrics[args.select_by]
        improved = (
            validation_score < best_validation_score
            if args.select_by == "loss"
            else validation_score > best_validation_score
        )
        if improved:
            best_validation_score = validation_score
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_metrics": validation_metrics,
                    "args": vars(args),
                },
                checkpoint_path,
            )
            print(f"saved {checkpoint_path}")

    if args.metrics_json is not None:
        metrics_path = Path(args.metrics_json)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps({"epochs": epoch_records}, indent=2))
        print(f"saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
