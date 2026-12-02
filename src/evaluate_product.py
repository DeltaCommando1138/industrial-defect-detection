"""Combine five camera scores into one product-level defect decision."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from evaluate import classification_metrics, load_model, print_classification
from realiad_dataset import make_dataloader
from train import choose_device


def aggregate_product_scores(view_predictions: list[dict]) -> list[dict]:
    """Use the highest camera probability as each product's defect score."""
    grouped: dict[str, dict] = defaultdict(
        lambda: {"scores": [], "cameras": [], "label": None}
    )
    for view in view_predictions:
        product = grouped[view["product_id"]]
        if product["label"] is not None and product["label"] != view["label"]:
            raise ValueError(f"Conflicting labels for {view['product_id']}")
        product["label"] = view["label"]
        product["scores"].append(float(view["score"]))
        product["cameras"].append(view["camera"])

    return [
        {
            "product_id": product_id,
            "score": max(product["scores"]),
            "label": product["label"],
            "views": len(product["scores"]),
        }
        for product_id, product in sorted(grouped.items())
    ]


def collect_product_scores(model, loader, device: torch.device) -> list[dict]:
    """Run every camera image and aggregate the resulting view predictions."""
    views = []
    with torch.inference_mode():
        for batch in loader:
            outputs = model(batch["image"].to(device))
            scores = torch.sigmoid(outputs["classification_logits"]).cpu().tolist()
            labels = batch["label"].int().tolist()
            for index, score in enumerate(scores):
                views.append(
                    {
                        "product_id": str(Path(batch["image_path"][index]).parent),
                        "score": float(score),
                        "label": labels[index],
                        "camera": batch["camera"][index],
                    }
                )
    return aggregate_product_scores(views)


def product_metrics(products: list[dict], threshold: float) -> dict[str, float | int]:
    """Calculate product confusion counts and derived binary metrics."""
    tp = fp = fn = tn = 0
    for product in products:
        prediction = product["score"] >= threshold
        target = bool(product["label"])
        tp += int(prediction and target)
        fp += int(prediction and not target)
        fn += int(not prediction and target)
        tn += int(not prediction and not target)
    return classification_metrics(tp, fp, fn, tn)


def choose_validation_threshold(products: list[dict]) -> tuple[float, dict]:
    """Choose the validation threshold with the highest product F1."""
    candidates = [0.0, 1.0] + sorted({product["score"] for product in products})
    scored = [(threshold, product_metrics(products, threshold)) for threshold in candidates]
    return max(
        scored,
        key=lambda item: (
            item[1]["f1"],
            item[1]["recall"],
            item[1]["precision"],
            item[1]["accuracy"],
        ),
    )


def choose_high_recall_threshold(
    products: list[dict], minimum_recall: float
) -> tuple[float, dict]:
    """Choose the most specific validation threshold meeting a recall target."""
    candidates = [0.0, 1.0] + sorted({product["score"] for product in products})
    scored = [(threshold, product_metrics(products, threshold)) for threshold in candidates]
    eligible = [item for item in scored if item[1]["recall"] >= minimum_recall]
    return max(
        eligible,
        key=lambda item: (
            item[1]["specificity"],
            item[1]["precision"],
            item[1]["f1"],
            item[0],
        ),
    )


def print_product_result(name: str, threshold: float, metrics: dict) -> None:
    print(f"{name}_threshold={threshold:.6f}")
    print_classification(name, metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--category", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--minimum-recall", type=float, default=0.95)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--image-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.minimum_recall <= 1:
        raise ValueError("--minimum-recall must be in (0, 1]")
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
    validation_products = collect_product_scores(
        model, make_dataloader("val", **loader_options), device
    )
    test_products = collect_product_scores(
        model, make_dataloader("test", **loader_options), device
    )

    best_threshold, validation_metrics = choose_validation_threshold(validation_products)
    recall_threshold, validation_recall_metrics = choose_high_recall_threshold(
        validation_products, args.minimum_recall
    )
    view_counts = [product["views"] for product in test_products]

    print(f"device={device}")
    print(f"validation_products={len(validation_products)}")
    print(f"test_products={len(test_products)}")
    print(f"test_views_per_product_min={min(view_counts)}")
    print(f"test_views_per_product_max={max(view_counts)}")
    print_product_result("validation_product", best_threshold, validation_metrics)
    print_product_result(
        "test_product", best_threshold, product_metrics(test_products, best_threshold)
    )
    print_product_result(
        "validation_product_high_recall",
        recall_threshold,
        validation_recall_metrics,
    )
    print_product_result(
        "test_product_high_recall",
        recall_threshold,
        product_metrics(test_products, recall_threshold),
    )
    print_product_result(
        "validation_product_default",
        0.5,
        product_metrics(validation_products, 0.5),
    )
    print_product_result(
        "test_product_default", 0.5, product_metrics(test_products, 0.5)
    )


if __name__ == "__main__":
    main()
