import sys
import unittest
from pathlib import Path


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from evaluate import classification_metrics  # noqa: E402
from evaluate_product import (  # noqa: E402
    aggregate_product_scores,
    choose_high_recall_threshold,
    choose_validation_threshold,
    product_metrics,
)


class EvaluationTest(unittest.TestCase):
    def test_classification_metrics_match_confusion_counts(self) -> None:
        metrics = classification_metrics(tp=8, fp=2, fn=1, tn=9)

        self.assertEqual(metrics["tp"], 8)
        self.assertEqual(metrics["fp"], 2)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tn"], 9)
        self.assertAlmostEqual(metrics["recall"], 8 / 9)
        self.assertAlmostEqual(metrics["precision"], 8 / 10)
        self.assertAlmostEqual(metrics["f1"], 16 / 19)

    def test_product_uses_highest_camera_score(self) -> None:
        views = [
            {"product_id": "good", "score": 0.1, "label": 0, "camera": "C1"},
            {"product_id": "good", "score": 0.2, "label": 0, "camera": "C2"},
            {"product_id": "bad", "score": 0.3, "label": 1, "camera": "C1"},
            {"product_id": "bad", "score": 0.8, "label": 1, "camera": "C2"},
        ]

        products = aggregate_product_scores(views)
        by_id = {product["product_id"]: product for product in products}

        self.assertEqual(by_id["good"]["score"], 0.2)
        self.assertEqual(by_id["bad"]["score"], 0.8)
        self.assertEqual(by_id["bad"]["views"], 2)
        self.assertEqual(
            product_metrics(products, threshold=0.5),
            classification_metrics(tp=1, fp=0, fn=0, tn=1),
        )

    def test_thresholds_are_selected_from_validation_products(self) -> None:
        products = [
            {"score": 0.9, "label": 1},
            {"score": 0.6, "label": 1},
            {"score": 0.4, "label": 1},
            {"score": 0.5, "label": 0},
            {"score": 0.45, "label": 0},
        ]

        best_threshold, best_metrics = choose_validation_threshold(products)
        recall_threshold, recall_metrics = choose_high_recall_threshold(
            products, minimum_recall=1.0
        )

        self.assertEqual(best_threshold, 0.6)
        self.assertAlmostEqual(best_metrics["f1"], 0.8)
        self.assertEqual(recall_threshold, 0.4)
        self.assertEqual(recall_metrics["recall"], 1.0)

    def test_conflicting_camera_labels_are_rejected(self) -> None:
        views = [
            {"product_id": "same", "score": 0.1, "label": 0, "camera": "C1"},
            {"product_id": "same", "score": 0.9, "label": 1, "camera": "C2"},
        ]

        with self.assertRaisesRegex(ValueError, "Conflicting labels"):
            aggregate_product_scores(views)


if __name__ == "__main__":
    unittest.main()
