import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from realiad_dataset import RealIADSingleViewDataset  # noqa: E402
from train import positive_and_topk_empty_bce, positive_mask_dice_loss  # noqa: E402


class TrainingOptionsTest(unittest.TestCase):
    def test_positive_dice_ignores_empty_items(self) -> None:
        logits = torch.zeros((2, 1, 2, 2))
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 0] = 1.0

        combined = positive_mask_dice_loss(logits, targets)
        positive_only = positive_mask_dice_loss(logits[:1], targets[:1])

        self.assertTrue(torch.allclose(combined, positive_only))

    def test_topk_empty_bce_uses_hardest_empty_pixels(self) -> None:
        logits = torch.tensor([[[[-4.0, 0.0], [2.0, -2.0]]]])
        targets = torch.zeros_like(logits)

        actual = positive_and_topk_empty_bce(
            logits, targets, empty_top_k=1, empty_weight=1.0
        )
        per_pixel = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )

        self.assertTrue(torch.allclose(actual, per_pixel.max()))

    def test_loader_preserves_soft_mask_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "image.png"
            mask_path = root / "mask.png"
            csv_path = root / "rows.csv"
            Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image_path)
            Image.fromarray(np.full((2, 2), 128, dtype=np.uint8)).save(mask_path)
            with csv_path.open("w", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=(
                        "image_path",
                        "mask_path",
                        "category",
                        "label",
                        "defect_type",
                        "sample_id",
                        "camera",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "image_path": image_path,
                        "mask_path": mask_path,
                        "category": "phone_battery",
                        "label": "NG",
                        "defect_type": "PS",
                        "sample_id": "S0001",
                        "camera": "C1",
                    }
                )

            item = RealIADSingleViewDataset(csv_path, image_size=2)[0]

        self.assertAlmostEqual(item["mask"][0, 0, 0].item(), 128 / 255, places=6)


if __name__ == "__main__":
    unittest.main()
