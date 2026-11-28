"""Single-view PyTorch dataset for Real-IAD classification and segmentation."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset


DEFECT_TO_ID = {
    "AK": 0,
    "BX": 1,
    "CH": 2,
    "HS": 3,
    "PS": 4,
    "QS": 5,
    "YW": 6,
    "ZW": 7,
}

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class RealIADSingleViewDataset(Dataset):
    """Load one Real-IAD camera image and its ground-truth mask per item."""

    def __init__(
        self,
        csv_path: str | Path,
        train: bool = False,
        category: str | list[str] | tuple[str, ...] | None = None,
        translation_pixels: int = 0,
        photometric_augmentation: bool = False,
        data_root: str | Path | None = None,
        image_size: int = 256,
    ) -> None:
        self.repo_root = Path(__file__).resolve().parent.parent
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_absolute():
            self.csv_path = self.repo_root / self.csv_path
        self.data_root = Path(data_root) if data_root is not None else None
        if self.data_root is not None and not self.data_root.is_absolute():
            self.data_root = self.repo_root / self.data_root
        self.image_size = image_size

        with self.csv_path.open(newline="") as file:
            self.rows = list(csv.DictReader(file))
        if category is not None:
            categories = {category} if isinstance(category, str) else set(category)
            self.rows = [row for row in self.rows if row["category"] in categories]
            if not self.rows:
                raise ValueError(f"No rows found for categories: {sorted(categories)}")
        self.train = train
        self.translation_pixels = translation_pixels
        self.photometric_augmentation = photometric_augmentation

    def _data_path(self, path: str) -> Path:
        if self.data_root is None:
            return self.repo_root / path
        relative = Path(path)
        try:
            relative = relative.relative_to("data/realiad_256")
        except ValueError:
            pass
        return self.data_root / relative

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        image_path = self._data_path(row["image_path"])
        image = Image.open(image_path).convert("RGB")

        if row["mask_path"]:
            mask_path = self._data_path(row["mask_path"])
            mask = Image.open(mask_path).convert("L")
        else:
            mask = Image.new("L", image.size, 0)

        target_size = (self.image_size, self.image_size)
        if image.size != target_size:
            image = image.resize(target_size, Image.Resampling.BILINEAR)
            mask = mask.resize(target_size, Image.Resampling.NEAREST)

        if self.train and torch.rand(()) < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.train and torch.rand(()) < 0.5:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        if self.translation_pixels > 0:
            limit = self.translation_pixels
            dx = int(torch.randint(-limit, limit + 1, ()).item())
            dy = int(torch.randint(-limit, limit + 1, ()).item())
            inverse_affine = (1, 0, -dx, 0, 1, -dy)
            image = image.transform(
                image.size,
                Image.Transform.AFFINE,
                inverse_affine,
                resample=Image.Resampling.BILINEAR,
                fillcolor=image.getpixel((0, 0)),
            )
            mask = mask.transform(
                mask.size,
                Image.Transform.AFFINE,
                inverse_affine,
                resample=Image.Resampling.NEAREST,
                fillcolor=0,
            )

        if self.photometric_augmentation:
            brightness = 0.8 + 0.4 * torch.rand(()).item()
            contrast = 0.8 + 0.4 * torch.rand(()).item()
            saturation = 0.9 + 0.2 * torch.rand(()).item()
            image = ImageEnhance.Brightness(image).enhance(brightness)
            image = ImageEnhance.Contrast(image).enhance(contrast)
            image = ImageEnhance.Color(image).enhance(saturation)

        image_array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        # Preserve soft edge values in resized Real-IAD masks instead of turning
        # every faint nonzero interpolation pixel into full foreground.
        mask_array = np.asarray(mask, dtype=np.float32)[None] / 255.0
        image_tensor = torch.from_numpy(image_array)
        mask_tensor = torch.from_numpy(mask_array)
        image_tensor = (image_tensor - IMAGENET_MEAN) / IMAGENET_STD

        is_defective = row["label"] == "NG"
        defect_type = row["defect_type"]
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(float(is_defective), dtype=torch.float32),
            "defect_type_id": torch.tensor(
                DEFECT_TO_ID.get(defect_type, -1), dtype=torch.long
            ),
            "defect_type": defect_type or "OK",
            "category": row["category"],
            "sample_id": row["sample_id"],
            "camera": row["camera"],
            "image_path": row["image_path"],
        }


def make_dataloader(
    split: str,
    batch_size: int = 32,
    num_workers: int = 0,
    category: str | list[str] | tuple[str, ...] | None = None,
    augment_train: bool = True,
    translation_pixels: int = 0,
    photometric_augmentation: bool = False,
    data_root: str | Path | None = None,
    image_size: int = 256,
) -> DataLoader:
    """Create a DataLoader for train, val, or test."""
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be 'train', 'val', or 'test'")

    dataset = RealIADSingleViewDataset(
        f"data/splits/{split}.csv",
        train=split == "train" and augment_train,
        category=category,
        translation_pixels=translation_pixels if split == "train" else 0,
        photometric_augmentation=(
            photometric_augmentation if split == "train" else False
        ),
        data_root=data_root,
        image_size=image_size,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


if __name__ == "__main__":
    loader = make_dataloader("train", batch_size=4)
    batch = next(iter(loader))
    print("images:", tuple(batch["image"].shape))
    print("masks: ", tuple(batch["mask"].shape))
    print("labels:", tuple(batch["label"].shape))
