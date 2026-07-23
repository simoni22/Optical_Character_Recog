"""Dataset over labeled line crops for TrOCR fine-tuning.

Each item: line crop image -> processor pixel_values; transcription -> token
ids with padding masked to -100 so the cross-entropy loss ignores pad
positions (the standard seq2seq labeling convention).

Train-time augmentation jitters the *existing* real crops (geometry, lighting,
noise) — no new content is created, but a small real dataset effectively
multiplies, which is the difference between memorizing tens of lines and
learning child letterforms from them.
"""
import csv
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import TrOCRProcessor


def build_train_augmentation() -> A.Compose:
    """Gentle, label-preserving distortions: nothing here can change what the
    text says, only how the strokes/paper look."""
    return A.Compose([
        A.Rotate(limit=3, border_mode=cv2.BORDER_CONSTANT, fill=255, p=0.7),
        A.Affine(scale=(0.9, 1.1), shear={"x": (-6, 6)}, translate_percent=(-0.02, 0.02),
                 border_mode=cv2.BORDER_CONSTANT, fill=255, p=0.7),
        A.ElasticTransform(alpha=30, sigma=6, border_mode=cv2.BORDER_CONSTANT, fill=255, p=0.4),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.4),
        A.GaussianBlur(blur_limit=(3, 5), p=0.3),
    ])


class HandwritingLineDataset(Dataset):
    def __init__(
        self,
        labels_csv: str | Path,
        processor: TrOCRProcessor,
        split: str,
        augment: bool = False,
        max_target_length: int = 96,
        include_unreviewed: bool = True,
    ) -> None:
        self.lines_dir = Path(labels_csv).parent
        self.processor = processor
        self.max_target_length = max_target_length
        self.augmentation = build_train_augmentation() if augment else None

        with open(labels_csv, newline="") as f:
            rows = list(csv.DictReader(f))
        self.samples = [
            (row["file"], row["text"])
            for row in rows
            if row["split"] == split and row["text"].strip()
            and (include_unreviewed or not int(row["needs_review"]))
        ]
        if not self.samples:
            raise ValueError(f"No labeled samples for split={split!r} in {labels_csv}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        filename, text = self.samples[idx]
        gray = cv2.imread(str(self.lines_dir / filename), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(self.lines_dir / filename)
        if self.augmentation is not None:
            gray = self.augmentation(image=gray)["image"]
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        pixel_values = self.processor(images=rgb, return_tensors="pt").pixel_values[0]
        labels = self.processor.tokenizer(
            text, padding="max_length", max_length=self.max_target_length, truncation=True,
        ).input_ids
        labels = [tok if tok != self.processor.tokenizer.pad_token_id else -100 for tok in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}


def load_split_texts(labels_csv: str | Path, split: str) -> list[str]:
    """Reference transcriptions for a split (for evaluation reporting)."""
    with open(labels_csv, newline="") as f:
        return [row["text"] for row in csv.DictReader(f)
                if row["split"] == split and row["text"].strip()]
