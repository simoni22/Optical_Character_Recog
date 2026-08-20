#!/usr/bin/env python
"""Segment pages in data/train/ and data/test/ into single-line crops.

data/train/ pages -> split train/val (by source page); data/test/ pages -> test.
Crops and a labels.csv (file, source, split, text, needs_review) are written to
data/lines/. Text is left blank for labeling. Re-running preserves existing rows.
"""
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.pipeline import preprocess
from src.preprocessing.segmentation import segment_lines
from src.utils.config import load_config

FIELDS = ["file", "source", "split", "text", "needs_review"]
VAL_FRACTION = 0.15  # of training pages held out for validation


def train_or_val(source: str) -> str:
    bucket = int(hashlib.md5(source.encode()).hexdigest(), 16) % 100
    return "val" if bucket < VAL_FRACTION * 100 else "train"


def main() -> None:
    config = load_config()
    lines_dir = REPO_ROOT / "data" / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    csv_path = lines_dir / "labels.csv"

    existing = {}
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            existing = {r["file"]: r for r in csv.DictReader(f)}

    rows = []
    for folder, base_split in [("train", None), ("test", "test")]:
        for page in sorted((REPO_ROOT / "data" / folder).glob("*.jpg")):
            image = cv2.imread(str(page))
            if image is None:
                continue
            gray = preprocess(image, config)
            regions = segment_lines(gray, config)
            split = base_split or train_or_val(page.stem)
            for i, region in enumerate(regions):
                name = f"{folder}_{page.stem}_line{i + 1:02d}.png"
                cv2.imwrite(str(lines_dir / name), region.crop)
                text = existing.get(name, {}).get("text", "")
                reviewed = existing.get(name, {}).get("needs_review", "1")
                rows.append({"file": name, "source": f"{folder}/{page.stem}",
                             "split": split, "text": text, "needs_review": reviewed})
            print(f"{folder}/{page.stem}: {len(regions)} lines -> {split}")

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    splits = Counter(r["split"] for r in rows)
    print(f"\nTotal {len(rows)} line crops -> {dict(splits)}")
    print(f"Labels: {csv_path}")


if __name__ == "__main__":
    main()
