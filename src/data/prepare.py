"""Turn uploaded pictures in data/real/ into labeled line crops for fine-tuning.

Flow: each picture is preprocessed and segmented with the phase-1 pipeline,
line crops land in data/real/lines/, and labels.csv holds one row per crop
(file, source, split, text, needs_review). Draft transcriptions can be
pre-filled by the base model and are flagged for human review.

Split is by SOURCE PICTURE, never by line: a page's writing style must not
leak from train into test. test_pic.jpg is pinned to the test split (it is
the phase-1 diagnosis image and the anchor of the 32.4% CER baseline).
"""
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from src.preprocessing.pipeline import preprocess
from src.preprocessing.segmentation import segment_lines

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PINNED_TEST_SOURCES = {"test_pic"}

CSV_FIELDS = ["file", "source", "split", "text", "needs_review"]


@dataclass
class LabeledLine:
    file: str          # crop filename inside lines/
    source: str        # source picture stem
    split: str         # train | val | test
    text: str          # transcription ("" until labeled)
    needs_review: int  # 1 = a human must confirm the text


def assign_split(source: str, val_fraction: float = 0.1, test_fraction: float = 0.2) -> str:
    """Deterministic split from a stable hash of the source picture name, so
    re-running preparation never shuffles pictures between splits."""
    if source in PINNED_TEST_SOURCES:
        return "test"
    bucket = int(hashlib.md5(source.encode()).hexdigest(), 16) % 100
    if bucket < test_fraction * 100:
        return "test"
    if bucket < (test_fraction + val_fraction) * 100:
        return "val"
    return "train"


def find_source_images(real_dir: Path) -> list[Path]:
    """Top-level pictures in data/real/ (the lines/ output dir is skipped)."""
    return sorted(
        p for p in real_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def find_manual_line_dirs(real_dir: Path) -> list[Path]:
    """Subdirectories of data/real/ (except lines/) hold manually cropped
    single-line images: each file is taken as one text line verbatim — no
    segmentation. They default to the train split (they exist because someone
    deliberately cropped them for training)."""
    return sorted(
        p for p in real_dir.iterdir()
        if p.is_dir() and p.name != "lines"
    )


def extract_lines(image_path: Path, out_dir: Path, config: dict[str, Any]) -> list[Path]:
    """Segment one picture into line crops saved as <stem>_line<NN>.png."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    gray = preprocess(image, config)
    regions = segment_lines(gray, config)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, region in enumerate(regions):
        crop_path = out_dir / f"{image_path.stem}_line{i + 1:02d}.png"
        cv2.imwrite(str(crop_path), region.crop)
        paths.append(crop_path)
    return paths


def sidecar_texts(image_path: Path, n_lines: int) -> list[str] | None:
    """If <picture>.txt exists and has exactly one text line per detected crop,
    use it as ground truth; otherwise the crops need manual labeling."""
    txt_path = image_path.with_suffix(".txt")
    if not txt_path.exists():
        return None
    lines = [ln.strip() for ln in txt_path.read_text().splitlines() if ln.strip()]
    return lines if len(lines) == n_lines else None


def load_labels(csv_path: Path) -> dict[str, LabeledLine]:
    """Existing rows keyed by crop filename — preserved across re-runs so human
    corrections are never overwritten."""
    if not csv_path.exists():
        return {}
    with open(csv_path, newline="") as f:
        return {
            row["file"]: LabeledLine(
                file=row["file"], source=row["source"], split=row["split"],
                text=row["text"], needs_review=int(row["needs_review"]),
            )
            for row in csv.DictReader(f)
        }


def save_labels(csv_path: Path, rows: list[LabeledLine]) -> None:
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: r.file):
            writer.writerow(vars(row))


def prepare(real_dir: Path, config: dict[str, Any], recognizer=None) -> list[LabeledLine]:
    """Process every picture in real_dir; returns the full label table.

    If a recognizer is given, unlabeled crops get a draft transcription from it
    (flagged needs_review=1 for human confirmation).
    """
    lines_dir = real_dir / "lines"
    csv_path = lines_dir / "labels.csv"
    existing = load_labels(csv_path)

    rows: list[LabeledLine] = []

    for line_dir in find_manual_line_dirs(real_dir):
        lines_dir.mkdir(parents=True, exist_ok=True)
        for image_path in sorted(line_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            crop_name = f"{line_dir.name}_{image_path.stem}.png"
            crop_path = lines_dir / crop_name
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            cv2.imwrite(str(crop_path), preprocess(image, config))
            if crop_name in existing:
                rows.append(existing[crop_name])
                continue
            draft = ""
            if recognizer is not None:
                draft = recognizer.recognize([cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)])[0]
            rows.append(LabeledLine(crop_name, line_dir.name, "train", draft, 1))

    for image_path in find_source_images(real_dir):
        crop_paths = extract_lines(image_path, lines_dir, config)
        texts = sidecar_texts(image_path, len(crop_paths))
        split = assign_split(image_path.stem)
        for i, crop_path in enumerate(crop_paths):
            if crop_path.name in existing:
                rows.append(existing[crop_path.name])  # keep human-reviewed labels
                continue
            if texts is not None:
                row = LabeledLine(crop_path.name, image_path.stem, split, texts[i], 0)
            else:
                draft = ""
                if recognizer is not None:
                    draft = recognizer.recognize([cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)])[0]
                row = LabeledLine(crop_path.name, image_path.stem, split, draft, 1)
            rows.append(row)

    save_labels(csv_path, rows)
    return rows
