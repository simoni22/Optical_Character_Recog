"""Fine-tuning data pipeline: split integrity, dataset tensors, label masking."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.prepare import assign_split, prepare
from src.utils.config import load_config

CONFIG = load_config()


def test_split_is_deterministic_and_by_picture():
    for name in ["page_a", "page_b", "kid3_notebook"]:
        assert assign_split(name) == assign_split(name)
    assert all(assign_split(n) in {"train", "val", "test"} for n in map(str, range(50)))


def test_test_pic_pinned_to_test():
    assert assign_split("test_pic") == "test"


def test_split_fractions_roughly_hold():
    splits = [assign_split(f"picture_{i}") for i in range(500)]
    test_frac = splits.count("test") / len(splits)
    val_frac = splits.count("val") / len(splits)
    assert 0.1 < test_frac < 0.3
    assert 0.05 < val_frac < 0.2


def _write_page(path: Path, lines: list[str]) -> None:
    page = np.full((150 * len(lines) + 60, 900, 3), 255, dtype=np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(page, text, (40, 120 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    cv2.imwrite(str(path), page)


def test_prepare_with_sidecar_txt(tmp_path):
    _write_page(tmp_path / "page1.jpg", ["hello world", "second line"])
    (tmp_path / "page1.txt").write_text("hello world\nsecond line")
    rows = prepare(tmp_path, CONFIG)
    assert len(rows) == 2
    assert [r.text for r in rows] == ["hello world", "second line"]
    assert all(r.needs_review == 0 for r in rows)
    assert (tmp_path / "lines" / "labels.csv").exists()


def test_prepare_preserves_human_corrections(tmp_path):
    _write_page(tmp_path / "page1.jpg", ["hello world"])
    prepare(tmp_path, CONFIG)  # no sidecar: text empty, flagged for review
    csv_path = tmp_path / "lines" / "labels.csv"
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows[0]["text"], rows[0]["needs_review"] = "hello world", "0"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    rows_after = prepare(tmp_path, CONFIG)  # re-run must not clobber the correction
    assert rows_after[0].text == "hello world"
    assert rows_after[0].needs_review == 0


@pytest.mark.slow
def test_dataset_tensors_and_label_masking(tmp_path):
    from transformers import TrOCRProcessor

    from src.data.dataset import HandwritingLineDataset

    _write_page(tmp_path / "page1.jpg", ["hello world", "second line"])
    (tmp_path / "page1.txt").write_text("hello world\nsecond line")
    rows = prepare(tmp_path, CONFIG)
    split = rows[0].split  # whatever page1 hashed to

    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    ds = HandwritingLineDataset(tmp_path / "lines" / "labels.csv", processor,
                                split, augment=True, max_target_length=32)
    item = ds[0]
    assert item["pixel_values"].shape == (3, 384, 384)
    assert item["labels"].shape == (32,)
    assert (item["labels"] == -100).any()          # padding masked
    decoded = processor.tokenizer.decode(
        [t for t in item["labels"].tolist() if t != -100], skip_special_tokens=True)
    assert decoded.strip() == "hello world"        # augmentation never touches the label
