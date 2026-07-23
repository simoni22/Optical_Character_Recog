"""Segmentation must find the right number of lines, in reading order."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.pipeline import preprocess, to_grayscale
from src.preprocessing.segmentation import segment_lines
from src.utils.config import load_config

CONFIG = load_config()


def render_page(lines: list[str], height: int = 400, width: int = 900) -> np.ndarray:
    """White page with one rendered text line per entry, evenly spaced."""
    page = np.full((height, width, 3), 255, dtype=np.uint8)
    step = height // (len(lines) + 1)
    for i, text in enumerate(lines):
        y = step * (i + 1)
        cv2.putText(page, text, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    return page


def test_three_lines_found_in_order():
    page = render_page(["the quick brown fox", "jumps over the", "lazy dog"])
    regions = segment_lines(to_grayscale(page), CONFIG)
    assert len(regions) == 3
    ys = [r.box[1] for r in regions]
    assert ys == sorted(ys)


def test_single_line():
    page = render_page(["hello world"])
    regions = segment_lines(to_grayscale(page), CONFIG)
    assert len(regions) == 1


def test_blank_page_falls_back_to_whole_image():
    page = np.full((300, 600, 3), 255, dtype=np.uint8)
    regions = segment_lines(to_grayscale(page), CONFIG)
    assert len(regions) == 1
    assert regions[0].box == (0, 0, 600, 300)


def test_full_preprocess_then_segment():
    page = render_page(["first line", "second line"])
    gray = preprocess(page, CONFIG)
    regions = segment_lines(gray, CONFIG)
    assert len(regions) == 2


def test_crops_are_within_page():
    page = render_page(["edge case near the border of the page"])
    gray = to_grayscale(page)
    for region in segment_lines(gray, CONFIG):
        x, y, w, h = region.box
        assert x >= 0 and y >= 0
        assert x + w <= gray.shape[1] and y + h <= gray.shape[0]
        assert region.crop.shape == (h, w)
