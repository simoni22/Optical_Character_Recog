"""Page -> text-line segmentation.

TrOCR reads one text line (or word) at a time, so this module turns a
preprocessed grayscale page into an ordered list of line crops. The approach is
classical and segmentation-loose (CLAUDE.md §6.4): binarize, dilate horizontally
so characters/words within a line merge into one blob, take contour bounding
boxes, group boxes that share a vertical band into a single line, sort
top-to-bottom. CTC/transformer decoding removes any need for per-character cuts.
"""
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.preprocessing.pipeline import ink_mask


@dataclass
class LineRegion:
    """A detected text line: crop from the grayscale page plus its bounding box."""
    crop: np.ndarray
    box: tuple[int, int, int, int]  # x, y, w, h


def _candidate_boxes(gray: np.ndarray, min_area_ratio: float, min_height_px: int) -> list[tuple[int, int, int, int]]:
    """Find blob bounding boxes after merging ink horizontally into line-shaped blobs."""
    h, w = gray.shape
    binary = ink_mask(gray)

    # Kernel width scales with the page so word gaps merge but separate lines don't.
    kernel_w = max(20, w // 25)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    dilated = cv2.dilate(binary, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * h * w
    boxes = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw * bh >= min_area and bh >= min_height_px:
            boxes.append((x, y, bw, bh))
    return boxes


def _group_into_lines(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Merge boxes whose vertical centers fall in the same band (wandering baselines
    and big word gaps often split one written line into several blobs)."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[1] + b[3] / 2)
    lines: list[list[tuple[int, int, int, int]]] = [[boxes[0]]]
    for box in boxes[1:]:
        current = lines[-1]
        line_top = min(b[1] for b in current)
        line_bottom = max(b[1] + b[3] for b in current)
        center = box[1] + box[3] / 2
        if line_top <= center <= line_bottom:
            current.append(box)
        else:
            lines.append([box])

    merged = []
    for group in lines:
        x0 = min(b[0] for b in group)
        y0 = min(b[1] for b in group)
        x1 = max(b[0] + b[2] for b in group)
        y1 = max(b[1] + b[3] for b in group)
        merged.append((x0, y0, x1 - x0, y1 - y0))
    return sorted(merged, key=lambda b: b[1])


def segment_lines(gray: np.ndarray, config: dict[str, Any]) -> list[LineRegion]:
    """Split a preprocessed grayscale page into ordered text-line crops.

    Fallback: if nothing is detected (e.g. a tight photo of a single word),
    the whole image is returned as one line — the model still gets a chance.
    """
    cfg = config["segmentation"]
    h, w = gray.shape
    boxes = _group_into_lines(_candidate_boxes(gray, cfg["min_area_ratio"], cfg["min_height_px"]))

    if not boxes:
        return [LineRegion(crop=gray, box=(0, 0, w, h))]

    pad = cfg["pad_px"]
    regions = []
    for x, y, bw, bh in boxes:
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        regions.append(LineRegion(crop=gray[y0:y1, x0:x1], box=(x0, y0, x1 - x0, y1 - y0)))
    return regions
