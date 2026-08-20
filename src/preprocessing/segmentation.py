"""Page -> ordered single-line crops.

Binarize, dilate horizontally so words within a line merge into one blob, take
contour boxes, split blobs that weld two lines together, group boxes into lines
by vertical overlap, then drop boxes far shorter than a real line (stray i-dots,
edge slivers). Assumes an upright, background-free page (see crop_to_page)."""
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.preprocessing.pipeline import ink_mask


@dataclass
class LineRegion:
    crop: np.ndarray
    box: tuple[int, int, int, int]  # x, y, w, h


def _candidate_boxes(gray: np.ndarray, min_area_ratio: float, min_height_px: int) -> list[tuple[int, int, int, int]]:
    h, w = gray.shape
    binary = ink_mask(gray)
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


def _split_tall_boxes(binary: np.ndarray, boxes: list[tuple[int, int, int, int]],
                      min_height_px: int) -> list[tuple[int, int, int, int]]:
    """Split boxes much taller than the median at horizontal-projection valleys:
    touching descenders can weld several lines into one blob."""
    if not boxes:
        return []
    median_h = float(np.median([b[3] for b in boxes]))
    out = []
    for x, y, w, h in boxes:
        if h <= 1.7 * median_h:
            out.append((x, y, w, h))
            continue
        profile = binary[y:y + h, x:x + w].sum(axis=1).astype(float)
        threshold = 0.08 * profile.max()
        in_line, start = False, 0
        for row, value in enumerate(profile):
            if value > threshold and not in_line:
                in_line, start = True, row
            elif value <= threshold and in_line:
                in_line = False
                if row - start >= min_height_px:
                    out.append((x, y + start, w, row - start))
        if in_line and h - start >= min_height_px:
            out.append((x, y + start, w, h - start))
    return out


def _group_into_lines(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Merge boxes into lines by majority vertical overlap (words and their dots
    on one baseline become a single line)."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[1] + b[3] / 2)
    lines: list[list[tuple[int, int, int, int]]] = [[boxes[0]]]
    for box in boxes[1:]:
        current = lines[-1]
        line_top = min(b[1] for b in current)
        line_bottom = max(b[1] + b[3] for b in current)
        overlap = min(line_bottom, box[1] + box[3]) - max(line_top, box[1])
        if overlap > 0.3 * box[3]:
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


def _drop_small(boxes: list[tuple[int, int, int, int]], min_height_ratio: float) -> list[tuple[int, int, int, int]]:
    """Remove lines far shorter than the median (stray dots, edge slivers)."""
    if not boxes:
        return []
    median_h = float(np.median([b[3] for b in boxes]))
    return [b for b in boxes if b[3] >= min_height_ratio * median_h]


def _drop_empty(binary: np.ndarray, boxes: list[tuple[int, int, int, int]],
                min_ink_ratio: float) -> list[tuple[int, int, int, int]]:
    """Remove boxes with almost no ink (page-edge/background slivers)."""
    kept = []
    for x, y, w, h in boxes:
        if binary[y:y + h, x:x + w].mean() / 255.0 >= min_ink_ratio:
            kept.append((x, y, w, h))
    return kept


def segment_lines(gray: np.ndarray, config: dict[str, Any]) -> list[LineRegion]:
    """Split a preprocessed grayscale page into ordered line crops; falls back to
    the whole image when nothing is detected (e.g. a tight single-word photo)."""
    cfg = config["segmentation"]
    h, w = gray.shape
    binary = ink_mask(gray)
    boxes = _candidate_boxes(gray, cfg["min_area_ratio"], cfg["min_height_px"])
    boxes = _split_tall_boxes(binary, boxes, cfg["min_height_px"])
    boxes = _group_into_lines(boxes)
    boxes = _drop_small(boxes, cfg["min_height_ratio"])
    boxes = _drop_empty(binary, boxes, cfg["min_ink_ratio"])

    if not boxes:
        return [LineRegion(crop=gray, box=(0, 0, w, h))]

    pad = cfg["pad_px"]
    regions = []
    for x, y, bw, bh in boxes:
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        regions.append(LineRegion(crop=gray[y0:y1, x0:x1], box=(x0, y0, x1 - x0, y1 - y0)))
    return regions
