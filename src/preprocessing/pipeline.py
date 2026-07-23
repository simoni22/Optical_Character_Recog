"""Photometric/geometric normalization (OpenCV).

Each step is a small, independently testable function; `preprocess` chains the
ones enabled in the config. Output stays grayscale (not hard-binarized): TrOCR
was trained on natural-looking crops, and hard binarization tends to destroy
faint pencil strokes. Binarization happens only inside segmentation.
"""
from typing import Any

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR/BGRA/gray input to single-channel grayscale."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_max_side(gray: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale so the longest side is at most `max_side` (phone photos are huge,
    and denoising/segmentation cost scales with pixels)."""
    h, w = gray.shape
    longest = max(h, w)
    if longest <= max_side:
        return gray
    scale = max_side / longest
    return cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def denoise(gray: np.ndarray) -> np.ndarray:
    """Suppress paper texture and sensor noise while keeping stroke edges."""
    return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate page skew (degrees, counter-clockwise positive) from the ink pixels'
    minimum-area bounding rectangle."""
    binary = ink_mask(gray)
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 50:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    # minAreaRect returns angles in (0, 90]; map to the smallest rotation that levels the text.
    if angle > 45:
        angle -= 90
    return angle


def deskew(gray: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """Rotate the image so text lines are horizontal. Estimates beyond `max_angle`
    are almost always the rect locking onto the page border rather than the text,
    so they are ignored."""
    angle = estimate_skew_angle(gray)
    if abs(angle) < 0.1 or abs(angle) > max_angle:
        return gray
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """CLAHE: lifts faint pencil strokes without blowing out the paper the way
    global histogram equalization would."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def ink_mask(gray: np.ndarray) -> np.ndarray:
    """Binary mask of ink pixels (white-on-black), via adaptive thresholding so it
    survives uneven lighting across a photographed page."""
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=15,
    )


def preprocess(image: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """Full normalization chain: image (any format) -> clean grayscale page."""
    cfg = config["preprocessing"]
    gray = to_grayscale(image)
    gray = resize_max_side(gray, cfg["max_side"])
    if cfg["denoise"]:
        gray = denoise(gray)
    if cfg["deskew"]:
        gray = deskew(gray, cfg["deskew_max_angle"])
    if cfg["clahe"]:
        gray = enhance_contrast(gray)
    return gray
