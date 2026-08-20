"""Photometric/geometric normalization (OpenCV). Output stays grayscale;
binarization happens only inside segmentation."""
from typing import Any

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_max_side(gray: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale so the longest side is at most `max_side`."""
    h, w = gray.shape
    longest = max(h, w)
    if longest <= max_side:
        return gray
    scale = max_side / longest
    return cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def crop_to_page(gray: np.ndarray, min_ratio: float = 0.3) -> np.ndarray:
    """Crop to the bright paper region, dropping a darker background border
    (carpet, desk). No-op when the page already fills the frame or no clear
    page region is found."""
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    ratio = (w * h) / float(gray.shape[0] * gray.shape[1])
    if ratio < min_ratio or ratio > 0.97:
        return gray  # detection failed, or the page already fills the frame
    m = 6
    y0, y1 = max(0, y - m), min(gray.shape[0], y + h + m)
    x0, x1 = max(0, x - m), min(gray.shape[1], x + w + m)
    return gray[y0:y1, x0:x1]


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Skew estimate (degrees) from the ink pixels' minimum-area rectangle."""
    binary = ink_mask(gray)
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 50:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    # minAreaRect returns (0, 90]; map to the smallest leveling rotation.
    if angle > 45:
        angle -= 90
    return angle


def deskew(gray: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """Rotate text level. Estimates beyond `max_angle` are treated as the
    rectangle locking onto the page border, not the text, and ignored."""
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
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def ink_mask(gray: np.ndarray) -> np.ndarray:
    """Binary ink mask (white-on-black) via adaptive thresholding, robust to
    uneven lighting across a photographed page."""
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=15,
    )


def preprocess(image: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    cfg = config["preprocessing"]
    gray = to_grayscale(image)
    if cfg.get("crop_to_page"):
        gray = crop_to_page(gray)
    gray = resize_max_side(gray, cfg["max_side"])
    if cfg["denoise"]:
        gray = denoise(gray)
    if cfg["deskew"]:
        gray = deskew(gray, cfg["deskew_max_angle"])
    if cfg["clahe"]:
        gray = enhance_contrast(gray)
    return gray
