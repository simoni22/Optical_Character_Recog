"""Debug visualization: save pipeline stages so failures are diagnosable."""
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.segmentation import LineRegion


def save_debug_images(
    out_dir: str | Path,
    original: np.ndarray,
    preprocessed: np.ndarray,
    regions: list[LineRegion],
    texts: list[str] | None = None,
) -> Path:
    """Write the original, the preprocessed page with line boxes drawn, and every
    line crop (named by reading order) into `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out / "00_original.png"), original)

    overlay = cv2.cvtColor(preprocessed, cv2.COLOR_GRAY2BGR)
    for i, region in enumerate(regions):
        x, y, w, h = region.box
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(overlay, str(i + 1), (x, max(0, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(str(out / "01_preprocessed_boxes.png"), overlay)

    for i, region in enumerate(regions):
        label = f"02_line_{i + 1:02d}"
        if texts and i < len(texts):
            safe = "".join(c if c.isalnum() else "_" for c in texts[i])[:40]
            label += f"_{safe}"
        cv2.imwrite(str(out / f"{label}.png"), region.crop)
    return out
