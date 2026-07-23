#!/usr/bin/env python
"""Local web UI: drag in a photo of handwriting, read the text back.

    python scripts/app.py          # then open the printed local URL
"""
import sys
from pathlib import Path

import gradio as gr
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.trocr import TrOCRRecognizer
from src.preprocessing.pipeline import preprocess
from src.preprocessing.segmentation import segment_lines
from src.utils.config import load_config, resolve_checkpoint

CONFIG = load_config()
_recognizers: dict[str, TrOCRRecognizer] = {}


def get_recognizer(model_name: str) -> TrOCRRecognizer:
    """Cache one recognizer per checkpoint so switching models doesn't reload."""
    checkpoint = resolve_checkpoint(CONFIG, model_name)
    if checkpoint not in _recognizers:
        _recognizers[checkpoint] = TrOCRRecognizer.from_config(CONFIG, checkpoint)
    return _recognizers[checkpoint]


def transcribe(image: np.ndarray | None, model_name: str):
    if image is None:
        return "", []
    recognizer = get_recognizer(model_name)
    # Gradio delivers RGB; our OpenCV pipeline expects BGR.
    gray = preprocess(image[..., ::-1].copy() if image.ndim == 3 else image, CONFIG)
    regions = segment_lines(gray, CONFIG)
    texts = recognizer.recognize([r.crop for r in regions])
    full_text = "\n".join(t for t in texts if t)
    gallery = [(region.crop, text or "(empty)") for region, text in zip(regions, texts)]
    return full_text, gallery


demo = gr.Interface(
    fn=transcribe,
    inputs=[
        gr.Image(label="Handwriting photo", type="numpy"),
        gr.Dropdown(sorted(CONFIG["model"]["checkpoints"]), value=CONFIG["model"]["name"],
                    label="Model"),
    ],
    outputs=[
        gr.Textbox(label="Transcription", lines=4, show_copy_button=True),
        gr.Gallery(label="Detected lines (check these if the text looks wrong)", columns=1),
    ],
    title="Children's Handwriting OCR",
    description="Upload a photo of English handwriting — the pipeline straightens and "
                "segments it with OpenCV, then a pretrained TrOCR model reads each line.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
