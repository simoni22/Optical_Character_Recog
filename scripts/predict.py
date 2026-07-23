#!/usr/bin/env python
"""CLI: photo of handwriting in, text out.

    python scripts/predict.py path/to/image.jpg
    python scripts/predict.py image.jpg --model large --debug debug_output/
"""
import argparse
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.trocr import TrOCRRecognizer
from src.preprocessing.pipeline import preprocess
from src.preprocessing.segmentation import segment_lines
from src.utils.config import load_config, resolve_checkpoint


def transcribe_image(image_path: str | Path, config: dict, recognizer: TrOCRRecognizer,
                     debug_dir: str | Path | None = None) -> str:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    gray = preprocess(image, config)
    regions = segment_lines(gray, config)
    texts = recognizer.recognize([r.crop for r in regions])
    if debug_dir:
        from src.utils.viz import save_debug_images
        save_debug_images(debug_dir, image, gray, regions, texts)
    return "\n".join(t for t in texts if t)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe handwriting from an image.")
    parser.add_argument("image", help="Path to the handwriting photo")
    parser.add_argument("--config", default=None, help="YAML config path (default: config/default.yaml)")
    parser.add_argument("--model", default=None,
                        help="Model short name from the config checkpoints map (base/large/finetuned/...)")
    parser.add_argument("--debug", metavar="DIR", default=None,
                        help="Save intermediate images (preprocessed page, line crops) to DIR")
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint = resolve_checkpoint(config, args.model)
    print(f"Loading {checkpoint} ...", file=sys.stderr)
    recognizer = TrOCRRecognizer.from_config(config, checkpoint)
    print(f"Device: {recognizer.device}", file=sys.stderr)

    text = transcribe_image(args.image, config, recognizer, debug_dir=args.debug)
    print(text)


if __name__ == "__main__":
    main()
