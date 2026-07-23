#!/usr/bin/env python
"""Evaluate the pipeline on a folder of images with ground-truth transcriptions.

Each image (jpg/jpeg/png) must have a same-stem .txt file next to it holding the
reference text. Reports per-image and corpus CER/WER (CLAUDE.md §6.6).

    python scripts/evaluate.py data/my_test_set/ [--model large]
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import cer, corpus_cer, corpus_wer, wer
from src.models.trocr import TrOCRRecognizer
from src.utils.config import load_config, resolve_checkpoint

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute CER/WER over a labeled folder.")
    parser.add_argument("folder", help="Folder of images with matching .txt ground truths")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", choices=["base", "large"], default=None)
    args = parser.parse_args()

    folder = Path(args.folder)
    samples = []
    for image_path in sorted(folder.iterdir()):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        gt_path = image_path.with_suffix(".txt")
        if not gt_path.exists():
            print(f"skipping {image_path.name}: no ground truth {gt_path.name}", file=sys.stderr)
            continue
        samples.append((image_path, gt_path.read_text().strip()))

    if not samples:
        sys.exit(f"No (image, .txt) pairs found in {folder}")

    config = load_config(args.config)
    checkpoint = resolve_checkpoint(config, args.model)
    print(f"Loading {checkpoint} ...", file=sys.stderr)
    recognizer = TrOCRRecognizer.from_config(config, checkpoint)

    from scripts.predict import transcribe_image

    references, hypotheses = [], []
    print(f"{'image':<30} {'CER':>7} {'WER':>7}  prediction")
    for image_path, reference in samples:
        hypothesis = transcribe_image(image_path, config, recognizer)
        references.append(reference)
        hypotheses.append(hypothesis)
        preview = hypothesis.replace("\n", " / ")
        print(f"{image_path.name:<30} {cer(reference, hypothesis):>7.3f} "
              f"{wer(reference, hypothesis):>7.3f}  {preview}")

    print("-" * 60)
    print(f"{'CORPUS (' + str(len(samples)) + ' images)':<30} "
          f"{corpus_cer(references, hypotheses):>7.3f} {corpus_wer(references, hypotheses):>7.3f}")


if __name__ == "__main__":
    main()
