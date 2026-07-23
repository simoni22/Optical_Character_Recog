#!/usr/bin/env python
"""Prepare uploaded pictures for fine-tuning: segment into line crops, draft
labels, assign train/val/test splits by source picture.

    python scripts/prepare_data.py                # segment + draft labels with base model
    python scripts/prepare_data.py --no-draft     # segment only, leave text empty

Re-running is safe: existing rows in labels.csv (e.g. human-corrected text)
are preserved; only new crops are added.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare import prepare
from src.utils.config import load_config, resolve_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment and label pictures in data/real/.")
    parser.add_argument("--real-dir", default=str(REPO_ROOT / "data" / "real"))
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-draft", action="store_true",
                        help="Skip base-model draft transcriptions for unlabeled crops")
    args = parser.parse_args()

    config = load_config(args.config)
    recognizer = None
    if not args.no_draft:
        from src.models.trocr import TrOCRRecognizer
        checkpoint = resolve_checkpoint(config, "base")
        print(f"Loading {checkpoint} for draft labels ...", file=sys.stderr)
        recognizer = TrOCRRecognizer.from_config(config, checkpoint)

    rows = prepare(Path(args.real_dir), config, recognizer)

    splits = Counter(r.split for r in rows)
    review = sum(r.needs_review for r in rows)
    print(f"{len(rows)} line crops from {len({r.source for r in rows})} pictures "
          f"-> {dict(splits)}")
    print(f"{review} crops need human review (needs_review=1 in labels.csv)")
    print(f"Labels file: {Path(args.real_dir) / 'lines' / 'labels.csv'}")


if __name__ == "__main__":
    main()
