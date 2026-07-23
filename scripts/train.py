#!/usr/bin/env python
"""Fine-tune TrOCR-base on the labeled line crops.

    python scripts/train.py                          # full run per config/finetune.yaml
    python scripts/train.py --smoke                  # overfit a tiny subset to prove wiring
    python scripts/train.py --run-name my-experiment  # separate experiment dir
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.training.train import run_training
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR on labeled line crops.")
    parser.add_argument("--config", default=str(REPO_ROOT / "config" / "finetune.yaml"))
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--smoke", action="store_true",
                        help="Overfit sanity check: few samples, few epochs, no augmentation")
    args = parser.parse_args()

    config = load_config(args.config)
    max_samples = None
    run_name = args.run_name
    if args.smoke:
        config["training"]["epochs"] = 20
        config["training"]["early_stopping_patience"] = 20
        config["training"]["label_smoothing"] = 0.0
        config["data"]["augment"] = False
        max_samples = 8
        run_name = run_name or "smoke"

    best_dir = run_training(config, max_samples=max_samples, run_name=run_name)
    print(f"\nTo use this model: add to config/default.yaml checkpoints:\n"
          f"  finetuned: {best_dir.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
