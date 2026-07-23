#!/usr/bin/env python
"""Render a small labeled test set with handwriting-style macOS fonts.

Not training data — just a sanity set so evaluate.py has something to score
before real photos arrive. Writes image + same-stem .txt pairs (the format
evaluate.py expects) into data/samples/.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "samples"

FONTS = {
    "bradley": "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "chalkboard": "/System/Library/Fonts/Supplemental/Chalkboard.ttc",
    "comic": "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
}

SAMPLES = {
    "single_word": ["hello"],
    "single_line": ["the cat sat on the mat"],
    "multi_line": ["My name is Dana", "I like to play outside", "with my dog Rex"],
}


def render(lines: list[str], font_path: str, font_size: int = 56) -> Image.Image:
    font = ImageFont.truetype(font_path, font_size)
    line_height = int(font_size * 1.8)
    width = 60 + max(int(font.getlength(line)) for line in lines)
    height = line_height * (len(lines) + 1)
    page = Image.new("L", (width, height), color=250)
    draw = ImageDraw.Draw(page)
    for i, line in enumerate(lines):
        draw.text((30, line_height * (i + 1) - font_size // 2), line, fill=20, font=font)
    return page


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for font_name, font_path in FONTS.items():
        if not Path(font_path).exists():
            print(f"skipping {font_name}: font not found", file=sys.stderr)
            continue
        for sample_name, lines in SAMPLES.items():
            stem = f"{font_name}_{sample_name}"
            render(lines, font_path).save(OUT_DIR / f"{stem}.png")
            (OUT_DIR / f"{stem}.txt").write_text("\n".join(lines))
            print(f"wrote {stem}.png")


if __name__ == "__main__":
    main()
