# Progress

## 2026-07-23 — Phase 1 built: working inference pipeline (no training)

Scope pivot recorded in decisions.md: pretrained TrOCR, inference-only, working end-to-end this session.

Done:
- Repo scaffolded per CLAUDE.md §8 (trimmed — no training dirs); `.venv` with pinned-range requirements.
- `src/evaluation/metrics.py` — CER/WER via jiwer, unit-tested (9 tests).
- `src/preprocessing/pipeline.py` — grayscale → resize → denoise → deskew → CLAHE, each step a toggleable function.
- `src/preprocessing/segmentation.py` — page → ordered line crops (adaptive threshold, horizontal dilation, contour boxes, vertical-band grouping), whole-image fallback; unit-tested (5 tests).
- `src/models/trocr.py` — pretrained TrOCR wrapper (base/large via config), MPS/CPU auto-select, batched beam-search decoding.
- `scripts/predict.py` (CLI + `--debug`), `scripts/app.py` (Gradio UI), `scripts/evaluate.py` (CER/WER over labeled folder), `scripts/make_test_samples.py` (rendered sanity set).

## Next (phase 2 candidates)

- Collect real children's handwriting photos; label; run `scripts/evaluate.py` for an honest baseline + error analysis.
- Fine-tune TrOCR on child-like data (augmentation + synthetic rendering per CLAUDE.md §6.5) — needs GPU (Colab).
- Segmentation hardening on real photos: shadows, ruled paper lines, multi-column worksheets.
