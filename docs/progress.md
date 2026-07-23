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

## 2026-07-23 (evening) — Phase 2: fine-tuning pipeline built and run on real data

Assignment scope confirmed: design, **train**, evaluate — fine-tune TrOCR-base (large untouched).

Built and verified:
- `scripts/prepare_data.py` — segments uploaded pictures into line crops, drafts labels with the base model, deterministic split **by source picture** (test_pic pinned to test).
- Dataset (17 pictures → 38 crops, reviewed by hand): 17 train / 2 val / 5 test usable lines. Unusable crops (busy-background card photo, torn edges, printed header, merged blob) kept in labels.csv with empty text.
- `src/data/dataset.py` — TrOCR tensors + label masking + label-preserving augmentation (train only).
- `src/training/train.py` — Seq2SeqTrainer, val-CER checkpoint selection, seeded, config-driven. Overfit smoke test passes (8 lines → train CER 2.7% in 2 min on MPS).
- Training runs: childtune-v1 (LR 1e-5, early-stopped at epoch 11 — undertrained; the 2-line val set is too weak a signal), childtune-v2 (LR 2e-5, 80 epochs, train loss → 0.58).

### Results on the held-out test lines (never trained on)

| Model | CER | WER |
|---|---|---|
| base (pretrained) | 0.484 | 0.933 |
| childtune-v2 | 0.452 | 0.867 |

**Honest read:** the training methodology is proven end-to-end, but 17 training lines — mostly in styles unlike the test pictures — cannot teach child letterforms, so the accuracy gain is marginal. The failing test lines (test_pic's "animals", the widely-spaced apple sentence) fail for both models. Neat-handwriting sanity set (data/samples): **no regression** — childtune-v2 scores CER 0.004 / WER 0.019 vs base's 0.025 / 0.111 (the fine-tune removed base's spurious-punctuation habit).

### The lever: more data

Everything is in place so that adding pictures is the *only* remaining step to better accuracy:
1. Drop pictures into `data/real/` (ideally printed child handwriting like test_pic, several pages per child).
2. `python scripts/prepare_data.py` → review flagged rows in `data/real/lines/labels.csv`.
3. `python scripts/train.py` → new checkpoint under `experiments/`.
4. `python scripts/evaluate.py --labels-csv data/real/lines/labels.csv --split test --model finetuned`.

Rough guide: 50–100 child-style lines → visible improvement; 300+ → real generalization.

## Next

- Collect more real children's pages (the single highest-value action).
- Segmentation hardening: busy backgrounds (the card photo failure), ruled-line removal.
- Optional: freeze-encoder run and per-character confusion analysis for the report.
