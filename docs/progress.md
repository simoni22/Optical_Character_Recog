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

### Results (childtune-v2, superseded)

First runs (v1 undertrained, v2 on 17 lines) barely moved test CER: 0.484 → 0.452. Root cause found by the team: page-photo crops carried ghost ink from vertically overlapping lines — contradictory supervision.

### 2026-07-23 (night) — data cleanup and childtune-v3 (current model)

- Segmentation fixes: vertical-overlap row grouping + projection-valley splitting of merged multi-line blobs (recovered 3 lines from the note).
- Team decision: **train only on inherently single-line images** (11 screenshot lines); the note's 9 labeled page-photo crops moved to the test split (now 14 lines). v1/v2/smoke checkpoints deleted.
- childtune-v3: from base, 100 epochs, LR 2e-5, ~11.5 min on MPS, train loss 0.61.

### Results on the held-out test lines (never trained on)

| Model | CER | WER |
|---|---|---|
| base (pretrained) | 0.357 | 0.722 |
| **childtune-v3** | **0.273** | **0.556** |

A 24% relative CER reduction. Child-print note lines improved most: "I can not", "come out", "Because I" now perfect; the apple sentence CER 0.643 → 0.357. Still failing: test_pic's "animals" (extreme letterforms, no training example of that child), "harts", "reases" fragments. Neat-handwriting sanity set: **no regression** (CER 0.004 vs base's 0.025).

### 2026-07-23 (late night) — childtune-v4: + hand-cropped note/card lines (registered model)

Team hand-cropped 8 clean line images (`data/real/Lines_note/`, `data/real/lines_mom/`); prepare_data.py now ingests any `data/real/` subdirectory as manual single-line crops (train split by default). Team-approved decision: train on test_pic's own lines — its test score is therefore partly memorization (recorded caveat; the other 10 test lines carry the generalization signal). 19 train lines total; v4 trained from base, same regime.

| Model | test CER | test WER |
|---|---|---|
| base | 0.357 | 0.722 |
| childtune-v3 (11 lines) | **0.273** | 0.556 |
| **childtune-v4 (19 lines, registered)** | 0.305 | **0.528** |

v4 vs v3 is within the noise of a 14-line test set: v3 edges CER, v4 edges WER. v4 is registered as `finetuned` because it clearly reads the *target child's* writing better — "to sort the" now correct (base and v3 both read "soft"), "animals." → "animajies" (was unrecognizable garbage) — which is what the manual crops were added to achieve. v3 kept on disk for comparison.

Neat-samples check: v4 CER 0.033 — a *slight* regression vs base (0.025) and v3 (0.004); specializing harder toward messy child print costs a little on clean handwriting. Acceptable trade for this project's goal; worth re-checking on future runs.

### 2026-07-23 (later) — childtune-v5: sharks notebook page — NEGATIVE RESULT, not registered

Added a notebook page (10 lines: 5 neat red teacher + 5 pencil child copies; one red + one pencil to val → 4 val lines; 27 train). v5 trained from base, same regime.

| Model | test CER | test WER | neat CER |
|---|---|---|---|
| childtune-v4 (registered) | 0.305 | 0.528 | 0.033 |
| childtune-v5 | 0.331 | 0.528 | **0.210** |

v5 regressed: it drops words/truncates ("I can not" → "I count", "I used" → "I", "bumped my" → "buzzed"), and the neat-samples canary collapsed (0.033 → 0.210) — exactly what that check exists to catch. Likely cause: the page photo is low-resolution (~500 px wide, blurry line crops) with ghost ink from neighboring lines; a third of the training set teaching "blurry smudge → short text" damaged the model's decoding behavior. `finetuned` stays on v4.

**Lesson recorded:** data *quality* gates data *quantity* — new pictures must be sharp (aim ≥1500 px page width) and cleanly cropped before they help. A re-shot/higher-resolution version of the same page, or hand-cropped lines from it, is worth retrying (as childtune-v6).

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
