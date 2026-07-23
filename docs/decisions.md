# Decisions log (lightweight ADR)

Format per entry: context → decision → why → alternatives rejected.

## 2026-07-23 — D1: Recognition granularity = word/line-level

- **Context:** CLAUDE.md §5 D1 — isolated characters vs. word/line sequences.
- **Decision:** Word/line-level sequence recognition. The pipeline segments a page into text lines and the model reads each line as a whole.
- **Why:** Matches the product goal directly (photo in → written words out) and avoids brittle per-character segmentation, which is exactly what fails on messy children's writing.
- **Rejected:** Character-level classification (would require per-letter cutting; EMNIST path adds a detour that doesn't serve the "working this session" goal).

## 2026-07-23 — D2: Framework = PyTorch (via Hugging Face transformers)

- **Context:** CLAUDE.md §5 D2 — PyTorch vs. Keras/TF.
- **Decision:** PyTorch, consumed through `transformers`.
- **Why:** TrOCR checkpoints and virtually all HTR reference code live in the PyTorch ecosystem; MPS backend gives GPU-ish speed on the team's Apple Silicon Mac.
- **Rejected:** TensorFlow/Keras (no pretrained handwriting checkpoint of comparable quality readily usable).

## 2026-07-23 — D3: Model = pretrained TrOCR, inference-only (major scope pivot)

- **Context:** CLAUDE.md proposed CRNN+CTC trained from scratch as the baseline, TrOCR fine-tuning as a stretch. Team decision in planning: the system must work **this session**, and **no training is possible** (no GPU for training, no labeled children's data).
- **Decision:** Use `microsoft/trocr-base-handwritten` off the shelf, no fine-tuning, with a config toggle to `microsoft/trocr-large-handwritten`. Beam search (4 beams) at decode time.
- **Why:** TrOCR is pretrained on English handwriting (IAM among others) and produces usable transcriptions with zero training. The recognizer sits behind a clean interface (`src/models/trocr.py`) so a fine-tuned checkpoint can drop in later without touching the rest of the pipeline.
- **Rejected:** CRNN+CTC from scratch (needs days of training + IAM registration before anything works); EasyOCR/docTR/Tesseract (print-oriented; markedly worse on handwriting).
- **Consequence:** Phase-2 work (fine-tuning on child-like data, augmentation, adult→children curriculum) is deferred, not cancelled. Known limitation: accuracy on genuinely messy children's writing will be below adult-handwriting accuracy until fine-tuning happens.

## 2026-07-23 — D4: Data = no training data; evaluation via own labeled photos + rendered samples

- **Context:** CLAUDE.md §5 D4. No access to real children's samples for now.
- **Decision:** No training data needed (inference-only). For evaluation, `scripts/evaluate.py` scores any folder of images with same-stem `.txt` ground truths; `scripts/make_test_samples.py` renders a small sanity set using handwriting-style macOS fonts.
- **Why:** Keeps an honest CER/WER loop ready for the day real children's photos are collected.
- **Rejected (for now):** IAM download (registration required, and not needed without training).

## 2026-07-23 — D5: Compute = local Apple Silicon Mac (MPS), inference-only

- **Context:** CLAUDE.md §5 D5.
- **Decision:** All inference runs locally; device auto-selects MPS, falls back to CPU. float32 only (fp16 on MPS is unreliable for generation).
- **Why:** No training means no need for CUDA; the base model transcribes a line in well under a second on MPS.

## 2026-07-23 — Interface = CLI + local Gradio web UI

- **Decision:** `scripts/predict.py` (CLI, with `--debug` intermediate-image dumps) and `scripts/app.py` (drag-and-drop Gradio page showing per-line crops next to their transcriptions).
- **Why:** CLI for scripting/evaluation; the web UI is the "upload a picture, read the words" experience the team asked for and doubles as an error-analysis view (you can see exactly which line crop produced which text).

## 2026-07-23 — Phase 2: fine-tune TrOCR-base on real uploaded pictures (no synthetic data)

- **Context:** The course assignment mandates designing, *training*, and evaluating the OCR system. Phase-1 diagnosis on real child writing (test_pic.jpg) gave CER 32.4% with clean segmentation — the recognizer is the bottleneck. The team explicitly rejected synthetic data generation and font downloading.
- **Decision:** Fine-tune `microsoft/trocr-base-handwritten` locally (MPS) on line crops cut from real pictures the team uploads to `data/real/`. `trocr-large` stays untouched.
- **Why:** Real data only, per team decision; base is small enough to train on the Mac. The recognizer interface from phase 1 lets the fine-tuned checkpoint drop in without touching the pipeline.
- **Rejected:** Synthetic child-style rendering + font pack (team decision); Colab training (team chose local so Claude can run it end-to-end).

## 2026-07-23 — Labeling and split policy for the real dataset

- **Transcriptions are literal**: the child's misspellings are kept ("reases", "harts") — the model must learn to read what is written, not what was meant. Case follows what a careful human reads off the page.
- **Unusable crops stay in labels.csv with empty text** (excluded from training/eval automatically): torn-paper noise, printed headers, multi-line merged blobs, and all crops from the "Dear Mom" card photo — segmentation fails on its busy background (hand, keyboard, torn page). Documented as a known preprocessing limitation.
- **Split is by source picture, never by line** (a page's writing style must not leak train→test); assignment is a deterministic hash of the picture name, and test_pic.jpg is pinned to test as the 32.4%-CER phase-1 baseline anchor.
- **Draft-then-review labeling**: prepare_data.py pre-fills transcriptions with the base model and flags them `needs_review=1`; a human (or Claude reading the crops) corrects them. Re-runs never overwrite reviewed rows.

## 2026-07-23 — Tiny-data training regime

- **Decision:** LR 1e-5 cosine, augmentation (label-preserving geometric/photometric jitter) on train only, val-CER checkpoint selection with early stopping, seeded, config-driven (config/finetune.yaml). **No label smoothing**: HF Trainer's `label_smoothing_factor` strips `labels` from the forward pass, but VisionEncoderDecoder derives `decoder_input_ids` from `labels` — the combination crashes at the first step.
- **Why:** With ~17 training lines the model memorizes within a few epochs; checkpoint selection by val CER matters more than epoch count, and augmentation is the main defense against overfitting. An overfit-8-lines smoke test gates every training change (train CER→~0 proves the wiring).

## 2026-07-23 — trocr-large removed from the project

- **Context:** The large checkpoint was kept as an accuracy-comparison toggle; on real children's writing the team found base performed better, and the project's model is now the fine-tuned base (childtune-v2).
- **Decision:** Remove `large` from the config/UI/docs and delete its 4.2 GB Hugging Face cache copy. Team decision.
- **Consequence:** Re-adding it later is one config line (`large: microsoft/trocr-large-handwritten`) plus the re-download.

## 2026-07-23 — Preprocessing output stays grayscale (binarization internal only)

- **Decision:** The model receives denoised/deskewed/CLAHE grayscale crops; hard binarization (adaptive threshold) is used only inside segmentation to find lines.
- **Why:** TrOCR was trained on natural-looking crops; binarization destroys faint pencil strokes. This mirrors the CLAUDE.md §6.4 note to keep binarization a toggle rather than a given.
