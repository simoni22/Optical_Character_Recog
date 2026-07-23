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

## 2026-07-23 — Preprocessing output stays grayscale (binarization internal only)

- **Decision:** The model receives denoised/deskewed/CLAHE grayscale crops; hard binarization (adaptive threshold) is used only inside segmentation to find lines.
- **Why:** TrOCR was trained on natural-looking crops; binarization destroys faint pencil strokes. This mirrors the CLAUDE.md §6.4 note to keep binarization a toggle rather than a given.
