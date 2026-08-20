# Fine-Tuning and Evaluation Report

**Project:** Recognition of Children's Handwriting (OCR)
**Team:** Guy Ratzin (208831636) and Sean Simoni (208918359)

This report documents a fine-tuning run of the TrOCR base model on real
children's handwriting, and the evaluation of the resulting model against the
base model on a held-out test set.

---

## 1. Objective

Adapt the pretrained `microsoft/trocr-base-handwritten` model to elementary
children's handwriting by fine-tuning it on real handwriting pages we collected,
then measure whether the fine-tuned model reads children's writing more
accurately than the base model on data neither model was trained on.

---

## 2. Dataset

Real handwriting pages were photographed, then split into individual line crops
by the preprocessing and segmentation pipeline. Pages photographed on textured
backgrounds were cropped upright before processing.

**20 source pages** were used: 15 in `data/train/` and 5 in `data/test/`.

**Split policy:** the split is by source page, so no page contributes lines to
more than one split. The test pages are entirely separate photographs that
neither training nor validation ever sees.

| Split | Source | Pages | Usable line crops |
|---|---|---|---|
| Train | `data/train/` | 11 | 128 |
| Validation | `data/train/` (held-out pages) | 4 | 45 |
| Test | `data/test/` (held out) | 5 | 73 |

- Training data comes only from `data/train/` pages. Validation uses 4 of those
  pages held out from gradient updates (for checkpoint selection only).
- Test data comes only from `data/test/` pages and is never used in training.
- Labels were transcribed by hand from the pages and reviewed. Line crops that
  segmentation produced incorrectly (a small number of merged or edge-artifact
  crops) were excluded so that every labeled crop is a clean single line.

---

## 3. Training setup

| Item | Value |
|---|---|
| Starting checkpoint | `microsoft/trocr-base-handwritten` (fresh, not a prior fine-tune) |
| Hardware | Apple Silicon, MPS backend, float32 |
| Batch size | 8 (gradient accumulation 1) |
| Batches per epoch | 16 (128 train lines / 8) |
| Epochs | up to 100, with early stopping |
| Early stopping | patience 8 on validation CER |
| Learning rate | 2e-5, cosine schedule, warmup ratio 0.1 |
| Weight decay | 0.01 |
| Label smoothing | 0.0 (incompatible with the VisionEncoderDecoder loss path) |
| Decoding for eval | beam search, 4 beams |
| Augmentation | train split only, on the fly |
| Seed | 42 |

**Augmentation (train only):** each epoch applies random label-preserving
distortions to the real crops (small rotation, shear, elastic warp, brightness
and contrast, noise, mild blur). Validation and test crops are never augmented.

**Checkpoint selection:** the checkpoint with the best validation CER is kept as
the final model (not the last epoch).

---

## 4. Training results

The run trained for **13 epochs** (208 steps) before early stopping, in about
**9 minutes** on the Apple Silicon MPS backend.

**Best model: epoch 5**, selected automatically by lowest validation CER:

| Metric (validation) | Best checkpoint (epoch 5) |
|---|---|
| CER | **0.196** |
| WER | **0.307** |

**Validation curve (per epoch):**

| Epoch | Val CER | Val WER |
|---|---|---|
| 1 | 0.208 | 0.393 |
| 2 | 0.198 | 0.321 |
| 3 | 0.202 | 0.307 |
| 4 | 0.202 | 0.307 |
| **5** | **0.196** | **0.307** |
| 6 | 0.357 | 0.479 |
| 7 | 0.205 | 0.336 |
| 8 | 0.270 | 0.400 |
| 9 | 0.342 | 0.436 |
| 10 | 0.261 | 0.457 |
| 11 | 0.270 | 0.379 |
| 12 | 0.276 | 0.421 |
| 13 | 0.327 | 0.464 |

**Reading the curve:** validation CER improved over the first five epochs, then
rose and stayed higher, the classic sign of overfitting on a small dataset. This
is exactly why the pipeline keeps the best-validation checkpoint rather than the
last one, and why early stopping (patience 8) ended the run at epoch 13 instead
of grinding to 100. The saved model is the epoch-5 checkpoint.

Note: validation is measured on 45 lines drawn from `data/train/` pages; it
guides checkpoint selection only. The unbiased measure of quality is the
held-out test set (Section 5).

---

## 5. Test evaluation

_To be added after the test step is run._

Planned contents: base model versus fine-tuned model on the 73 held-out test
lines, reported as CER and WER for each model, plus a per-model view of which
lines each read correctly and an error analysis. A neat-handwriting sanity check
is included to confirm the fine-tuned model does not regress on clean writing.

---

## 6. Conclusion

_To be added after evaluation._
