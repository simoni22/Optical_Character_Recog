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

Both models were run on the **73 held-out test lines** (from `data/test/` pages,
never seen in training). Each line crop was fed directly to the recognizer, so
this measures recognition only. A line counts as an exact match when the
transcription matches the ground truth exactly, including capitalization and
punctuation. CER and WER are pooled over all 73 lines.

### 5.1 Headline results

| Model | CER | WER | Exact matches (of 73) |
|---|---|---|---|
| Base (pretrained) | 0.168 | 0.329 | 15 |
| **Fine-tuned (ours)** | **0.131** | **0.189** | **30** |

Fine-tuning reduced character error by **22%** and word error by **43%**
relative to the base model, and **doubled** the number of perfectly transcribed
lines (15 to 30). The fine-tuned model is better on every metric.

### 5.2 What fine-tuning fixed (21 lines)

21 lines were wrong for the base model but exact for the fine-tuned model. Two
patterns account for most of them:

- **Spurious trailing punctuation removed.** The base model habitually appends a
  stray " .", " ,", or "..." to a correctly read line; the fine-tuned model
  learned not to. Examples (base -> fine-tuned):
  - `We found a hidden tunnel ,` -> `We found a hidden tunnel`
  - `My brother built a wooden boat ...` -> `My brother built a wooden boat`
  - `We discovered a secret garden .` -> `We discovered a secret garden`
- **Letterform misreads corrected.** For example the base model read "stopped"
  as `starred` in "The old clock stopped working"; the fine-tuned model read it
  correctly.

### 5.3 Where fine-tuning regressed (6 lines)

6 lines were exact for the base model but wrong for the fine-tuned model. The
fine-tuned model's characteristic failure is **truncation, dropping the last
word or two** of a line:

- `A tiny green frog` -> `A tiny green`
- `Tomorrow we will visit the museum` -> `Tomorrow we will visit the`
- `The dog ran across the yard` -> `The dog can across the`

It also made a few word substitutions (`Blue kite flies high` -> `Blue rice
flies high`). This is the behavior to target with more data next.

### 5.4 Hardest lines (37 both wrong)

On the 37 lines neither model got exactly right, the two models fail
differently: the base model tends to **hallucinate extra text** (for example one
line became "Weekly of the Year of the Year of the Year..."), while the
fine-tuned model tends to **stop short** (the same line became "Be a"). The
fine-tuned model's errors are shorter and more contained, which is why its WER is
far lower even though many hard lines remain unsolved. These are mostly the
messiest, most irregular child lines.

### 5.5 Neat-handwriting sanity check

To check the fine-tuned model did not lose its general ability, both models were
also run on the rendered neat-handwriting samples:

| Model | CER (neat) | WER (neat) |
|---|---|---|
| Base | 0.025 | 0.111 |
| Fine-tuned | 0.099 | 0.111 |

The fine-tuned model gave up some accuracy on clean handwriting (CER 0.025 ->
0.099, same WER). This is the expected cost of specializing a small model toward
messy child print, and is an accepted trade for this project's goal.

---

## 6. Conclusion

Fine-tuning the base model on real children's handwriting produced a clearly
better recognizer for the target domain. On data neither model was trained on,
the fine-tuned model cut character error by 22% and word error by 43%, and
doubled the number of exactly transcribed lines (15 to 30 of 73). It removed the
base model's stray-punctuation habit and corrected a range of child letterforms.

The costs are honest and bounded: a modest regression on clean adult-style
handwriting, and a tendency to truncate the end of some lines. Both point to the
same fix, which is the highest-value next step: **more labeled real pages, from
more children**, so the model sees enough of the target distribution to stop
truncating and to solve more of the hardest lines. The pipeline supports this
directly: new pages drop into `data/train/`, are segmented and labeled, and the
model retrains from base with a single command.
