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

### 5.6 Full per-line comparison (all 73 test lines)

Every test line with both models' raw output, grouped by which model read it more
accurately (lower CER). Counts: **fine-tuned better on 40 lines, base better on
19, tie on 14** (9 of the ties are both exactly correct).

**Fine-tuned did better (40 lines)** — sorted by largest improvement first:

| Ground truth | Base output | Fine-tuned output | Base CER | FT CER |
|---|---|---|---|---|
| The garden has many flowers | Weekly of the Year of the Year of the Year of the Year of the Year | Be a | 1.96 | 0.89 |
| I like playing board games | " The " grandchildren's money at slowers . | The garden is | 1.23 | 0.73 |
| She wore a yellow dress | If she wore more more than more than | She were | 1.00 | 0.65 |
| Grass is soft green | grass is expressed | grass is soft | 0.53 | 0.37 |
| He kicked the ball far away | ( Ticketed the ball for 1.000 | Ricked the ball far | 0.41 | 0.33 |
| The water feels cold | the water feels cold ... . | The water feels cold cold | 0.35 | 0.25 |
| I found my lost toy | " I found my last tag | I found my lost | 0.26 | 0.21 |
| purple socks | fuffle socks | Purple socks | 0.25 | 0.08 |
| I counted five red apples | " United five red guns , Y. | United five red | 0.56 | 0.52 |
| The moon is very bright | The moon is very bright ... | The moon is very bright | 0.17 | 0.00 |
| The car stopped near the house | There can stopped near the house . | The car stopped near the house | 0.17 | 0.00 |
| She opened the door | She opened the door to | She opened the door | 0.16 | 0.00 |
| The kitchen smells wonderful | The kitchen smells wonderful ... | The kitchen smalls wonderful | 0.14 | 0.04 |
| put the keys beside the lamp | put the keys beside the lamp ... | put the key beside the lamp | 0.14 | 0.04 |
| The room was clean and quiet | 2 The room was clean and quiet . | The room was clear and quiet | 0.14 | 0.04 |
| My phone is on the table | My Rhone is on the table . | My Phone is on the table | 0.12 | 0.04 |
| My sister likes chocolate | by sister likes chocolate . | My sister likes chocolate | 0.12 | 0.00 |
| Grandma baked bread | Grandma baked bread . | Grandma backed bread | 0.11 | 0.05 |
| The old clock stopped working | The old clock starred working | The old clock stopped working | 0.10 | 0.00 |
| I forgot my umbrella | I forgot my umbrella . | I forgot my umbrella | 0.10 | 0.00 |
| We build tall towers | We build tall towers . | We build tall towers | 0.10 | 0.00 |
| I have a red bicycle | I have a red bicycle . | I have a red bicycle | 0.10 | 0.00 |
| Dad made pancakes this morning | " Pad made pancakes this morning | Pad made parcakes this morning | 0.10 | 0.07 |
| The rabbit ate a carrot | " The rabbit ate a carrot | The rabbit at a carrot | 0.09 | 0.04 |
| A yellow kite flew away | A yellow kite stew away | A yellow bite flew away | 0.09 | 0.04 |
| I drew a funny picture | I drew a funny picture . | I drew a funny picture | 0.09 | 0.00 |
| The little bird can fly | The little bird can fly . | The little bird can fly | 0.09 | 0.00 |
| We found a hidden tunnel | We found a hidden tunnel , | We found a hidden tunnel | 0.08 | 0.00 |
| The sun is shining today | The sun is shining today . | The sun is shining today | 0.08 | 0.00 |
| We have two cats at home | We have two cats at home . | We have two cats at home | 0.08 | 0.00 |
| The wind moves the leaves | The wind moves the leaves . | The wind moves the leaves | 0.08 | 0.00 |
| I need three more minutes | I need three more minutes . | I need three more minutes | 0.08 | 0.00 |
| The fish swims in circles | The fish swims in circles . | The fish swims in circles | 0.08 | 0.00 |
| My shoes are under the bed | # My shoes are under the bed | My shoes are under the bed | 0.08 | 0.00 |
| We saw a rainbow yesterday | We saw a rainbow yesterday . | We saw a rainbow yesterday | 0.08 | 0.00 |
| There is a crack in the wall | There is a crack in the wall . | There is a crack in the wall | 0.07 | 0.00 |
| We discovered a secret garden | We discovered a secret garden . | We discovered a secret garden | 0.07 | 0.00 |
| my favorite number is eight | my favorite number is eight - | My favorite number is eight | 0.07 | 0.04 |
| We went to the beach | " We went to the beach . | we went to the beach | 0.20 | 0.05 |
| My brother built a wooden boat | My brother built a wooden boat ... | My brother built a wooden boat | 0.13 | 0.00 |

**Base did better (19 lines)** — the fine-tuned model mostly truncates the last word(s):

| Ground truth | Base output | Fine-tuned output | Base CER | FT CER |
|---|---|---|---|---|
| Blue kite flies high | Blue kite flies high | Blue rice flies high | 0.00 | 0.10 |
| I love sunny days | I love sunny days | I one sunny days | 0.00 | 0.12 |
| please bring me a pencil | please bring me a pencil | Please bring the a pencil | 0.00 | 0.12 |
| Tomorrow we will visit the museum | Tomorrow we will visit the museum | Tomorrow we will visit the | 0.00 | 0.21 |
| The dog ran across the yard | The dog ran across the yard | The dog can across the | 0.00 | 0.22 |
| A tiny green frog | A tiny green frog | A tiny green | 0.00 | 0.29 |
| The sky looks beautiful tonight | The sky looks beautiful tonight . | The sky looks beautiful | 0.06 | 0.26 |
| Can you hear that? | Can you hear that ? | Can you hear that that | 0.06 | 0.28 |
| The rabbit jumped over the box | 2 The rabbit jumped over the box | The rabbit jumped over the | 0.07 | 0.13 |
| The cookies are in the box | The cookies are in the box . | The cookies are in the | 0.08 | 0.15 |
| I heard a strange noise | I heard a strange noise . | I heard a strange | 0.09 | 0.26 |
| The tree is very tall | The tree is very tall . | The tree is very | 0.10 | 0.24 |
| Five ducks crossed the road | Five ducks crossed the road to | Five ducks crossed the | 0.11 | 0.19 |
| There are six chairs here | There are six chirs here . | There are six drivers here | 0.12 | 0.20 |
| I packed my bag for school | I packed my bag for School . | I packed my bag for school school | 0.12 | 0.27 |
| Cat sleeps on rug | Cut sleeps on rug . | Cat sleeps on | 0.18 | 0.24 |
| I learn something new today | I learn something new badly . | I learn something new | 0.19 | 0.22 |
| The bird sat on a branch | " The bird sat on a branch of | The bird sat on | 0.21 | 0.38 |
| I finished my book today | AI finished my look today . | I finished my | 0.17 | 0.46 |

**Tie (14 lines)** — equal CER (9 are both exactly correct):

| Ground truth | Base output | Fine-tuned output | Base CER | FT CER |
|---|---|---|---|---|
| The rabbit ate lettuce | The rabbit ate lettuce | The rabbit ate lettuce | 0.00 | 0.00 |
| Please check the mailbox | Please check the mailbox | Please check the mailbox | 0.00 | 0.00 |
| He drinks cold milk | He drinks cold milk | He drinks cold milk | 0.00 | 0.00 |
| We played outside after school | We played outside after school | We played outside after school | 0.00 | 0.00 |
| She smiled at her friend | She smiled at her friend | She smiled at her friend | 0.00 | 0.00 |
| We ate pizza for dinner | We ate pizza for dinner | We ate pizza for dinner | 0.00 | 0.00 |
| He has a new backpack | He has a new backpack | He has a new backpack | 0.00 | 0.00 |
| I wrote a short story | I wrote a short story | I wrote a short story | 0.00 | 0.00 |
| The baby is sleeping | The baby is sleeping | The baby is sleeping | 0.00 | 0.00 |
| The sandwich has cheese | The Sandwich has cheese | The Sandwich has cheese | 0.04 | 0.04 |
| Turn the page slowly | Turn the rage slowly | Turn the rage slowly | 0.05 | 0.05 |
| my lunch is in the kitchen | my lunch as in the kitchen . | my lunch in the kitchen | 0.12 | 0.12 |
| The stars disappeared at Dawn | The stars disappeared at dawn ... | The stars discovered at dawn | 0.17 | 0.17 |
| The train arrived on time | " Train arrived on time at | Brain arrived on the | 0.28 | 0.28 |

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
