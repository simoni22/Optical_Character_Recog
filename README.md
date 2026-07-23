# Children's Handwriting Recognition (OCR)

An offline OCR system tailored to the handwriting of elementary-school children.
Give it a photo of handwritten English — messy letters, wandering baselines,
reversed characters and all — and it returns the written words as digital text.

**Team:** Guy Ratzin & Shon Simoni

## How it works

Hybrid classical-CV + deep-learning pipeline:

```
photo ─► [1] Preprocessing (OpenCV) ─► [2] Line segmentation ─► [3] TrOCR ─► text
          grayscale, denoise,           page → ordered           transformer
          deskew, contrast (CLAHE)      single-line crops        encoder-decoder,
                                                                 beam-search decode
```

1. **Preprocessing** (`src/preprocessing/pipeline.py`) — normalizes the photo:
   grayscale, non-local-means denoising, skew correction, contrast enhancement.
2. **Line segmentation** (`src/preprocessing/segmentation.py`) — splits the page
   into single text lines (adaptive thresholding, morphological dilation, contour
   grouping by vertical overlap, projection-valley splitting of touching lines).
3. **Recognition** (`src/models/trocr.py`) — each line crop is read by a TrOCR
   vision-transformer model. Two checkpoints are configured:
   - `base` — pretrained `microsoft/trocr-base-handwritten` (adult English handwriting)
   - `finetuned` — **our model**: base fine-tuned on real children's handwriting
     (lives in `experiments/childtune-v3/best/`)

### Results

On a held-out test set of 14 real children's handwriting lines (never seen in training):

| Model | Character Error Rate | Word Error Rate |
|---|---|---|
| base (pretrained) | 35.7% | 72.2% |
| **finetuned (ours)** | **27.3%** | **55.6%** |

The fine-tune also *improves* on clean handwriting (0.4% vs 2.5% CER on a rendered
sanity set) — no regression on neat input.

## Setup

Requires Python 3.10+. On Apple Silicon the model runs on the GPU (MPS) automatically;
otherwise CPU.

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

The first run downloads the pretrained base model (~1.3 GB) from Hugging Face;
after that everything works offline.

> **Note:** the fine-tuned model (`experiments/childtune-v3/best/`, ~1.2 GB) is included
> in the submission archive but is git-ignored. If you cloned this repo without it, use
> `--model base`, or recreate it with the training workflow below.

## Usage

### Web UI (recommended)

```bash
./.venv/bin/python scripts/app.py
```

Open the printed local URL, drag in a photo, and read the transcription. The page also
shows every detected line crop next to its text — useful for seeing *why* an output
looks the way it does. A dropdown switches between the base and fine-tuned models.

### Command line

```bash
./.venv/bin/python scripts/predict.py path/to/photo.jpg                 # base model
./.venv/bin/python scripts/predict.py path/to/photo.jpg --model finetuned
./.venv/bin/python scripts/predict.py photo.jpg --debug out/            # save intermediate images
```

`--debug` writes the preprocessed page, the detected line boxes, and every line crop
to a folder — the first place to look when a transcription is wrong.

### Evaluation (CER / WER)

Point at a folder of images with same-stem `.txt` ground-truth files:

```bash
./.venv/bin/python scripts/evaluate.py data/samples/ --model finetuned
```

`data/samples/` ships with 9 rendered example images. CER = character-level edit
distance ÷ reference length; WER is the same at word level; 0 is perfect, lower is better.

### Training on your own handwriting data

The full fine-tuning workflow is included and reproducible from `config/finetune.yaml`:

```bash
# 1. Put photos in data/real/ (pages are auto-segmented). For guaranteed-clean input,
#    put pre-cropped single-line images in any subdirectory, e.g. data/real/my_lines/.
./.venv/bin/python scripts/prepare_data.py     # segment + draft labels
# 2. Review/correct data/real/lines/labels.csv (literal transcription per line).
./.venv/bin/python scripts/train.py            # fine-tune; best checkpoint by val CER
# 3. Register the new model: set its path under model.checkpoints in config/default.yaml.
./.venv/bin/python scripts/evaluate.py --labels-csv data/real/lines/labels.csv --split test --model finetuned
```

Data is split train/val/test **by source picture** so one page's writing style never
leaks between training and evaluation. Photos should be sharp (≥1500 px page width) —
low-resolution input measurably degrades training.

### Tests

```bash
./.venv/bin/python -m pytest tests/
```

Covers the CER/WER metrics, line segmentation, and the data-preparation pipeline.

## Repository layout

```
config/          default.yaml (pipeline + model registry), finetune.yaml (training)
src/
  preprocessing/ OpenCV pipeline: normalization + line segmentation
  models/        TrOCR recognizer wrapper (MPS/CPU auto-select)
  data/          dataset preparation, splits, augmentation
  training/      Seq2SeqTrainer fine-tuning loop
  evaluation/    CER/WER metrics (jiwer)
  utils/         config loading, debug visualization
scripts/         predict.py, app.py, evaluate.py, prepare_data.py, train.py,
                 make_test_samples.py (renders the data/samples set)
data/samples/    rendered example images + ground truths (demo/evaluation)
experiments/     fine-tuned model checkpoint (childtune-v3/best)
tests/           unit tests
```
