# Children's Handwriting Recognition (OCR)

Offline OCR for children's English handwriting. Give it a photo of handwritten
text and it returns the written words as digital text.

**Team:** Guy Ratzin & Sean Simoni

## How it works

```
photo ─► preprocessing (OpenCV) ─► line segmentation ─► TrOCR ─► text
         grayscale, denoise,        page → single-line     transformer
         deskew, contrast           crops                  recognizer
```

Two models are configured: `base` (pretrained `microsoft/trocr-base-handwritten`)
and `finetuned` (our model, fine-tuned on children's handwriting, in
`experiments/finetuned/best/`).

## Setup

Requires Python 3.10+. On Apple Silicon it uses the GPU (MPS) automatically, else CPU.

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

The first run downloads the pretrained base model (~1.3 GB) from Hugging Face;
afterwards it runs offline.

## Usage

**Web UI** — drag in a photo, read the transcription:

```bash
./.venv/bin/python scripts/app.py
```

**Command line:**

```bash
./.venv/bin/python scripts/predict.py path/to/photo.jpg --model finetuned
./.venv/bin/python scripts/predict.py photo.jpg --debug out/   # save intermediate images
```

**Evaluate** (CER/WER) on a folder of images with same-stem `.txt` ground-truth files:

```bash
./.venv/bin/python scripts/evaluate.py data/samples/ --model finetuned
```

## Test data

Sample images to try the system on are included:

- **`data/real/`** — real children's handwriting (single-line sentence photos).
- **`data/samples/`** — rendered example images, each with a matching `.txt` ground
  truth, used by the evaluation script.

```bash
./.venv/bin/python scripts/predict.py "data/real/Screenshot 2026-07-23 at 21.20.04.png" --model finetuned
```

## Training on your own data

```bash
# 1. Put photos in data/real/ (auto-segmented into lines). Pre-cropped single-line
#    images can go in a subdirectory, e.g. data/real/my_lines/.
./.venv/bin/python scripts/prepare_data.py
# 2. Review/correct the transcriptions in data/real/lines/labels.csv.
./.venv/bin/python scripts/train.py
# 3. Point model.checkpoints.finetuned in config/default.yaml at the new checkpoint.
```

Data is split train/val/test by source picture so a page's style never leaks
between splits.

## Tests

```bash
./.venv/bin/python -m pytest tests/
```

## Layout

```
config/          default.yaml (pipeline + models), finetune.yaml (training)
src/
  preprocessing/ OpenCV normalization + line segmentation
  models/        TrOCR recognizer wrapper
  data/          dataset preparation and augmentation
  training/      fine-tuning loop
  evaluation/    CER/WER metrics
  utils/         config loading, debug visualization
scripts/         predict.py, app.py, evaluate.py, prepare_data.py, train.py
data/samples/    rendered example images + ground truths
data/real/       real handwriting samples
experiments/     fine-tuned model checkpoint
tests/           unit tests
```
