# Code Overview

A guide to every folder and file in the project: what it is and what it is for.
The system is a hybrid pipeline: **classical computer vision (OpenCV)** prepares
and cuts the image into text lines, and a **fine-tuned TrOCR model** reads each
line into text.

---

## Top-level files

| File | Purpose |
|------|---------|
| `README.md` | How to set up and run the project (install, web UI, command line, evaluation, training, tests). |
| `requirements.txt` | The Python packages the project depends on (torch, transformers, opencv, gradio, jiwer, etc.). |
| `.gitignore` | Files and folders git should ignore (virtual environment, caches, the model directory, `.claude/`, archives). |
| `PRESENTATION.md` | A spoken script for presenting the project. |
| `CODE_OVERVIEW.md` | This document. |
| `Handwriting_OCR_Report.pdf` | The written project report (overview, results, analysis). |

Any `*.zip` and the `..._GoogleDrive_link_...docx` in the folder are submission
packaging created by the team, not part of the codebase.

---

## `config/` - settings, kept out of the code

All tunable parameters live here, so behavior can change without editing code.

| File | Purpose |
|------|---------|
| `default.yaml` | The main configuration. Lists the available models (`base` and `finetuned`) and their locations, the inference device, beam-search width, and all preprocessing and segmentation parameters (image size limits, deskew angle, blob-size thresholds, padding). |
| `finetune.yaml` | The training configuration: which checkpoint to start from, the dataset location, learning rate, number of epochs, batch size, augmentation on/off, and early-stopping settings. |

---

## `src/` - the library (all the reusable code)

### `src/preprocessing/` - the classical computer-vision half

| File | Purpose |
|------|---------|
| `pipeline.py` | Image normalization. Each step is a small function: convert to grayscale, downscale huge photos, denoise, estimate and correct page skew (deskew), enhance contrast with CLAHE, and build a binary "ink mask." The `preprocess()` function chains together the steps enabled in the config. Output is a clean grayscale page. |
| `segmentation.py` | Splits a page into single text-line crops. It finds ink regions, merges the words of each line into one blob, turns blobs into bounding boxes, groups boxes into lines by vertical overlap, and splits lines that are welded together by touching descenders. `segment_lines()` returns an ordered list of line crops (top to bottom). Defines the `LineRegion` data structure (a crop plus its box). |

### `src/models/` - the deep-learning recognizer

| File | Purpose |
|------|---------|
| `trocr.py` | The wrapper around the TrOCR model. `resolve_device()` picks the GPU (MPS on Apple Silicon) or CPU. The `TrOCRRecognizer` class loads a checkpoint (base or fine-tuned), and its `recognize()` method turns a list of line-crop images into a list of text strings using beam search. This is the single point where either model is loaded; the rest of the code does not care which one. |

### `src/data/` - dataset preparation for training

| File | Purpose |
|------|---------|
| `prepare.py` | Turns raw pictures in `data/real/` into labeled line crops. It segments each picture, saves the crops, and builds a `labels.csv` with one row per crop (filename, source picture, train/val/test split, text, and a "needs review" flag). Splitting is done **by source picture**, so a page never appears in two splits. It can pre-fill draft transcriptions with the base model for a human to correct, and it never overwrites labels already reviewed. |
| `dataset.py` | The PyTorch `Dataset` used during training. It reads `labels.csv`, loads each line crop, applies label-preserving augmentation on the training split (small rotations, shear, elastic warp, brightness, noise), converts the image into the tensor the model expects, and tokenizes the text into label IDs (with padding masked out of the loss). |

### `src/training/` - fine-tuning

| File | Purpose |
|------|---------|
| `train.py` | Runs the fine-tuning. It loads the base model, wires up the training and validation datasets, and uses Hugging Face's `Seq2SeqTrainer` to train. It evaluates with CER each epoch, keeps the checkpoint with the best validation CER, and saves the finished model and its tokenizer to disk. `configure_generation()` sets the model's decoding tokens; `seed_everything()` makes runs reproducible. |

### `src/evaluation/` - accuracy metrics

| File | Purpose |
|------|---------|
| `metrics.py` | Computes Character Error Rate (CER) and Word Error Rate (WER) using the `jiwer` library. Provides per-line functions (`cer`, `wer`) and pooled corpus-level functions (`corpus_cer`, `corpus_wer`) that weight longer sentences proportionally. 0 means a perfect match. |

### `src/utils/` - shared helpers

| File | Purpose |
|------|---------|
| `config.py` | Loads a YAML config file into a dictionary, and `resolve_checkpoint()` maps a short model name (`base`, `finetuned`) to either a Hugging Face model ID or a local folder path. |
| `viz.py` | Saves debugging images: the original photo, the preprocessed page with the detected line boxes drawn on it, and each individual line crop. Used by the `--debug` option so failures can be inspected. |

### `src/__init__.py` and the `__init__.py` in each subfolder

Empty files that mark each folder as a Python package, so the modules can be
imported (for example `from src.models.trocr import TrOCRRecognizer`).

---

## `scripts/` - the programs you actually run

| File | Purpose |
|------|---------|
| `predict.py` | Command line: give it an image, it prints the transcription. `--model` chooses base or fine-tuned; `--debug` saves the intermediate images. Contains `transcribe_image()`, the full photo-to-text function reused by the other scripts. |
| `app.py` | The local web application (Gradio). Drag in a photo and see the transcription plus the detected line crops. A dropdown switches between the base and fine-tuned models. |
| `evaluate.py` | Measures accuracy. Runs the models over a folder of images (each with a matching `.txt` ground truth) or over the labeled `labels.csv`, and reports per-image and overall CER and WER. |
| `prepare_data.py` | Command-line front end for `src/data/prepare.py`: segments the pictures in `data/real/` and creates the label file for training. |
| `train.py` | Command-line front end for `src/training/train.py`: starts a fine-tuning run. `--smoke` runs a tiny sanity check; `--run-name` names the output folder. |

---

## `tests/` - automated checks

| File | Purpose |
|------|---------|
| `test_metrics.py` | Verifies CER/WER are computed correctly against hand-worked examples. |
| `test_segmentation.py` | Verifies line segmentation finds the right number of lines, in reading order, on generated multi-line images. |
| `test_data_pipeline.py` | Verifies the data preparation: the split-by-picture logic, that human labels are preserved on re-runs, and that the dataset produces correctly shaped tensors with augmentation. |

Run them all with `python -m pytest tests/`.

---

## `data/` - example and training data

| Folder | Purpose |
|--------|---------|
| `data/samples/` | Rendered handwriting-style example images, each with a matching `.txt` ground-truth file. Used for quick demos and for the evaluation script. |
| `data/real/` | Real photographs of children's single-line handwriting, used as test and demonstration material. |
| `data/real/lines/` | Created automatically by `prepare_data.py` when you run training: the segmented line crops and the `labels.csv`. Not shipped; regenerated on demand. |

---

## `experiments/` - the trained model

| Folder | Purpose |
|--------|---------|
| `experiments/finetuned/best/` | Our fine-tuned model. This is a standard Hugging Face model folder. |

The model is not one file but a set:

| File | Purpose |
|------|---------|
| `model.safetensors` | The trained network weights (the vision encoder and text decoder). This is the large file, and the only one whose contents differ from the base model. |
| `config.json` | The architecture specification: a Vision-Encoder-Decoder made of a ViT image encoder and a TrOCR text decoder. |
| `generation_config.json` | Default decoding settings (beam search, maximum length, special token IDs). |
| `preprocessor_config.json` | How an image is turned into model input (resize to 384x384, normalization). |
| `vocab.json`, `merges.txt`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` | The tokenizer: the rules for converting between text and the token IDs the model uses. |
| `training_args.bin` | A record of the settings used to train this model. Not needed to run it. |

The base model (`microsoft/trocr-base-handwritten`) has the same set of files and
is downloaded automatically on first use into the Hugging Face cache. The model
*architecture code itself* lives in the `transformers` library, not in this
repository; our code only loads and runs it.

---

## How the pieces connect (a single prediction)

1. `scripts/predict.py` (or `app.py`) reads a photo.
2. `src/preprocessing/pipeline.py` cleans it into a grayscale page.
3. `src/preprocessing/segmentation.py` cuts the page into single-line crops.
4. `src/models/trocr.py` loads the chosen model (via `src/utils/config.py`) and
   reads each crop into text.
5. The line texts are joined and returned.

For training, the flow is: `scripts/prepare_data.py` -> `src/data/prepare.py`
(make labeled crops) -> `scripts/train.py` -> `src/training/train.py`
(fine-tune, using `src/data/dataset.py` and scoring with `src/evaluation/metrics.py`)
-> a new model folder under `experiments/`.
