# Downloading the Fine-Tuned Model

The fine-tuned model is **not included in this repository** because it is about
**1.2 GB**, too large for git. Download it separately and place it in the project
before using `--model finetuned`.

> Without the fine-tuned model you can still run everything with the base model
> (`--model base`), which downloads automatically from Hugging Face on first use.

## 1. Download

Download the model archive from Google Drive:

**https://drive.google.com/file/d/14VCVd6qLOpKZt0uAAVwZ_VruSUWN7iUi/view?usp=sharing**

The archive is a zip of the `best` model folder (about 1.2 GB).

## 2. Where to put it

Unzip it so that this exact folder exists, starting from the project root:

```
mini_image_processing/
└── experiments/
    └── finetuned/
        └── best/
            ├── config.json
            ├── generation_config.json
            ├── model.safetensors        <- the weights (~1.2 GB)
            ├── preprocessor_config.json
            ├── tokenizer.json
            ├── tokenizer_config.json
            ├── vocab.json
            ├── merges.txt
            ├── special_tokens_map.json
            └── training_args.bin
```

If the zip extracts to a folder called `best/`, move it so the final path is
`experiments/finetuned/best/` at the project root. (Create the `experiments/`
and `experiments/finetuned/` folders if they do not exist.)

No configuration change is needed: `config/default.yaml` already points the
`finetuned` model at `experiments/finetuned/best`.

## 3. Verify

From the project root, this file should exist:

```bash
ls experiments/finetuned/best/model.safetensors
```

## 4. Use it

```bash
# command line
./.venv/bin/python scripts/predict.py path/to/photo.jpg --model finetuned

# evaluation
./.venv/bin/python scripts/evaluate.py data/samples/ --model finetuned

# web app (choose "finetuned" in the model dropdown)
./.venv/bin/python scripts/app.py
```

---

### Note for whoever uploads the model

Compress **only** `experiments/finetuned/best/` (about 1.2 GB). Do **not** upload
the whole `experiments/finetuned/` folder: it also contains training checkpoints
and logs (`checkpoint-*`, `runs/`) that total roughly 8.7 GB and are not needed to
run the model.

```bash
# from the project root, create the archive to upload
cd experiments/finetuned && zip -r finetuned_best.zip best
```
