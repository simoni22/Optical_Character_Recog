"""Fine-tune TrOCR-base on labeled real line crops.

Uses Hugging Face Seq2SeqTrainer (CLAUDE.md §11: don't reinvent the training
loop). Small-data regime: low learning rate, augmentation on the train split,
val CER decides the best checkpoint and early stopping — on tens/hundreds of
lines the model overfits within a few epochs, so checkpoint selection matters
more than epoch count.
"""
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)

from src.data.dataset import HandwritingLineDataset
from src.evaluation.metrics import corpus_cer, corpus_wer
from src.utils.config import REPO_ROOT


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_generation(model: VisionEncoderDecoderModel, processor: TrOCRProcessor,
                         max_length: int, num_beams: int) -> None:
    """VisionEncoderDecoder needs the decoder's special tokens wired explicitly."""
    tok = processor.tokenizer
    model.config.decoder_start_token_id = tok.cls_token_id or tok.bos_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.config.eos_token_id = tok.sep_token_id or tok.eos_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.generation_config.max_length = max_length
    model.generation_config.num_beams = num_beams
    model.generation_config.early_stopping = True


def run_training(config: dict[str, Any], max_samples: int | None = None,
                 run_name: str | None = None) -> Path:
    """Train per config; returns the directory of the best (saved) model.

    max_samples: cap the train set (used by the overfit smoke test).
    """
    seed_everything(config["seed"])
    data_cfg, model_cfg, train_cfg = config["data"], config["model"], config["training"]
    run_name = run_name or config["run_name"]
    labels_csv = REPO_ROOT / data_cfg["labels_csv"]
    output_dir = REPO_ROOT / train_cfg["output_root"] / run_name

    processor = TrOCRProcessor.from_pretrained(model_cfg["checkpoint"])
    model = VisionEncoderDecoderModel.from_pretrained(model_cfg["checkpoint"])
    configure_generation(model, processor, data_cfg["max_target_length"],
                         train_cfg["eval_num_beams"])
    if model_cfg["freeze_encoder"]:
        for p in model.encoder.parameters():
            p.requires_grad = False

    train_ds = HandwritingLineDataset(labels_csv, processor, "train",
                                      augment=data_cfg["augment"],
                                      max_target_length=data_cfg["max_target_length"])
    if max_samples is not None:
        train_ds.samples = train_ds.samples[:max_samples]
    try:
        val_ds = HandwritingLineDataset(labels_csv, processor, "val",
                                        max_target_length=data_cfg["max_target_length"])
    except ValueError:
        # Smoke tests / tiny datasets may have no val pictures yet: validate on
        # (unaugmented) train data. Fine for wiring checks, never for real runs.
        print("WARNING: no val split found - validating on train data (smoke-test mode)")
        val_ds = HandwritingLineDataset(labels_csv, processor, "train",
                                        max_target_length=data_cfg["max_target_length"])
        if max_samples is not None:
            val_ds.samples = val_ds.samples[:max_samples]

    def compute_metrics(eval_pred):
        pred_ids, label_ids = eval_pred.predictions, eval_pred.label_ids
        label_ids = np.where(label_ids == -100, processor.tokenizer.pad_token_id, label_ids)
        hyps = processor.batch_decode(pred_ids, skip_special_tokens=True)
        refs = processor.batch_decode(label_ids, skip_special_tokens=True)
        return {"cer": corpus_cer(refs, hyps), "wer": corpus_wer(refs, hyps)}

    args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        run_name=run_name,
        seed=config["seed"],
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum"],
        learning_rate=float(train_cfg["learning_rate"]),
        lr_scheduler_type="cosine",
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        label_smoothing_factor=train_cfg["label_smoothing"],
        predict_with_generate=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        logging_strategy="epoch",
        report_to=["tensorboard"],
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=train_cfg["early_stopping_patience"])],
    )

    print(f"Training on {len(train_ds)} lines, validating on {len(val_ds)}; "
          f"device={model.device if hasattr(model, 'device') else 'auto'}")
    trainer.train()

    best_dir = output_dir / "best"
    trainer.save_model(str(best_dir))
    processor.save_pretrained(str(best_dir))
    metrics = trainer.evaluate()
    print(f"Best model saved to {best_dir}")
    print(f"Final val metrics: CER={metrics['eval_cer']:.3f} WER={metrics['eval_wer']:.3f}")
    return best_dir
