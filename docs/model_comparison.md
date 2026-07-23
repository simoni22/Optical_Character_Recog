# Model comparison — submission candidate (2026-07-23)

All existing models, evaluated on the two fixed sets:
**Test** = 14 held-out real children's handwriting lines (never trained on¹).
**Neat** = 9 rendered clean-handwriting files (regression canary).

| Model | Test: perfect lines | Test CER | Test WER | Neat: perfect files | Neat CER |
|---|---|---|---|---|---|
| base (pretrained) | 3 / 14 | 0.357 | 0.722 | 6 / 9 | 0.025 |
| **childtune-v3** ← submit | **6 / 14** | **0.273** | 0.556 | **8 / 9** | **0.004** |
| childtune-v4 | 5 / 14 | 0.305 | **0.528** | 7 / 9 | 0.033 |

¹ Exception: v4's training set included test_pic's lines (team-approved), which *helps* v4 on 4 of the 14 test lines — and it still trails v3.

## Recommendation: submit childtune-v3

- Most exactly-correct lines on real child writing (6/14, double the base model's 3).
- Best character error rate on both sets; on clean handwriting it *improves* on the pretrained model (0.4% vs 2.5%) instead of regressing.
- Trained purely on data it never gets tested on — the cleanest generalization story for the report.

v4's only wins are word error rate (0.528 vs 0.556, within noise of a 14-line set) and reading the specific child of test_pic (whose lines it saw in training — memorization, not generalization). If the submission demo centers on that exact picture, v4 reads it better; for every other purpose v3 is the stronger and more defensible model.

Training recipe of the winner (fully reproducible from `config/finetune.yaml` @ commit `1f8f35e` + seed 42): TrOCR-base fine-tuned for 100 epochs, LR 2e-5, label-preserving augmentation, on 11 clean single-line real handwriting images; best checkpoint by val CER.

Deleted earlier candidates for reference: v1 (undertrained), v2 (trained on ghost-ink crops), v5 (low-res page degraded it — see progress.md negative result).
