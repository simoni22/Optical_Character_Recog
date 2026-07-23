"""CER / WER metrics.

We wrap jiwer rather than hand-rolling Levenshtein (CLAUDE.md §11: don't reinvent
edit distance). CER = character-level edit distance / reference characters;
WER = the same at word level. Both are 0.0 for a perfect match and can exceed
1.0 when the hypothesis contains many insertions.
"""
import jiwer


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate between a reference transcription and a hypothesis."""
    if not reference:
        # jiwer rejects empty references; by convention an empty reference has
        # zero error iff the hypothesis is also empty.
        return 0.0 if not hypothesis else float(len(hypothesis))
    return jiwer.cer(reference, hypothesis)


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate between a reference transcription and a hypothesis."""
    if not reference.split():
        return 0.0 if not hypothesis.split() else float(len(hypothesis.split()))
    return jiwer.wer(reference, hypothesis)


def corpus_cer(references: list[str], hypotheses: list[str]) -> float:
    """CER over a whole test set (pooled edit distance, not a mean of per-image CERs,
    so long references are weighted proportionally)."""
    pairs = [(r, h) for r, h in zip(references, hypotheses, strict=True) if r]
    if not pairs:
        return 0.0
    refs, hyps = zip(*pairs)
    return jiwer.cer(list(refs), list(hyps))


def corpus_wer(references: list[str], hypotheses: list[str]) -> float:
    """WER over a whole test set (pooled, see corpus_cer)."""
    pairs = [(r, h) for r, h in zip(references, hypotheses, strict=True) if r.split()]
    if not pairs:
        return 0.0
    refs, hyps = zip(*pairs)
    return jiwer.wer(list(refs), list(hyps))
