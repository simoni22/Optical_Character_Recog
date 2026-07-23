"""CER / WER via jiwer. 0.0 is perfect; values can exceed 1.0 under many insertions."""
import jiwer


def cer(reference: str, hypothesis: str) -> float:
    if not reference:
        # jiwer rejects empty references; empty reference has zero error iff hypothesis is empty.
        return 0.0 if not hypothesis else float(len(hypothesis))
    return jiwer.cer(reference, hypothesis)


def wer(reference: str, hypothesis: str) -> float:
    if not reference.split():
        return 0.0 if not hypothesis.split() else float(len(hypothesis.split()))
    return jiwer.wer(reference, hypothesis)


def corpus_cer(references: list[str], hypotheses: list[str]) -> float:
    """Pooled CER over a set (long references weighted proportionally)."""
    pairs = [(r, h) for r, h in zip(references, hypotheses, strict=True) if r]
    if not pairs:
        return 0.0
    refs, hyps = zip(*pairs)
    return jiwer.cer(list(refs), list(hyps))


def corpus_wer(references: list[str], hypotheses: list[str]) -> float:
    """Pooled WER over a set."""
    pairs = [(r, h) for r, h in zip(references, hypotheses, strict=True) if r.split()]
    if not pairs:
        return 0.0
    refs, hyps = zip(*pairs)
    return jiwer.wer(list(refs), list(hyps))
