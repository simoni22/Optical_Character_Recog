"""CER/WER are correctness-critical and easy to get subtly wrong — pin them down."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import cer, corpus_cer, corpus_wer, wer


def test_cer_perfect_match():
    assert cer("hello world", "hello world") == 0.0


def test_cer_single_deletion():
    # "helo" vs "hello": 1 edit / 5 reference chars
    assert cer("hello", "helo") == pytest.approx(0.2)


def test_cer_substitution():
    # mirrored-letter confusion, the classic children's error: b -> d
    assert cer("bad", "dad") == pytest.approx(1 / 3)


def test_cer_can_exceed_one():
    assert cer("a", "abc") == pytest.approx(2.0)


def test_wer_one_of_three_words_wrong():
    assert wer("the cat sat", "the bat sat") == pytest.approx(1 / 3)


def test_wer_perfect():
    assert wer("the cat sat", "the cat sat") == 0.0


def test_empty_reference_conventions():
    assert cer("", "") == 0.0
    assert wer("", "") == 0.0
    assert cer("", "abc") == 3.0


def test_corpus_metrics_pool_by_length():
    refs = ["aaaaaaaaaa", "b"]          # 10 + 1 reference chars
    hyps = ["aaaaaaaaaa", "c"]          # 1 error total
    assert corpus_cer(refs, hyps) == pytest.approx(1 / 11)
    assert corpus_wer(refs, hyps) == pytest.approx(1 / 2)


def test_corpus_metrics_length_mismatch_raises():
    with pytest.raises(ValueError):
        corpus_cer(["a"], ["a", "b"])
