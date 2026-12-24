"""Tests for Jast model mock."""

from jast.model import MockModel


def test_mock_model_forward() -> None:
    model = MockModel(vocab_size=100)
    logits = model.forward([1, 2, 3])
    assert len(logits) == 3
    assert all(len(logit) == 100 for logit in logits)


def test_mock_model_sample() -> None:
    model = MockModel(vocab_size=100)
    logits = [0.1] * 100
    token = model.sample(logits, temperature=1.0)
    assert 0 <= token < 100


def test_mock_model_sample_greedy() -> None:
    model = MockModel(vocab_size=100)
    logits = [0.0] * 99 + [10.0]
    token = model.sample(logits, temperature=0.0)
    assert token == 99
