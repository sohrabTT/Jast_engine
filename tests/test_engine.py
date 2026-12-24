"""Tests for Jast inference engine."""

from jast.engine import GenerationConfig, InferenceEngine


def test_generate_basic() -> None:
    engine = InferenceEngine()
    result = engine.generate("Hello", GenerationConfig(max_tokens=5))
    assert result.tokens_generated > 0
    assert result.total_ms > 0
    assert result.tokens_per_second > 0
    assert isinstance(result.text, str)


def test_generate_empty_prompt() -> None:
    engine = InferenceEngine()
    result = engine.generate("", GenerationConfig(max_tokens=3))
    assert result.tokens_generated > 0


def test_generate_stream() -> None:
    engine = InferenceEngine()
    chunks = list(engine.generate_stream("Test", GenerationConfig(max_tokens=3)))
    assert len(chunks) > 0
    assert all(isinstance(c, str) for c in chunks)
