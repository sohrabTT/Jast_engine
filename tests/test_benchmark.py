"""Tests for Jast benchmark."""

from jast.benchmark import run_benchmark
from jast.engine import InferenceEngine


def test_run_benchmark() -> None:
    engine = InferenceEngine()
    results = run_benchmark(engine, prompt="test", max_tokens=3, iterations=2)
    assert results["iterations"] == 2
    assert results["avg_ttft_ms"] >= 0
    assert results["avg_tokens_per_second"] > 0
