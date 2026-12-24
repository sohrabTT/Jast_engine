"""Benchmark harness for Jast."""

from __future__ import annotations

import statistics
from typing import Any

from .engine import GenerationConfig, InferenceEngine


def run_benchmark(
    engine: InferenceEngine,
    prompt: str = "Hello world",
    max_tokens: int = 64,
    iterations: int = 5,
) -> dict[str, Any]:
    """Run benchmark and return aggregated metrics."""
    config = GenerationConfig(max_tokens=max_tokens)
    ttft_times: list[float] = []
    total_times: list[float] = []
    tokens_per_second: list[float] = []
    tokens_generated: list[int] = []

    for i in range(iterations):
        result = engine.generate(prompt, config)
        ttft_times.append(result.ttft_ms)
        total_times.append(result.total_ms)
        tokens_per_second.append(result.tokens_per_second)
        tokens_generated.append(result.tokens_generated)

    return {
        "iterations": iterations,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "avg_ttft_ms": statistics.mean(ttft_times),
        "median_ttft_ms": statistics.median(ttft_times),
        "avg_total_ms": statistics.mean(total_times),
        "median_total_ms": statistics.median(total_times),
        "avg_tokens_per_second": statistics.mean(tokens_per_second),
        "median_tokens_per_second": statistics.median(tokens_per_second),
        "avg_tokens_generated": statistics.mean(tokens_generated),
        "all_ttft_ms": ttft_times,
        "all_total_ms": total_times,
        "all_tokens_per_second": tokens_per_second,
    }
