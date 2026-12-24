"""Benchmark runner for Jast."""

from __future__ import annotations

import sys
from pathlib import Path

# Add src to path for direct execution
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from jast.benchmark import run_benchmark
from jast.engine import InferenceEngine


def main() -> int:
    """Run benchmark with default settings."""
    engine = InferenceEngine()
    results = run_benchmark(
        engine,
        prompt="The quick brown fox jumps over the lazy dog.",
        max_tokens=64,
        iterations=10,
    )

    print("=" * 60)
    print("Jast Benchmark Results")
    print("=" * 60)
    print(f"Prompt: {results['prompt']}")
    print(f"Max tokens: {results['max_tokens']}")
    print(f"Iterations: {results['iterations']}")
    print()
    print(f"Avg TTFT:        {results['avg_ttft_ms']:.2f} ms")
    print(f"Median TTFT:     {results['median_ttft_ms']:.2f} ms")
    print(f"Avg Total:       {results['avg_total_ms']:.2f} ms")
    print(f"Median Total:    {results['median_total_ms']:.2f} ms")
    print(f"Avg Tokens/sec:  {results['avg_tokens_per_second']:.2f}")
    print(f"Median Tok/sec:  {results['median_tokens_per_second']:.2f}")
    print(f"Avg Tokens Gen:  {results['avg_tokens_generated']:.2f}")
    print()
    print("Note: These are mock model results. Real model benchmarks")
    print("will be added after model weights are downloaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
