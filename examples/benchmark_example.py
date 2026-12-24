"""Example: Running benchmarks with Jast."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from jast.benchmark import run_benchmark
from jast.engine import InferenceEngine


def main() -> int:
    """Run a benchmark and display results."""
    engine = InferenceEngine()

    print("Running benchmark...")
    print("-" * 40)

    results = run_benchmark(
        engine,
        prompt="The quick brown fox jumps over the lazy dog.",
        max_tokens=64,
        iterations=10,
    )

    print(f"Prompt: {results['prompt']}")
    print(f"Max tokens: {results['max_tokens']}")
    print(f"Iterations: {results['iterations']}")
    print()
    print("Results:")
    print(f"  Avg TTFT: {results['avg_ttft_ms']:.2f} ms")
    print(f"  Median TTFT: {results['median_ttft_ms']:.2f} ms")
    print(f"  Avg Total: {results['avg_total_ms']:.2f} ms")
    print(f"  Median Total: {results['median_total_ms']:.2f} ms")
    print(f"  Avg Tokens/sec: {results['avg_tokens_per_second']:.2f}")
    print(f"  Median Tokens/sec: {results['median_tokens_per_second']:.2f}")
    print(f"  Avg Tokens Generated: {results['avg_tokens_generated']:.1f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
