"""Example: Basic generation with Jast."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from jast.engine import GenerationConfig, InferenceEngine


def main() -> int:
    engine = InferenceEngine()
    config = GenerationConfig(max_tokens=50, temperature=0.8)
    result = engine.generate("Write a short story about a robot.", config)

    print("Generated text:")
    print(result.text)
    print()
    print("Metrics:")
    print(f"  Tokens: {result.tokens_generated}")
    print(f"  TTFT: {result.ttft_ms:.2f} ms")
    print(f"  Total: {result.total_ms:.2f} ms")
    print(f"  Tokens/sec: {result.tokens_per_second:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
