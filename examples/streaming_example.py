"""Example: Streaming generation with Jast."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from jast.engine import GenerationConfig, InferenceEngine


def main() -> int:
    """Demonstrate streaming text generation."""
    engine = InferenceEngine()
    config = GenerationConfig(max_tokens=30, temperature=0.8)

    prompt = "Once upon a time"
    print(f"Prompt: {prompt}")
    print("Streaming output: ", end="", flush=True)

    for chunk in engine.generate_stream(prompt, config):
        print(chunk, end="", flush=True)

    print()  # New line after completion
    return 0


if __name__ == "__main__":
    sys.exit(main())
