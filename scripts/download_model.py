"""Download the LFM3-1.7B Q4_K_M model and tokenizer into models/."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REF_DIR = MODELS_DIR / "ref"


def main() -> int:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub is required: pip install huggingface_hub", file=sys.stderr)
        return 1

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)

    gguf_path = hf_hub_download(
        repo_id="LiquidAI/LFM3-1.7B-GGUF",
        filename="LFM3-1.7B-Q4_K_M.gguf",
        local_dir=str(MODELS_DIR),
    )
    print(f"Model: {gguf_path}")

    tokenizer_path = hf_hub_download(
        repo_id="LiquidAI/LFM3-1.7B",
        filename="tokenizer.json",
        local_dir=str(REF_DIR),
    )
    print(f"Tokenizer: {tokenizer_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
