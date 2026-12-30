"""Jast Engine CLI - Command-line interface.

Provides a clean, user-friendly CLI for:
- Text generation
- Model management
- Server management
- Benchmarking
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

from .core.engine import JastEngine, EngineConfig, GenerationConfig
from .api.server import APIServer, ServerConfig
from .logging import setup_logging

logger = setup_logging("INFO")


def cmd_generate(args: argparse.Namespace) -> int:
    """Generate text from prompt.

    Args:
        args: Parsed arguments

    Returns:
        Exit code
    """
    config = EngineConfig(
        model_path=args.model,
        tokenizer_path=args.tokenizer,
        max_seq_len=args.max_seq_len,
    )

    engine = JastEngine(config)
    engine.load_model(args.model, args.tokenizer)

    gen_config = GenerationConfig(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )

    result = engine.generate(args.prompt, gen_config)

    print(f"\nGenerated: {result.text}")
    print(f"\nMetrics:")
    print(f"  Tokens: {result.tokens_generated}")
    print(f"  TTFT: {result.ttft_ms:.2f} ms")
    print(f"  Total: {result.total_ms:.2f} ms")
    print(f"  Tokens/sec: {result.tokens_per_second:.2f}")

    engine.cleanup()
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Start API server.

    Args:
        args: Parsed arguments

    Returns:
        Exit code
    """
    config = ServerConfig(
        host=args.host,
        port=args.port,
        model_path=args.model,
        tokenizer_path=args.tokenizer,
        max_tokens=args.max_tokens,
    )

    server = APIServer(config)
    server.run()

    return 0


def cmd_info(args: argparse.Namespace) -> int:
    """Show model information.

    Args:
        args: Parsed arguments

    Returns:
        Exit code
    """
    config = EngineConfig(
        model_path=args.model,
        tokenizer_path=args.tokenizer,
    )

    engine = JastEngine(config)
    engine.load_model(args.model, args.tokenizer)

    info = engine.get_model_info()

    print("\nModel Information:")
    print(f"  Layers: {info.get('n_layers', 'N/A')}")
    print(f"  Heads: {info.get('n_heads', 'N/A')}")
    print(f"  Head dim: {info.get('head_dim', 'N/A')}")
    print(f"  Embedding dim: {info.get('n_embd', 'N/A')}")
    print(f"  Vocab size: {info.get('vocab_size', 'N/A')}")
    print(f"  Context length: {info.get('context_length', 'N/A')}")

    engine.cleanup()
    return 0


def main() -> int:
    """Main CLI entry point.

    Returns:
        Exit code
    """
    parser = argparse.ArgumentParser(
        prog="jast",
        description="Jast Engine - High-performance CPU inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  jast generate "Hello world" --model model.gguf
  jast serve --model model.gguf --port 8080
  jast info --model model.gguf
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate text")
    gen_parser.add_argument("prompt", help="Input prompt")
    gen_parser.add_argument("--model", required=True, help="Path to GGUF model")
    gen_parser.add_argument("--tokenizer", help="Path to tokenizer")
    gen_parser.add_argument("--max-tokens", type=int, default=128, help="Max tokens to generate")
    gen_parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    gen_parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling")
    gen_parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling")
    gen_parser.add_argument("--max-seq-len", type=int, default=4096, help="Max sequence length")

    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Start API server")
    serve_parser.add_argument("--model", required=True, help="Path to GGUF model")
    serve_parser.add_argument("--tokenizer", help="Path to tokenizer")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    serve_parser.add_argument("--port", type=int, default=8080, help="Port to bind")
    serve_parser.add_argument("--max-tokens", type=int, default=128, help="Max tokens per request")

    # Info command
    info_parser = subparsers.add_parser("info", help="Show model information")
    info_parser.add_argument("--model", required=True, help="Path to GGUF model")
    info_parser.add_argument("--tokenizer", help="Path to tokenizer")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    try:
        if args.command == "generate":
            return cmd_generate(args)
        elif args.command == "serve":
            return cmd_serve(args)
        elif args.command == "info":
            return cmd_info(args)
        else:
            parser.print_help()
            return 1
    except Exception as e:
        logger.error(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
