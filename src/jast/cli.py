"""Command-line interface for Jast."""

from __future__ import annotations

import argparse
import sys

from .config import JastConfig
from .engine import GenerationConfig, InferenceEngine
from .logging import setup_logging


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Jast inference engine")
    subparsers = parser.add_subparsers(dest="command")

    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate text from a prompt")
    gen_parser.add_argument("prompt", help="Input prompt")
    gen_parser.add_argument("--max-tokens", type=int, default=128, help="Max tokens to generate")
    gen_parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    gen_parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling")
    gen_parser.add_argument("--model", type=str, default="", help="Model path")
    gen_parser.add_argument("--config", type=str, default="", help="Config file path")

    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Start HTTP API server")
    serve_parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind")
    serve_parser.add_argument("--port", type=int, default=8080, help="Port to listen on")
    serve_parser.add_argument("--model", type=str, default="", help="Model path")
    serve_parser.add_argument("--config", type=str, default="", help="Config file path")

    # Benchmark command
    bench_parser = subparsers.add_parser("benchmark", help="Run benchmark")
    bench_parser.add_argument("--prompt", type=str, default="Hello world", help="Benchmark prompt")
    bench_parser.add_argument("--max-tokens", type=int, default=64, help="Max tokens")
    bench_parser.add_argument("--iterations", type=int, default=5, help="Number of iterations")
    bench_parser.add_argument("--model", type=str, default="", help="Model path")
    bench_parser.add_argument("--config", type=str, default="", help="Config file path")

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 1

    # Load config if provided
    config = JastConfig()
    if hasattr(args, "config") and args.config:
        config = JastConfig.from_file(args.config)

    # Setup logging
    setup_logging(config.log_level)

    # Override with CLI args
    if hasattr(args, "model") and args.model:
        config.model_path = args.model
    if hasattr(args, "host"):
        config.host = args.host
    if hasattr(args, "port"):
        config.port = args.port

    # Create engine
    engine = InferenceEngine()
    if config.model_path:
        engine.load_model(config.model_path)

    if args.command == "generate":
        gen_config = GenerationConfig(
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        result = engine.generate(args.prompt, gen_config)
        print(result.text)
        print(f"\n--- Metrics ---")
        print(f"Tokens generated: {result.tokens_generated}")
        print(f"TTFT: {result.ttft_ms:.2f} ms")
        print(f"Total: {result.total_ms:.2f} ms")
        print(f"Tokens/sec: {result.tokens_per_second:.2f}")
        return 0

    elif args.command == "serve":
        from .api import create_server

        server = create_server(engine, config.host, config.port)
        print(f"Jast API server running at http://{config.host}:{config.port}")
        print("Endpoints: /health, /v1/models, /v1/completions")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down...")
            server.shutdown()
        return 0

    elif args.command == "benchmark":
        from .benchmark import run_benchmark

        results = run_benchmark(
            engine,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            iterations=args.iterations,
        )
        print("Benchmark Results:")
        print(f"  Iterations: {results['iterations']}")
        print(f"  Avg TTFT: {results['avg_ttft_ms']:.2f} ms")
        print(f"  Avg Total: {results['avg_total_ms']:.2f} ms")
        print(f"  Avg Tokens/sec: {results['avg_tokens_per_second']:.2f}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
