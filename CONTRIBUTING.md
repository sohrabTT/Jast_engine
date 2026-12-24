# Contributing to Jast Engine

Thank you for your interest in contributing to Jast Engine.

## Project Philosophy

Jast is a private, CPU-first inference engine prototype. Key principles:

- Keep the first implementation small and measurable
- Prefer C++ for performance-critical runtime code
- Use deterministic benchmark workloads before claiming speedups
- Keep third-party model licenses and notices separate from Jast engine code

## Development Setup

### Prerequisites

- Python 3.9 or higher
- Git

### Installation

```bash
# Clone the repository
git clone https://github.com/sohrabTT/c299-engine.git
cd c299-engine

# Install in development mode (no external dependencies for MVP)
pip install -e .
```

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_engine.py

# Run with coverage
pytest --cov=jast --cov-report=html
```

### Running the CLI

```bash
# Generate text
jast generate "Hello world" --max-tokens 50

# Start API server
jast serve --host 127.0.0.1 --port 8080

# Run benchmark
jast benchmark --prompt "Hello world" --iterations 5
```

## Code Style

- Follow PEP 8 for Python code
- Use type hints where appropriate
- Keep functions focused and small
- Add docstrings to public APIs

## Project Structure

```
src/jast/
├── api.py          # HTTP API server
├── engine.py       # Inference engine orchestrator
├── model.py        # Model interface and mock
├── tokenizer.py    # Tokenizer interface and placeholder
├── backend.py      # Compute backend abstraction
├── cache.py        # KV cache implementation
├── benchmark.py    # Benchmark harness
├── config.py       # Configuration management
└── cli.py          # Command-line interface
```

## Submitting Changes

1. Create a new branch for your feature
2. Make your changes and add tests
3. Ensure all tests pass
4. Submit a pull request with a clear description

## Future Work Areas

- Real tokenizer (BPE/SentencePiece)
- Real model loading (GGUF/safetensors)
- C++/SIMD CPU backend
- GPU backend
- Continuous batching
- Real model benchmarks

See `docs/` for more detailed architecture information.
