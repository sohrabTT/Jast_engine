# Jast Engine

Private, CPU-first inference engine for text generation and future self-improving optimization workflows.

## Features

- **CPU-first**: Optimized for running on laptops without discrete GPUs
- **Small models**: Designed for 1B-3B quantized models that fit in 16 GB RAM
- **Private**: Proprietary codebase for private deployments
- **Independent**: No fork dependency on existing inference engines
- **Simple API**: OpenAI-compatible HTTP API and CLI

## Installation

### From Source

```bash
git clone https://github.com/sohrabTT/c299-engine.git
cd c299-engine
pip install -e .
```

### For Development

```bash
pip install -e .
pip install -r requirements-dev.txt
```

### For Real Model Support

```bash
pip install -r requirements-real.txt
```

## Quick Start

### CLI

```bash
# Generate text
jast generate "Write a short story about a robot." --max-tokens 50

# Start API server
jast serve --host 127.0.0.1 --port 8080

# Run benchmark
jast benchmark --prompt "Hello world" --iterations 5
```

### Python API

```python
from jast.engine import InferenceEngine, GenerationConfig

engine = InferenceEngine()
config = GenerationConfig(max_tokens=50, temperature=0.8)
result = engine.generate("Write a short story about a robot.", config)

print(result.text)
print(f"Tokens/sec: {result.tokens_per_second:.2f}")
```

### HTTP API

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello world", "max_tokens": 50}'
```

## Architecture

```
Client (CLI / HTTP)
    |
    v
API Layer (HTTP server, request parsing, streaming)
    |
    v
Inference Engine (orchestrates tokenization, model execution, KV cache, decoding)
    |
    +--> Tokenizer (text <-> token ids)
    |
    +--> Model Runtime (loads weights, runs forward pass)
    |
    +--> KV Cache (stores past key/value tensors per request)
    |
    +--> Backend (CPU executor; future: CUDA, HIP)
```

## Development Status

### Implemented (MVP Skeleton)

- Python package structure
- Inference engine with prefill and decode loop
- Mock model for pipeline testing
- Whitespace tokenizer placeholder
- KV cache implementation
- CPU backend placeholder
- HTTP API with OpenAI-compatible endpoints
- CLI with generate, serve, and benchmark commands
- Benchmark harness
- Configuration file support
- Unit tests

### Not Yet Implemented

- Real tokenizer (BPE/SentencePiece)
- Real model loading (GGUF/safetensors)
- C++/SIMD CPU backend
- GPU backend
- Continuous batching
- Real model benchmarks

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
├── cli.py          # Command-line interface
└── logging.py      # Logging configuration
```

## Configuration

Create a JSON config file:

```json
{
  "model_path": "models/qwen2.5-1b-q4.gguf",
  "max_tokens": 128,
  "temperature": 0.7,
  "top_k": 40,
  "host": "127.0.0.1",
  "port": 8080,
  "log_level": "INFO"
}
```

Use it with CLI:

```bash
jast generate "Hello" --config config.json
```

## Development

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=jast --cov-report=html

# Run specific test
pytest tests/test_engine.py
```

### Using Makefile

```bash
make install    # Install package
make test       # Run tests
make test-cov   # Run tests with coverage
make lint       # Run linting
make clean      # Clean build artifacts
make serve      # Start API server
make benchmark  # Run benchmark
```

### Docker

```bash
# Build image
docker build -t jast-engine .

# Run container
docker run -p 8080:8080 jast-engine
```

## Future Roadmap

1. Real tokenizer (BPE/SentencePiece)
2. Real model loading (GGUF/safetensors)
3. C++/SIMD CPU backend
4. GPU backend
5. Continuous batching
6. Real model benchmarks
7. Optimization lab with candidate evaluation
8. Automatic promotion/rollback

## License

Proprietary. See [LICENSE](LICENSE) for details.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for version history.
