# Jast Engine

Private, CPU-first inference engine for text generation and future self-improving optimization workflows.

## Current Scope

- Text-only inference
- CPU backend first
- Small quantized open models suitable for 16 GB RAM laptops
- Private/proprietary codebase
- Independent architecture; no fork dependency in the MVP

## Planned Architecture

```text
Client
  -> API / CLI
  -> Scheduler
  -> Tokenizer
  -> Model Runtime
  -> CPU Executor
  -> KV Cache
  -> Streaming Output
```

Future layers:

- Candidate optimization engine
- Benchmark/evaluation sandbox
- Stable/candidate promotion and rollback
- GPU backend
- Enterprise serving controls

## Development Status

MVP skeleton implemented:

- Python package with tokenizer, model interface, inference engine, KV cache, and CPU backend placeholders
- Mock model for pipeline testing without real weights
- CLI with `generate`, `serve`, and `benchmark` commands
- HTTP API with `/health`, `/v1/models`, and `/v1/completions`
- Benchmark harness and unit tests
- Configuration file support

Not yet implemented:

- Real tokenizer (BPE/SentencePiece)
- Real model loading (GGUF/safetensors)
- C++/SIMD CPU backend
- GPU backend
- Continuous batching
- Real model benchmarks
