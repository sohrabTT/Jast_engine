# Jast MVP Architecture

## Scope

The MVP is a CPU-first, text-only inference engine for small quantized language models. It runs on a 16 GB RAM laptop without a discrete GPU.

## High-Level Flow

```text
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

## Module Boundaries

### `jast.api`

- HTTP server using Python stdlib.
- Endpoints: `/v1/completions`, `/v1/models`, `/health`.
- Handles request validation, streaming, and error responses.

### `jast.engine`

- `InferenceEngine`: main orchestrator.
- Accepts a prompt, tokenizes, runs prefill, then decode loop.
- Supports streaming and non-streaming generation.
- Tracks metrics: TTFT, tokens/sec, latency.

### `jast.tokenizer`

- `Tokenizer` protocol: `encode(text) -> list[int]`, `decode(ids) -> str`.
- MVP uses a placeholder whitespace tokenizer; real tokenizer will be loaded from model files later.

### `jast.model`

- `Model` protocol: `load(path)`, `forward(input_ids, kv_cache) -> logits`, `sample(logits, temperature) -> next_token`.
- MVP uses a `MockModel` for testing without real weights.

### `jast.cache`

- `KVCache`: stores key/value tensors for each layer.
- MVP stores Python lists; later will use NumPy or C++ tensors.

### `jast.backend`

- `Backend` protocol: `matmul`, `attention`, `layer_norm`, etc.
- MVP CPU backend is a placeholder; real implementation will be C++/SIMD.

### `jast.benchmark`

- Runs fixed workloads and reports TTFT, throughput, memory.
- Compares against baselines later.

## Data Flow

1. Client sends prompt.
2. API validates and calls `InferenceEngine.generate`.
3. Engine tokenizes prompt.
4. Engine runs prefill through `Model.forward`.
5. Engine samples first token and yields it.
6. Engine appends token to KV cache and repeats decode loop.
7. Engine yields tokens until stop condition or max length.
8. API streams tokens back to client.

## Future Extensions

- Continuous batching
- Multi-model serving
- GPU backend
- Optimization lab with candidate evaluation
- Automatic promotion/rollback
- Enterprise API and multi-tenancy

## Constraints

- No heavy downloads during development.
- No GPU code in MVP.
- No external dependencies beyond Python stdlib for the skeleton.
- Real model loading will be added after user approves downloads.
