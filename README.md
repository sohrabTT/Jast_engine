# Jast Engine

**CPU-first inference engine for local LLM chat.**

Jast Engine runs quantized GGUF models directly on CPU without a GPU. This repository contains the direct-quantized LFM3 runtime, the JAST Engine inference optimizations, and **C299 Chat** — a private, local desktop chat interface powered by JAST Engine.

## Highlights

- **Direct Q4_K / Q6_K inference** — unpacked quantized weights are consumed directly by decode kernels; no full weight dequantization per token.
- **Fast CPU decode** — row-blocked Numba kernels, fused FFN `gate/up + SiLU`, grouped attention, and preallocated KV cache.
- **Private by design** — prompts, responses, and model data never leave the machine.
- **Local streaming chat UI** — minimal RTL interface with light/dark themes, markdown/code blocks, and server-side context reuse.
- **No GPU required** — runs on modern laptops with 16 GB RAM.

## Requirements

- Python 3.11+ (tested on Python 3.14 on Windows)
- 16 GB RAM recommended for LFM3-1.7B Q4_K_M
- Windows, Linux, or macOS

```bash
pip install -r requirements.txt
```

Optional tools for model download and icon generation:

```bash
pip install huggingface_hub pillow
```

## Model Setup

Place the model and its tokenizer under `models/`:

```text
models/
├── LFM3-1.7B-Q4_K_M.gguf
└── ref/
    └── tokenizer.json
```

Download with the helper script:

```bash
python scripts/download_model.py
```

Or download manually from Hugging Face:

- `LiquidAI/LFM3-1.7B-GGUF` → `LFM3-1.7B-Q4_K_M.gguf`
- `LiquidAI/LFM3-1.7B` → `tokenizer.json` (place in `models/ref/tokenizer.json`)

Model weights are large and ignored by Git.

## Run C299 Chat (Desktop)

Start the local server and desktop window:

```bash
python launch_chat.pyw
```

Useful options:

```bash
python launch_chat.pyw --no-browser --port 8765
python launch_chat.pyw --model models/LFM3-1.7B-Q4_K_M.gguf
```

On Windows, create a desktop shortcut automatically:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_desktop_icon.ps1 -Pythonw "C:\Path\To\pythonw.exe"
```

The app stores logs, browser profile, and cache under `data/` (ignored by Git). The default endpoint is `http://127.0.0.1:8765/`.

### API

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/status` | GET | Model load status and load time |
| `/api/chat` | POST | SSE streaming chat completion |
| `/api/stop` | POST | Stop current generation |
| `/api/reset` | POST | Clear chat KV cache |
| `/api/ping` | POST | Client heartbeat |
| `/api/shutdown` | POST | Stop server and free model memory |

## Engine Design

The main runtime is in `src/jast/model_lfm3.py` and `src/jast/ops/quant_matvec.py`:

- **Architecture**: LFM3 with gated short-conv layers, sliding-window attention, full-attention layers with partial RoPE, RM/Sandwich norms, and sigmoid attention gates.
- **Metadata compatibility**: model configuration is derived from GGUF metadata with validation of layer types, per-layer KV heads, key/value dimensions, partial-RoPE factors, tensor shapes, and tokenizer/model vocabulary alignment. Sampling is restricted to real tokenizer IDs when the embedding matrix is padded.
- **Quantization**: GGUF `Q4_K` and `Q6_K` tensors are unpacked once into compact 8-bit codes with block scales; kernels read codes and scales directly.
- **Decode optimizations**:
  - 4-row blocked Q4_K matvec kernels
  - 8-row blocked Q6_K matvec kernels
  - Fused FFN `silu(gate) * up` kernel
  - Grouped attention without `repeat` copies and preallocated KV buffers
  - Fast top-k/top-p sampling
- **Prefill optimizations**:
  - Contiguous-output 4-token Q4_K/Q6_K matmul kernels for small batches (`T < 80`), avoiding strided writes
  - Parallel dequantization followed by BLAS GEMM for larger batches
  - Full-prefix logits match incremental cached decoding to within ~7e-5 max absolute difference
- **Fallback**: if Numba is unavailable, NumPy implementations are used.

Benchmark on the development laptop (Intel i5-1035G7, 16 GB RAM): decode improved from ~0.69 s/token to ~0.30 s/token, and short-prompt prefill improved from ~5.7–16 s to ~0.2–1.0 s for 4–21 tokens after the kernel and cache optimizations (results vary with CPU load and thermal state).

## Project Structure

```text
.
├── assets/                  # App icons
├── scripts/
│   ├── download_model.py    # Download GGUF + tokenizer
│   ├── install_desktop_icon.ps1
│   ├── make_icon.py
│   └── smoke_chat_api.py    # Server streaming smoke test
├── src/jast/
│   ├── chat_server.py       # Local streaming chat server
│   ├── gguf_tokenizer.py    # LFM3 tokenizer + chat template handling
│   ├── model_lfm3.py        # LFM3 direct-quantized model
│   ├── ops/                 # Quantized kernels and optimized ops
│   ├── api/                 # Prototype HTTP API
│   ├── core/                # Prototype CLI engine
│   └── ...                  # Base interfaces and utilities
├── tests/                   # Unit tests
├── web/index.html           # C299 Chat UI
├── launch_chat.pyw          # Desktop launcher
└── requirements.txt
```

## Tests

```bash
pytest -q
python scripts/smoke_chat_api.py 8765
```

The API smoke test expects a running C299 Chat server on the given port (default `8790` when no port is passed). The test suite includes metadata/sampling compatibility tests and kernel parity checks for Q4_K/Q6_K across decode, prefill, tail-row, and dequantization-threshold cases.

## Status

Implemented: LFM3 GGUF loading, Q4_K/Q6_K direct kernel path, streaming local chat, C299 Chat UI, desktop launcher, and Numba acceleration.

Planned: native C++/AVX2 kernels, speculative decoding, and broader GGUF architecture support.

## License

See [LICENSE](LICENSE).
