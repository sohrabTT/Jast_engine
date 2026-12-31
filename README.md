# Jast Engine

**CPU-first inference engine for local LLM chat.**

Jast Engine runs quantized GGUF models directly on CPU without a GPU. This repository contains the direct-quantized LFM3 runtime, the JAST Engine inference optimizations, and **C299 Chat** — a private, local desktop chat interface powered by JAST Engine.

## Highlights

- **Direct Q4_K / Q6_K inference** — unpacked quantized weights are consumed directly by decode kernels; no full weight dequantization per token.
- **Fast startup and loading** — a lightweight GGUF reader skips huge tokenizer arrays, parallel Numba kernels unpack weights in under a second (cached), and raw mappings are released after loading.
- **Fast CPU decode & prefill** — 8-row blocked Q4_K/Q6_K decode kernels, 4-row fused FFN `gate/up + SiLU`, contiguous 4-token prefill kernels, grouped attention, and preallocated KV cache.
- **Private by design** — prompts, responses, and model data never leave the machine.
- **Local streaming chat UI** — minimal RTL interface with incremental UTF-8-safe streaming, light/dark themes, markdown/code blocks, server-side context reuse, and installable PWA support for mobile/desktop.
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
python launch_chat.pyw --host 0.0.0.0 --port 8765   # trusted LAN / mobile access
```

On Windows, create a desktop shortcut automatically:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_desktop_icon.ps1 -Pythonw "C:\Path\To\pythonw.exe"
```

The app stores logs, browser profile, and cache under `data/` (ignored by Git). The default endpoint is `http://127.0.0.1:8765/`.

### Local agent API

In the chat window, **حالت ایجنت** is enabled by default: normal chat stays on the fast direct path, while file/math/time/note requests enter the bounded tool loop automatically. Tool steps, observations, and the route decision render inline in the assistant message. **اجازهٔ نوشتن فایل** is opt-in and enables `write_note`; both toggles persist locally.

`POST /api/agent/chat` accepts the same `messages` payload and runs a bounded deterministic agent loop around LFM3. `/api/chat` accepts `"agent": true` for the same behavior, and `tool_format` (`xml` default or `json`), `allow_write`, and `max_steps` options are honored by the HTTP layer:

- Router keeps smalltalk on the fast direct path and sends actionable requests (including arbitrary apps and messages, not a fixed site or phrase list) to the general model-driven tool loop.
- Safe built-in tools: `calculator`, `system_info` (time, disk, memory, cpu, os), `open_url` (any http/https URL or web search in Chrome/default browser), `desktop` (open any installed app via PATH/registry/Start Menu, focus/list windows, click buttons by text or x/y, type text, press keys, media controls, scroll, wait, generic `send_message`, and `sequence` for multi-step desktop actions), `read_file`, `search_files`, and opt-in `write_note` (requires `"allow_write": true`).
- Files are restricted to the workspace directory (`data/workspace` or `C299_WORKSPACE`); path traversal is rejected.
- The model emits one action at a time; the default format is LFM3's native XML tool call (`<tool_call><function=...><parameter=...>`), while the JSON `call/final/ask` format remains available via `"tool_format":"json"`. The loop has at most 8 steps by default (capped at 12 via `max_steps`), parser validation, one repair retry, and system-prefix KV-cache reuse.
- `calculator`, `system_info`, and `open_url` use deterministic fixed answer templates only when they are the sole routed tool (multi-step requests such as calculate-then-save-note continue the loop).
- Agent decisions are greedy (`temperature=0`) so tool selection is deterministic and reproducible; final answers use the normal sampling settings.
- Prefix KV caches are bounded (LRU, 8 profiles) and cleared on chat reset; stopping a request exits the loop cleanly without an error.
- SSE emits `route`, `tool_start`, `tool_result`, `text`, `error`, and final `done` events; `done.timings` breaks down prefix build, decision prefill/decode, final prefill/decode and tool time, alongside decision/final token counts. The web UI consumes all of these events and shows a live tool trace.

```bash
curl -N http://127.0.0.1:8765/api/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Calculate 17*23"}],"max_tokens":64}'
```

Evaluation harness (68 Persian/English cases; offline router run is instant, model run supports `--format xml|json` and `--limit`):

```bash
python scripts/eval_agent.py --offline
python scripts/eval_agent.py --only-agent --limit 12 --format xml
python scripts/eval_agent.py --cases tests/fixtures/agent_holdout.jsonl --offline
```

The router is intentionally deterministic first; an optional lightweight embedding/classifier router can be attached later without changing the orchestrator.

### Mobile / PWA

The web UI is responsive and ships a web app manifest and service worker, so it can be installed as a standalone PWA on Android/iOS/desktop from a supported browser. To open the chat from a phone on the same trusted network, start the server with `--host 0.0.0.0` (or set `C299_HOST=0.0.0.0`) and browse to `http://<computer-ip>:8765/`. The server has no authentication, so only expose it on a network you trust; the default remains loopback-only.

The engine/API layer is kept independent from the desktop launcher so a native Android WebView/JNI shell can reuse the same endpoints later.

### API

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/status` | GET | Model load status and load time |
| `/api/chat` | POST | SSE streaming chat completion |
| `/api/agent/chat` | POST | Bounded local agent loop with safe tools (SSE) |
| `/api/stop` | POST | Stop current generation |
| `/api/reset` | POST | Clear chat KV cache |
| `/api/ping` | POST | Client heartbeat |
| `/api/shutdown` | POST | Stop server and free model memory |

## Engine Design

The main runtime is in `src/jast/model_lfm3.py` and `src/jast/ops/quant_matvec.py`:

- **Architecture**: LFM3 with gated short-conv layers, sliding-window attention, full-attention layers with partial RoPE, RM/Sandwich norms, and sigmoid attention gates.
- **Metadata compatibility**: model configuration is derived from GGUF metadata with validation of layer types, per-layer KV heads, key/value dimensions, partial-RoPE factors, tensor shapes, and tokenizer/model vocabulary alignment. Sampling is restricted to real tokenizer IDs when the embedding matrix is padded.
- **Fast loading & memory**:
  - `gguf_fast.py` parses GGUF header/metadata/tensor headers without eagerly materialising tokenizer token/merge string arrays (~9 s → ~0.1 s per scan)
  - The model and tokenizer share one metadata scan; tokenizer loading no longer re-reads the GGUF
  - Numba parallel Q4_K/Q6_K unpack kernels replace per-tensor NumPy bit-unpacking
  - Raw memmap tensor views are released after unpacking (RSS ~3.7 GB → ~2.3 GB in the development run)
- **Quantization**: GGUF `Q4_K` and `Q6_K` tensors are unpacked once into compact 8-bit codes with block scales; kernels read codes and scales directly.
- **Decode optimizations**:
  - 8-row blocked Q4_K matvec kernel and paired-group 8-row Q6_K matvec kernel
  - 4-row fused FFN `silu(gate) * up` kernel
  - Compiled Numba RMSNorm kernel shared by all norm sites
  - Grouped attention without `repeat` copies and preallocated KV buffers
  - Fast top-k/top-p sampling
  - JIT kernel warmup during model load so first response avoids compile delay (compiled kernels are cached)
- **Prefill optimizations**:
  - Tiled contiguous-output Q4_K/Q6_K prefill matmul kernels (`T < 80`) that keep a row block hot while iterating over all token groups, avoiding repeated weight streams and strided writes
  - Parallel dequantization followed by BLAS GEMM for larger batches
  - Full-prefix logits match incremental cached decoding to within ~7e-5 max absolute difference
- **Streaming optimizations**:
  - Incremental UTF-8-safe token decoding (no O(n²) full-response decode per token)
  - `TCP_NODELAY` on the local HTTP stream and animation-frame-throttled markdown rendering in the UI
- **Fallback**: if Numba is unavailable, NumPy implementations are used.

Benchmark on the development laptop (Intel i5-1035G7, 16 GB RAM, cached JIT): model ready in ~2.5 s (was ~27 s), short-prompt prefill ~0.8–0.9 s for 25 tokens, and decode ~0.085–0.09 s/token (~11–12 tok/s); T=21 prefill ~0.75 s, T=32 ~1.10 s, T=40 ~1.43 s. Results vary with CPU load and thermal state. Native compiled AVX2 kernels remain future work; the current optimized path uses Numba's LLVM JIT plus contiguous blocked/tiled loops.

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
│   ├── gguf_fast.py         # Low-allocation GGUF metadata/tensor reader
│   ├── gguf_tokenizer.py    # LFM3 tokenizer + chat template handling
│   ├── model_lfm3.py        # LFM3 direct-quantized model
│   ├── ops/                 # Quantized kernels and optimized ops
│   ├── api/                 # Prototype HTTP API
│   ├── core/                # Prototype CLI engine
│   └── ...                  # Base interfaces and utilities
├── tests/                   # Unit tests
├── web/                     # C299 Chat UI, PWA manifest and service worker
├── launch_chat.pyw          # Desktop launcher
└── requirements.txt
```

## Tests

```bash
pytest -q
python scripts/smoke_chat_api.py 8765
```

The API smoke test expects a running C299 Chat server on the given port (default `8790` when no port is passed). The test suite includes metadata/sampling compatibility tests, fast GGUF reader tests, Numba unpack parity tests, incremental decoder tests, and kernel parity checks for Q4_K/Q6_K across decode, prefill, tail-row, and dequantization-threshold cases.

## Status

Implemented: LFM3 GGUF loading via fast reader, Q4_K/Q6_K direct kernel path with parallel unpack, optimized decode/prefill kernels, incremental streaming local chat, C299 Chat UI with PWA/mobile support, desktop launcher, Numba acceleration, and the deterministic local agent runtime integrated into both the API and chat UI (router, safe tools, inline tool trace, opt-in workspace writes, evaluation harness).

Planned: native C++/AVX2/NEON kernels, speculative decoding, and broader GGUF architecture support.

## License

See [LICENSE](LICENSE).
