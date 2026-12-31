"""Local streaming chat server for C299 Chat (LFM3 1.7B)."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
ASSETS_DIR = ROOT / "assets"
DEFAULT_MODEL = ROOT / "models" / "LFM3-1.7B-Q4_K_M.gguf"
MAX_BODY_BYTES = 2 * 1024 * 1024
CONTEXT_TOKEN_LIMIT = 1536


def parse_chat_options(data: Dict[str, Any], agent_mode: bool = False) -> Dict[str, Any]:
    options: Dict[str, Any] = {
        key: data[key]
        for key in ("max_tokens", "temperature", "top_k", "top_p")
        if data.get(key) is not None
    }
    if agent_mode or data.get("agent"):
        options["agent"] = True
        if data.get("allow_write") is not None:
            options["allow_write"] = bool(data.get("allow_write"))
        if data.get("max_steps") is not None:
            options["max_steps"] = int(data.get("max_steps"))
        fmt = str(data.get("tool_format") or "xml").strip().lower()
        options["tool_format"] = fmt if fmt in ("xml", "json") else "xml"
    return options


def _trim_messages(messages: List[Dict[str, str]], tokenizer: GGUFTokenizer, thinking: bool) -> Tuple[List[Dict[str, str]], List[int]]:
    def encode(msgs: List[Dict[str, str]]) -> List[int]:
        text = tokenizer.apply_chat_template(msgs, enable_thinking=thinking)
        return tokenizer.encode(text, add_bos=False)

    ids = encode(messages)
    if len(ids) <= CONTEXT_TOKEN_LIMIT or len(messages) <= 1:
        return messages, ids
    trimmed = list(messages)
    while len(trimmed) > 1 and len(ids) > CONTEXT_TOKEN_LIMIT:
        drop = 1
        if trimmed[0].get("role") == "system" and len(trimmed) > 2:
            drop = 2
        trimmed = trimmed[drop:]
        ids = encode(trimmed)
    return trimmed, ids


class ChatService:
    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self.model: Optional[Any] = None
        self.tokenizer: Optional[Any] = None
        self.ready = False
        self.error: Optional[str] = None
        self.load_seconds: Optional[float] = None
        self.load_started = time.time()
        self._load_done_at: Optional[float] = None
        self.gen_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.cache: Optional[Any] = None
        self.cache_ids: List[int] = []
        self.last_seen = time.monotonic()
        self._loader: Optional[threading.Thread] = None
        self.stage = "starting"
        self.load_timings: Dict[str, float] = {}
        self.agent: Optional[Any] = None

    def touch(self) -> None:
        self.last_seen = time.monotonic()

    def start_loading(self) -> None:
        self._loader = threading.Thread(target=self._load, name="c299-model-loader", daemon=True)
        self._loader.start()

    def _load(self) -> None:
        try:
            from .gguf_tokenizer import GGUFTokenizer
            from .model_lfm3 import LFM3Model

            logger.info("Loading LFM3 model from %s", self.model_path)
            self.stage = "loading weights"
            model = LFM3Model()
            model.load(str(self.model_path))
            self.stage = "preparing tokenizer"
            t_tok = time.perf_counter()
            tokenizer = GGUFTokenizer(self.model_path, metadata=model.metadata)
            tokenizer_seconds = time.perf_counter() - t_tok
            if tokenizer.vocab_size > model.config.vocab_size:
                raise ValueError(
                    f"Tokenizer vocab {tokenizer.vocab_size} exceeds model vocab "
                    f"{model.config.vocab_size}"
                )
            if tokenizer.vocab_size < model.config.vocab_size:
                logger.info(
                    "Model vocab has %d padding entries beyond tokenizer vocab %d; "
                    "sampling will be restricted to tokenizer ids",
                    model.config.vocab_size, tokenizer.vocab_size,
                )
            self.stage = "warming up kernels"
            t_warm = time.perf_counter()
            model.warmup()
            warmup_seconds = time.perf_counter() - t_warm
            self.load_timings = dict(getattr(model, "load_timings", {}))
            self.load_timings["tokenizer"] = tokenizer_seconds
            self.load_timings["warmup"] = warmup_seconds
            from .agent import AgentOrchestrator

            self.model = model
            self.tokenizer = tokenizer
            workspace = Path(os.environ.get("C299_WORKSPACE", str(ROOT / "data" / "workspace")))
            self.agent = AgentOrchestrator(model, tokenizer, workspace_root=workspace)
            self.load_seconds = time.time() - self.load_started
            self.ready = True
            self._load_done_at = time.time()
            self.stage = "ready"
            logger.info(
                "LFM3 chat model ready in %.1fs (vocab=%d, reader=%.2fs weights=%.2fs warmup=%.2fs)",
                self.load_seconds, tokenizer.vocab_size,
                self.load_timings.get("reader", 0.0),
                self.load_timings.get("weights", 0.0),
                self.load_timings.get("warmup", 0.0),
            )
        except Exception as exc:
            self.stage = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            logger.error("Model load failed: %s\n%s", self.error, traceback.format_exc())

    def status(self) -> Dict[str, Any]:
        elapsed = time.time() - self.load_started
        if self._load_done_at is not None:
            elapsed = self.load_seconds or elapsed
        return {
            "app": "c299-chat",
            "ready": self.ready,
            "error": self.error,
            "elapsed": round(elapsed, 1),
            "stage": self.stage,
            "model": self.model_path.name,
            "load_seconds": round(self.load_seconds, 2) if self.load_seconds else None,
            "load_timings": {k: round(v, 3) for k, v in self.load_timings.items()} if self.ready else None,
            "agent": self.agent is not None,
        }

    def reset(self) -> None:
        with self.gen_lock:
            self.cache = None
            self.cache_ids = []
            if self.agent is not None:
                self.agent.reset()

    def request_stop(self) -> None:
        self.stop_event.set()

    def _clean_messages(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        clean: List[Dict[str, str]] = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            if role not in ("system", "user", "assistant"):
                continue
            if not content.strip():
                continue
            clean.append({"role": role, "content": content})
        if not clean or clean[-1]["role"] != "user":
            raise ValueError("messages must end with a user message")
        return clean

    def _build_prompt(self, messages: List[Dict[str, str]]) -> List[int]:
        assert self.tokenizer is not None
        clean = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            if role not in ("system", "user", "assistant"):
                continue
            if not content.strip():
                continue
            clean.append({"role": role, "content": content})
        if not clean or clean[-1]["role"] != "user":
            raise ValueError("messages must end with a user message")
        ids = self.tokenizer.encode(self.tokenizer.apply_chat_template(clean, enable_thinking=False), add_bos=False)
        if len(ids) > CONTEXT_TOKEN_LIMIT:
            _, ids = _trim_messages(clean, self.tokenizer, False)
        return ids

    def chat(
        self,
        messages: List[Dict[str, str]],
        options: Dict[str, Any],
        emit: Callable[[Dict[str, Any]], bool],
    ) -> None:
        if not self.ready or self.model is None or self.tokenizer is None:
            raise RuntimeError(self.error or "model is still loading")

        from .model_lfm3 import LFM3Cache

        max_tokens = max(1, min(int(options.get("max_tokens", 512)), 2048))
        temperature = max(0.0, min(float(options.get("temperature", 0.65)), 2.0))
        top_k = max(0, min(int(options.get("top_k", 40)), 256))
        top_p = max(0.01, min(float(options.get("top_p", 0.92)), 1.0))

        with self.gen_lock:
            self.stop_event.clear()
            if options.get("agent"):
                if self.agent is None:
                    raise RuntimeError("agent runtime is not ready")
                clean = self._clean_messages(messages)
                t_route = time.perf_counter()
                decision = self.agent.router.route(clean, options)
                emit({"route": decision.as_dict()})
                logger.info(
                    "agent route: mode=%s intent=%s tools=%s confidence=%.2f",
                    decision.mode, decision.intent, list(decision.tools), decision.confidence,
                )
                if decision.mode == "agent":
                    self.agent.run(clean, decision, options, emit, self.stop_event, t_route)
                    return
                messages = clean
            t0 = time.perf_counter()
            prompt_ids = self._build_prompt(messages)
            model = self.model
            tok = self.tokenizer

            cache = self.cache
            prefix_ids = self.cache_ids
            reuse = (
                cache is not None
                and bool(prefix_ids)
                and len(prompt_ids) > len(prefix_ids)
                and prompt_ids[: len(prefix_ids)] == prefix_ids
            )
            if reuse:
                new_ids = prompt_ids[len(prefix_ids) :]
                logger.info("chat: cache reuse %d/%d tokens, prefill %d", len(prefix_ids), len(prompt_ids), len(new_ids))
            else:
                cache = LFM3Cache()
                new_ids = prompt_ids
                self.cache = None
                self.cache_ids = []
                logger.info("chat: full prefill %d tokens", len(new_ids))

            try:
                logits = model.forward(new_ids, cache=cache, last_token_only=True)
            except Exception:
                logger.error("prefill failed, retrying from scratch\n%s", traceback.format_exc())
                cache = LFM3Cache()
                new_ids = prompt_ids
                logits = model.forward(new_ids, cache=cache, last_token_only=True)

            self.cache = cache
            cache_ids = list(prompt_ids)
            self.cache_ids = cache_ids
            prefill_s = time.perf_counter() - t0

            gen_ids: List[int] = []
            stopped = False
            full_text = ""
            decoder = tok.new_incremental_decoder()
            stop_ids = set(tok.hidden_ids)
            stop_ids.add(tok.eos_id)
            try:
                for step in range(max_tokens):
                    if self.stop_event.is_set():
                        stopped = True
                        break
                    next_id = int(
                        model.sample(
                            logits[0],
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            valid_vocab_size=tok.vocab_size,
                        )
                    )
                    if next_id in stop_ids:
                        break
                    gen_ids.append(next_id)
                    delta = decoder.add(next_id)
                    if delta:
                        full_text = decoder.text
                        if not emit({"text": full_text}):
                            stopped = True
                            break
                    if step + 1 >= max_tokens:
                        break
                    logits = model.forward([next_id], cache=cache, last_token_only=True)
                    cache_ids.append(next_id)
                tail = decoder.finish()
                if tail and not stopped:
                    full_text = decoder.text
                    emit({"text": full_text})
            except Exception as exc:
                logger.error("generation failed: %s\n%s", exc, traceback.format_exc())
                self.cache = None
                self.cache_ids = []
                emit({"error": f"خطای تولید پاسخ: {type(exc).__name__}: {exc}"})
                return

            elapsed = time.perf_counter() - t0
            tokens_per_s = len(gen_ids) / max(elapsed, 1e-6)
            logger.info(
                "chat: %d tokens in %.2fs (%.2f tok/s), prefill %.2fs, stopped=%s",
                len(gen_ids),
                elapsed,
                tokens_per_s,
                prefill_s,
                stopped,
            )
            emit(
                {
                    "done": True,
                    "tokens": len(gen_ids),
                    "seconds": round(elapsed, 3),
                    "prefill_seconds": round(prefill_s, 3),
                    "tok_s": round(tokens_per_s, 2),
                    "stopped": stopped,
                }
            )


class ChatHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "C299Chat/1.0"
    disable_nagle_algorithm = True
    service: ChatService

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug("%s - %s", self.address_string(), fmt % args)

    def _send_bytes(self, status: int, body: bytes, content_type: str, cache: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=86400" if cache else "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError("invalid request body size")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON object expected")
        return data

    def do_GET(self) -> None:
        self.service.touch()
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                body = (WEB_DIR / "index.html").read_bytes()
            except OSError:
                self._send_json(500, {"error": "web/index.html not found"})
                return
            self._send_bytes(200, body, "text/html; charset=utf-8")
            return
        if path in ("/icon.png", "/favicon.ico", "/icon.ico", "/apple-touch-icon.png"):
            icon = ASSETS_DIR / "icon.png"
            try:
                body = icon.read_bytes()
            except OSError:
                self._send_json(404, {"error": "icon not found"})
                return
            self._send_bytes(200, body, "image/png", cache=True)
            return
        if path == "/icon-192.png":
            icon = ASSETS_DIR / "icon-192.png"
            try:
                body = icon.read_bytes()
            except OSError:
                self._send_json(404, {"error": "icon not found"})
                return
            self._send_bytes(200, body, "image/png", cache=True)
            return
        if path == "/manifest.webmanifest":
            try:
                body = (WEB_DIR / "manifest.webmanifest").read_bytes()
            except OSError:
                self._send_json(404, {"error": "manifest not found"})
                return
            self._send_bytes(200, body, "application/manifest+json; charset=utf-8", cache=True)
            return
        if path == "/sw.js":
            try:
                body = (WEB_DIR / "sw.js").read_bytes()
            except OSError:
                self._send_json(404, {"error": "service worker not found"})
                return
            self._send_bytes(200, body, "application/javascript; charset=utf-8")
            return
        if path == "/api/status":
            self._send_json(200, self.service.status())
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        self.service.touch()
        path = self.path.split("?", 1)[0]
        if path == "/api/chat":
            self._handle_chat()
        elif path == "/api/agent/chat":
            self._handle_chat(agent_mode=True)
        elif path == "/api/stop":
            self.service.request_stop()
            self._send_json(200, {"ok": True})
        elif path == "/api/reset":
            self.service.reset()
            self._send_json(200, {"ok": True})
        elif path == "/api/ping":
            self._send_json(200, {"ok": True})
        elif path == "/api/shutdown":
            logger.info("shutdown requested")
            self._send_json(200, {"ok": True})
            threading.Timer(0.35, self._terminate, args=(self.server,)).start()
        else:
            self._send_json(404, {"error": "not found"})

    def _handle_chat(self, agent_mode: bool = False) -> None:
        try:
            data = self._read_json()
            messages = data.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a non-empty list")
            if not self.service.ready:
                self._send_json(503, {"error": self.service.error or "مدل هنوز آماده نیست."})
                return
        except Exception as exc:
            self._send_json(400, {"error": f"درخواست نامعتبر: {exc}"})
            return

        try:
            options = parse_chat_options(data, agent_mode=agent_mode)
        except (TypeError, ValueError) as exc:
            self._send_json(400, {"error": f"گزینه‌های نامعتبر: {exc}"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def emit(payload: Dict[str, Any]) -> bool:
            try:
                line = "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                self.service.request_stop()
                return False

        try:
            self.service.chat(messages, options, emit)
        except Exception as exc:
            logger.error("chat endpoint error: %s\n%s", exc, traceback.format_exc())
            emit({"error": f"{type(exc).__name__}: {exc}"})

    @staticmethod
    def _terminate(server: ThreadingHTTPServer) -> None:
        try:
            server.shutdown()
        except Exception:
            pass
        try:
            server.server_close()
        except Exception:
            pass
        time.sleep(0.05)
        os._exit(0)


def create_server(
    port: int = 8765,
    model_path: Optional[Path] = None,
    host: Optional[str] = None,
) -> Tuple[ThreadingHTTPServer, ChatService]:
    model = Path(model_path) if model_path else Path(os.environ.get("C299_MODEL", DEFAULT_MODEL))
    bind_host = host or os.environ.get("C299_HOST", "127.0.0.1")
    service = ChatService(model)
    handler = type("C299ChatHandler", (ChatHandler,), {"service": service})
    httpd = ThreadingHTTPServer((bind_host, port), handler)
    httpd.daemon_threads = True
    return httpd, service


def _idle_watchdog(service: ChatService, timeout_s: float) -> None:
    last_tick = time.monotonic()
    while True:
        time.sleep(5.0)
        now = time.monotonic()
        if now - last_tick > 30.0:
            service.touch()
            last_tick = now
            continue
        last_tick = now
        if now - service.last_seen > timeout_s:
            logger.info("no client heartbeat for %.0fs; shutting down", timeout_s)
            os._exit(0)


def run_server(
    port: int = 8765,
    model_path: Optional[Path] = None,
    idle_timeout: float = 120.0,
    host: Optional[str] = None,
) -> None:
    httpd, service = create_server(port, model_path, host)
    bind_host = host or os.environ.get("C299_HOST", "127.0.0.1")
    service.ready = False
    service.start_loading()
    threading.Thread(target=_idle_watchdog, args=(service, idle_timeout), name="c299-idle", daemon=True).start()
    logger.info("C299 Chat server listening on http://%s:%d", bind_host, port)
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            httpd.server_close()
        except Exception:
            pass
