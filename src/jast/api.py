"""HTTP API for Jast using Python stdlib."""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from .engine import GenerationConfig, InferenceEngine
from .logging import get_logger

logger = get_logger(__name__)


class JastAPIHandler(BaseHTTPRequestHandler):
    """HTTP request handler for Jast API."""

    engine: InferenceEngine

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default logging."""
        pass

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        """Send JSON response."""
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict[str, Any]:
        """Read and parse JSON request body."""
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        body = self.rfile.read(length)
        try:
            return json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            return {}

    def do_GET(self) -> None:
        """Handle GET requests."""
        logger.debug(f"GET {self.path}")
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._send_json(200, {"models": [{"id": "jast-mock", "object": "model"}]})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        """Handle POST requests."""
        logger.debug(f"POST {self.path}")
        if self.path == "/v1/completions":
            self._handle_completions()
        else:
            self._send_json(404, {"error": "not found"})

    def _handle_completions(self) -> None:
        """Handle completion requests."""
        data = self._read_body()
        prompt = data.get("prompt", "")
        if not prompt:
            self._send_json(400, {"error": "prompt is required"})
            return

        config = GenerationConfig(
            max_tokens=data.get("max_tokens", 128),
            temperature=data.get("temperature", 0.7),
            top_k=data.get("top_k", 40),
            stream=data.get("stream", False),
        )

        start = time.perf_counter()
        result = self.engine.generate(prompt, config)
        total_ms = (time.perf_counter() - start) * 1000

        response = {
            "id": f"cmpl-{int(time.time())}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": "jast-mock",
            "choices": [
                {
                    "text": result.text,
                    "index": 0,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt.split()),
                "completion_tokens": result.tokens_generated,
                "total_tokens": len(prompt.split()) + result.tokens_generated,
            },
            "jast_metrics": {
                "ttft_ms": result.ttft_ms,
                "total_ms": total_ms,
                "tokens_per_second": result.tokens_per_second,
            },
        }
        self._send_json(200, response)


def create_server(engine: InferenceEngine, host: str = "127.0.0.1", port: int = 8080) -> HTTPServer:
    """Create and return HTTP server."""
    handler = type("Handler", (JastAPIHandler,), {"engine": engine})
    server = HTTPServer((host, port), handler)
    return server
