"""Production-ready HTTP API server for Jast Engine.

OpenAI-compatible API with:
- Fast response times
- Streaming support
- Error handling
- Metrics collection
"""

from __future__ import annotations

import time
import json
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, AsyncIterator
from contextlib import asynccontextmanager

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import StreamingResponse, JSONResponse
    from pydantic import BaseModel
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

from ..core.engine import JastEngine, EngineConfig, GenerationConfig
from ..logging import get_logger

logger = get_logger(__name__)


@dataclass
class ServerConfig:
    """Configuration for API server."""

    host: str = "0.0.0.0"
    port: int = 8080
    model_path: str = ""
    tokenizer_path: str = ""
    max_tokens: int = 128
    enable_metrics: bool = True


class GenerationRequest(BaseModel):
    """OpenAI-compatible generation request."""

    model: str
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    stream: bool = False


class GenerationResponse(BaseModel):
    """OpenAI-compatible generation response."""

    id: str
    object: str = "text.completion"
    created: int
    model: str
    choices: list[dict]
    usage: dict


class APIServer:
    """Production-ready API server."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.engine: Optional[JastEngine] = None
        self.metrics: Dict[str, Any] = {
            "total_requests": 0,
            "total_tokens": 0,
            "total_latency_ms": 0,
        }

        if not FASTAPI_AVAILABLE:
            raise ImportError(
                "FastAPI is required. Install with: pip install fastapi uvicorn"
            )

        self.app = FastAPI(
            title="Jast Engine API",
            version="0.1.0",
            description="High-performance CPU inference engine",
        )

        self._setup_routes()
        self._setup_lifecycle()

    def _setup_lifecycle(self) -> None:
        """Setup lifecycle events."""

        @self.app.on_event("startup")
        async def startup():
            """Initialize engine on startup."""
            logger.info("Starting Jast Engine API server...")

            engine_config = EngineConfig(
                model_path=self.config.model_path,
                tokenizer_path=self.config.tokenizer_path,
                max_seq_len=4096,
            )

            self.engine = JastEngine(engine_config)
            self.engine.load_model(self.config.model_path, self.config.tokenizer_path)

            logger.info("Jast Engine API server ready")

        @self.app.on_event("shutdown")
        async def shutdown():
            """Cleanup on shutdown."""
            if self.engine:
                self.engine.cleanup()
            logger.info("Jast Engine API server shutdown")

    def _setup_routes(self) -> None:
        """Setup API routes."""

        @self.app.get("/health")
        async def health():
            """Health check endpoint."""
            return {"status": "healthy", "model_loaded": self.engine is not None}

        @self.app.get("/v1/models")
        async def list_models():
            """List available models."""
            if not self.engine:
                return {"object": "list", "data": []}

            model_info = self.engine.get_model_info()
            return {
                "object": "list",
                "data": [
                    {
                        "id": self.config.model_path,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "jast",
                        "permission": [],
                        "root": self.config.model_path,
                        "parent": None,
                    }
                ],
            }

        @self.app.post("/v1/completions")
        async def completions(request: GenerationRequest):
            """Generate completion (OpenAI-compatible)."""
            if not self.engine:
                raise HTTPException(status_code=503, detail="Model not loaded")

            start_time = time.time()

            try:
                gen_config = GenerationConfig(
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_k=request.top_k,
                    top_p=request.top_p,
                    stream=request.stream,
                )

                if request.stream:
                    return StreamingResponse(
                        self._stream_response(request, gen_config),
                        media_type="text/event-stream",
                    )
                else:
                    result = self.engine.generate(request.prompt, gen_config)

                    self.metrics["total_requests"] += 1
                    self.metrics["total_tokens"] += result.tokens_generated
                    self.metrics["total_latency_ms"] += result.total_ms

                    return GenerationResponse(
                        id=f"cmpl-{int(time.time() * 1000)}",
                        created=int(time.time()),
                        model=request.model,
                        choices=[
                            {
                                "index": 0,
                                "text": result.text,
                                "finish_reason": "stop",
                            }
                        ],
                        usage={
                            "prompt_tokens": result.prompt_tokens,
                            "completion_tokens": result.tokens_generated,
                            "total_tokens": result.prompt_tokens + result.tokens_generated,
                        },
                    )

            except Exception as e:
                logger.error(f"Generation error: {e}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/metrics")
        async def metrics():
            """Get server metrics."""
            if not self.config.enable_metrics:
                raise HTTPException(status_code=404, detail="Metrics disabled")

            avg_latency = (
                self.metrics["total_latency_ms"] / self.metrics["total_requests"]
                if self.metrics["total_requests"] > 0
                else 0
            )

            return {
                "total_requests": self.metrics["total_requests"],
                "total_tokens": self.metrics["total_tokens"],
                "average_latency_ms": avg_latency,
                "tokens_per_second": (
                    self.metrics["total_tokens"] / (self.metrics["total_latency_ms"] / 1000)
                    if self.metrics["total_latency_ms"] > 0
                    else 0
                ),
            }

    async def _stream_response(
        self,
        request: GenerationRequest,
        config: GenerationConfig,
    ) -> AsyncIterator[str]:
        """Stream generation response.

        Args:
            request: Generation request
            config: Generation configuration

        Yields:
            SSE-formatted chunks
        """
        if not self.engine:
            raise HTTPException(status_code=503, detail="Model not loaded")

        chunk_id = 0
        created = int(time.time())

        for chunk in self.engine.generate_stream(request.prompt, config):
            chunk_data = {
                "id": f"cmpl-{created}-{chunk_id}",
                "object": "text.completion.chunk",
                "created": created,
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"text": chunk},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(chunk_data)}\n\n"
            chunk_id += 1

        # Final chunk
        final_chunk = {
            "id": f"cmpl-{created}-{chunk_id}",
            "object": "text.completion.chunk",
            "created": created,
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        }
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    def run(self) -> None:
        """Run the server."""
        import uvicorn

        uvicorn.run(
            self.app,
            host=self.config.host,
            port=self.config.port,
            log_level="info",
        )
