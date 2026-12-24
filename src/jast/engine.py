"""Inference engine for Jast."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

from .backend import CPUBackend
from .cache import KVCache
from .logging import get_logger
from .model import MockModel, Model
from .tokenizer import WhitespaceTokenizer, Tokenizer

logger = get_logger(__name__)


@dataclass
class GenerationConfig:
    """Configuration for text generation."""

    max_tokens: int = 128
    temperature: float = 0.7
    top_k: int = 40
    stop_sequences: list[str] = field(default_factory=list)
    stream: bool = False


@dataclass
class GenerationResult:
    """Result of a generation request."""

    text: str
    tokens_generated: int
    ttft_ms: float
    total_ms: float
    tokens_per_second: float


class InferenceEngine:
    """Main inference engine orchestrator."""

    def __init__(
        self,
        model: Model | None = None,
        tokenizer: Tokenizer | None = None,
        backend: CPUBackend | None = None,
    ) -> None:
        self.model = model or MockModel()
        self.tokenizer = tokenizer or WhitespaceTokenizer()
        self.backend = backend or CPUBackend()
        self._loaded = False

    def load_model(self, path: str) -> None:
        """Load model weights."""
        logger.info(f"Loading model from {path}")
        self.model.load(path)
        self._loaded = True
        logger.info("Model loaded successfully")

    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        """Generate text synchronously."""
        config = config or GenerationConfig()
        logger.debug(f"Generating with prompt: {prompt[:50]}...")
        start_time = time.perf_counter()

        # Tokenize prompt
        input_ids = self.tokenizer.encode(prompt)
        if not input_ids:
            input_ids = [0]  # Ensure at least one token

        # Prefill: run forward on prompt
        kv_cache = KVCache()
        logits = self.model.forward(input_ids, kv_cache)

        # Sample first token
        first_logits = logits[-1]
        next_token = self.model.sample(
            first_logits,
            temperature=config.temperature,
            top_k=config.top_k,
        )

        ttft = time.perf_counter() - start_time

        # Decode loop
        generated_ids: list[int] = []
        current_ids = input_ids + [next_token]
        generated_ids.append(next_token)

        for _ in range(config.max_tokens - 1):
            # For mock model, run forward on full sequence
            # Real implementation will use KV cache for incremental decoding
            logits = self.model.forward(current_ids, kv_cache)
            next_logits = logits[-1]
            next_token = self.model.sample(
                next_logits,
                temperature=config.temperature,
                top_k=config.top_k,
            )
            generated_ids.append(next_token)
            current_ids.append(next_token)

            # Check stop sequences (simplified for mock)
            decoded = self.tokenizer.decode(generated_ids)
            if any(seq in decoded for seq in config.stop_sequences):
                break

        total_time = time.perf_counter() - start_time
        text = self.tokenizer.decode(generated_ids)
        tokens_generated = len(generated_ids)
        tokens_per_second = tokens_generated / total_time if total_time > 0 else 0.0

        logger.info(f"Generated {tokens_generated} tokens in {total_time:.3f}s ({tokens_per_second:.2f} tokens/s)")

        return GenerationResult(
            text=text,
            tokens_generated=tokens_generated,
            ttft_ms=ttft * 1000,
            total_ms=total_time * 1000,
            tokens_per_second=tokens_per_second,
        )

    def generate_stream(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> Iterator[str]:
        """Generate text with streaming."""
        config = config or GenerationConfig()
        config.stream = True

        input_ids = self.tokenizer.encode(prompt)
        if not input_ids:
            input_ids = [0]

        kv_cache = KVCache()
        logits = self.model.forward(input_ids, kv_cache)
        next_token = self.model.sample(
            logits[-1],
            temperature=config.temperature,
            top_k=config.top_k,
        )

        generated_ids: list[int] = [next_token]
        current_ids = input_ids + [next_token]
        yield self.tokenizer.decode([next_token])

        for _ in range(config.max_tokens - 1):
            logits = self.model.forward(current_ids, kv_cache)
            next_token = self.model.sample(
                logits[-1],
                temperature=config.temperature,
                top_k=config.top_k,
            )
            generated_ids.append(next_token)
            current_ids.append(next_token)

            decoded_chunk = self.tokenizer.decode([next_token])
            yield decoded_chunk

            decoded = self.tokenizer.decode(generated_ids)
            if any(seq in decoded for seq in config.stop_sequences):
                break
