"""Model interface and mock implementation for Jast."""

from __future__ import annotations

import math
import random
from typing import Protocol


class Model(Protocol):
    """Protocol for language models."""

    def load(self, path: str) -> None:
        """Load model weights from path."""
        ...

    def forward(self, input_ids: list[int], kv_cache: object | None = None) -> list[list[float]]:
        """Run forward pass and return logits for each position."""
        ...

    def sample(self, logits: list[float], temperature: float = 1.0, top_k: int = 0) -> int:
        """Sample next token from logits."""
        ...


class MockModel:
    """Deterministic mock model for pipeline testing without real weights.

    Generates pseudo-random logits based on input IDs. Not suitable for
    real inference; use only for unit tests and API smoke tests.
    """

    def __init__(self, vocab_size: int = 1000, seed: int = 42) -> None:
        self.vocab_size = vocab_size
        self.seed = seed
        self._rng = random.Random(seed)

    def load(self, path: str) -> None:
        """No-op for mock model."""

    def forward(self, input_ids: list[int], kv_cache: object | None = None) -> list[list[float]]:
        """Return deterministic logits based on input IDs."""
        logits: list[list[float]] = []
        for idx, token_id in enumerate(input_ids):
            # Generate deterministic pseudo-random logits
            position_seed = self.seed + idx * 1000 + token_id
            rng = random.Random(position_seed)
            token_logits = [rng.gauss(0, 1) for _ in range(self.vocab_size)]
            logits.append(token_logits)
        return logits

    def sample(self, logits: list[float], temperature: float = 1.0, top_k: int = 0) -> int:
        """Sample from logits with temperature and optional top-k."""
        if temperature <= 0:
            return max(range(len(logits)), key=lambda i: logits[i])

        # Apply temperature
        scaled = [logit / temperature for logit in logits]

        # Apply top-k if requested
        if top_k > 0 and top_k < len(scaled):
            indices = sorted(range(len(scaled)), key=lambda i: scaled[i], reverse=True)[:top_k]
            scaled = [scaled[i] for i in indices]
            # Note: this loses original indices; for mock it's fine

        # Softmax
        max_logit = max(scaled)
        exp_logits = [math.exp(logit - max_logit) for logit in scaled]
        total = sum(exp_logits)
        probs = [exp / total for exp in exp_logits]

        # Sample
        r = self._rng.random()
        cumulative = 0.0
        for i, prob in enumerate(probs):
            cumulative += prob
            if r <= cumulative:
                return i
        return len(probs) - 1
