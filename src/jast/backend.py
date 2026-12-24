"""Backend abstractions for Jast."""

from __future__ import annotations

from typing import Protocol


class Backend(Protocol):
    """Protocol for compute backends."""

    def matmul(self, a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        """Matrix multiplication."""
        ...

    def add(self, a: list[float], b: list[float]) -> list[float]:
        """Element-wise addition."""
        ...

    def softmax(self, logits: list[float]) -> list[float]:
        """Softmax over logits."""
        ...


class CPUBackend:
    """Placeholder CPU backend using pure Python.

    Real implementation will use NumPy, C++ extensions, or SIMD.
    """

    def matmul(self, a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        """Naive matrix multiplication."""
        if not a or not b:
            return []
        rows = len(a)
        cols = len(b[0]) if b else 0
        inner = len(b)
        result = [[0.0] * cols for _ in range(rows)]
        for i in range(rows):
            for j in range(cols):
                sum_val = 0.0
                for k in range(inner):
                    sum_val += a[i][k] * b[k][j]
                result[i][j] = sum_val
        return result

    def add(self, a: list[float], b: list[float]) -> list[float]:
        """Element-wise addition."""
        return [x + y for x, y in zip(a, b)]

    def softmax(self, logits: list[float]) -> list[float]:
        """Softmax over logits."""
        import math

        max_logit = max(logits)
        exp_logits = [math.exp(logit - max_logit) for logit in logits]
        total = sum(exp_logits)
        return [exp / total for exp in exp_logits]
