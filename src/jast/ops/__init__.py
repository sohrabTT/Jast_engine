"""Optimized operations for Jast Engine.

This module provides high-performance implementations of key operations:
- Attention (vectorized, blocked)
- Direct Q4_K/Q6_K matvec (NumPy + optional Numba JIT)
- Dequantization helpers
"""

from .attention import VectorizedAttention, BlockedAttention, get_optimized_attention
from .dequantization import (
    VectorizedDequantization,
    NumbaDequantization,
    get_optimized_dequantization,
)
from .quant_matvec import QuantQ4K, QuantQ6K, quant_from_gguf

__all__ = [
    'VectorizedAttention',
    'BlockedAttention',
    'get_optimized_attention',
    'VectorizedDequantization',
    'NumbaDequantization',
    'get_optimized_dequantization',
    'QuantQ4K',
    'QuantQ6K',
    'quant_from_gguf',
]
