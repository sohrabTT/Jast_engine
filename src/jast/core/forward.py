"""Real forward pass implementation for Jast Engine.

This module implements the actual transformer forward pass:
- Embedding lookup
- Transformer layers with QKV projections
- Attention computation with real weights
- MLP layers
- Residual connections and layer norm
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass

from .model import GGUFModel
from .ops import OptimizedOps
from ..logging import get_logger

logger = get_logger(__name__)


@dataclass
class KVCache:
    """KV cache for incremental decoding."""

    keys: List[np.ndarray]
    values: List[np.ndarray]
    seq_len: int

    def __init__(self, n_layers: int, max_seq_len: int, n_heads: int, head_dim: int):
        self.keys = [np.zeros((max_seq_len, n_heads, head_dim), dtype=np.float16) for _ in range(n_layers)]
        self.values = [np.zeros((max_seq_len, n_heads, head_dim), dtype=np.float16) for _ in range(n_layers)]
        self.seq_len = 0

    def append(self, layer_idx: int, k: np.ndarray, v: np.ndarray) -> None:
        """Append key and value for a layer."""
        if self.seq_len >= self.keys[0].shape[0]:
            raise ValueError("KV cache full")
        self.keys[layer_idx][self.seq_len] = k
        self.values[layer_idx][self.seq_len] = v

    def get(self, layer_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get all keys and values for a layer."""
        return self.keys[layer_idx][:self.seq_len], self.values[layer_idx][:self.seq_len]

    def increment(self) -> None:
        """Increment sequence length."""
        self.seq_len += 1


class TransformerLayer:
    """Single transformer layer with QKV projections and MLP."""

    def __init__(
        self,
        layer_idx: int,
        model: GGUFModel,
        ops: OptimizedOps,
    ):
        self.layer_idx = layer_idx
        self.model = model
        self.ops = ops

        # Get layer weights
        self._load_weights()

    def _load_weights(self) -> None:
        """Load weights for this layer."""
        # QKV projections
        self.w_q = self.model.get_tensor(f"layers.{self.layer_idx}.attention.wq.weight")
        self.w_k = self.model.get_tensor(f"layers.{self.layer_idx}.attention.wk.weight")
        self.w_v = self.model.get_tensor(f"layers.{self.layer_idx}.attention.wv.weight")
        self.w_o = self.model.get_tensor(f"layers.{self.layer_idx}.attention.wo.weight")

        # MLP
        self.w_gate = self.model.get_tensor(f"layers.{self.layer_idx}.feed_forward.w1.weight")
        self.w_up = self.model.get_tensor(f"layers.{self.layer_idx}.feed_forward.w2.weight")
        self.w_down = self.model.get_tensor(f"layers.{self.layer_idx}.feed_forward.w3.weight")

        # Layer norm
        self.norm1_weight = self.model.get_tensor(f"layers.{self.layer_idx}.attention_norm.weight")
        self.norm1_bias = self.model.get_tensor(f"layers.{self.layer_idx}.attention_norm.bias")
        self.norm2_weight = self.model.get_tensor(f"layers.{self.layer_idx}.ffn_norm.weight")
        self.norm2_bias = self.model.get_tensor(f"layers.{self.layer_idx}.ffn_norm.bias")

        logger.debug(f"Loaded weights for layer {self.layer_idx}")

    def forward(
        self,
        x: np.ndarray,
        kv_cache: Optional[KVCache],
        is_prefill: bool,
    ) -> np.ndarray:
        """Forward pass for this layer.

        Args:
            x: Input tensor (seq_len, n_embd)
            kv_cache: KV cache for incremental decoding
            is_prefill: Whether this is prefill stage

        Returns:
            Output tensor (seq_len, n_embd)
        """
        # Layer norm 1
        x_norm = self.ops.layer_norm(x, self.norm1_weight, self.norm1_bias)

        # QKV projections
        q = self.ops.matmul(x_norm, self.w_q.T)  # (seq_len, n_embd)
        k = self.ops.matmul(x_norm, self.w_k.T)
        v = self.ops.matmul(x_norm, self.w_v.T)

        # Reshape for multi-head attention
        seq_len, n_embd = x.shape
        n_heads = self.model.n_heads
        head_dim = self.model.head_dim

        q = q.reshape(seq_len, n_heads, head_dim)
        k = k.reshape(seq_len, n_heads, head_dim)
        v = v.reshape(seq_len, n_heads, head_dim)

        # Attention
        if is_prefill:
            # Full attention during prefill
            attn_output = self._attention_prefill(q, k, v)
            # Store in KV cache
            if kv_cache:
                for i in range(seq_len):
                    kv_cache.append(self.layer_idx, k[i], v[i])
                kv_cache.increment()
        else:
            # Incremental attention with KV cache
            attn_output = self._attention_decode(q, k, v, kv_cache)
            # Store in KV cache
            if kv_cache:
                kv_cache.append(self.layer_idx, k[0], v[0])
                kv_cache.increment()

        # Output projection
        attn_output = attn_output.reshape(seq_len, n_embd)
        attn_output = self.ops.matmul(attn_output, self.w_o.T)

        # Residual connection
        x = x + attn_output

        # Layer norm 2
        x_norm = self.ops.layer_norm(x, self.norm2_weight, self.norm2_bias)

        # MLP
        gate = self.ops.gelu(self.ops.matmul(x_norm, self.w_gate.T))
        up = self.ops.matmul(x_norm, self.w_up.T)
        mlp_output = self.ops.matmul(gate * up, self.w_down.T)

        # Residual connection
        x = x + mlp_output

        return x

    def _attention_prefill(
        self,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
    ) -> np.ndarray:
        """Full attention during prefill.

        Args:
            q: Query (seq_len, n_heads, head_dim)
            k: Key (seq_len, n_heads, head_dim)
            v: Value (seq_len, n_heads, head_dim)

        Returns:
            Output (seq_len, n_heads, head_dim)
        """
        scale = 1.0 / np.sqrt(self.model.head_dim)
        return self.ops.attention(q, k, v, scale)

    def _attention_decode(
        self,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        kv_cache: KVCache,
    ) -> np.ndarray:
        """Incremental attention with KV cache.

        Args:
            q: Query (1, n_heads, head_dim)
            k: Key (1, n_heads, head_dim)
            v: Value (1, n_heads, head_dim)
            kv_cache: KV cache

        Returns:
            Output (1, n_heads, head_dim)
        """
        # Get cached keys and values
        cached_k, cached_v = kv_cache.get(self.layer_idx)

        # Concatenate current with cached
        k_full = np.concatenate([cached_k, k], axis=0)
        v_full = np.concatenate([cached_v, v], axis=0)

        # Compute attention
        scale = 1.0 / np.sqrt(self.model.head_dim)
        return self.ops.attention(q, k_full, v_full, scale)


class ForwardPass:
    """Complete forward pass implementation."""

    def __init__(self, model: GGUFModel):
        self.model = model
        self.ops = OptimizedOps()
        self.layers = []

        # Initialize layers
        for i in range(model.n_layers):
            layer = TransformerLayer(i, model, self.ops)
            self.layers.append(layer)

        logger.info(f"Initialized {len(self.layers)} transformer layers")

    def prefill(
        self,
        input_ids: List[int],
        kv_cache: Optional[KVCache] = None,
    ) -> np.ndarray:
        """Prefill stage - process prompt tokens.

        Args:
            input_ids: Input token IDs
            kv_cache: Optional KV cache

        Returns:
            Logits for next token
        """
        logger.debug(f"Prefill with {len(input_ids)} tokens")

        # Embedding lookup
        hidden_states = self._embedding_lookup(input_ids)

        # Process through all layers
        for layer in self.layers:
            hidden_states = layer.forward(hidden_states, kv_cache, is_prefill=True)

        # Final layer norm
        ln_f_weight = self.model.get_tensor("output_norm.weight")
        ln_f_bias = self.model.get_tensor("output_norm.bias")
        hidden_states = self.ops.layer_norm(hidden_states, ln_f_weight, ln_f_bias)

        # Output projection
        w_output = self.model.get_tensor("output.weight")
        logits = self.ops.matmul(hidden_states, w_output.T)

        # Return last token's logits
        return logits[-1]

    def decode(
        self,
        input_ids: List[int],
        kv_cache: KVCache,
    ) -> np.ndarray:
        """Decode stage - process single token.

        Args:
            input_ids: Input token IDs (usually single token)
            kv_cache: KV cache

        Returns:
            Logits for next token
        """
        logger.debug(f"Decode with {len(input_ids)} tokens")

        # Embedding lookup
        hidden_states = self._embedding_lookup(input_ids)

        # Process through all layers
        for layer in self.layers:
            hidden_states = layer.forward(hidden_states, kv_cache, is_prefill=False)

        # Final layer norm
        ln_f_weight = self.model.get_tensor("output_norm.weight")
        ln_f_bias = self.model.get_tensor("output_norm.bias")
        hidden_states = self.ops.layer_norm(hidden_states, ln_f_weight, ln_f_bias)

        # Output projection
        w_output = self.model.get_tensor("output.weight")
        logits = self.ops.matmul(hidden_states, w_output.T)

        # Return last token's logits
        return logits[-1]

    def _embedding_lookup(self, input_ids: List[int]) -> np.ndarray:
        """Lookup embeddings for input IDs.

        Args:
            input_ids: Input token IDs

        Returns:
            Embeddings (seq_len, n_embd)
        """
        w_embeddings = self.model.get_tensor("tok_embeddings.weight")

        # Get embeddings for each token
        embeddings = w_embeddings[input_ids]

        return embeddings
