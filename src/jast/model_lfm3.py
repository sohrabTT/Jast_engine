"""LFM3 model implementation with a direct-quantized forward pass (CPU).

Architecture follows LiquidAI/LFM3-1.7B (config: layer_types alternating
conv/attention, sandwich norms, sigmoid attention gate, gated shortconv,
zero-tail partial RoPE on full-attention layers, sliding window on
sliding-attention layers).

Quantized Q4_K/Q6_K weights run directly from unpacked 8-bit codes with
precomputed block scales (no full fp16/fp32 weight copy); F32 tensors stay
float32. Math runs in float32, with optional Numba JIT kernels in
:mod:`jast.ops.quant_matvec` (NumPy fallback when Numba is unavailable).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import gguf
import numpy as np

from .logging import get_logger
from .ops.quant_matvec import FusedGateUp, quant_from_gguf

logger = get_logger(__name__)

_F32 = np.float32


@dataclass
class LFM3Config:
    n_layers: int = 24
    n_embd: int = 2048
    n_ff: int = 7680
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 128
    vocab_size: int = 128000
    context_length: int = 262144
    rms_norm_eps: float = 1e-5
    rope_freq_base: float = 1000000.0
    rope_freq_base_swa: float = 10000.0
    sliding_window: int = 256
    shortconv_kernel: int = 7
    full_attention_layers: tuple = (2, 6, 10, 14, 18, 22)
    sliding_attention_layers: tuple = (4, 8, 12, 16, 20)
    attention_layers: tuple = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22)


@dataclass
class LFM3Cache:
    pos: int = 0
    k: Dict[int, np.ndarray] = field(default_factory=dict)
    v: Dict[int, np.ndarray] = field(default_factory=dict)
    kv_len: Dict[int, int] = field(default_factory=dict)
    conv: Dict[int, np.ndarray] = field(default_factory=dict)


def _linear(x: np.ndarray, w) -> np.ndarray:
    """x: (..., K) fp32; w: quantized matrix or fp32 ndarray (N, K) -> (..., N) fp32."""
    if hasattr(w, "matmul"):
        return w.matmul(x).astype(_F32, copy=False)
    n = w.shape[0]
    x2 = x.reshape(-1, x.shape[-1])
    return (x2 @ w.T).reshape(*x.shape[:-1], n)


class LFM3Layer:
    def __init__(self, layer_idx, is_attention, is_sliding, weights, cfg):
        self.layer_idx = layer_idx
        self.is_attention = is_attention
        self.is_sliding = is_sliding
        self.w = weights
        self.cfg = cfg

    def _rms_norm(self, x, weight):
        x = x.astype(_F32, copy=False)
        var = np.mean(x * x, axis=-1, keepdims=True)
        return (x / np.sqrt(var + self.cfg.rms_norm_eps)) * weight

    @staticmethod
    def _silu(x):
        return x / (1.0 + np.exp(-x))

    def forward(self, x, cache, positions, cos, sin):
        residual = x
        x_norm = self._rms_norm(x, self.w["attn_norm"])

        if self.is_attention:
            op_out = self._attention(x_norm, cache, positions, cos, sin)
        else:
            op_out = self._shortconv(x_norm, cache)

        op_out = self._rms_norm(op_out, self.w["post_attention_norm"])
        x = residual + op_out

        ffn_in = self._rms_norm(x, self.w["ffn_norm"])
        if "ffn_gate_up" in self.w:
            gate_up = _linear(ffn_in, self.w["ffn_gate_up"])
        else:
            gate = _linear(ffn_in, self.w["ffn_gate"])
            up = _linear(ffn_in, self.w["ffn_up"])
            gate_up = self._silu(gate) * up
        ffn_out = _linear(gate_up, self.w["ffn_down"])
        ffn_out = self._rms_norm(ffn_out, self.w["post_ffw_norm"])
        return x + ffn_out

    def _attention(self, x, cache, positions, cos, sin):
        cfg = self.cfg
        T = x.shape[0]
        q = _linear(x, self.w["attn_q"]).reshape(T, cfg.n_heads, cfg.head_dim)
        k = _linear(x, self.w["attn_k"]).reshape(T, cfg.n_kv_heads, cfg.head_dim)
        v = _linear(x, self.w["attn_v"]).reshape(T, cfg.n_kv_heads, cfg.head_dim)

        q = self._rms_norm(q, self.w["attn_q_norm"])
        k = self._rms_norm(k, self.w["attn_k_norm"])

        q = self._apply_rope(q, cos, sin)
        k = self._apply_rope(k, cos, sin)

        if cache is not None:
            prev_len = cache.kv_len.get(self.layer_idx, 0)
            total = prev_len + T
            k_buf = cache.k.get(self.layer_idx)
            v_buf = cache.v.get(self.layer_idx)
            if k_buf is None or total > k_buf.shape[0]:
                cap = 64 if k_buf is None else k_buf.shape[0]
                while cap < total:
                    cap *= 2
                new_k = np.empty((cap, cfg.n_kv_heads, cfg.head_dim), dtype=_F32)
                new_v = np.empty_like(new_k)
                if k_buf is not None and prev_len:
                    new_k[:prev_len] = k_buf[:prev_len]
                    new_v[:prev_len] = v_buf[:prev_len]
                k_buf, v_buf = new_k, new_v
                cache.k[self.layer_idx] = k_buf
                cache.v[self.layer_idx] = v_buf
            k_buf[prev_len:total] = k
            v_buf[prev_len:total] = v
            cache.kv_len[self.layer_idx] = total
            k_hist = k_buf[:total]
            v_hist = v_buf[:total]
        else:
            k_hist, v_hist = k, v

        groups = cfg.n_heads // cfg.n_kv_heads
        qg = q.reshape(T, cfg.n_kv_heads, groups, cfg.head_dim)
        k_start = 0
        if self.is_sliding:
            k_start = max(0, int(positions[0]) - cfg.sliding_window + 1)
            if k_start:
                k_hist = k_hist[k_start:]
                v_hist = v_hist[k_start:]
        scores = np.einsum("tkgd,skd->kgts", qg, k_hist) / np.sqrt(cfg.head_dim)
        q_pos = positions[:, None]
        k_pos = np.arange(k_start, total)[None, :]
        allowed = k_pos <= q_pos
        if self.is_sliding:
            allowed &= (q_pos - k_pos) < cfg.sliding_window
        scores = np.where(allowed[None, None, :, :], scores, -np.inf)
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)

        out = np.einsum("kgts,skd->tkgd", probs, v_hist)
        out = out.reshape(T, cfg.n_heads, cfg.head_dim)
        gate_logits = _linear(x, self.w["attn_gate"])  # (T, n_heads)
        gate = 1.0 / (1.0 + np.exp(-gate_logits))
        out = out * gate[:, :, None]
        out = out.reshape(T, cfg.n_heads * cfg.head_dim)
        return _linear(out, self.w["attn_output"])

    def _apply_rope(self, t, cos, sin):
        # NEOX style: rotate pairs (p, p + head_dim/2), zero-tail partial RoPE
        half = self.cfg.head_dim // 2
        t1 = t[..., :half]
        t2 = t[..., half:]
        c = cos[:, None, :]
        s = sin[:, None, :]
        return np.concatenate([t1 * c - t2 * s, t1 * s + t2 * c], axis=-1)

    def _shortconv(self, x, cache):
        cfg = self.cfg
        T = x.shape[0]
        proj = _linear(x, self.w["shortconv_in_proj"])  # (T, 3*n_embd)
        b = proj[:, : cfg.n_embd]
        c = proj[:, cfg.n_embd : 2 * cfg.n_embd]
        x_in = proj[:, 2 * cfg.n_embd :]
        bx = b * x_in

        kernel = self.w["shortconv_conv"]  # (n_embd, 7) float32
        state = cache.conv.get(self.layer_idx) if cache is not None else None
        if state is None:
            state = np.zeros((cfg.shortconv_kernel - 1, cfg.n_embd), dtype=_F32)
        combined = np.concatenate([state, bx], axis=0)
        out = np.zeros_like(bx)
        for k in range(cfg.shortconv_kernel):
            out += combined[k : k + T] * kernel[:, k]
        if cache is not None:
            cache.conv[self.layer_idx] = combined[-(cfg.shortconv_kernel - 1) :]

        y = c * out
        return _linear(y, self.w["shortconv_out_proj"])


class LFM3Model:
    """LFM3 model with real forward pass."""

    def __init__(self):
        self.config = LFM3Config()
        self.reader: Optional[gguf.GGUFReader] = None
        self.tensor_map: Dict[str, np.ndarray] = {}
        self.layers: List[LFM3Layer] = []
        self.loaded = False

    # ------------------------------------------------------------------ load
    def load(self, path: str) -> None:
        logger.info(f"Loading LFM3 model from {path}")
        self.reader = gguf.GGUFReader(path)
        self._read_config()
        self.tok_embeddings = self._get_tensor("token_embd.weight")
        self.output_norm = self._get_tensor("output_norm.weight")
        try:
            self.rope_freqs = self._get_tensor("rope_freqs.weight")
        except ValueError:
            self.rope_freqs = None
        self._build_rope_tables()
        self._init_layers()
        self.loaded = True
        logger.info("LFM3 model loaded successfully")

    def _meta(self, key, default):
        field_ = self.reader.fields.get(key)
        if field_ is None:
            return default
        try:
            val = field_.contents()
        except Exception:
            return default
        return val if val is not None else default

    def _read_config(self):
        cfg = self.config
        arch = self._meta("general.architecture", "lfm3")
        p = f"{arch}."
        cfg.n_layers = int(self._meta(p + "block_count", cfg.n_layers))
        cfg.n_embd = int(self._meta(p + "embedding_length", cfg.n_embd))
        cfg.n_ff = int(self._meta(p + "feed_forward_length", cfg.n_ff))
        cfg.context_length = int(self._meta(p + "context_length", cfg.context_length))
        cfg.n_heads = int(self._meta(p + "attention.head_count", cfg.n_heads))
        head_count_kv = self._meta(p + "attention.head_count_kv", None)
        if head_count_kv is not None:
            arr = np.asarray(head_count_kv).astype(int).ravel()
            nonzero = arr[arr > 0]
            if nonzero.size:
                cfg.n_kv_heads = int(nonzero[0])
        cfg.head_dim = cfg.n_embd // cfg.n_heads
        cfg.rms_norm_eps = float(self._meta(p + "attention.layer_norm_rms_epsilon", cfg.rms_norm_eps))
        cfg.rope_freq_base = float(self._meta(p + "rope.freq_base", cfg.rope_freq_base))
        cfg.rope_freq_base_swa = float(self._meta(p + "rope.freq_base_swa", cfg.rope_freq_base_swa))
        sw = self._meta(p + "attention.sliding_window", cfg.sliding_window)
        if sw is not None and np.asarray(sw).size:
            cfg.sliding_window = int(np.asarray(sw).ravel()[0])
        cfg.shortconv_kernel = int(self._meta(p + "shortconv.l_cache", cfg.shortconv_kernel))
        logger.info(
            f"config: layers={cfg.n_layers} embd={cfg.n_embd} ff={cfg.n_ff} "
            f"heads={cfg.n_heads} kv={cfg.n_kv_heads} head_dim={cfg.head_dim} "
            f"eps={cfg.rms_norm_eps} window={cfg.sliding_window} k={cfg.shortconv_kernel}"
        )

    def _get_tensor(self, name: str):
        if name in self.tensor_map:
            return self.tensor_map[name]
        for t in self.reader.tensors:
            if t.name != name:
                continue
            if t.tensor_type == gguf.GGMLQuantizationType.F32:
                arr = np.ascontiguousarray(gguf.dequantize(t.data, t.tensor_type), dtype=_F32)
            else:
                arr = quant_from_gguf(t)
            self.tensor_map[name] = arr
            return arr
        raise ValueError(f"Tensor {name} not found")

    def _build_rope_tables(self):
        cfg = self.config
        dim = cfg.head_dim
        half = dim // 2
        inv_full = np.zeros(half, dtype=_F32)
        # partial rotary factor 0.5: first half of frequencies, zero tail
        angles = np.arange(0, dim // 2, 2, dtype=_F32)  # 0,2,...,62
        inv_full[: angles.size] = 1.0 / (cfg.rope_freq_base ** (angles / dim))
        inv_swa = 1.0 / (cfg.rope_freq_base_swa ** (np.arange(0, dim, 2, dtype=_F32) / dim))
        self.inv_freq_full = inv_full
        self.inv_freq_sliding = inv_swa

    def _init_layers(self):
        cfg = self.config
        for i in range(cfg.n_layers):
            prefix = f"blk.{i}."
            is_attn = i in cfg.attention_layers
            is_sliding = i in cfg.sliding_attention_layers
            names = {
                "attn_norm": "attn_norm.weight",
                "ffn_norm": "ffn_norm.weight",
                "post_attention_norm": "post_attention_norm.weight",
                "post_ffw_norm": "post_ffw_norm.weight",
                "ffn_gate": "ffn_gate.weight",
                "ffn_up": "ffn_up.weight",
                "ffn_down": "ffn_down.weight",
            }
            if is_attn:
                names.update(
                    {
                        "attn_q": "attn_q.weight",
                        "attn_k": "attn_k.weight",
                        "attn_v": "attn_v.weight",
                        "attn_output": "attn_output.weight",
                        "attn_q_norm": "attn_q_norm.weight",
                        "attn_k_norm": "attn_k_norm.weight",
                        "attn_gate": "attn_gate.weight",
                    }
                )
            else:
                names.update(
                    {
                        "shortconv_conv": "shortconv.conv.weight",
                        "shortconv_in_proj": "shortconv.in_proj.weight",
                        "shortconv_out_proj": "shortconv.out_proj.weight",
                    }
                )
            weights = {key: self._get_tensor(prefix + suffix) for key, suffix in names.items()}
            if "ffn_gate" in weights and "ffn_up" in weights:
                weights["ffn_gate_up"] = FusedGateUp(weights["ffn_gate"], weights["ffn_up"])
            self.layers.append(LFM3Layer(i, is_attn, is_sliding, weights, cfg))
        n_attn = sum(1 for l in self.layers if l.is_attention)
        logger.info(f"Initialized {len(self.layers)} layers ({n_attn} attention)")

    # --------------------------------------------------------------- forward
    def _rms_norm(self, x, weight):
        x = x.astype(_F32, copy=False)
        var = np.mean(x * x, axis=-1, keepdims=True)
        return (x / np.sqrt(var + self.config.rms_norm_eps)) * weight

    def _rope_cos_sin(self, positions, kind):
        inv = self.inv_freq_sliding if kind == "sliding" else self.inv_freq_full
        freqs = positions[:, None].astype(_F32) * inv[None, :]
        return np.cos(freqs).astype(_F32), np.sin(freqs).astype(_F32)

    def embed(self, input_ids) -> np.ndarray:
        ids = np.asarray(input_ids, dtype=np.int64)
        if hasattr(self.tok_embeddings, "dequant_rows"):
            return self.tok_embeddings.dequant_rows(ids).astype(_F32, copy=False)
        return self.tok_embeddings[ids].astype(_F32, copy=False)

    def forward(
        self,
        input_ids: List[int],
        cache: Optional[LFM3Cache] = None,
        last_token_only: bool = False,
    ) -> np.ndarray:
        if not self.loaded:
            raise RuntimeError("Model not loaded")
        if cache is None:
            cache = LFM3Cache()
        ids = np.asarray(input_ids, dtype=np.int64)
        T = ids.size
        positions = np.arange(cache.pos, cache.pos + T, dtype=np.int64)
        cos_full, sin_full = self._rope_cos_sin(positions, "full")
        cos_slide, sin_slide = self._rope_cos_sin(positions, "sliding")

        x = self.embed(ids)
        for layer in self.layers:
            if layer.is_attention:
                if layer.is_sliding:
                    cos, sin = cos_slide, sin_slide
                else:
                    cos, sin = cos_full, sin_full
                x = layer.forward(x, cache, positions, cos, sin)
            else:
                x = layer.forward(x, cache, positions, None, None)
        cache.pos += T

        x = self._rms_norm(x, self.output_norm)
        if last_token_only:
            x = x[-1:]
        logits = _linear(x, self.tok_embeddings)
        return logits

    def sample(
        self,
        logits: np.ndarray,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 1.0,
    ) -> int:
        logits = np.asarray(logits, dtype=np.float32).ravel()
        if temperature <= 0:
            return int(np.argmax(logits))
        scaled = logits / temperature
        n = scaled.size
        k = top_k if 0 < top_k < n else n
        if k < n:
            idx = np.argpartition(scaled, -k)[-k:]
            vals = scaled[idx]
        else:
            idx = np.arange(n)
            vals = scaled
        m = float(vals.max())
        p = np.exp(vals - m)
        p /= np.sum(p)
        if 0.0 < top_p < 1.0:
            order = np.argsort(p)[::-1]
            csum = np.cumsum(p[order])
            cutoff = csum > top_p
            cutoff[0] = False
            p[order[cutoff]] = 0.0
            p /= np.sum(p)
        return int(idx[int(np.random.choice(p.size, p=p))])
