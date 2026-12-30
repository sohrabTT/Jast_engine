"""LFM3 model implementation with a direct-quantized forward pass (CPU).

Architecture follows LiquidAI/LFM3 (alternating shortconv/attention layers,
sandwich norms, sigmoid attention gate, gated shortconv, partial RoPE on
full-attention layers, sliding window on sliding-attention layers).

Configuration is read from GGUF metadata and validated against tensor shapes
at load time. Quantized Q4_K/Q6_K weights run directly from unpacked 8-bit
codes with precomputed block scales (no full fp16/fp32 weight copy); other
floating tensors stay float32. Math runs in float32, with optional Numba JIT
kernels in :mod:`jast.ops.quant_matvec` (NumPy fallback when Numba is
unavailable).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import gguf
import numpy as np

from .gguf_fast import FastGGUFReader
from .logging import get_logger
from .ops.nn import rms_norm
from .ops.quant_matvec import FusedGateUp, quant_from_gguf

logger = get_logger(__name__)

_F32 = np.float32
_SUPPORTED_ARCH = "lfm3"
_ROPE_FACTOR_OFF = 1.0e20


@dataclass
class LFM3Config:
    arch: str = _SUPPORTED_ARCH
    n_layers: int = 24
    n_embd: int = 2048
    n_ff: int = 7680
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 128
    v_head_dim: int = 128
    vocab_size: int = 128000
    context_length: int = 262144
    rms_norm_eps: float = 1e-5
    rope_freq_base: float = 1000000.0
    rope_freq_base_swa: float = 10000.0
    rope_dim_count: int = 128
    sliding_window: int = 256
    shortconv_kernel: int = 7
    full_attention_layers: Tuple[int, ...] = ()
    sliding_attention_layers: Tuple[int, ...] = ()
    attention_layers: Tuple[int, ...] = ()
    layer_kv_heads: Tuple[int, ...] = ()
    layer_is_sliding: Tuple[bool, ...] = ()

    @classmethod
    def from_metadata(
        cls,
        meta,
        tensor_names: Optional[set] = None,
    ) -> "LFM3Config":
        arch_val = meta("general.architecture", None)
        arch = str(arch_val).strip() if arch_val is not None else ""
        if arch != _SUPPORTED_ARCH:
            raise ValueError(
                f"Unsupported model architecture {arch!r}; "
                f"this runtime supports {_SUPPORTED_ARCH!r}"
            )
        p = f"{arch}."
        cfg = cls(arch=arch)

        def get_int(key: str, default: Optional[int] = None, required: bool = False) -> int:
            val = meta(key, None)
            if val is None:
                if required:
                    raise ValueError(f"Missing required GGUF metadata: {key}")
                assert default is not None
                return int(default)
            arr = np.asarray(val).ravel()
            if arr.size == 0:
                if required:
                    raise ValueError(f"Empty GGUF metadata: {key}")
                assert default is not None
                return int(default)
            try:
                return int(arr[0])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid integer metadata {key}={val!r}") from exc

        def get_float(key: str, default: float, required: bool = False) -> float:
            val = meta(key, None)
            if val is None:
                if required:
                    raise ValueError(f"Missing required GGUF metadata: {key}")
                return float(default)
            arr = np.asarray(val).ravel()
            if arr.size == 0:
                if required:
                    raise ValueError(f"Empty GGUF metadata: {key}")
                return float(default)
            try:
                return float(arr[0])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid float metadata {key}={val!r}") from exc

        cfg.n_layers = get_int(p + "block_count", required=True)
        cfg.n_embd = get_int(p + "embedding_length", required=True)
        cfg.n_ff = get_int(p + "feed_forward_length", required=True)
        cfg.n_heads = get_int(p + "attention.head_count", required=True)
        cfg.context_length = get_int(p + "context_length", 262144)
        cfg.rms_norm_eps = get_float(p + "attention.layer_norm_rms_epsilon", 1e-5)
        cfg.rope_freq_base = get_float(p + "rope.freq_base", 1000000.0)
        cfg.rope_freq_base_swa = get_float(p + "rope.freq_base_swa", 10000.0)
        cfg.sliding_window = get_int(p + "attention.sliding_window", 256)
        cfg.shortconv_kernel = get_int(p + "shortconv.l_cache", 7)

        if cfg.n_layers <= 0 or cfg.n_embd <= 0 or cfg.n_ff <= 0 or cfg.n_heads <= 0:
            raise ValueError("Invalid LFM3 metadata: block_count/embedding/ff/head_count must be positive")
        if cfg.context_length <= 0:
            raise ValueError("Invalid LFM3 metadata: context_length must be positive")
        if cfg.rms_norm_eps <= 0:
            raise ValueError("Invalid LFM3 metadata: rms epsilon must be positive")
        if cfg.rope_freq_base <= 0 or cfg.rope_freq_base_swa <= 0:
            raise ValueError("Invalid LFM3 metadata: rope frequency bases must be positive")

        key_len = get_int(p + "attention.key_length", 0) or None
        if key_len is None:
            if cfg.n_embd % cfg.n_heads:
                raise ValueError("embedding_length is not divisible by attention.head_count")
            key_len = cfg.n_embd // cfg.n_heads
        cfg.head_dim = int(key_len)
        cfg.v_head_dim = get_int(p + "attention.value_length", cfg.head_dim)
        cfg.rope_dim_count = get_int(p + "rope.dimension_count", cfg.head_dim)
        if cfg.head_dim <= 0 or cfg.v_head_dim <= 0:
            raise ValueError("Invalid LFM3 metadata: attention key/value length must be positive")
        if cfg.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        if cfg.rope_dim_count <= 0 or cfg.rope_dim_count > cfg.head_dim or cfg.rope_dim_count % 2:
            raise ValueError(
                f"Invalid rope.dimension_count={cfg.rope_dim_count} for head_dim={cfg.head_dim}"
            )
        if cfg.sliding_window <= 0:
            raise ValueError("Invalid LFM3 metadata: sliding_window must be positive")
        if cfg.shortconv_kernel < 2:
            raise ValueError("Invalid LFM3 metadata: shortconv.l_cache must be >= 2")

        kv_val = meta(p + "attention.head_count_kv", None)
        if kv_val is None:
            raise ValueError(f"Missing required GGUF metadata: {p}attention.head_count_kv")
        kv_arr = np.asarray(kv_val).ravel()
        if kv_arr.size == 1:
            kv_arr = np.full(cfg.n_layers, kv_arr[0], dtype=np.int64)
        elif kv_arr.size != cfg.n_layers:
            raise ValueError(
                f"{p}attention.head_count_kv has {kv_arr.size} entries; expected {cfg.n_layers}"
            )
        try:
            kv_arr = kv_arr.astype(np.int64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid head_count_kv metadata") from exc
        if np.any(kv_arr < 0):
            raise ValueError("Invalid negative head_count_kv metadata")
        attention_layers = tuple(int(i) for i in np.flatnonzero(kv_arr > 0))
        if not attention_layers:
            raise ValueError("LFM3 model has no attention layers according to head_count_kv")
        for i in attention_layers:
            kv = int(kv_arr[i])
            if kv <= 0 or cfg.n_heads % kv:
                raise ValueError(
                    f"Layer {i}: head_count_kv={kv} is incompatible with head_count={cfg.n_heads}"
                )

        pat_val = meta(p + "attention.sliding_window_pattern", None)
        if pat_val is None:
            raise ValueError(f"Missing required GGUF metadata: {p}attention.sliding_window_pattern")
        pat = np.asarray(pat_val).ravel()
        if pat.size == 1:
            pat = np.full(cfg.n_layers, bool(pat[0]), dtype=bool)
        elif pat.size != cfg.n_layers:
            raise ValueError(
                f"{p}attention.sliding_window_pattern has {pat.size} entries; expected {cfg.n_layers}"
            )
        else:
            pat = pat.astype(bool)
        full_layers = tuple(
            i for i in attention_layers if not bool(pat[i])
        )
        sliding_layers = tuple(
            i for i in attention_layers if bool(pat[i])
        )
        layer_kv_heads = tuple(int(v) for v in kv_arr)

        if tensor_names:
            tensor_attn = tuple(
                i for i in range(cfg.n_layers)
                if f"blk.{i}.attn_q.weight" in tensor_names or f"blk.{i}.attn_k.weight" in tensor_names
            )
            if set(tensor_attn) != set(attention_layers):
                raise ValueError(
                    "head_count_kv attention layers "
                    f"{attention_layers} disagree with attention tensors in GGUF {tensor_attn}"
                )

        cfg.attention_layers = attention_layers
        cfg.full_attention_layers = full_layers
        cfg.sliding_attention_layers = sliding_layers
        cfg.layer_kv_heads = layer_kv_heads
        cfg.layer_is_sliding = tuple(
            bool(pat[i]) if i in attention_layers else False for i in range(cfg.n_layers)
        )
        cfg.n_kv_heads = max((int(kv_arr[i]) for i in attention_layers), default=0)
        return cfg


@dataclass
class LFM3Cache:
    pos: int = 0
    k: Dict[int, np.ndarray] = field(default_factory=dict)
    v: Dict[int, np.ndarray] = field(default_factory=dict)
    kv_len: Dict[int, int] = field(default_factory=dict)
    conv: Dict[int, np.ndarray] = field(default_factory=dict)

    def reset(self) -> None:
        self.pos = 0
        self.k.clear()
        self.v.clear()
        self.kv_len.clear()
        self.conv.clear()

    def clone(self) -> "LFM3Cache":
        out = LFM3Cache(pos=self.pos)
        out.k = {idx: arr.copy() for idx, arr in self.k.items()}
        out.v = {idx: arr.copy() for idx, arr in self.v.items()}
        out.kv_len = dict(self.kv_len)
        out.conv = {idx: arr.copy() for idx, arr in self.conv.items()}
        return out


def _linear(x: np.ndarray, w) -> np.ndarray:
    """x: (..., K) fp32; w: quantized matrix or fp32 ndarray (N, K) -> (..., N) fp32."""
    if hasattr(w, "matmul"):
        return w.matmul(x).astype(_F32, copy=False)
    n = w.shape[0]
    x2 = x.reshape(-1, x.shape[-1])
    return (x2 @ w.T).reshape(*x.shape[:-1], n)


def _weight_shape(w) -> Tuple[int, ...]:
    if hasattr(w, "n_out") and hasattr(w, "k_in"):
        return (int(w.n_out), int(w.k_in))
    return tuple(int(v) for v in w.shape)


class LFM3Layer:
    def __init__(self, layer_idx, is_attention, is_sliding, kv_heads, weights, cfg):
        self.layer_idx = layer_idx
        self.is_attention = is_attention
        self.is_sliding = is_sliding
        self.n_kv_heads = kv_heads
        self.w = weights
        self.cfg = cfg

    def _rms_norm(self, x, weight):
        return rms_norm(x, weight, self.cfg.rms_norm_eps)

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
        k = _linear(x, self.w["attn_k"]).reshape(T, self.n_kv_heads, cfg.head_dim)
        v = _linear(x, self.w["attn_v"]).reshape(T, self.n_kv_heads, cfg.v_head_dim)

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
                new_k = np.empty((cap, self.n_kv_heads, cfg.head_dim), dtype=_F32)
                new_v = np.empty((cap, self.n_kv_heads, cfg.v_head_dim), dtype=_F32)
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
            total = T

        groups = cfg.n_heads // self.n_kv_heads
        qg = q.reshape(T, self.n_kv_heads, groups, cfg.head_dim)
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
        out = out.reshape(T, cfg.n_heads, cfg.v_head_dim)
        gate_logits = _linear(x, self.w["attn_gate"])
        gate = 1.0 / (1.0 + np.exp(-gate_logits))
        out = out * gate[:, :, None]
        out = out.reshape(T, cfg.n_heads * cfg.v_head_dim)
        return _linear(out, self.w["attn_output"])

    def _apply_rope(self, t, cos, sin):
        half = self.cfg.head_dim // 2
        t1 = t[..., :half]
        t2 = t[..., half:]
        c = cos[:, None, :]
        s = sin[:, None, :]
        return np.concatenate([t1 * c - t2 * s, t1 * s + t2 * c], axis=-1)

    def _shortconv(self, x, cache):
        cfg = self.cfg
        T = x.shape[0]
        proj = _linear(x, self.w["shortconv_in_proj"])
        b = proj[:, : cfg.n_embd]
        c = proj[:, cfg.n_embd : 2 * cfg.n_embd]
        x_in = proj[:, 2 * cfg.n_embd :]
        bx = b * x_in

        kernel = self.w["shortconv_conv"]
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
    """LFM3 model with real, metadata-validated forward pass."""

    def __init__(self):
        self.config = LFM3Config()
        self.reader: Optional[FastGGUFReader] = None
        self.metadata: Dict[str, Any] = {}
        self.tensor_map: Dict[str, np.ndarray] = {}
        self.layers: List[LFM3Layer] = []
        self.loaded = False
        self._tensors_by_name: Dict[str, Any] = {}
        self.inv_freq_full: Optional[np.ndarray] = None
        self.inv_freq_sliding: Optional[np.ndarray] = None
        self.rope_freqs: Optional[np.ndarray] = None
        self.load_timings: Dict[str, float] = {}

    def load(self, path: str) -> None:
        import time
        from pathlib import Path

        self.config = LFM3Config()
        self.reader = None
        self.metadata = {}
        self.tensor_map = {}
        self.layers = []
        self.loaded = False
        self._tensors_by_name = {}
        self.rope_freqs = None
        self.load_timings = {}

        model_path = Path(path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        logger.info("Loading LFM3 model from %s", model_path)
        t_reader = time.perf_counter()
        reader = FastGGUFReader(str(model_path))
        self.reader = reader
        self.metadata = reader.metadata()
        self._timings_reset()
        self._tensors_by_name = {}
        for tensor in reader.tensors:
            if tensor.name in self._tensors_by_name:
                raise ValueError(f"Duplicate tensor in GGUF: {tensor.name}")
            self._tensors_by_name[tensor.name] = tensor
        if not self._tensors_by_name:
            raise ValueError("GGUF file contains no tensors")
        self._record_timing("reader", time.perf_counter() - t_reader)

        self.config = LFM3Config.from_metadata(self._meta, set(self._tensors_by_name))
        cfg = self.config

        t_weights = time.perf_counter()
        self.tok_embeddings = self._get_tensor("token_embd.weight")
        embed_shape = _weight_shape(self.tok_embeddings)
        if len(embed_shape) != 2 or embed_shape[1] != cfg.n_embd:
            raise ValueError(
                f"tensor 'token_embd.weight' has shape {embed_shape}, "
                f"expected (vocab_size, {cfg.n_embd})"
            )
        cfg.vocab_size = int(embed_shape[0])
        if cfg.vocab_size <= 0:
            raise ValueError("token_embd.weight has empty vocabulary dimension")

        self.output_norm = self._get_tensor("output_norm.weight")
        self._expect_shape("output_norm.weight", self.output_norm, (cfg.n_embd,))
        if "output.weight" in self._tensors_by_name:
            self.output_weight = self._get_tensor("output.weight")
            self._expect_shape("output.weight", self.output_weight, (cfg.vocab_size, cfg.n_embd))
        else:
            self.output_weight = self.tok_embeddings

        if "rope_freqs.weight" in self._tensors_by_name:
            rope = np.array(self._get_tensor("rope_freqs.weight"), dtype=_F32, order="C", copy=True).ravel()
            expected = cfg.head_dim // 2
            if rope.size != expected:
                raise ValueError(
                    f"tensor 'rope_freqs.weight' has {rope.size} entries, expected {expected}"
                )
            self.rope_freqs = rope
        self._build_rope_tables()
        self._init_layers()
        self._record_timing("weights", time.perf_counter() - t_weights)
        # Raw GGUF tensor views are no longer needed after weights are unpacked;
        # release the mapping and tensor descriptors to lower resident memory.
        self._tensors_by_name = {}
        self.reader = None
        self.loaded = True
        n_attn = sum(1 for layer in self.layers if layer.is_attention)
        self._record_timing("total", time.perf_counter() - t_reader)
        logger.info(
            "LFM3 loaded in %.2fs (weights %.2fs): arch=%s layers=%d attention=%d sliding=%d full=%d "
            "embd=%d ff=%d heads=%d kv=%s head_dim=%d v_head_dim=%d vocab=%d "
            "window=%d shortconv=%d",
            self.load_timings.get("total", 0.0), self.load_timings.get("weights", 0.0),
            cfg.arch, cfg.n_layers, n_attn, len(cfg.sliding_attention_layers),
            len(cfg.full_attention_layers), cfg.n_embd, cfg.n_ff, cfg.n_heads,
            cfg.n_kv_heads, cfg.head_dim, cfg.v_head_dim, cfg.vocab_size,
            cfg.sliding_window, cfg.shortconv_kernel,
        )

    def _timings_reset(self) -> None:
        self.load_timings = {}

    def _record_timing(self, name: str, seconds: float) -> None:
        self.load_timings[name] = seconds

    def warmup(self) -> None:
        """Compile inference kernels before the first user request."""
        from .ops.nn import warmup_nn_kernels
        from .ops.quant_matvec import warmup_kernels

        warmup_nn_kernels()
        warmup_kernels()

    def _meta(self, key: str, default=None):
        if key in self.metadata:
            return self.metadata[key]
        if self.reader is None:
            return default
        field_ = self.reader.fields.get(key)
        if field_ is None:
            return default
        return field_.contents()

    @staticmethod
    def _weight_shape(w) -> Tuple[int, ...]:
        return _weight_shape(w)

    def _expect_shape(self, name: str, value, expected: Tuple[int, ...]) -> None:
        actual = _weight_shape(value)
        if actual != tuple(expected):
            raise ValueError(f"tensor '{name}' has shape {actual}, expected {tuple(expected)}")

    def _get_tensor(self, name: str):
        if name in self.tensor_map:
            return self.tensor_map[name]
        tensor = self._tensors_by_name.get(name)
        if tensor is None:
            raise ValueError(f"Required tensor '{name}' is missing from the GGUF file")
        try:
            if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
                arr = np.array(tensor.data, dtype=_F32, order="C", copy=True)
            elif tensor.tensor_type in self._float_quant_types():
                arr = np.array(
                    gguf.dequantize(tensor.data, tensor.tensor_type),
                    dtype=_F32, order="C", copy=True,
                )
            else:
                arr = quant_from_gguf(tensor)
        except Exception as exc:
            raise ValueError(
                f"Failed to load tensor '{name}' ({tensor.tensor_type}): {exc}"
            ) from exc
        self.tensor_map[name] = arr
        return arr

    @staticmethod
    def _float_quant_types() -> Tuple[Any, ...]:
        out = []
        for attr in ("F16", "BF16"):
            val = getattr(gguf.GGMLQuantizationType, attr, None)
            if val is not None:
                out.append(val)
        return tuple(out)

    def _build_rope_tables(self) -> None:
        cfg = self.config
        dim = cfg.head_dim
        pairs = dim // 2
        angles = np.arange(0, dim, 2, dtype=np.float64) / float(dim)
        base_full = (1.0 / (cfg.rope_freq_base ** angles)).astype(_F32)
        inv_swa = (1.0 / (cfg.rope_freq_base_swa ** angles)).astype(_F32)
        if self.rope_freqs is not None:
            freqs = np.asarray(self.rope_freqs, dtype=np.float64).ravel()
            factors = np.where(
                np.isfinite(freqs) & (freqs > 0) & (freqs < _ROPE_FACTOR_OFF),
                freqs, 0.0
            ).astype(_F32)
            inv_full = (base_full * factors).astype(_F32)
        else:
            inv_full = base_full
            if cfg.rope_dim_count < dim:
                inv_full = inv_full.copy()
                inv_full[cfg.rope_dim_count // 2 :] = 0.0
        self.inv_freq_full = inv_full
        self.inv_freq_sliding = inv_swa

    def _init_layers(self):
        cfg = self.config
        if len(cfg.layer_kv_heads) != cfg.n_layers:
            raise ValueError("layer_kv_heads metadata is missing or incomplete")
        for i in range(cfg.n_layers):
            prefix = f"blk.{i}."
            kv_heads = int(cfg.layer_kv_heads[i])
            is_attn = kv_heads > 0
            is_sliding = bool(cfg.layer_is_sliding[i])
            shapes = {
                "attn_norm": ("attn_norm.weight", (cfg.n_embd,)),
                "ffn_norm": ("ffn_norm.weight", (cfg.n_embd,)),
                "post_attention_norm": ("post_attention_norm.weight", (cfg.n_embd,)),
                "post_ffw_norm": ("post_ffw_norm.weight", (cfg.n_embd,)),
                "ffn_gate": ("ffn_gate.weight", (cfg.n_ff, cfg.n_embd)),
                "ffn_up": ("ffn_up.weight", (cfg.n_ff, cfg.n_embd)),
                "ffn_down": ("ffn_down.weight", (cfg.n_embd, cfg.n_ff)),
            }
            if is_attn:
                shapes.update(
                    {
                        "attn_q": ("attn_q.weight", (cfg.n_heads * cfg.head_dim, cfg.n_embd)),
                        "attn_k": ("attn_k.weight", (kv_heads * cfg.head_dim, cfg.n_embd)),
                        "attn_v": ("attn_v.weight", (kv_heads * cfg.v_head_dim, cfg.n_embd)),
                        "attn_output": ("attn_output.weight", (cfg.n_embd, cfg.n_heads * cfg.v_head_dim)),
                        "attn_q_norm": ("attn_q_norm.weight", (cfg.head_dim,)),
                        "attn_k_norm": ("attn_k_norm.weight", (cfg.head_dim,)),
                        "attn_gate": ("attn_gate.weight", (cfg.n_heads, cfg.n_embd)),
                    }
                )
            else:
                shapes.update(
                    {
                        "shortconv_conv": ("shortconv.conv.weight", (cfg.n_embd, cfg.shortconv_kernel)),
                        "shortconv_in_proj": ("shortconv.in_proj.weight", (3 * cfg.n_embd, cfg.n_embd)),
                        "shortconv_out_proj": ("shortconv.out_proj.weight", (cfg.n_embd, cfg.n_embd)),
                    }
                )
            weights = {}
            for key, (suffix, expected) in shapes.items():
                name = prefix + suffix
                tensor = self._get_tensor(name)
                self._expect_shape(name, tensor, expected)
                weights[key] = tensor
            if "ffn_gate" in weights and "ffn_up" in weights:
                weights["ffn_gate_up"] = FusedGateUp(weights["ffn_gate"], weights["ffn_up"])
            self.layers.append(LFM3Layer(i, is_attn, is_sliding, kv_heads, weights, cfg))

    def _rms_norm(self, x, weight):
        return rms_norm(x, weight, self.config.rms_norm_eps)

    def _rope_cos_sin(self, positions, kind):
        inv = self.inv_freq_sliding if kind == "sliding" else self.inv_freq_full
        freqs = positions[:, None].astype(_F32) * inv[None, :]
        return np.cos(freqs).astype(_F32), np.sin(freqs).astype(_F32)

    def embed(self, input_ids) -> np.ndarray:
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim != 1:
            raise ValueError("input_ids must be one-dimensional")
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.config.vocab_size):
            raise ValueError(
                f"token id out of range [0, {self.config.vocab_size - 1}]"
            )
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
        if ids.ndim != 1:
            raise ValueError("input_ids must be a one-dimensional sequence")
        T = int(ids.size)
        if T == 0:
            raise ValueError("input_ids must not be empty")
        if int(ids.min()) < 0 or int(ids.max()) >= self.config.vocab_size:
            raise ValueError(
                f"token id out of range [0, {self.config.vocab_size - 1}]"
            )
        if cache.pos + T > self.config.context_length:
            raise ValueError(
                f"context length exceeded: position {cache.pos + T} > {self.config.context_length}"
            )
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

        if last_token_only:
            x = x[-1:]
        x = self._rms_norm(x, self.output_norm)
        return _linear(x, self.output_weight)

    def sample(
        self,
        logits: np.ndarray,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 1.0,
        valid_vocab_size: Optional[int] = None,
    ) -> int:
        logits = np.asarray(logits, dtype=np.float32).ravel()
        if valid_vocab_size is not None:
            v = int(valid_vocab_size)
            if v <= 0 or v > logits.size:
                raise ValueError(
                    f"valid_vocab_size={valid_vocab_size} out of range [1, {logits.size}]"
                )
            logits = logits[:v]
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
