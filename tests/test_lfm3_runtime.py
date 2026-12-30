"""Tests for LFM3 metadata compatibility, RoPE tables, sampling and kernels."""

from __future__ import annotations

import numpy as np
import pytest

from jast.model_lfm3 import LFM3Config, LFM3Model
from jast.ops import quant_matvec as qm


def _lfm3_meta(overrides=None):
    values = {
        "general.architecture": "lfm3",
        "lfm3.block_count": 4,
        "lfm3.embedding_length": 256,
        "lfm3.feed_forward_length": 512,
        "lfm3.attention.head_count": 4,
        "lfm3.attention.head_count_kv": [0, 0, 4, 4],
        "lfm3.attention.key_length": 64,
        "lfm3.attention.value_length": 64,
        "lfm3.rope.freq_base": 1_000_000.0,
        "lfm3.rope.freq_base_swa": 10_000.0,
        "lfm3.rope.dimension_count": 64,
        "lfm3.attention.sliding_window": 256,
        "lfm3.attention.sliding_window_pattern": [False, False, False, True],
        "lfm3.shortconv.l_cache": 7,
        "lfm3.context_length": 2048,
        "lfm3.attention.layer_norm_rms_epsilon": 1e-5,
    }
    if overrides:
        values.update(overrides)

    def meta(key, default=None):
        return values.get(key, default)

    return meta


def test_config_derives_layers_and_dimensions_from_metadata():
    cfg = LFM3Config.from_metadata(_lfm3_meta())
    assert cfg.arch == "lfm3"
    assert cfg.n_layers == 4
    assert cfg.head_dim == 64
    assert cfg.v_head_dim == 64
    assert cfg.attention_layers == (2, 3)
    assert cfg.full_attention_layers == (2,)
    assert cfg.sliding_attention_layers == (3,)
    assert cfg.layer_kv_heads == (0, 0, 4, 4)
    assert cfg.layer_is_sliding == (False, False, False, True)
    assert cfg.n_kv_heads == 4


def test_config_supports_separate_value_head_dim_and_varying_kv():
    meta = _lfm3_meta(
        {
            "lfm3.attention.head_count_kv": [0, 2, 4, 4],
            "lfm3.attention.key_length": 64,
            "lfm3.attention.value_length": 32,
            "lfm3.attention.sliding_window_pattern": [False, False, True, False],
        }
    )
    cfg = LFM3Config.from_metadata(meta)
    assert cfg.attention_layers == (1, 2, 3)
    assert cfg.full_attention_layers == (1, 3)
    assert cfg.sliding_attention_layers == (2,)
    assert cfg.v_head_dim == 32
    assert cfg.layer_kv_heads == (0, 2, 4, 4)


def test_config_rejects_unsupported_architecture_or_invalid_metadata():
    with pytest.raises(ValueError, match="Unsupported model architecture"):
        LFM3Config.from_metadata(_lfm3_meta({"general.architecture": "llama"}))

    with pytest.raises(ValueError, match="head_count_kv"):
        LFM3Config.from_metadata(_lfm3_meta({"lfm3.attention.head_count_kv": [0, 0, 3, 4]}))

    with pytest.raises(ValueError, match="Missing required GGUF metadata"):
        LFM3Config.from_metadata(_lfm3_meta({"lfm3.attention.head_count_kv": None}))

    with pytest.raises(ValueError, match="sliding_window_pattern"):
        LFM3Config.from_metadata(
            _lfm3_meta({"lfm3.attention.sliding_window_pattern": [False, True]})
        )


def test_config_validates_tensor_layer_layout():
    names = {
        "blk.0.shortconv.in_proj.weight",
        "blk.1.shortconv.in_proj.weight",
        "blk.2.attn_q.weight",
        "blk.3.attn_q.weight",
    }
    cfg = LFM3Config.from_metadata(_lfm3_meta(), names)
    assert cfg.attention_layers == (2, 3)

    bad_names = {
        "blk.0.shortconv.in_proj.weight",
        "blk.1.shortconv.in_proj.weight",
        "blk.2.attn_q.weight",
    }
    with pytest.raises(ValueError, match="disagree with attention tensors"):
        LFM3Config.from_metadata(_lfm3_meta(), bad_names)


def test_rope_tables_use_rope_freqs_mask_for_partial_full_attention():
    cfg = LFM3Config.from_metadata(_lfm3_meta())
    model = LFM3Model()
    model.config = cfg
    freqs = np.ones(cfg.head_dim // 2, dtype=np.float32)
    freqs[cfg.head_dim // 4 :] = 1e30
    model.rope_freqs = freqs
    model._build_rope_tables()
    assert np.all(model.inv_freq_full[: cfg.head_dim // 4] > 0)
    assert np.all(model.inv_freq_full[cfg.head_dim // 4 :] == 0)
    assert np.all(model.inv_freq_sliding > 0)


def test_rope_tables_respect_rope_dimension_count_without_freq_tensor():
    cfg = LFM3Config.from_metadata(_lfm3_meta({"lfm3.rope.dimension_count": 32}))
    model = LFM3Model()
    model.config = cfg
    model.rope_freqs = None
    model._build_rope_tables()
    assert np.all(model.inv_freq_full[:16] > 0)
    assert np.all(model.inv_freq_full[16:] == 0)
    assert np.all(model.inv_freq_sliding > 0)


def test_sample_restricts_to_valid_vocab_size():
    model = LFM3Model()
    logits = np.zeros(16, dtype=np.float32)
    logits[10:] = 100.0
    for _ in range(10):
        token = model.sample(logits, temperature=0.8, top_k=16, top_p=1.0, valid_vocab_size=8)
        assert 0 <= token < 8
    assert model.sample(logits, temperature=0.0, valid_vocab_size=8) < 8
    with pytest.raises(ValueError):
        model.sample(logits, valid_vocab_size=0)
    with pytest.raises(ValueError):
        model.sample(logits, valid_vocab_size=17)


def _make_q4k(n_out=10, k_in=256, seed=7):
    rng = np.random.default_rng(seed)
    w = qm.QuantQ4K.__new__(qm.QuantQ4K)
    w.n_out = n_out
    w.k_in = k_in
    w.ng = k_in // 32
    w.q = rng.integers(0, 16, size=(n_out, w.ng, 32), dtype=np.uint8)
    w.scale = rng.uniform(0.005, 0.05, size=(n_out, w.ng)).astype(np.float32)
    w.mins = rng.uniform(0.0, 0.02, size=(n_out, w.ng)).astype(np.float32)
    return w


def _make_q6k(n_out=10, k_in=256, seed=11):
    rng = np.random.default_rng(seed)
    w = qm.QuantQ6K.__new__(qm.QuantQ6K)
    w.n_out = n_out
    w.k_in = k_in
    w.ng = k_in // 16
    w.q = rng.integers(0, 64, size=(n_out, w.ng, 16), dtype=np.uint8)
    w.scale = rng.uniform(0.002, 0.02, size=(n_out, w.ng)).astype(np.float32)
    return w


@pytest.mark.parametrize("make", [_make_q4k, _make_q6k])
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 7, 8, 11, 16, 32, 35, 80, 83])
def test_quant_matmul_matches_dequantized_reference(make, tokens):
    w = make()
    rng = np.random.default_rng(123)
    x = rng.standard_normal((tokens, w.k_in)).astype(np.float32) * 0.1
    ref_w = w.dequant_rows(np.arange(w.n_out))
    ref = x @ ref_w.T
    out = w.matmul(x)
    assert out.shape == (tokens, w.n_out)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, ref, rtol=2e-4, atol=2e-3)


@pytest.mark.parametrize("make", [_make_q4k, _make_q6k])
def test_quant_matmul_handles_remaining_rows_and_vector_input(make):
    w = make(n_out=11)
    rng = np.random.default_rng(5)
    x = rng.standard_normal(w.k_in).astype(np.float32) * 0.1
    ref = w.dequant_rows(np.arange(w.n_out)) @ x
    np.testing.assert_allclose(w.matmul(x), ref, rtol=2e-4, atol=2e-3)
    x2 = np.stack([x, x * 0.5], axis=0)
    ref2 = x2 @ w.dequant_rows(np.arange(w.n_out)).T
    np.testing.assert_allclose(w.matmul(x2), ref2, rtol=2e-4, atol=2e-3)


def test_fused_gate_up_paths():
    gate = _make_q4k(n_out=11, k_in=256, seed=1)
    up = _make_q4k(n_out=11, k_in=256, seed=2)
    rng = np.random.default_rng(9)
    x = rng.standard_normal((3, 256)).astype(np.float32) * 0.1
    wg = gate.dequant_rows(np.arange(gate.n_out))
    wu = up.dequant_rows(np.arange(up.n_out))
    ref = (x @ wg.T / (1.0 + np.exp(-(x @ wg.T)))) * (x @ wu.T)
    fused = qm.FusedGateUp(gate, up)
    np.testing.assert_allclose(fused.matmul(x), ref, rtol=2e-4, atol=2e-3)
    xv = x[0]
    ref_v = (wg @ xv / (1.0 + np.exp(-(wg @ xv)))) * (wu @ xv)
    np.testing.assert_allclose(fused.matmul(xv), ref_v, rtol=2e-4, atol=2e-3)
    fallback = qm.FusedGateUp(wg, wu)
    np.testing.assert_allclose(fallback.matmul(x), ref, rtol=1e-5, atol=1e-5)
    mixed = qm.FusedGateUp(_make_q6k(n_out=11, k_in=256, seed=3), up)
    wg6 = mixed.gate.dequant_rows(np.arange(11))
    ref_m = (x @ wg6.T / (1.0 + np.exp(-(x @ wg6.T)))) * (x @ wu.T)
    np.testing.assert_allclose(mixed.matmul(x), ref_m, rtol=2e-4, atol=2e-3)
