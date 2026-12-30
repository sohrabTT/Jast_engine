"""Tests for fast GGUF loading, Numba unpack kernels, and incremental decoding."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from gguf.constants import GGUF_MAGIC, GGUF_VERSION, GGUFValueType, GGMLQuantizationType

from jast.gguf_fast import FastGGUFReader
from jast.gguf_tokenizer import IncrementalDecoder
from jast.ops import quant_matvec as qm
from jast.ops.nn import rms_norm


def _u32(v):
    return struct.pack("<I", int(v))


def _u64(v):
    return struct.pack("<Q", int(v))


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return _u64(len(b)) + b


def _kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _gguf_str(key) + _u32(vtype) + payload


def _build_gguf() -> bytes:
    kvs = []
    kvs.append(_kv("general.architecture", GGUFValueType.STRING, _gguf_str("lfm3")))
    kvs.append(_kv("general.alignment", GGUFValueType.UINT32, _u32(32)))
    kvs.append(_kv("lfm3.block_count", GGUFValueType.UINT32, _u32(24)))
    kvs.append(_kv("lfm3.attention.head_count_kv", GGUFValueType.ARRAY,
                   _u32(GGUFValueType.UINT32) + _u64(3) + _u32(0) + _u32(0) + _u32(4)))
    kvs.append(_kv("tokenizer.ggml.tokens", GGUFValueType.ARRAY,
                   _u32(GGUFValueType.STRING) + _u64(2) + _gguf_str("a") + _gguf_str("bb")))
    kvs.append(_kv("tokenizer.ggml.bos_token_id", GGUFValueType.UINT32, _u32(7)))
    kvs.append(_kv("tokenizer.chat_template", GGUFValueType.STRING, _gguf_str("{{ bos_token }}")))
    head = struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 1, len(kvs))
    body = b"".join(kvs)
    info = _gguf_str("test.weight") + _u32(2)
    info += struct.pack("<QQ", 3, 2)  # ggml dims ne0=3, ne1=2 -> logical (2, 3)
    info += _u32(GGMLQuantizationType.F32.value) + _u64(0)
    raw = head + body + info
    padding = (-len(raw)) % 32
    data = np.arange(1, 7, dtype=np.float32).reshape(2, 3).tobytes()
    return raw + b"\x00" * padding + data


def test_fast_gguf_reader_skips_heavy_arrays_and_reads_tensor(tmp_path):
    path = tmp_path / "mini.gguf"
    path.write_bytes(_build_gguf())
    reader = FastGGUFReader(str(path))
    assert reader.fields["general.architecture"].contents() == "lfm3"
    assert reader.fields["lfm3.block_count"].contents() == 24
    assert reader.fields["lfm3.attention.head_count_kv"].contents() == [0, 0, 4]
    assert reader.fields["tokenizer.ggml.bos_token_id"].contents() == 7
    assert "tokenizer.ggml.tokens" not in reader.fields
    tensor = reader.get_tensor("test.weight")
    assert tensor is not None
    assert tensor.tensor_type == GGMLQuantizationType.F32
    assert tuple(tensor.data.shape) == (2, 3)
    np.testing.assert_array_equal(tensor.data, np.arange(1, 7, dtype=np.float32).reshape(2, 3))


def _ref_q4k_unpack(raw, n_out, k_in):
    nb = k_in // 256
    ng = k_in // 32
    q = np.empty((n_out, ng, 32), dtype=np.uint8)
    scale = np.empty((n_out, ng), dtype=np.float32)
    mins = np.empty((n_out, ng), dtype=np.float32)
    r = raw.reshape(n_out, nb, 144)
    d = np.ascontiguousarray(r[:, :, 0:2]).view(np.float16).reshape(n_out, nb).astype(np.float32)
    dm = np.ascontiguousarray(r[:, :, 2:4]).view(np.float16).reshape(n_out, nb).astype(np.float32)
    scal = r[:, :, 4:16].reshape(n_out, nb, 3, 4)
    a, m, md = scal[:, :, 0, :], scal[:, :, 1, :], scal[:, :, 2, :]
    scv = np.concatenate([a & 0x3F, (md & 0x0F) | ((a >> 2) & 0x30)], axis=-1)
    mnv = np.concatenate([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], axis=-1)
    scale[:] = (d[:, :, None] * scv.astype(np.float32)).reshape(n_out, ng)
    mins[:] = (dm[:, :, None] * mnv.astype(np.float32)).reshape(n_out, ng)
    qs4 = r[:, :, 16:144].reshape(n_out, nb, 4, 32)
    qv = q.reshape(n_out, nb, 4, 2, 32)
    qv[:, :, :, 0, :] = qs4 & 0x0F
    qv[:, :, :, 1, :] = qs4 >> 4
    return q, scale, mins


def test_numba_q4k_unpack_matches_reference():
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 256, size=(2, 144), dtype=np.uint8)
    raw[:, 0:2] = np.array([1.0], dtype="<f2").view(np.uint8)
    raw[:, 2:4] = np.array([0.25], dtype="<f2").view(np.uint8)
    w = qm.QuantQ4K(raw, 2, 256)
    rq, rs, rm = _ref_q4k_unpack(raw, 2, 256)
    np.testing.assert_array_equal(w.q, rq)
    np.testing.assert_allclose(w.scale, rs, rtol=0, atol=0)
    np.testing.assert_allclose(w.mins, rm, rtol=0, atol=0)


def _ref_q6k_unpack(raw, n_out, k_in):
    nb = k_in // 256
    ng = k_in // 16
    q = np.empty((n_out, ng, 16), dtype=np.uint8)
    scales_out = np.empty((n_out, ng), dtype=np.float32)
    r = raw.reshape(n_out, nb, 210)
    ql = r[:, :, 0:128].reshape(n_out, nb, 2, 64)
    qh = r[:, :, 128:192].reshape(n_out, nb, 2, 32)
    scales = r[:, :, 192:208].copy().view(np.int8).astype(np.float32)
    d = np.ascontiguousarray(r[:, :, 208:210]).view(np.float16).reshape(n_out, nb).astype(np.float32)
    ql_v = np.empty((n_out, nb, 2, 2, 64), dtype=np.uint8)
    ql_v[:, :, :, 0, :] = ql & 0x0F
    ql_v[:, :, :, 1, :] = ql >> 4
    ql_v = ql_v.reshape(n_out, nb, 8, 32)
    qh_v = np.empty((n_out, nb, 2, 4, 32), dtype=np.uint8)
    for shift in range(4):
        qh_v[:, :, :, shift, :] = (qh >> (2 * shift)) & 0x03
    qh_v = qh_v.reshape(n_out, nb, 8, 32)
    q[:] = (ql_v | (qh_v << 4)).reshape(n_out, ng, 16)
    scales_out[:] = (d[:, :, None] * scales).reshape(n_out, ng)
    return q, scales_out


def test_numba_q6k_unpack_matches_reference():
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 256, size=(2, 210), dtype=np.uint8)
    raw[:, 208:210] = np.array([1.0], dtype="<f2").view(np.uint8)
    w = qm.QuantQ6K(raw, 2, 256)
    rq, rs = _ref_q6k_unpack(raw, 2, 256)
    np.testing.assert_array_equal(w.q, rq)
    np.testing.assert_allclose(w.scale, rs, rtol=0, atol=0)


class _FakeTokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, skip_special_tokens=False):
        data = b"".join(self.pieces[i] for i in ids)
        return data.decode("utf-8", errors="replace")


def test_rms_norm_matches_numpy():
    rng = np.random.default_rng(17)
    x = (rng.standard_normal((3, 5, 32)) * 1.7).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(32,)).astype(np.float32)
    eps = 1e-5
    out = rms_norm(x, w, eps)
    ref = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_incremental_decoder_holds_partial_utf8():
    # U+0627 = D8 A7; token 1 is its first byte, token 2 completes it.
    tok = _FakeTokenizer({1: b"\xd8", 2: b"\xa7", 3: b"ok"})
    dec = IncrementalDecoder(tok)
    assert dec.add(1) == ""
    assert dec.add(2) == "ا"
    assert dec.add(3) == "ok"
    assert dec.text == "اok"
    assert dec.finish() == ""
