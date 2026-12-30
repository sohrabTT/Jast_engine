"""Direct quantized matvec kernels for Q4_K and Q6_K (NumPy prototype).

No full dequantization: blocks are unpacked once into 8-bit codes plus
precomputed per-subblock scales/min factors (kept in memory compactly), and
matvec/matmul run directly against those codes.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

_F32 = np.float32
_POOL: Optional[ThreadPoolExecutor] = None
_THREAD_MIN_ELEMS = 2_000_000
_PREFILL_BLOCK = 4
_PREFILL_DEQUANT_MIN_TOKENS = 80

try:
    from numba import njit, prange

    _HAVE_NUMBA = True
except Exception:
    _HAVE_NUMBA = False

if _HAVE_NUMBA:

    @njit(cache=True, fastmath=True, parallel=True)
    def _q4k_dequant_nb(q, scale, mins, out):
        n = q.shape[0]
        ng = q.shape[1]
        for r in prange(n):
            for j in range(ng):
                s = scale[r, j]
                m = mins[r, j]
                base = j * 32
                for k in range(32):
                    out[r, base + k] = np.float32(q[r, j, k]) * s - m

    @njit(cache=True, fastmath=True, parallel=True)
    def _q6k_dequant_nb(q, scale, out):
        n = q.shape[0]
        ng = q.shape[1]
        for r in prange(n):
            for j in range(ng):
                s = scale[r, j]
                base = j * 16
                for k in range(16):
                    out[r, base + k] = (np.float32(q[r, j, k]) - 32.0) * s

    @njit(cache=True, fastmath=True, parallel=True)
    def _q4k_matvec4_nb(q, scale, mins, x, sx, out):
        n = q.shape[0]
        ng = q.shape[1]
        nb = n // 4
        for bi in prange(nb):
            r0 = bi * 4
            a0 = np.float32(0.0)
            a1 = np.float32(0.0)
            a2 = np.float32(0.0)
            a3 = np.float32(0.0)
            for j in range(ng):
                d0 = np.float32(0.0)
                d1 = np.float32(0.0)
                d2 = np.float32(0.0)
                d3 = np.float32(0.0)
                base = j * 32
                for k in range(32):
                    xv = x[base + k]
                    d0 += np.float32(q[r0, j, k]) * xv
                    d1 += np.float32(q[r0 + 1, j, k]) * xv
                    d2 += np.float32(q[r0 + 2, j, k]) * xv
                    d3 += np.float32(q[r0 + 3, j, k]) * xv
                sm = sx[j]
                a0 += d0 * scale[r0, j] - sm * mins[r0, j]
                a1 += d1 * scale[r0 + 1, j] - sm * mins[r0 + 1, j]
                a2 += d2 * scale[r0 + 2, j] - sm * mins[r0 + 2, j]
                a3 += d3 * scale[r0 + 3, j] - sm * mins[r0 + 3, j]
            out[r0] = a0
            out[r0 + 1] = a1
            out[r0 + 2] = a2
            out[r0 + 3] = a3
        for r in range(nb * 4, n):
            acc = np.float32(0.0)
            for j in range(ng):
                d = np.float32(0.0)
                base = j * 32
                for k in range(32):
                    d += np.float32(q[r, j, k]) * x[base + k]
                acc += d * scale[r, j] - sx[j] * mins[r, j]
            out[r] = acc

    @njit(cache=True, fastmath=True, parallel=True)
    def _q6k_matvec8_nb(q, scale, x, sx32, out):
        n = q.shape[0]
        ng = q.shape[1]
        nb = n // 8
        for bi in prange(nb):
            r0 = bi * 8
            a0 = np.float32(0.0)
            a1 = np.float32(0.0)
            a2 = np.float32(0.0)
            a3 = np.float32(0.0)
            a4 = np.float32(0.0)
            a5 = np.float32(0.0)
            a6 = np.float32(0.0)
            a7 = np.float32(0.0)
            for j in range(ng):
                d0 = np.float32(0.0)
                d1 = np.float32(0.0)
                d2 = np.float32(0.0)
                d3 = np.float32(0.0)
                d4 = np.float32(0.0)
                d5 = np.float32(0.0)
                d6 = np.float32(0.0)
                d7 = np.float32(0.0)
                base = j * 16
                for k in range(16):
                    xv = x[base + k]
                    d0 += np.float32(q[r0, j, k]) * xv
                    d1 += np.float32(q[r0 + 1, j, k]) * xv
                    d2 += np.float32(q[r0 + 2, j, k]) * xv
                    d3 += np.float32(q[r0 + 3, j, k]) * xv
                    d4 += np.float32(q[r0 + 4, j, k]) * xv
                    d5 += np.float32(q[r0 + 5, j, k]) * xv
                    d6 += np.float32(q[r0 + 6, j, k]) * xv
                    d7 += np.float32(q[r0 + 7, j, k]) * xv
                sm = sx32[j]
                a0 += (d0 - sm) * scale[r0, j]
                a1 += (d1 - sm) * scale[r0 + 1, j]
                a2 += (d2 - sm) * scale[r0 + 2, j]
                a3 += (d3 - sm) * scale[r0 + 3, j]
                a4 += (d4 - sm) * scale[r0 + 4, j]
                a5 += (d5 - sm) * scale[r0 + 5, j]
                a6 += (d6 - sm) * scale[r0 + 6, j]
                a7 += (d7 - sm) * scale[r0 + 7, j]
            out[r0] = a0
            out[r0 + 1] = a1
            out[r0 + 2] = a2
            out[r0 + 3] = a3
            out[r0 + 4] = a4
            out[r0 + 5] = a5
            out[r0 + 6] = a6
            out[r0 + 7] = a7
        for r in range(nb * 8, n):
            acc = np.float32(0.0)
            for j in range(ng):
                d = np.float32(0.0)
                base = j * 16
                for k in range(16):
                    d += np.float32(q[r, j, k]) * x[base + k]
                acc += (d - sx32[j]) * scale[r, j]
            out[r] = acc

    @njit(cache=True, fastmath=True, parallel=True)
    def _q4k_matmul4_nb(q, scale, mins, x, sx, out):
        """Four tokens against four output rows at once; out is (n_out, 4)."""
        n = q.shape[0]
        ng = q.shape[1]
        nb = n // 4
        for bi in prange(nb):
            r0 = bi * 4
            a = np.zeros((4, 4), dtype=np.float32)
            for j in range(ng):
                d = np.zeros((4, 4), dtype=np.float32)
                base = j * 32
                for k in range(32):
                    xv0 = x[0, base + k]
                    xv1 = x[1, base + k]
                    xv2 = x[2, base + k]
                    xv3 = x[3, base + k]
                    q0 = np.float32(q[r0, j, k])
                    q1 = np.float32(q[r0 + 1, j, k])
                    q2 = np.float32(q[r0 + 2, j, k])
                    q3 = np.float32(q[r0 + 3, j, k])
                    d[0, 0] += q0 * xv0
                    d[0, 1] += q0 * xv1
                    d[0, 2] += q0 * xv2
                    d[0, 3] += q0 * xv3
                    d[1, 0] += q1 * xv0
                    d[1, 1] += q1 * xv1
                    d[1, 2] += q1 * xv2
                    d[1, 3] += q1 * xv3
                    d[2, 0] += q2 * xv0
                    d[2, 1] += q2 * xv1
                    d[2, 2] += q2 * xv2
                    d[2, 3] += q2 * xv3
                    d[3, 0] += q3 * xv0
                    d[3, 1] += q3 * xv1
                    d[3, 2] += q3 * xv2
                    d[3, 3] += q3 * xv3
                sm0 = sx[0, j]
                sm1 = sx[1, j]
                sm2 = sx[2, j]
                sm3 = sx[3, j]
                for rr in range(4):
                    sc = scale[r0 + rr, j]
                    mn = mins[r0 + rr, j]
                    a[rr, 0] += d[rr, 0] * sc - sm0 * mn
                    a[rr, 1] += d[rr, 1] * sc - sm1 * mn
                    a[rr, 2] += d[rr, 2] * sc - sm2 * mn
                    a[rr, 3] += d[rr, 3] * sc - sm3 * mn
            for tt in range(4):
                out[r0, tt] = a[0, tt]
                out[r0 + 1, tt] = a[1, tt]
                out[r0 + 2, tt] = a[2, tt]
                out[r0 + 3, tt] = a[3, tt]
        for r in range(nb * 4, n):
            for t in range(4):
                acc = np.float32(0.0)
                for j in range(ng):
                    d = np.float32(0.0)
                    base = j * 32
                    for k in range(32):
                        d += np.float32(q[r, j, k]) * x[t, base + k]
                    acc += d * scale[r, j] - sx[t, j] * mins[r, j]
                out[r, t] = acc

    @njit(cache=True, fastmath=True, parallel=True)
    def _q4k_matmul_rows_nb(q, scale, mins, x, sx, out):
        """Row-blocked small-batch matmul; out is (n_out, T)."""
        n = q.shape[0]
        ng = q.shape[1]
        t_len = x.shape[0]
        nb = n // 4
        for bi in prange(nb):
            r0 = bi * 4
            for t in range(t_len):
                a0 = np.float32(0.0)
                a1 = np.float32(0.0)
                a2 = np.float32(0.0)
                a3 = np.float32(0.0)
                for j in range(ng):
                    d0 = np.float32(0.0)
                    d1 = np.float32(0.0)
                    d2 = np.float32(0.0)
                    d3 = np.float32(0.0)
                    base = j * 32
                    for k in range(32):
                        xv = x[t, base + k]
                        d0 += np.float32(q[r0, j, k]) * xv
                        d1 += np.float32(q[r0 + 1, j, k]) * xv
                        d2 += np.float32(q[r0 + 2, j, k]) * xv
                        d3 += np.float32(q[r0 + 3, j, k]) * xv
                    sm = sx[t, j]
                    a0 += d0 * scale[r0, j] - sm * mins[r0, j]
                    a1 += d1 * scale[r0 + 1, j] - sm * mins[r0 + 1, j]
                    a2 += d2 * scale[r0 + 2, j] - sm * mins[r0 + 2, j]
                    a3 += d3 * scale[r0 + 3, j] - sm * mins[r0 + 3, j]
                out[r0, t] = a0
                out[r0 + 1, t] = a1
                out[r0 + 2, t] = a2
                out[r0 + 3, t] = a3
        for r in range(nb * 4, n):
            for t in range(t_len):
                acc = np.float32(0.0)
                for j in range(ng):
                    d = np.float32(0.0)
                    base = j * 32
                    for k in range(32):
                        d += np.float32(q[r, j, k]) * x[t, base + k]
                    acc += d * scale[r, j] - sx[t, j] * mins[r, j]
                out[r, t] = acc

    @njit(cache=True, fastmath=True, parallel=True)
    def _q6k_matmul4_nb(q, scale, x, sx32, out):
        """Four tokens against four output rows at once; out is (n_out, 4)."""
        n = q.shape[0]
        ng = q.shape[1]
        nb = n // 4
        for bi in prange(nb):
            r0 = bi * 4
            a = np.zeros((4, 4), dtype=np.float32)
            for j in range(ng):
                d = np.zeros((4, 4), dtype=np.float32)
                base = j * 16
                for k in range(16):
                    xv0 = x[0, base + k]
                    xv1 = x[1, base + k]
                    xv2 = x[2, base + k]
                    xv3 = x[3, base + k]
                    q0 = np.float32(q[r0, j, k])
                    q1 = np.float32(q[r0 + 1, j, k])
                    q2 = np.float32(q[r0 + 2, j, k])
                    q3 = np.float32(q[r0 + 3, j, k])
                    d[0, 0] += q0 * xv0
                    d[0, 1] += q0 * xv1
                    d[0, 2] += q0 * xv2
                    d[0, 3] += q0 * xv3
                    d[1, 0] += q1 * xv0
                    d[1, 1] += q1 * xv1
                    d[1, 2] += q1 * xv2
                    d[1, 3] += q1 * xv3
                    d[2, 0] += q2 * xv0
                    d[2, 1] += q2 * xv1
                    d[2, 2] += q2 * xv2
                    d[2, 3] += q2 * xv3
                    d[3, 0] += q3 * xv0
                    d[3, 1] += q3 * xv1
                    d[3, 2] += q3 * xv2
                    d[3, 3] += q3 * xv3
                sm0 = sx32[0, j]
                sm1 = sx32[1, j]
                sm2 = sx32[2, j]
                sm3 = sx32[3, j]
                for rr in range(4):
                    sc = scale[r0 + rr, j]
                    a[rr, 0] += (d[rr, 0] - sm0) * sc
                    a[rr, 1] += (d[rr, 1] - sm1) * sc
                    a[rr, 2] += (d[rr, 2] - sm2) * sc
                    a[rr, 3] += (d[rr, 3] - sm3) * sc
            for tt in range(4):
                out[r0, tt] = a[0, tt]
                out[r0 + 1, tt] = a[1, tt]
                out[r0 + 2, tt] = a[2, tt]
                out[r0 + 3, tt] = a[3, tt]
        for r in range(nb * 4, n):
            for t in range(4):
                acc = np.float32(0.0)
                for j in range(ng):
                    d = np.float32(0.0)
                    base = j * 16
                    for k in range(16):
                        d += np.float32(q[r, j, k]) * x[t, base + k]
                    acc += (d - sx32[t, j]) * scale[r, j]
                out[r, t] = acc

    @njit(cache=True, fastmath=True, parallel=True)
    def _q6k_matmul_rows_nb(q, scale, x, sx32, out):
        """Row-blocked small-batch matmul; out is (n_out, T)."""
        n = q.shape[0]
        ng = q.shape[1]
        t_len = x.shape[0]
        nb = n // 4
        for bi in prange(nb):
            r0 = bi * 4
            for t in range(t_len):
                a0 = np.float32(0.0)
                a1 = np.float32(0.0)
                a2 = np.float32(0.0)
                a3 = np.float32(0.0)
                for j in range(ng):
                    d0 = np.float32(0.0)
                    d1 = np.float32(0.0)
                    d2 = np.float32(0.0)
                    d3 = np.float32(0.0)
                    base = j * 16
                    for k in range(16):
                        xv = x[t, base + k]
                        d0 += np.float32(q[r0, j, k]) * xv
                        d1 += np.float32(q[r0 + 1, j, k]) * xv
                        d2 += np.float32(q[r0 + 2, j, k]) * xv
                        d3 += np.float32(q[r0 + 3, j, k]) * xv
                    sm = sx32[t, j]
                    a0 += (d0 - sm) * scale[r0, j]
                    a1 += (d1 - sm) * scale[r0 + 1, j]
                    a2 += (d2 - sm) * scale[r0 + 2, j]
                    a3 += (d3 - sm) * scale[r0 + 3, j]
                out[r0, t] = a0
                out[r0 + 1, t] = a1
                out[r0 + 2, t] = a2
                out[r0 + 3, t] = a3
        for r in range(nb * 4, n):
            for t in range(t_len):
                acc = np.float32(0.0)
                for j in range(ng):
                    d = np.float32(0.0)
                    base = j * 16
                    for k in range(16):
                        d += np.float32(q[r, j, k]) * x[t, base + k]
                    acc += (d - sx32[t, j]) * scale[r, j]
                out[r, t] = acc

    @njit(cache=True, fastmath=True, parallel=True)
    def _q4k_gate_up_nb(qg, sg, mg, qu, su, mu, x, sx, out):
        n = qg.shape[0]
        ng = qg.shape[1]
        nb = n // 2
        for bi in prange(nb):
            r0 = bi * 2
            r1 = r0 + 1
            g0 = np.float32(0.0)
            g1 = np.float32(0.0)
            u0 = np.float32(0.0)
            u1 = np.float32(0.0)
            for j in range(ng):
                dg0 = np.float32(0.0)
                dg1 = np.float32(0.0)
                du0 = np.float32(0.0)
                du1 = np.float32(0.0)
                base = j * 32
                for k in range(32):
                    xv = x[base + k]
                    dg0 += np.float32(qg[r0, j, k]) * xv
                    dg1 += np.float32(qg[r1, j, k]) * xv
                    du0 += np.float32(qu[r0, j, k]) * xv
                    du1 += np.float32(qu[r1, j, k]) * xv
                sm = sx[j]
                g0 += dg0 * sg[r0, j] - sm * mg[r0, j]
                g1 += dg1 * sg[r1, j] - sm * mg[r1, j]
                u0 += du0 * su[r0, j] - sm * mu[r0, j]
                u1 += du1 * su[r1, j] - sm * mu[r1, j]
            out[r0] = (g0 / (1.0 + np.exp(-g0))) * u0
            out[r1] = (g1 / (1.0 + np.exp(-g1))) * u1
        if n % 2:
            r = n - 1
            g = np.float32(0.0)
            u = np.float32(0.0)
            for j in range(ng):
                dg = np.float32(0.0)
                du = np.float32(0.0)
                base = j * 32
                for k in range(32):
                    xv = x[base + k]
                    dg += np.float32(qg[r, j, k]) * xv
                    du += np.float32(qu[r, j, k]) * xv
                g += dg * sg[r, j] - sx[j] * mg[r, j]
                u += du * su[r, j] - sx[j] * mu[r, j]
            out[r] = (g / (1.0 + np.exp(-g))) * u


def _get_pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=max(2, min(4, os.cpu_count() or 2)))
    return _POOL


def _run_chunks(n: int, step: int, fn, threaded: bool):
    bounds = [(s, min(n, s + step)) for s in range(0, n, step)]
    if threaded and len(bounds) > 1:
        return _get_pool().map(fn, bounds)
    return (fn(b) for b in bounds)


class QuantQ4K:
    """Q4_K weight matrix (N, K): q codes 0..15, per-32-group scale/min."""

    type_name = "Q4_K"

    def __init__(self, raw: np.ndarray, n_out: int, k_in: int):
        raw = np.asarray(raw)
        nb = k_in // 256
        row_bytes = nb * 144
        if raw.ndim != 2 or raw.shape != (n_out, row_bytes):
            raise ValueError(f"Q4_K raw shape {raw.shape} != {(n_out, row_bytes)}")
        self.n_out = n_out
        self.k_in = k_in
        self.ng = k_in // 32  # 32-weight groups
        self.q = np.empty((n_out, self.ng, 32), dtype=np.uint8)
        self.scale = np.empty((n_out, self.ng), dtype=_F32)
        self.mins = np.empty((n_out, self.ng), dtype=_F32)

        chunk_rows = max(1, (8_000_000 // k_in))
        for s in range(0, n_out, chunk_rows):
            e = min(n_out, s + chunk_rows)
            r = raw[s:e].reshape(e - s, nb, 144)
            d = np.ascontiguousarray(r[:, :, 0:2]).view(np.float16).reshape(e - s, nb)
            dmin = np.ascontiguousarray(r[:, :, 2:4]).view(np.float16).reshape(e - s, nb)
            d = d.astype(_F32)
            dmin = dmin.astype(_F32)
            scal = r[:, :, 4:16].reshape(e - s, nb, 3, 4)
            a = scal[:, :, 0, :]
            m = scal[:, :, 1, :]
            md = scal[:, :, 2, :]
            scv = np.concatenate([a & 0x3F, (md & 0x0F) | ((a >> 2) & 0x30)], axis=-1)
            mnv = np.concatenate([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], axis=-1)
            self.scale[s:e] = (d[:, :, None] * scv.astype(_F32)).reshape(e - s, self.ng)
            self.mins[s:e] = (dmin[:, :, None] * mnv.astype(_F32)).reshape(e - s, self.ng)
            qs4 = r[:, :, 16:144].reshape(e - s, nb, 4, 32)
            q = self.q[s:e].reshape(e - s, nb, 4, 2, 32)
            q[:, :, :, 0, :] = qs4 & 0x0F
            q[:, :, :, 1, :] = qs4 >> 4

    def _matvec1(self, x: np.ndarray) -> np.ndarray:
        ng = self.ng
        xg = x.reshape(ng, 32)
        sx = xg.sum(axis=-1)
        n = self.n_out
        step = max(64, 512 if ng <= 64 else 256)
        threaded = n * self.k_in >= _THREAD_MIN_ELEMS

        def work(se):
            s, e = se
            qf = self.q[s:e].reshape(e - s, ng * 32).astype(_F32).reshape(e - s, ng, 32)
            dots = np.einsum("rjk,jk->rj", qf, xg)
            out = (dots * self.scale[s:e]).sum(axis=-1)
            out -= (sx[None, :] * self.mins[s:e]).sum(axis=-1)
            return s, e, out

        y = np.empty(n, dtype=_F32)
        for s, e, v in _run_chunks(n, step, work, threaded):
            y[s:e] = v
        return y

    def _matmul_rows(self, x: np.ndarray, step: int) -> np.ndarray:
        """Dequantize row-chunks to fp32 and use BLAS GEMM for multi-token input."""
        T = x.shape[0]
        n = self.n_out
        k = self.k_in
        ng = self.ng
        out = np.empty((T, n), dtype=_F32)
        threaded = n * k * T >= _THREAD_MIN_ELEMS

        def work(se):
            s, e = se
            qf = self.q[s:e].astype(_F32)
            w = qf * self.scale[s:e, :, None] - self.mins[s:e, :, None]
            w = w.reshape(e - s, k)
            return s, e, x @ w.T

        for s, e, v in _run_chunks(n, step, work, threaded):
            out[:, s:e] = v
        return out

    def _matmul_small(self, x: np.ndarray) -> np.ndarray:
        T = x.shape[0]
        ng = self.ng
        Xg = x.reshape(T, ng, 32)
        sx = Xg.sum(axis=-1)
        n = self.n_out
        out = np.empty((T, n), dtype=_F32)
        threaded = n * self.k_in * T >= _THREAD_MIN_ELEMS

        def work(se):
            s, e = se
            qf = self.q[s:e].reshape(e - s, ng * 32).astype(_F32).reshape(e - s, ng, 32)
            acc = np.empty((T, e - s), dtype=_F32)
            for t in range(T):
                dots = np.einsum("rjk,jk->rj", qf, Xg[t])
                acc[t] = (dots * self.scale[s:e]).sum(axis=-1)
                acc[t] -= (sx[t][None, :] * self.mins[s:e]).sum(axis=-1)
            return s, e, acc

        for s, e, v in _run_chunks(n, 512, work, threaded):
            out[:, s:e] = v
        return out

    def matmul(self, x: np.ndarray) -> np.ndarray:
        if _HAVE_NUMBA:
            xc = np.ascontiguousarray(x, dtype=_F32)
            if xc.ndim == 1:
                sx = xc.reshape(self.ng, 32).sum(axis=-1).astype(_F32)
                out = np.empty(self.n_out, dtype=_F32)
                _q4k_matvec4_nb(self.q, self.scale, self.mins, xc, sx, out)
                return out
            if xc.ndim != 2:
                raise ValueError(f"expected 1D or 2D input, got shape {xc.shape}")
            t = xc.shape[0]
            if t == 0:
                return np.empty((0, self.n_out), dtype=_F32)
            if t == 1:
                sx = xc[0].reshape(self.ng, 32).sum(axis=-1).astype(_F32)
                out = np.empty(self.n_out, dtype=_F32)
                _q4k_matvec4_nb(self.q, self.scale, self.mins, xc[0], sx, out)
                return out[None, :]
            if t >= _PREFILL_DEQUANT_MIN_TOKENS:
                w = np.empty((self.n_out, self.k_in), dtype=_F32)
                _q4k_dequant_nb(self.q, self.scale, self.mins, w)
                return xc @ w.T

            sx = xc.reshape(t, self.ng, 32).sum(axis=-1).astype(_F32)
            out = np.empty((t, self.n_out), dtype=_F32)
            full = (t // _PREFILL_BLOCK) * _PREFILL_BLOCK
            if full:
                chunk = np.empty((self.n_out, _PREFILL_BLOCK), dtype=_F32)
                for s in range(0, full, _PREFILL_BLOCK):
                    _q4k_matmul4_nb(
                        self.q, self.scale, self.mins,
                        xc[s:s + _PREFILL_BLOCK], sx[s:s + _PREFILL_BLOCK], chunk,
                    )
                    out[s:s + _PREFILL_BLOCK] = chunk.T
            rem = t - full
            if rem == 1:
                vec = np.empty(self.n_out, dtype=_F32)
                _q4k_matvec4_nb(self.q, self.scale, self.mins, xc[full], sx[full], vec)
                out[full] = vec
            elif rem > 1:
                tail = np.empty((self.n_out, rem), dtype=_F32)
                _q4k_matmul_rows_nb(
                    self.q, self.scale, self.mins, xc[full:], sx[full:], tail,
                )
                out[full:] = tail.T
            return out
        if x.ndim == 1:
            return self._matvec1(x)
        t = x.shape[0]
        if t == 1:
            return self._matvec1(x[0])[None, :]
        if t <= 10:
            return self._matmul_small(x)
        threads = max(2, min(4, os.cpu_count() or 2))
        step = max(32, (self.n_out + threads * 4 - 1) // (threads * 4))
        return self._matmul_rows(x, step)

    def dequant_rows(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        q = self.q[ids].astype(_F32)  # (n, ng, 32)
        return (q * self.scale[ids, :, None] - self.mins[ids, :, None]).reshape(len(ids), self.k_in)


class QuantQ6K:
    """Q6_K weight matrix (N, K): q codes 0..63 (offset 32), per-16 scale."""

    type_name = "Q6_K"

    def __init__(self, raw: np.ndarray, n_out: int, k_in: int):
        raw = np.asarray(raw)
        nb = k_in // 256
        row_bytes = nb * 210
        if raw.ndim != 2 or raw.shape != (n_out, row_bytes):
            raise ValueError(f"Q6_K raw shape {raw.shape} != {(n_out, row_bytes)}")
        self.n_out = n_out
        self.k_in = k_in
        self.ng = k_in // 16
        self.q = np.empty((n_out, self.ng, 16), dtype=np.uint8)
        self.scale = np.empty((n_out, self.ng), dtype=_F32)

        chunk_rows = max(1, (8_000_000 // k_in))
        for s in range(0, n_out, chunk_rows):
            e = min(n_out, s + chunk_rows)
            R = e - s
            r = raw[s:e].reshape(R, nb, 210)
            ql = r[:, :, 0:128].reshape(R, nb, 2, 64)
            qh = r[:, :, 128:192].reshape(R, nb, 2, 32)
            scales = r[:, :, 192:208].copy().view(np.int8).astype(_F32)
            d = np.ascontiguousarray(r[:, :, 208:210]).view(np.float16).reshape(R, nb).astype(_F32)
            ql_v = np.empty((R, nb, 2, 2, 64), dtype=np.uint8)
            ql_v[:, :, :, 0, :] = ql & 0x0F
            ql_v[:, :, :, 1, :] = ql >> 4
            ql_v = ql_v.reshape(R, nb, 8, 32)
            qh_v = np.empty((R, nb, 2, 4, 32), dtype=np.uint8)
            for shift in range(4):
                qh_v[:, :, :, shift, :] = (qh >> (2 * shift)) & 0x03
            qh_v = qh_v.reshape(R, nb, 8, 32)
            qv = (ql_v | (qh_v << 4)).reshape(R, self.ng, 16)
            self.q[s:e] = qv
            self.scale[s:e] = (d[:, :, None] * scales).reshape(R, self.ng)

    def _matvec1(self, x: np.ndarray) -> np.ndarray:
        ng = self.ng
        xg = x.reshape(ng, 16)
        sx = xg.sum(axis=-1)
        n = self.n_out
        step = max(64, 1024 if ng <= 128 else 512)
        threaded = n * self.k_in >= _THREAD_MIN_ELEMS

        def work(se):
            s, e = se
            qf = self.q[s:e].reshape(e - s, ng * 16).astype(_F32).reshape(e - s, ng, 16)
            dots = np.einsum("rjk,jk->rj", qf, xg)
            dots -= 32.0 * sx[None, :]
            return s, e, (dots * self.scale[s:e]).sum(axis=-1)

        y = np.empty(n, dtype=_F32)
        for s, e, v in _run_chunks(n, step, work, threaded):
            y[s:e] = v
        return y

    def _matmul_rows(self, x: np.ndarray, step: int) -> np.ndarray:
        T = x.shape[0]
        n = self.n_out
        k = self.k_in
        out = np.empty((T, n), dtype=_F32)
        threaded = n * k * T >= _THREAD_MIN_ELEMS

        def work(se):
            s, e = se
            qf = self.q[s:e].astype(_F32) - 32.0
            w = (qf * self.scale[s:e, :, None]).reshape(e - s, k)
            return s, e, x @ w.T

        for s, e, v in _run_chunks(n, step, work, threaded):
            out[:, s:e] = v
        return out

    def _matmul_small(self, x: np.ndarray) -> np.ndarray:
        T = x.shape[0]
        ng = self.ng
        Xg = x.reshape(T, ng, 16)
        sx = Xg.sum(axis=-1)
        n = self.n_out
        out = np.empty((T, n), dtype=_F32)
        threaded = n * self.k_in * T >= _THREAD_MIN_ELEMS

        def work(se):
            s, e = se
            qf = self.q[s:e].reshape(e - s, ng * 16).astype(_F32).reshape(e - s, ng, 16)
            acc = np.empty((T, e - s), dtype=_F32)
            for t in range(T):
                dots = np.einsum("rjk,jk->rj", qf, Xg[t])
                dots -= 32.0 * sx[t][None, :]
                acc[t] = (dots * self.scale[s:e]).sum(axis=-1)
            return s, e, acc

        for s, e, v in _run_chunks(n, 512, work, threaded):
            out[:, s:e] = v
        return out

    def matmul(self, x: np.ndarray) -> np.ndarray:
        if _HAVE_NUMBA:
            xc = np.ascontiguousarray(x, dtype=_F32)
            if xc.ndim == 1:
                sx32 = (xc.reshape(self.ng, 16).sum(axis=-1) * 32.0).astype(_F32)
                out = np.empty(self.n_out, dtype=_F32)
                _q6k_matvec8_nb(self.q, self.scale, xc, sx32, out)
                return out
            if xc.ndim != 2:
                raise ValueError(f"expected 1D or 2D input, got shape {xc.shape}")
            t = xc.shape[0]
            if t == 0:
                return np.empty((0, self.n_out), dtype=_F32)
            if t == 1:
                sx32 = (xc[0].reshape(self.ng, 16).sum(axis=-1) * 32.0).astype(_F32)
                out = np.empty(self.n_out, dtype=_F32)
                _q6k_matvec8_nb(self.q, self.scale, xc[0], sx32, out)
                return out[None, :]
            if t >= _PREFILL_DEQUANT_MIN_TOKENS:
                w = np.empty((self.n_out, self.k_in), dtype=_F32)
                _q6k_dequant_nb(self.q, self.scale, w)
                return xc @ w.T

            sx32 = (xc.reshape(t, self.ng, 16).sum(axis=-1) * 32.0).astype(_F32)
            out = np.empty((t, self.n_out), dtype=_F32)
            full = (t // _PREFILL_BLOCK) * _PREFILL_BLOCK
            if full:
                chunk = np.empty((self.n_out, _PREFILL_BLOCK), dtype=_F32)
                for s in range(0, full, _PREFILL_BLOCK):
                    _q6k_matmul4_nb(
                        self.q, self.scale,
                        xc[s:s + _PREFILL_BLOCK], sx32[s:s + _PREFILL_BLOCK], chunk,
                    )
                    out[s:s + _PREFILL_BLOCK] = chunk.T
            rem = t - full
            if rem == 1:
                vec = np.empty(self.n_out, dtype=_F32)
                _q6k_matvec8_nb(self.q, self.scale, xc[full], sx32[full], vec)
                out[full] = vec
            elif rem > 1:
                tail = np.empty((self.n_out, rem), dtype=_F32)
                _q6k_matmul_rows_nb(
                    self.q, self.scale, xc[full:], sx32[full:], tail,
                )
                out[full:] = tail.T
            return out
        if x.ndim == 1:
            return self._matvec1(x)
        t = x.shape[0]
        if t == 1:
            return self._matvec1(x[0])[None, :]
        if t <= 10:
            return self._matmul_small(x)
        threads = max(2, min(4, os.cpu_count() or 2))
        step = max(32, (self.n_out + threads * 4 - 1) // (threads * 4))
        return self._matmul_rows(x, step)

    def dequant_rows(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        q = self.q[ids].astype(_F32)
        return ((q - 32.0) * self.scale[ids, :, None]).reshape(len(ids), self.k_in)



class FusedGateUp:
    """Fused silu(gate(x)) * up(x) for Q4_K FFN projections (decode fast path)."""

    def __init__(self, gate, up):
        self.gate = gate
        self.up = up
        self.fused = isinstance(gate, QuantQ4K) and isinstance(up, QuantQ4K)
        if self.fused:
            self.n_out = gate.n_out
            self.k_in = gate.k_in
            self.ng = gate.ng
        else:
            if hasattr(gate, "n_out"):
                n_out = gate.n_out
                k_in = gate.k_in
            else:
                n_out, k_in = gate.shape[0], gate.shape[1]
            self.n_out = int(n_out)
            self.k_in = int(k_in)

    @staticmethod
    def _project(w, x: np.ndarray) -> np.ndarray:
        if hasattr(w, "matmul"):
            return w.matmul(x)
        return (x @ w.T).astype(_F32, copy=False)

    def matmul(self, x: np.ndarray) -> np.ndarray:
        xc = np.ascontiguousarray(x, dtype=_F32)
        if _HAVE_NUMBA and self.fused and (xc.ndim == 1 or (xc.ndim == 2 and xc.shape[0] == 1)):
            xv = xc if xc.ndim == 1 else xc[0]
            sx = xv.reshape(self.ng, 32).sum(axis=-1).astype(_F32)
            out = np.empty(self.n_out, dtype=_F32)
            _q4k_gate_up_nb(
                self.gate.q, self.gate.scale, self.gate.mins,
                self.up.q, self.up.scale, self.up.mins,
                xv, sx, out,
            )
            return out if xc.ndim == 1 else out[None, :]
        g = self._project(self.gate, xc)
        u = self._project(self.up, xc)
        return (g / (1.0 + np.exp(-g))) * u


def quant_from_gguf(tensor):
    """Build a direct-quantized matrix from a gguf tensor (Q4_K/Q6_K)."""
    import gguf

    tt = tensor.tensor_type
    shape = tuple(int(x) for x in reversed(tensor.shape))  # logical (N, K)
    if tt == gguf.GGMLQuantizationType.Q4_K:
        return QuantQ4K(tensor.data, shape[0], shape[1])
    if tt == gguf.GGMLQuantizationType.Q6_K:
        return QuantQ6K(tensor.data, shape[0], shape[1])
    raise ValueError(f"Unsupported quantized type: {tt}")
