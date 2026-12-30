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
_F16_LUT = np.arange(65536, dtype=np.uint16).view(np.float16).astype(_F32)

try:
    from numba import njit, prange

    _HAVE_NUMBA = True
except Exception:
    _HAVE_NUMBA = False

if _HAVE_NUMBA:

    @njit(cache=True, parallel=True)
    def _q4k_unpack_nb(raw_u8, raw_u16, f16_lut, q, scale, mins):
        n = q.shape[0]
        ng = q.shape[1]
        nb = ng // 8
        for r in prange(n):
            for b in range(nb):
                d = f16_lut[raw_u16[r, b * 72]]
                dm = f16_lut[raw_u16[r, b * 72 + 1]]
                bo = b * 144
                a0 = raw_u8[r, bo + 4]
                a1 = raw_u8[r, bo + 5]
                a2 = raw_u8[r, bo + 6]
                a3 = raw_u8[r, bo + 7]
                m0 = raw_u8[r, bo + 8]
                m1 = raw_u8[r, bo + 9]
                m2 = raw_u8[r, bo + 10]
                m3 = raw_u8[r, bo + 11]
                d0 = raw_u8[r, bo + 12]
                d1 = raw_u8[r, bo + 13]
                d2 = raw_u8[r, bo + 14]
                d3 = raw_u8[r, bo + 15]
                gi = b * 8
                scale[r, gi] = np.float32(a0 & 63) * d
                scale[r, gi + 1] = np.float32(a1 & 63) * d
                scale[r, gi + 2] = np.float32(a2 & 63) * d
                scale[r, gi + 3] = np.float32(a3 & 63) * d
                scale[r, gi + 4] = np.float32((d0 & 15) | ((a0 >> 2) & 48)) * d
                scale[r, gi + 5] = np.float32((d1 & 15) | ((a1 >> 2) & 48)) * d
                scale[r, gi + 6] = np.float32((d2 & 15) | ((a2 >> 2) & 48)) * d
                scale[r, gi + 7] = np.float32((d3 & 15) | ((a3 >> 2) & 48)) * d
                mins[r, gi] = np.float32(m0 & 63) * dm
                mins[r, gi + 1] = np.float32(m1 & 63) * dm
                mins[r, gi + 2] = np.float32(m2 & 63) * dm
                mins[r, gi + 3] = np.float32(m3 & 63) * dm
                mins[r, gi + 4] = np.float32((d0 >> 4) | ((m0 >> 2) & 48)) * dm
                mins[r, gi + 5] = np.float32((d1 >> 4) | ((m1 >> 2) & 48)) * dm
                mins[r, gi + 6] = np.float32((d2 >> 4) | ((m2 >> 2) & 48)) * dm
                mins[r, gi + 7] = np.float32((d3 >> 4) | ((m3 >> 2) & 48)) * dm
                qo = bo + 16
                for c in range(4):
                    qg = gi + c * 2
                    for k in range(32):
                        byte = raw_u8[r, qo + c * 32 + k]
                        q[r, qg, k] = byte & 15
                        q[r, qg + 1, k] = byte >> 4

    @njit(cache=True, parallel=True)
    def _q6k_unpack_nb(raw_u8, raw_u16, f16_lut, q, scale):
        n = q.shape[0]
        ng = q.shape[1]
        nb = ng // 16
        for r in prange(n):
            for b in range(nb):
                bo = b * 210
                d = f16_lut[raw_u16[r, b * 105 + 104]]
                for s in range(16):
                    rawv = raw_u8[r, bo + 192 + s]
                    sv = np.int32(rawv)
                    if sv >= 128:
                        sv -= 256
                    scale[r, b * 16 + s] = np.float32(sv) * d
                for h in range(2):
                    for g in range(4):
                        g32 = h * 4 + g
                        ql_off = bo + h * 64 + (g % 2) * 32
                        nib_shift = 4 if (g // 2) else 0
                        qh_off = bo + 128 + h * 32
                        sh = 2 * g
                        for k32 in range(32):
                            qlb = raw_u8[r, ql_off + k32]
                            low = (qlb >> nib_shift) & 15
                            qhb = raw_u8[r, qh_off + k32]
                            high = (qhb >> sh) & 3
                            g16 = g32 * 2 + (k32 // 16)
                            kk = k32 % 16
                            q[r, b * 16 + g16, kk] = low | (high << 4)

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
    def _q4k_matvec8_nb(q, scale, mins, x, sx, out):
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
                base = j * 32
                for k in range(32):
                    xv = x[base + k]
                    d0 += np.float32(q[r0, j, k]) * xv
                    d1 += np.float32(q[r0 + 1, j, k]) * xv
                    d2 += np.float32(q[r0 + 2, j, k]) * xv
                    d3 += np.float32(q[r0 + 3, j, k]) * xv
                    d4 += np.float32(q[r0 + 4, j, k]) * xv
                    d5 += np.float32(q[r0 + 5, j, k]) * xv
                    d6 += np.float32(q[r0 + 6, j, k]) * xv
                    d7 += np.float32(q[r0 + 7, j, k]) * xv
                sm = sx[j]
                a0 += d0 * scale[r0, j] - sm * mins[r0, j]
                a1 += d1 * scale[r0 + 1, j] - sm * mins[r0 + 1, j]
                a2 += d2 * scale[r0 + 2, j] - sm * mins[r0 + 2, j]
                a3 += d3 * scale[r0 + 3, j] - sm * mins[r0 + 3, j]
                a4 += d4 * scale[r0 + 4, j] - sm * mins[r0 + 4, j]
                a5 += d5 * scale[r0 + 5, j] - sm * mins[r0 + 5, j]
                a6 += d6 * scale[r0 + 6, j] - sm * mins[r0 + 6, j]
                a7 += d7 * scale[r0 + 7, j] - sm * mins[r0 + 7, j]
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
                base = j * 32
                for k in range(32):
                    d += np.float32(q[r, j, k]) * x[base + k]
                acc += d * scale[r, j] - sx[j] * mins[r, j]
            out[r] = acc

    @njit(cache=True, fastmath=True, parallel=True)
    def _q6k_matvec8_nb(qp, scale, x, sx32, out):
        """8-row Q6_K matvec; qp is q reshaped to (n_out, ng//2, 32)."""
        n = qp.shape[0]
        npair = qp.shape[1]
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
            for p in range(npair):
                j0 = 2 * p
                j1 = j0 + 1
                sm0 = sx32[j0]
                sm1 = sx32[j1]
                da0 = np.float32(0.0)
                da1 = np.float32(0.0)
                da2 = np.float32(0.0)
                da3 = np.float32(0.0)
                da4 = np.float32(0.0)
                da5 = np.float32(0.0)
                da6 = np.float32(0.0)
                da7 = np.float32(0.0)
                db0 = np.float32(0.0)
                db1 = np.float32(0.0)
                db2 = np.float32(0.0)
                db3 = np.float32(0.0)
                db4 = np.float32(0.0)
                db5 = np.float32(0.0)
                db6 = np.float32(0.0)
                db7 = np.float32(0.0)
                base = p * 32
                for k in range(16):
                    xv0 = x[base + k]
                    xv1 = x[base + 16 + k]
                    da0 += np.float32(qp[r0, p, k]) * xv0
                    da1 += np.float32(qp[r0 + 1, p, k]) * xv0
                    da2 += np.float32(qp[r0 + 2, p, k]) * xv0
                    da3 += np.float32(qp[r0 + 3, p, k]) * xv0
                    da4 += np.float32(qp[r0 + 4, p, k]) * xv0
                    da5 += np.float32(qp[r0 + 5, p, k]) * xv0
                    da6 += np.float32(qp[r0 + 6, p, k]) * xv0
                    da7 += np.float32(qp[r0 + 7, p, k]) * xv0
                    db0 += np.float32(qp[r0, p, 16 + k]) * xv1
                    db1 += np.float32(qp[r0 + 1, p, 16 + k]) * xv1
                    db2 += np.float32(qp[r0 + 2, p, 16 + k]) * xv1
                    db3 += np.float32(qp[r0 + 3, p, 16 + k]) * xv1
                    db4 += np.float32(qp[r0 + 4, p, 16 + k]) * xv1
                    db5 += np.float32(qp[r0 + 5, p, 16 + k]) * xv1
                    db6 += np.float32(qp[r0 + 6, p, 16 + k]) * xv1
                    db7 += np.float32(qp[r0 + 7, p, 16 + k]) * xv1
                a0 += (da0 - sm0) * scale[r0, j0] + (db0 - sm1) * scale[r0, j1]
                a1 += (da1 - sm0) * scale[r0 + 1, j0] + (db1 - sm1) * scale[r0 + 1, j1]
                a2 += (da2 - sm0) * scale[r0 + 2, j0] + (db2 - sm1) * scale[r0 + 2, j1]
                a3 += (da3 - sm0) * scale[r0 + 3, j0] + (db3 - sm1) * scale[r0 + 3, j1]
                a4 += (da4 - sm0) * scale[r0 + 4, j0] + (db4 - sm1) * scale[r0 + 4, j1]
                a5 += (da5 - sm0) * scale[r0 + 5, j0] + (db5 - sm1) * scale[r0 + 5, j1]
                a6 += (da6 - sm0) * scale[r0 + 6, j0] + (db6 - sm1) * scale[r0 + 6, j1]
                a7 += (da7 - sm0) * scale[r0 + 7, j0] + (db7 - sm1) * scale[r0 + 7, j1]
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
            for p in range(npair):
                j0 = 2 * p
                j1 = j0 + 1
                da = np.float32(0.0)
                db = np.float32(0.0)
                base = p * 32
                for k in range(16):
                    da += np.float32(qp[r, p, k]) * x[base + k]
                    db += np.float32(qp[r, p, 16 + k]) * x[base + 16 + k]
                acc += (da - sx32[j0]) * scale[r, j0]
                acc += (db - sx32[j1]) * scale[r, j1]
            out[r] = acc

    @njit(cache=True, fastmath=True, parallel=True)
    def _q4k_matmul4_nb(q, scale, mins, x, sx, out):
        """Tiled prefill matmul (T multiple of 4): reuse a q block across all tokens.

        out is (n_out, T). Each thread owns four output rows and keeps their
        quantized block hot in cache while iterating over all token groups.
        """
        n = q.shape[0]
        ng = q.shape[1]
        T = x.shape[0]
        nb = n // 4
        for bi in prange(nb):
            r0 = bi * 4
            for t0 in range(0, T, 4):
                a = np.zeros((4, 4), dtype=np.float32)
                for j in range(ng):
                    d = np.zeros((4, 4), dtype=np.float32)
                    base = j * 32
                    for k in range(32):
                        xv0 = x[t0, base + k]
                        xv1 = x[t0 + 1, base + k]
                        xv2 = x[t0 + 2, base + k]
                        xv3 = x[t0 + 3, base + k]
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
                    sm0 = sx[t0, j]
                    sm1 = sx[t0 + 1, j]
                    sm2 = sx[t0 + 2, j]
                    sm3 = sx[t0 + 3, j]
                    for rr in range(4):
                        sc = scale[r0 + rr, j]
                        mn = mins[r0 + rr, j]
                        a[rr, 0] += d[rr, 0] * sc - sm0 * mn
                        a[rr, 1] += d[rr, 1] * sc - sm1 * mn
                        a[rr, 2] += d[rr, 2] * sc - sm2 * mn
                        a[rr, 3] += d[rr, 3] * sc - sm3 * mn
                for tt in range(4):
                    out[r0, t0 + tt] = a[0, tt]
                    out[r0 + 1, t0 + tt] = a[1, tt]
                    out[r0 + 2, t0 + tt] = a[2, tt]
                    out[r0 + 3, t0 + tt] = a[3, tt]
        for r in range(nb * 4, n):
            for t0 in range(0, T, 4):
                for tt in range(4):
                    t = t0 + tt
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
        """Tiled prefill matmul (T multiple of 4); out is (n_out, T)."""
        n = q.shape[0]
        ng = q.shape[1]
        T = x.shape[0]
        nb = n // 4
        for bi in prange(nb):
            r0 = bi * 4
            for t0 in range(0, T, 4):
                a = np.zeros((4, 4), dtype=np.float32)
                for j in range(ng):
                    d = np.zeros((4, 4), dtype=np.float32)
                    base = j * 16
                    for k in range(16):
                        xv0 = x[t0, base + k]
                        xv1 = x[t0 + 1, base + k]
                        xv2 = x[t0 + 2, base + k]
                        xv3 = x[t0 + 3, base + k]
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
                    sm0 = sx32[t0, j]
                    sm1 = sx32[t0 + 1, j]
                    sm2 = sx32[t0 + 2, j]
                    sm3 = sx32[t0 + 3, j]
                    for rr in range(4):
                        sc = scale[r0 + rr, j]
                        a[rr, 0] += (d[rr, 0] - sm0) * sc
                        a[rr, 1] += (d[rr, 1] - sm1) * sc
                        a[rr, 2] += (d[rr, 2] - sm2) * sc
                        a[rr, 3] += (d[rr, 3] - sm3) * sc
                for tt in range(4):
                    out[r0, t0 + tt] = a[0, tt]
                    out[r0 + 1, t0 + tt] = a[1, tt]
                    out[r0 + 2, t0 + tt] = a[2, tt]
                    out[r0 + 3, t0 + tt] = a[3, tt]
        for r in range(nb * 4, n):
            for t0 in range(0, T, 4):
                for tt in range(4):
                    t = t0 + tt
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
        nb = n // 4
        for bi in prange(nb):
            r0 = bi * 4
            g0 = np.float32(0.0)
            g1 = np.float32(0.0)
            g2 = np.float32(0.0)
            g3 = np.float32(0.0)
            u0 = np.float32(0.0)
            u1 = np.float32(0.0)
            u2 = np.float32(0.0)
            u3 = np.float32(0.0)
            for j in range(ng):
                dg0 = np.float32(0.0)
                dg1 = np.float32(0.0)
                dg2 = np.float32(0.0)
                dg3 = np.float32(0.0)
                du0 = np.float32(0.0)
                du1 = np.float32(0.0)
                du2 = np.float32(0.0)
                du3 = np.float32(0.0)
                base = j * 32
                for k in range(32):
                    xv = x[base + k]
                    dg0 += np.float32(qg[r0, j, k]) * xv
                    dg1 += np.float32(qg[r0 + 1, j, k]) * xv
                    dg2 += np.float32(qg[r0 + 2, j, k]) * xv
                    dg3 += np.float32(qg[r0 + 3, j, k]) * xv
                    du0 += np.float32(qu[r0, j, k]) * xv
                    du1 += np.float32(qu[r0 + 1, j, k]) * xv
                    du2 += np.float32(qu[r0 + 2, j, k]) * xv
                    du3 += np.float32(qu[r0 + 3, j, k]) * xv
                sm = sx[j]
                g0 += dg0 * sg[r0, j] - sm * mg[r0, j]
                g1 += dg1 * sg[r0 + 1, j] - sm * mg[r0 + 1, j]
                g2 += dg2 * sg[r0 + 2, j] - sm * mg[r0 + 2, j]
                g3 += dg3 * sg[r0 + 3, j] - sm * mg[r0 + 3, j]
                u0 += du0 * su[r0, j] - sm * mu[r0, j]
                u1 += du1 * su[r0 + 1, j] - sm * mu[r0 + 1, j]
                u2 += du2 * su[r0 + 2, j] - sm * mu[r0 + 2, j]
                u3 += du3 * su[r0 + 3, j] - sm * mu[r0 + 3, j]
            out[r0] = (g0 / (1.0 + np.exp(-g0))) * u0
            out[r0 + 1] = (g1 / (1.0 + np.exp(-g1))) * u1
            out[r0 + 2] = (g2 / (1.0 + np.exp(-g2))) * u2
            out[r0 + 3] = (g3 / (1.0 + np.exp(-g3))) * u3
        for r in range(nb * 4, n):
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
        if n_out <= 0 or k_in <= 0 or k_in % 256 != 0:
            raise ValueError(f"Q4_K dimensions must be positive multiples of 256, got ({n_out}, {k_in})")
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

        if _HAVE_NUMBA:
            raw_c = np.ascontiguousarray(raw, dtype=np.uint8)
            raw_u16 = raw_c.view(np.uint16)
            _q4k_unpack_nb(raw_c, raw_u16, _F16_LUT, self.q, self.scale, self.mins)
            return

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
                _q4k_matvec8_nb(self.q, self.scale, self.mins, xc, sx, out)
                return out
            if xc.ndim != 2:
                raise ValueError(f"expected 1D or 2D input, got shape {xc.shape}")
            t = xc.shape[0]
            if t == 0:
                return np.empty((0, self.n_out), dtype=_F32)
            if t == 1:
                sx = xc[0].reshape(self.ng, 32).sum(axis=-1).astype(_F32)
                out = np.empty(self.n_out, dtype=_F32)
                _q4k_matvec8_nb(self.q, self.scale, self.mins, xc[0], sx, out)
                return out[None, :]
            if t >= _PREFILL_DEQUANT_MIN_TOKENS:
                w = np.empty((self.n_out, self.k_in), dtype=_F32)
                _q4k_dequant_nb(self.q, self.scale, self.mins, w)
                return xc @ w.T

            sx = xc.reshape(t, self.ng, 32).sum(axis=-1).astype(_F32)
            out = np.empty((t, self.n_out), dtype=_F32)
            full = (t // _PREFILL_BLOCK) * _PREFILL_BLOCK
            if full:
                batch = np.empty((self.n_out, full), dtype=_F32)
                _q4k_matmul4_nb(
                    self.q, self.scale, self.mins, xc[:full], sx[:full], batch,
                )
                out[:full] = batch.T
            rem = t - full
            if rem == 1:
                vec = np.empty(self.n_out, dtype=_F32)
                _q4k_matvec8_nb(self.q, self.scale, self.mins, xc[full], sx[full], vec)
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
        if n_out <= 0 or k_in <= 0 or k_in % 256 != 0:
            raise ValueError(f"Q6_K dimensions must be positive multiples of 256, got ({n_out}, {k_in})")
        nb = k_in // 256
        row_bytes = nb * 210
        if raw.ndim != 2 or raw.shape != (n_out, row_bytes):
            raise ValueError(f"Q6K raw shape {raw.shape} != {(n_out, row_bytes)}")
        self.n_out = n_out
        self.k_in = k_in
        self.ng = k_in // 16
        self.q = np.empty((n_out, self.ng, 16), dtype=np.uint8)
        self.scale = np.empty((n_out, self.ng), dtype=_F32)

        if _HAVE_NUMBA:
            raw_c = np.ascontiguousarray(raw, dtype=np.uint8)
            raw_u16 = raw_c.view(np.uint16)
            _q6k_unpack_nb(raw_c, raw_u16, _F16_LUT, self.q, self.scale)
            return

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
            q_pair = self.q.reshape(self.n_out, self.ng // 2, 32)
            if xc.ndim == 1:
                sx32 = (xc.reshape(self.ng, 16).sum(axis=-1) * 32.0).astype(_F32)
                out = np.empty(self.n_out, dtype=_F32)
                _q6k_matvec8_nb(q_pair, self.scale, xc, sx32, out)
                return out
            if xc.ndim != 2:
                raise ValueError(f"expected 1D or 2D input, got shape {xc.shape}")
            t = xc.shape[0]
            if t == 0:
                return np.empty((0, self.n_out), dtype=_F32)
            if t == 1:
                sx32 = (xc[0].reshape(self.ng, 16).sum(axis=-1) * 32.0).astype(_F32)
                out = np.empty(self.n_out, dtype=_F32)
                _q6k_matvec8_nb(q_pair, self.scale, xc[0], sx32, out)
                return out[None, :]
            if t >= _PREFILL_DEQUANT_MIN_TOKENS:
                w = np.empty((self.n_out, self.k_in), dtype=_F32)
                _q6k_dequant_nb(self.q, self.scale, w)
                return xc @ w.T

            sx32 = (xc.reshape(t, self.ng, 16).sum(axis=-1) * 32.0).astype(_F32)
            out = np.empty((t, self.n_out), dtype=_F32)
            full = (t // _PREFILL_BLOCK) * _PREFILL_BLOCK
            if full:
                batch = np.empty((self.n_out, full), dtype=_F32)
                _q6k_matmul4_nb(
                    self.q, self.scale, xc[:full], sx32[:full], batch,
                )
                out[:full] = batch.T
            rem = t - full
            if rem == 1:
                vec = np.empty(self.n_out, dtype=_F32)
                _q6k_matvec8_nb(q_pair, self.scale, xc[full], sx32[full], vec)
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


def warmup_kernels() -> bool:
    """Precompile Numba kernel specialisations with tiny synthetic inputs."""
    if not _HAVE_NUMBA:
        return False
    q4 = np.zeros((8, 8, 32), dtype=np.uint8)
    s4 = np.ones((8, 8), dtype=_F32)
    x1 = np.zeros(256, dtype=_F32)
    sx1 = np.zeros(8, dtype=_F32)
    out1 = np.zeros(8, dtype=_F32)
    _q4k_matvec8_nb(q4, s4, s4, x1, sx1, out1)
    x4 = np.zeros((4, 256), dtype=_F32)
    sx4 = np.zeros((4, 8), dtype=_F32)
    out4 = np.empty((8, 4), dtype=_F32)
    _q4k_matmul4_nb(q4, s4, s4, x4, sx4, out4)
    x2 = np.zeros((2, 256), dtype=_F32)
    sx2 = np.zeros((2, 8), dtype=_F32)
    out2 = np.empty((8, 2), dtype=_F32)
    _q4k_matmul_rows_nb(q4, s4, s4, x2, sx2, out2)
    _q4k_dequant_nb(q4, s4, s4, np.empty((8, 256), dtype=_F32))
    _q4k_gate_up_nb(q4, s4, s4, q4, s4, s4, x1, sx1, out1)
    q6 = np.zeros((8, 16, 16), dtype=np.uint8)
    q6p = q6.reshape(8, 8, 32)
    s6 = np.ones((8, 16), dtype=_F32)
    sx6 = np.zeros(16, dtype=_F32)
    _q6k_matvec8_nb(q6p, s6, x1, sx6, out1)
    sx64 = np.zeros((4, 16), dtype=_F32)
    out64 = np.empty((8, 4), dtype=_F32)
    _q6k_matmul4_nb(q6, s6, x4, sx64, out64)
    sx62 = np.zeros((2, 16), dtype=_F32)
    out62 = np.empty((8, 2), dtype=_F32)
    _q6k_matmul_rows_nb(q6, s6, x2, sx62, out62)
    _q6k_dequant_nb(q6, s6, np.empty((8, 256), dtype=_F32))
    return True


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
