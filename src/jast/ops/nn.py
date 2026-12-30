"""Small compiled neural-network ops shared by the LFM3 runtime."""

from __future__ import annotations

import numpy as np

_F32 = np.float32

try:
    from numba import njit

    _HAVE_NUMBA = True
except Exception:
    _HAVE_NUMBA = False

if _HAVE_NUMBA:

    @njit(cache=True, fastmath=True)
    def _rms_norm_nb(x, weight, eps, out):
        rows, dim = x.shape
        inv_dim = np.float32(1.0) / np.float32(dim)
        for r in range(rows):
            ss = np.float32(0.0)
            for i in range(dim):
                v = x[r, i]
                ss += v * v
            inv = np.float32(1.0) / np.sqrt(ss * inv_dim + eps)
            for i in range(dim):
                out[r, i] = x[r, i] * inv * weight[i]


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """RMS-normalize the last axis of ``x`` and scale by ``weight``."""
    x = np.asarray(x, dtype=_F32)
    shape = x.shape
    dim = shape[-1]
    x2 = x.reshape(-1, dim)
    if not x2.flags.c_contiguous:
        x2 = np.ascontiguousarray(x2)
    w = np.ascontiguousarray(weight, dtype=_F32)
    if w.shape != (dim,):
        raise ValueError(f"rms_norm weight shape {w.shape} != ({dim},)")
    out = np.empty_like(x2)
    if _HAVE_NUMBA:
        _rms_norm_nb(x2, w, _F32(eps), out)
    else:
        var = np.mean(x2 * x2, axis=-1, keepdims=True)
        out[:] = (x2 / np.sqrt(var + eps)) * w
    return out.reshape(shape)


def warmup_nn_kernels() -> bool:
    if not _HAVE_NUMBA:
        return False
    rms_norm(np.zeros((1, 32), dtype=_F32), np.ones(32, dtype=_F32), 1e-5)
    return True
