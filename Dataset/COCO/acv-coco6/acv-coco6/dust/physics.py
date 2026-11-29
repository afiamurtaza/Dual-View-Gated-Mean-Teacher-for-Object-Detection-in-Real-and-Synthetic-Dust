"""Per-channel atmospheric scattering model for sand/dust.

    I_c = J_c * t_c + A_c * (1 - t_c),     t_c = exp(-beta_c * d)

Re-degradation by factor k > 1 (makes an observed dusty image physically dustier):

    I'_c = I_c * t_c^(k-1) + A_c * (1 - t_c^(k-1))

which equals synthesising directly from J with t^k (i.e. beta -> k * beta).
All arrays RGB float in [0, 1]; d is HxW in [0, 1] (near = 0, far = 1); beta and A are length-3 RGB.
"""
from __future__ import annotations

import numpy as np


def transmission(d: np.ndarray, beta_rgb) -> np.ndarray:
    """t of shape (H, W, 3) from depth d (H, W) and per-channel beta (3,)."""
    beta = np.asarray(beta_rgb, dtype=np.float32).reshape(1, 1, 3)
    return np.exp(-beta * d.astype(np.float32)[..., None])


def synthesize(J: np.ndarray, d: np.ndarray, beta_rgb, A_rgb):
    """Return (I, t). J: HxWx3 RGB float [0,1]."""
    t = transmission(d, beta_rgb)
    A = np.asarray(A_rgb, dtype=np.float32).reshape(1, 1, 3)
    I = J.astype(np.float32) * t + A * (1.0 - t)
    return np.clip(I, 0.0, 1.0), t


def redegrade(I: np.ndarray, t: np.ndarray, A_rgb, k: float) -> np.ndarray:
    """Make I dustier: equivalent to transmission t -> t^k. t is HxWx3 (or HxWx1) in (0, 1]."""
    if k < 1:
        raise ValueError("k must be >= 1")
    A = np.asarray(A_rgb, dtype=np.float32).reshape(1, 1, 3)
    tk = np.power(t.astype(np.float32), k - 1.0)
    return np.clip(I.astype(np.float32) * tk + A * (1.0 - tk), 0.0, 1.0)
