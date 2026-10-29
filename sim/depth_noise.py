"""Depth sensor noise model for the simulated cameras (off by default; --depth-noise).

shoulder (ZED 2i, stereo): sigma = 0.002 + 0.005 * z^2  [m]
wrist (RealSense D405):    sigma = 0.001 + 0.0111 * z^2 [m]  (~2 mm at 0.30 m, per the spec's intent;
                           the literal 0.02 coefficient would give 2.8 mm) and NaN outside 0.07-0.50 m.
Both: 2 % random holes (NaN) and edge bleed, i.e. at depth discontinuities > 2 cm each edge pixel takes
the depth of one random 8-neighbour (one random morphological dilation across the edge).
"""
from __future__ import annotations

import numpy as np

HOLE_FRACTION = 0.02
EDGE_JUMP_M = 0.02
WRIST_RANGE = (0.07, 0.50)
SIGMA = {
    "shoulder": lambda z: 0.002 + 0.005 * z * z,
    "wrist": lambda z: 0.001 + 0.0111 * z * z,
}
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def sigma_of(camera: str, z: np.ndarray) -> np.ndarray:
    return SIGMA.get(camera, SIGMA["shoulder"])(np.asarray(z, dtype=np.float64))


def edge_bleed(depth: np.ndarray, rng: np.random.Generator, jump: float = EDGE_JUMP_M) -> np.ndarray:
    """Replace each pixel at a depth discontinuity by the depth of one random 8-neighbour."""
    d = depth.copy()
    h, w = d.shape
    pad = np.pad(d, 1, mode="edge")
    edge = np.zeros_like(d, dtype=bool)
    for dy, dx in _OFFSETS:
        nb = pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        diff = np.abs(d - nb)
        edge |= np.isfinite(diff) & (diff > jump)
    idx = rng.integers(0, len(_OFFSETS), size=d.shape)
    out = d.copy()
    for k, (dy, dx) in enumerate(_OFFSETS):
        sel = edge & (idx == k)
        if sel.any():
            nb = pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            out[sel] = nb[sel]
    return out


def add_depth_noise(depth: np.ndarray, camera: str, rng: np.random.Generator) -> np.ndarray:
    d = np.asarray(depth, dtype=np.float32).copy()
    d = edge_bleed(d, rng)
    valid = np.isfinite(d)
    sig = sigma_of(camera, np.where(valid, d, 0.0))
    d[valid] = (d[valid] + rng.normal(0.0, 1.0, size=int(valid.sum())) * sig[valid]).astype(np.float32)
    d[rng.random(d.shape) < HOLE_FRACTION] = np.nan
    if camera == "wrist":
        lo, hi = WRIST_RANGE
        with np.errstate(invalid="ignore"):
            d[(d < lo) | (d > hi)] = np.nan
    return d
