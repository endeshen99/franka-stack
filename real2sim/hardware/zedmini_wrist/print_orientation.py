#!/usr/bin/env python3
"""Which way up to print bracket.stl: score candidate bed orientations by flat contact, overhang and support volume.

    .venv312/bin/python real2sim/hardware/zedmini_wrist/print_orientation.py [bracket.stl]

For each candidate "down" direction: height, flat area resting on the bed (faces within 0.3 mm of the lowest plane
facing down), overhang area (downward faces steeper than 45 deg from horizontal, not on the bed), a support proxy
(overhang area x drop to the bed, cm3), and how much of that overhang lies inside the camera pocket (supports there
scar the sliding surfaces) or on Franka's block. 2026-12-02 result: the Franka block's underside (its z- face, the
one that hugs the hand's base ring) down is the pose to use: largest flat contact, shortest print, pocket overhang =
the two lips only (2.5 mm bridges). "Cradle back face down" rests on one gusset corner and the block pokes below it.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bracket as B  # noqa: E402
from render import stl_triangles  # noqa: E402


def candidates(tilt_deg: float):
    t = math.radians(tilt_deg)
    return {
        "block underside (z-) down  <- use this": np.array([0, 0, -1.0]),
        "block top (z+) down": np.array([0, 0, 1.0]),
        "cradle back face down (lens up)": -np.array([math.sin(t), 0, math.cos(t)]),
        "lens face down (lips on bed)": np.array([math.sin(t), 0, math.cos(t)]),
        "cradle long side wall down": np.array([-math.cos(t), 0, math.sin(t)]),
        "other long side wall down": np.array([math.cos(t), 0, -math.sin(t)]),
        "hand-side face (x+) down": np.array([1.0, 0, 0]),
        "outboard (x-) down": np.array([-1.0, 0, 0]),
        "cradle closed end (y-) down": np.array([0, -1.0, 0]),
        "cradle open end (y+) down": np.array([0, 1.0, 0]),
    }


def score(path: str, tilt_deg: float = 35.0, cam_x: float = -62.0, cam_z: float = 38.0) -> None:
    tris = stl_triangles(path)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    nn = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    cen = tris.mean(axis=1)
    if np.einsum("ij,ij->i", cen, n).sum() < 0:          # inward normals: flip
        nn = -nn
    t = math.radians(tilt_deg)
    pl, ph, pd = B.MINI_L + 2 * B.CLEAR, B.MINI_H + 2 * B.CLEAR, B.MINI_D + 2 * B.CLEAR
    ax_X, ax_Y, ax_Z = np.array([0, 1.0, 0]), np.array([-math.cos(t), 0, math.sin(t)]), np.array([math.sin(t), 0, math.cos(t)])
    rel = cen - np.array([cam_x, 0, cam_z])
    lx, ly, lz = rel @ ax_X, rel @ ax_Y, rel @ ax_Z
    in_pocket = (np.abs(lx) < pl / 2 + 1) & (np.abs(ly) < ph / 2 + 0.5) & (lz > -pd / 2 - 0.5) & (lz < pd / 2 + B.LIP_T + 0.5)
    in_block = (cen[:, 0] > -40.5) & (cen[:, 0] < -14.5) & (cen[:, 2] > -8) & (cen[:, 2] < 50) & (np.abs(cen[:, 1]) < 30.5)
    print(f"{'orientation':40s} {'height':>7s} {'on bed':>7s} {'overhang':>9s} {'support~':>9s} {'pocket':>7s} {'block':>7s}")
    for name, d in candidates(tilt_deg).items():
        d = d / np.linalg.norm(d)
        h = tris @ d
        hbed = h.max()
        cos = nn @ d
        drop = hbed - cen @ d
        on_bed = (cos > 0.98) & (drop < 0.3)
        over = (cos > math.cos(math.radians(45))) & ~on_bed
        sup = (area[over] * cos[over] * drop[over]).sum() / 1000
        print(f"{name:40s} {hbed - h.min():7.1f} {area[on_bed].sum():7.0f} {area[over].sum():9.0f} {sup:9.1f} "
              f"{area[over & in_pocket].sum():7.0f} {area[over & in_block].sum():7.0f}")
    print("mm | mm2 flat on the bed | mm2 of overhang needing support | cm3 support proxy | overhang mm2 inside the pocket / on the block")


if __name__ == "__main__":
    score(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "bracket.stl"))
