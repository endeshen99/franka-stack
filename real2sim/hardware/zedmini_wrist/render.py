#!/usr/bin/env python3
"""Flat-shaded renders of the bracket on a rough Franka Hand envelope with the ZED Mini ghost and its view cone.

    .venv312/bin/python real2sim/hardware/zedmini_wrist/render.py [--cam-z 38] [--compare 18] [--out DIR]

Writes ``bracket_on_hand.png`` (side view, fingers down, with the FOV lines; with --compare a second panel at the
other camera height) and ``bracket_oblique.png``. Pure numpy + PIL: binary STL triangles, orthographic projection,
painter's algorithm. Not a CAD check (bracket.py does the solid checks); it is for looking.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bracket as B  # noqa: E402

FINGERTIP_Z = 93.4            # block frame (hand z 103.4)


def stl_triangles(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        data = f.read()
    n = int(np.frombuffer(data[80:84], dtype=np.uint32)[0])
    rec = np.frombuffer(data[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(float)


def mesh_triangles(wp) -> np.ndarray:
    import cadquery as cq
    tmp = os.path.join(HERE, "_tmp_render.stl")
    cq.exporters.export(wp, tmp, tolerance=0.1, angularTolerance=0.2)
    tris = stl_triangles(tmp)
    os.remove(tmp)
    return tris


def hand_envelope():
    """Rough Franka Hand in the block frame: base ring, body, finger carriages, fingers (open)."""
    import cadquery as cq
    ring = cq.Workplane("XY").circle(31.5).extrude(10).translate((0, 0, -10))
    body = cq.Workplane("XY").box(40, 200, 50, centered=(True, True, False)).edges("|Z").fillet(8)
    parts = ring.union(body)
    for s in (-1, 1):
        parts = parts.union(cq.Workplane("XY").box(24, 22, 22, centered=(True, True, False)).translate((0, s * 33, 50)))
        parts = parts.union(cq.Workplane("XY").box(18, 8, 23, centered=(True, True, False)).translate((0, s * 40, 71)))
    return parts


class View:
    """Orthographic view: ``R`` maps block coords to (right, up, toward-viewer)."""

    def __init__(self, R: np.ndarray, size=(1100, 900), scale=4.0, centre=(-40.0, 0.0, 40.0)) -> None:
        self.R, self.size, self.scale, self.centre = np.asarray(R, dtype=float), size, scale, np.asarray(centre, dtype=float)
        self.img = Image.new("RGB", size, (255, 255, 255))
        self.draw = ImageDraw.Draw(self.img, "RGBA")
        self._faces = []

    def project(self, p: np.ndarray) -> np.ndarray:
        q = (np.asarray(p, dtype=float) - self.centre) @ self.R.T
        x = self.size[0] / 2 + q[..., 0] * self.scale
        y = self.size[1] / 2 - q[..., 1] * self.scale
        return np.stack([x, y, q[..., 2]], axis=-1)

    def add_mesh(self, tris: np.ndarray, color, alpha=255, light=(-0.4, 0.8, 0.45)) -> None:
        light = np.asarray(light) / np.linalg.norm(light)
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        nv = n @ self.R.T
        shade = 0.45 + 0.55 * np.clip(nv @ light, 0, 1)
        proj = self.project(tris)                                  # (T, 3, 3)
        depth = proj[:, :, 2].mean(axis=1)
        for i in range(len(tris)):
            c = tuple(int(min(255, v * shade[i])) for v in color) + (alpha,)
            self._faces.append((depth[i], proj[i, :, :2].round(1), c))

    def flush(self) -> None:
        self._faces.sort(key=lambda f: f[0])                       # far first
        for _, poly, c in self._faces:
            self.draw.polygon([tuple(p) for p in poly], fill=c)
        self._faces = []

    def line(self, a, b, color, width=2, dash=0) -> None:
        pa, pb = self.project(np.asarray(a, dtype=float))[:2], self.project(np.asarray(b, dtype=float))[:2]
        if not dash:
            self.draw.line([tuple(pa), tuple(pb)], fill=color, width=width)
            return
        v = pb - pa
        L = np.linalg.norm(v)
        u = v / max(L, 1e-9)
        t = 0.0
        while t < L:
            s, e = pa + u * t, pa + u * min(t + dash, L)
            self.draw.line([tuple(s), tuple(e)], fill=color, width=width)
            t += dash * 1.8

    def dot(self, p, color, r=5) -> None:
        x, y = self.project(np.asarray(p, dtype=float))[:2]
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=color)

    def text(self, xy, s, color=(30, 30, 30)) -> None:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 16)
        except OSError:
            font = ImageFont.load_default()
        self.draw.text(xy, s, fill=color, font=font)


def side_view(tilt, cam_x, cam_z, bracket_tris, hand_tris, title, scale=4.0) -> Image.Image:
    # side: block x to the right, block z DOWN (fingers down), looking along -y (operator side)
    R = [[1, 0, 0], [0, 0, -1], [0, -1, 0]]
    v = View(R, size=(1100, 900), scale=scale, centre=(-30.0, 0.0, 60.0))
    v.add_mesh(hand_tris, (175, 180, 188), alpha=255)
    v.add_mesh(bracket_tris, (36, 87, 184))
    import cadquery as cq
    cam = B.camera_frame(tilt, cam_x, cam_z)(cq.Workplane("XY").box(B.MINI_L, B.MINI_H, B.MINI_D))
    v.add_mesh(mesh_triangles(cam), (70, 70, 75), alpha=150)
    v.flush()
    lp = lambda X, Y, Z: B.local_point(tilt, cam_x, cam_z, X, Y, Z)  # noqa: E731
    c = lp(0, 0, 0)
    v.line(c, lp(0, 0, 220), (220, 30, 30), 2)
    for s in (-1, 1):
        v.line(c, lp(0, s * 220 * math.tan(math.radians(30)), 220), (200, 40, 200), 2, dash=8)
    v.dot((0, 0, FINGERTIP_Z), (20, 150, 70), 6)
    v.line((-120, 0, -10), (60, 0, -10), (220, 60, 60), 1)                                  # flange face
    v.line((-120, 0, FINGERTIP_Z), (60, 0, FINGERTIP_Z), (120, 120, 120), 1, dash=6)      # fingertip level
    tip = np.array([0 - cam_x, FINGERTIP_Z - cam_z]); t = math.radians(tilt)
    off = math.degrees(math.acos((tip[0] * math.sin(t) + tip[1] * math.cos(t)) / np.linalg.norm(tip)))
    v.text((14, 10), title)
    v.text((14, 32), f"camera centre {abs(cam_x):.0f} mm outboard, hand z {cam_z + 10:.0f} mm; tilt {tilt:.0f} deg; "
                     f"fingertips (green) {np.linalg.norm(tip):.0f} mm away, {off:.0f} deg below the image centre")
    v.text((14, 54), "red = optical axis, magenta = 60 deg vertical FOV, thin red = flange face, dashed grey = fingertip level")
    return v.img


def oblique_view(tilt, cam_x, cam_z, bracket_tris, hand_tris) -> Image.Image:
    a, b = math.radians(-35), math.radians(28)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    base = np.array([[1, 0, 0], [0, 0, -1], [0, -1, 0]])     # fingers down first
    R = Rx @ Ry @ base
    v = View(R, size=(1100, 900), scale=3.6, centre=(-30.0, 0.0, 50.0))
    v.add_mesh(hand_tris, (175, 180, 188), alpha=255)
    v.add_mesh(bracket_tris, (36, 87, 184))
    import cadquery as cq
    cam = B.camera_frame(tilt, cam_x, cam_z)(cq.Workplane("XY").box(B.MINI_L, B.MINI_H, B.MINI_D))
    v.add_mesh(mesh_triangles(cam), (70, 70, 75), alpha=150)
    v.flush()
    v.dot((0, 0, FINGERTIP_Z), (20, 150, 70), 6)
    v.text((14, 10), "oblique, fingers down: bracket (blue), ZED Mini ghost (grey), rough hand envelope (light grey)")
    return v.img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tilt", type=float, default=30.0)
    ap.add_argument("--cam-x", type=float, default=-62.0)
    ap.add_argument("--cam-z", type=float, default=38.0)
    ap.add_argument("--compare", type=float, default=None, help="also render the side view at this other cam-z (left panel)")
    ap.add_argument("--compare-tilt", type=float, default=None, help="tilt of the comparison panel (default: the same tilt)")
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    step = os.path.join(HERE, "Generic_Camera_Mount.step")
    hand_tris = mesh_triangles(hand_envelope())

    def tris_for(cz, tilt):
        br, _ = B.build(tilt, a.cam_x, cz, step)
        return mesh_triangles(br)
    new = tris_for(a.cam_z, a.tilt)
    side = side_view(a.tilt, a.cam_x, a.cam_z, new, hand_tris, f"side view, cam-z {a.cam_z:g}, tilt {a.tilt:g}" + (" (current)" if a.compare is not None else ""))
    if a.compare is not None:
        ct = a.compare_tilt if a.compare_tilt is not None else a.tilt
        old = side_view(ct, a.cam_x, a.compare, tris_for(a.compare, ct), hand_tris, f"side view, cam-z {a.compare:g}, tilt {ct:g} (before)")
        sheet = Image.new("RGB", (side.width * 2 + 20, side.height), (255, 255, 255))
        sheet.paste(old, (0, 0)); sheet.paste(side, (side.width + 20, 0))
        side = sheet
    p1 = os.path.join(a.out, "bracket_on_hand.png"); side.save(p1)
    p2 = os.path.join(a.out, "bracket_oblique.png"); oblique_view(a.tilt, a.cam_x, a.cam_z, new, hand_tris).save(p2)
    print(p1); print(p2)


if __name__ == "__main__":
    main()
