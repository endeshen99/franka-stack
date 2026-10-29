"""Synthetic photogrammetry-style "scan" for testing real2sim/scan_to_mjcf.py.

A textured cylinder (the cup) with a handle-like protrusion, fused to a thin flat floor slab, the way a
phone scan captures the table under the object.  Exported as OBJ + MTL + PNG texture, optionally with
an arbitrary scale and a tilt so the pipeline's scale recovery and upright correction have work to do.
"""
from __future__ import annotations

import argparse
import math
import os
from typing import Optional

import numpy as np
import trimesh
from PIL import Image

CUP_R, CUP_H = 0.030, 0.090        # metres, before the optional scan-scale factor
HANDLE_W, HANDLE_T = 0.025, 0.012  # protrusion along +x: width (radial), thickness (y)
FLOOR_HALF, FLOOR_T = 0.09, 0.002  # floor slab half-width and thickness


def make_texture(path: str, size: int = 256) -> str:
    """Red body with a dark checker band so UV survival is visible in renders."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[..., 0] = 230
    img[..., 1] = 40
    img[..., 2] = 40
    yy, xx = np.mgrid[0:size, 0:size]
    band = (yy > size * 0.45) & (yy < size * 0.55)
    checker = ((xx // 16 + yy // 16) % 2 == 0)
    img[band & checker] = (30, 30, 30)
    img[band & ~checker] = (240, 240, 240)
    Image.fromarray(img).save(path)
    return path


def cylinder_uv(mesh: trimesh.Trimesh, height: float) -> np.ndarray:
    v = mesh.vertices
    u = np.arctan2(v[:, 1], v[:, 0]) / (2 * math.pi) + 0.5
    w = np.clip((v[:, 2] + height / 2) / height, 0, 1)
    return np.stack([u, w], axis=1)


def make_scan(out_dir: str, scale: float = 1.0, tilt_deg: float = 0.0, handle: bool = True,
              floor: bool = True, hollow: bool = False, name: str = "scan", extra_body: bool = False) -> str:
    """Write <out_dir>/<name>.obj (+ .mtl + texture). Returns the OBJ path.

    scale: the scan's arbitrary unit scale (photogrammetry has none); tilt_deg: rotate the whole scan about
    the x axis so 'up' is not exactly z; hollow: open cup (inner wall) instead of a solid cylinder.
    """
    os.makedirs(out_dir, exist_ok=True)
    tex_path = make_texture(os.path.join(out_dir, f"{name}_texture.png"))
    parts = []
    if hollow:
        outer = trimesh.creation.annulus(r_min=CUP_R - 0.004, r_max=CUP_R, height=CUP_H, sections=64)
        bottom = trimesh.creation.cylinder(radius=CUP_R, height=0.004, sections=64)
        bottom.apply_translation([0, 0, -CUP_H / 2 + 0.002])
        body = trimesh.util.concatenate([outer, bottom])
    else:
        body = trimesh.creation.cylinder(radius=CUP_R, height=CUP_H, sections=64)
    body = body.subdivide().subdivide().subdivide()      # ~50k faces, like a phone scan
    body.visual = trimesh.visual.TextureVisuals(uv=cylinder_uv(body, CUP_H), image=Image.open(tex_path))
    body.apply_translation([0, 0, CUP_H / 2])          # base on z = 0 (before tilt)
    parts.append(body)
    if handle:
        h = trimesh.creation.box(extents=[HANDLE_W, HANDLE_T, CUP_H * 0.55]).subdivide().subdivide()
        h.apply_translation([CUP_R + HANDLE_W / 2 - 0.004, 0, CUP_H * 0.5])
        h.visual = trimesh.visual.TextureVisuals(uv=np.full((len(h.vertices), 2), 0.5), image=Image.open(tex_path))
        parts.append(h)
    if floor:
        f = trimesh.creation.box(extents=[2 * FLOOR_HALF, 2 * FLOOR_HALF, FLOOR_T]).subdivide().subdivide()
        f.apply_translation([0, 0, -FLOOR_T / 2])      # slab top flush with the cup base
        f.visual = trimesh.visual.TextureVisuals(uv=np.full((len(f.vertices), 2), 0.9), image=Image.open(tex_path))
        parts.append(f)
    # photogrammetry returns ONE fused surface: boolean-union the parts (manifold3d), then re-apply UVs
    scan = trimesh.boolean.union(parts, engine="manifold") if len(parts) > 1 else parts[0]
    scan = scan.subdivide() if len(scan.faces) < 20000 else scan
    if extra_body:
        # a second, smaller, disconnected object next to the cup (multi-object scan); it does not touch the slab
        ball = trimesh.creation.icosphere(subdivisions=3, radius=0.015)
        ball.apply_translation([-0.06, 0.05, 0.02])
        scan = trimesh.util.concatenate([scan, ball])
    uv = cylinder_uv(scan, CUP_H)
    uv[:, 1] = np.clip(scan.vertices[:, 2] / CUP_H, 0, 1)
    scan.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.open(tex_path))
    T = trimesh.transformations.rotation_matrix(math.radians(tilt_deg), [1, 0, 0])
    T[:3, :3] *= scale
    uv = scan.visual.uv.copy()
    scan.apply_transform(T)
    scan.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.open(tex_path))
    obj_path = os.path.join(out_dir, f"{name}.obj")
    scan.export(obj_path)
    # trimesh names the texture material_0.png; rename to follow the source texture name
    for fn in os.listdir(out_dir):
        if fn.startswith("material") and fn.endswith(".png") and fn != os.path.basename(tex_path):
            os.replace(os.path.join(out_dir, fn), tex_path)
    mtl = os.path.join(out_dir, "material.mtl")
    if os.path.exists(mtl):
        txt = open(mtl).read()
        import re
        txt = re.sub(r"map_Kd .*", f"map_Kd {os.path.basename(tex_path)}", txt)
        open(mtl, "w").write(txt)
    return obj_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--scale", type=float, default=1.0, help="arbitrary scan unit scale")
    ap.add_argument("--tilt-deg", type=float, default=0.0)
    ap.add_argument("--no-handle", action="store_true")
    ap.add_argument("--no-floor", action="store_true")
    ap.add_argument("--hollow", action="store_true")
    ap.add_argument("--name", default="scan")
    ap.add_argument("--extra-body", action="store_true", help="add a second small object (multi-object scan)")
    a = ap.parse_args()
    p = make_scan(a.out_dir, a.scale, a.tilt_deg, not a.no_handle, not a.no_floor, a.hollow, a.name, a.extra_body)
    print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
