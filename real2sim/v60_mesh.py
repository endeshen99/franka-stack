"""Parametric Hario V60-02 dripper as a scan-style mesh (OBJ + MTL + PNG) for real2sim/scan_to_mjcf.py.

No freely licensed V60 mesh was found online (2026-12-03: marketplace models are paid or editorial-only, the
printable STLs are under print-only licences), so the dripper is modelled from Hario's published size-02
figures: 116 mm top diameter, 102 mm tall, 137 mm wide across the handle tab. The base ring diameter is not
published; 100 mm is assumed (``--base-mm`` to change it once the real one is measured). The 60-degree cone
(30 deg half-angle, the "V60") runs from a 40 mm drain hole up to the rim; the ribs inside are left out.

    .venv/bin/python real2sim/v60_mesh.py OUT_DIR            # writes OUT_DIR/v60.obj (+ .mtl, .png)
    .venv/bin/python real2sim/scan_to_mjcf.py OUT_DIR/v60.obj --name v60_dripper --height-mm 102 --mass-g 150 \
        --mass-source estimated --hollow --material plastic --no-validate --out sim/assets

The mesh is a surface of revolution (closed profile, watertight) plus a handle box, Z up, base centre at the
origin, handle toward +x (the pipeline's canonical yaw). Wall 4 mm: thicker than the real plastic (about 3 mm)
so the finger pads find contact on it.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import trimesh
from PIL import Image

TOP_DIAMETER = 0.116     # Hario: phi 116 mm
HEIGHT = 0.102           # Hario: H 102 mm
HANDLE_REACH = 0.137     # Hario: W 137 mm across the tab
HOLE_DIAMETER = 0.040    # drain hole
HALF_ANGLE_DEG = 30.0    # "V60": 60 deg cone
WALL = 0.004
HANDLE_W, HANDLE_T = 0.025, 0.006   # tab width (along y) and thickness (along z)
FOOT_INNER_DIAMETER = 0.072          # the foot ring's inner edge: rims narrower than this fall through


def profile(base_d: float, top_d: float = TOP_DIAMETER, height: float = HEIGHT, hole_d: float = HOLE_DIAMETER,
            wall: float = WALL, half_angle_deg: float = HALF_ANGLE_DEG, foot_in_d: float = FOOT_INNER_DIAMETER,
            foot_t: float = WALL) -> np.ndarray:
    """Closed (r, z) polygon of the shell, counter-clockwise, starting at the foot ring's outer edge.

    The base is a skirt of diameter ``base_d`` standing on a flat foot ring that reaches inward to
    ``foot_in_d``: the ring is what rests on a mug rim, so the dripper seats on rims between the two diameters
    (72-100 mm by default), as the real one does with its three-legged foot."""
    r_top_in = top_d / 2 - wall
    r_hole = hole_d / 2
    cone_h = (r_top_in - r_hole) / math.tan(math.radians(half_angle_deg))
    z_cone0 = height - cone_h                 # cone bottom (drain) height = top of the base skirt
    r_base = base_d / 2
    plate_t = wall                            # flat plate joining the skirt to the cone bottom
    pts = [
        (r_base, 0.0),                         # outer foot
        (r_base, z_cone0),                     # skirt outside, up to the plate
        (r_top_in + wall / math.cos(math.radians(half_angle_deg)), height),   # cone outside, to the rim
        (r_top_in, height),                    # rim top
        (r_hole, z_cone0 + plate_t),           # cone inside, down to the drain
        (r_hole, z_cone0),                     # drain edge (plate underside)
        (r_base - wall, z_cone0),              # plate underside out to the skirt
        (r_base - wall, foot_t),               # skirt inside, down to the foot ring
        (foot_in_d / 2, foot_t),               # foot ring top, inward
        (foot_in_d / 2, 0.0),                  # foot ring inner edge
    ]
    return np.asarray(pts, dtype=float)


def revolve_closed(prof: np.ndarray, sections: int = 64) -> trimesh.Trimesh:
    """Revolve a closed (r, z) polygon about z into a watertight surface (a torus-like quad grid, triangulated)."""
    n, k = len(prof), sections
    ang = np.linspace(0.0, 2 * math.pi, k, endpoint=False)
    verts = np.array([[r * math.cos(a), r * math.sin(a), z] for a in ang for r, z in prof])
    faces = []
    for i in range(k):
        j = (i + 1) % k
        for p in range(n):
            q = (p + 1) % n
            a, b, c, d = i * n + p, i * n + q, j * n + q, j * n + p
            faces += [[a, b, c], [a, c, d]]
    m = trimesh.Trimesh(verts, np.asarray(faces), process=True)
    m.merge_vertices()
    if m.volume < 0:
        m.invert()
    return m


def make_mesh(base_d: float = 0.100) -> trimesh.Trimesh:
    prof = profile(base_d)
    shell = revolve_closed(prof)
    # handle tab: from inside the rim wall (so the union fuses it) out to the W-137 tip, under the rim top
    r_wall_out = prof[2, 0]
    x0, x1 = r_wall_out - 0.006, HANDLE_REACH - r_wall_out      # W 137 is rim-to-tab-tip across the dripper
    tab = trimesh.creation.box(extents=[x1 - x0, HANDLE_W, HANDLE_T])
    tab.apply_translation([(x0 + x1) / 2, 0.0, HEIGHT - HANDLE_T / 2 - 0.002])
    mesh = trimesh.boolean.union([shell, tab])       # one watertight body: the converter keeps one component
    if not mesh.is_watertight:
        raise RuntimeError("dripper union is not watertight")
    # cylindrical UVs so the pipeline's texture path is exercised like a real scan
    v = mesh.vertices
    u = np.arctan2(v[:, 1], v[:, 0]) / (2 * math.pi) + 0.5
    w = np.clip(v[:, 2] / HEIGHT, 0, 1)
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.column_stack([u, w]))
    return mesh


def make_texture(path: str, size: int = 256) -> str:
    """Matte white plastic with a faint grey band near the rim (the real one is translucent or white)."""
    img = np.full((size, size, 3), 235, dtype=np.uint8)
    yy = np.arange(size)[:, None]
    img[(yy < size * 0.08).repeat(size, 1)] = 200
    Image.fromarray(img).save(path)
    return path


def write(out_dir: str, name: str = "v60", base_d: float = 0.100) -> str:
    os.makedirs(out_dir, exist_ok=True)
    mesh = make_mesh(base_d)
    tex = make_texture(os.path.join(out_dir, f"{name}.png"))
    obj = os.path.join(out_dir, f"{name}.obj")
    with open(os.path.join(out_dir, f"{name}.mtl"), "w") as f:
        f.write(f"newmtl {name}\nKd 0.92 0.92 0.92\nmap_Kd {os.path.basename(tex)}\n")
    uv = mesh.visual.uv
    with open(obj, "w") as f:
        f.write(f"mtllib {name}.mtl\nusemtl {name}\n")
        for p in mesh.vertices:
            f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for t in uv:
            f.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
        for a, b, c in mesh.faces + 1:
            f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    return obj


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--name", default="v60")
    ap.add_argument("--base-mm", type=float, default=100.0, help="base ring outer diameter (not published; assumed)")
    a = ap.parse_args()
    obj = write(a.out_dir, a.name, a.base_mm / 1000.0)
    m = trimesh.load(obj, force="mesh", process=False)
    print(f"wrote {obj}: {len(m.faces)} faces, extents {np.round(m.extents * 1000, 1)} mm, watertight={m.is_watertight}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
