#!/usr/bin/env python3
"""Does Franka's mount block seat on the Franka Hand? Checked against Franka's own hand mesh, not the rough envelope.

    .venv312/bin/python real2sim/hardware/zedmini_wrist/hand_fit.py [--hand-mesh PATH ...] [--ring-top 7.5]

Franka's FR3 hand CAD is SolidWorks-only (Franka_Hand_Research_FR3_movable.zip), which nothing here can open. The
next best thing is Franka's visual mesh of the hand from franka_description (hand.dae, Blender 2018) or its
mujoco_menagerie conversion (hand_0..4.obj, the default): hand frame, metres, z toward the fingers, flange face at
z = 0, x across the broad faces. The block's frame has z = 0 at the plane that sits on the base ring's top, so
z_hand = z_block + ring_top; ring_top = 7.5 is what the mesh shows (ring from z 0 to 7.5) and what the block's 7.5 mm
lip is cut for.

Writes ``hand_fit.svg`` / ``hand_fit.png`` (side section at y = 0, and a top section through the tongue; hand mesh in
grey, block in blue, contact faces in orange) and prints the gaps the block has to the hand and the volume of block
inside hand (0 = no penetration).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import xml.etree.ElementTree as ET

import cadquery as cq
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import drawing as D  # noqa: E402
from render import mesh_triangles, stl_triangles  # noqa: E402

DEFAULT_MESHES = sorted(glob.glob(os.path.join(REPO, "third_party", "mujoco_menagerie", "franka_emika_panda", "assets", "hand_[0-9].obj")))
import bracket as B  # noqa: E402

STEP = os.path.join(HERE, "Generic_Camera_Mount.step")
FACE_X, TONGUE_X, TONGUE_Z = -20.2, B.TONGUE_TIP_X + B.TONGUE_EXTRA, (4.0, 18.5)   # block: STEP + the rev-5 tongue extension (drawing.py checks these)
ARC_R, BORE_X = 31.6, -25.0


# ------------------------------------------------------------------------------------------------------ meshes
def load_obj(path: str) -> np.ndarray:
    V, F = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(t) for t in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    F.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(V, float)[np.asarray(F, int)]


def load_dae(path: str) -> np.ndarray:
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    root = ET.parse(path).getroot()
    out = []
    for mesh in root.findall(".//c:geometry/c:mesh", ns):
        srcs = {s.attrib["id"]: np.fromstring(s.find("c:float_array", ns).text, sep=" ") for s in mesh.findall("c:source", ns)}
        pos_id = mesh.find("c:vertices/c:input[@semantic='POSITION']", ns).attrib["source"][1:]
        P = srcs[pos_id].reshape(-1, 3)
        for prim in list(mesh.findall("c:triangles", ns)) + list(mesh.findall("c:polylist", ns)):
            inputs = prim.findall("c:input", ns)
            stride = max(int(i.attrib["offset"]) for i in inputs) + 1
            voff = [int(i.attrib["offset"]) for i in inputs if i.attrib["semantic"] == "VERTEX"][0]
            idx = np.fromstring(prim.find("c:p", ns).text, sep=" ", dtype=int)
            out.append(P[idx[voff::stride].reshape(-1, 3)])
    return np.concatenate(out)


def load_hand(paths) -> np.ndarray:
    tris = []
    for p in paths:
        ext = os.path.splitext(p)[1].lower()
        t = load_obj(p) if ext == ".obj" else load_dae(p) if ext == ".dae" else stl_triangles(p)
        tris.append(t)
    T = np.concatenate(tris)
    if np.abs(T).max() < 2.0:          # metres
        T = T * 1000.0
    return T


def plane_section(T: np.ndarray, axis: int, value: float) -> np.ndarray:
    """Segments (n, 2, 3) where the plane axis = value cuts the triangles."""
    d = T[:, :, axis] - value
    cross = ~((d > 0).all(1) | (d < 0).all(1))
    segs = []
    for tri, dd in zip(T[cross], d[cross]):
        pts = []
        for i in range(3):
            j = (i + 1) % 3
            if dd[i] * dd[j] < 0:
                t = dd[i] / (dd[i] - dd[j])
                pts.append(tri[i] + t * (tri[j] - tri[i]))
            elif dd[i] == 0:
                pts.append(tri[i])
        if len(pts) >= 2:
            segs.append([pts[0], pts[1]])
    return np.asarray(segs) if segs else np.zeros((0, 2, 3))


def inside_mesh(P: np.ndarray, T: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """Ray parity along +z: odd number of triangles above the point -> inside."""
    v0, v1, v2 = T[:, 0], T[:, 1], T[:, 2]
    n = np.cross(v1 - v0, v2 - v0)
    nz = np.where(np.abs(n[:, 2]) > 1e-9, n[:, 2], np.nan)
    out = np.zeros(len(P), bool)
    for s in range(0, len(P), chunk):
        Q = P[s:s + chunk]
        qx, qy = Q[:, None, 0], Q[:, None, 1]
        d1 = (qx - v1[None, :, 0]) * (v0[None, :, 1] - v1[None, :, 1]) - (v0[None, :, 0] - v1[None, :, 0]) * (qy - v1[None, :, 1])
        d2 = (qx - v2[None, :, 0]) * (v1[None, :, 1] - v2[None, :, 1]) - (v1[None, :, 0] - v2[None, :, 0]) * (qy - v2[None, :, 1])
        d3 = (qx - v0[None, :, 0]) * (v2[None, :, 1] - v0[None, :, 1]) - (v2[None, :, 0] - v0[None, :, 0]) * (qy - v0[None, :, 1])
        hit = ~(((d1 < 0) | (d2 < 0) | (d3 < 0)) & ((d1 > 0) | (d2 > 0) | (d3 > 0)))
        zpl = v0[None, :, 2] - (n[None, :, 0] * (qx - v0[None, :, 0]) + n[None, :, 1] * (qy - v0[None, :, 1])) / nz[None, :]
        above = hit & (zpl > Q[:, None, 2])
        out[s:s + chunk] = (np.nansum(above, axis=1).astype(int) % 2) == 1
    return out


# ------------------------------------------------------------------------------------------------------- checks
def profile(segs: np.ndarray, side: float, z0: float, z1: float, step: float = 0.5):
    """Max |x| of the hand section on one side (sign of ``side``) per z bin."""
    P = segs.reshape(-1, 3)
    P = P[np.sign(P[:, 0]) == np.sign(side)]
    rows = []
    for z in np.arange(z0, z1, step):
        m = (P[:, 2] >= z) & (P[:, 2] < z + step)
        if m.any():
            rows.append((z, np.abs(P[m, 0]).max()))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand-mesh", nargs="*", default=DEFAULT_MESHES)
    ap.add_argument("--ring-top", type=float, default=7.5, help="hand z of the base ring's top = block z 0")
    ap.add_argument("--side", type=float, default=-1.0, help="which broad face the block is on (sign of hand x)")
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    if not a.hand_mesh:
        sys.exit("no hand mesh: pass --hand-mesh (franka_description hand.dae or mujoco_menagerie hand_*.obj)")
    H = load_hand(a.hand_mesh)
    bb = H.reshape(-1, 3)
    print(f"hand mesh: {len(H)} triangles, x[{bb[:,0].min():.1f},{bb[:,0].max():.1f}] y[{bb[:,1].min():.1f},{bb[:,1].max():.1f}] "
          f"z[{bb[:,2].min():.1f},{bb[:,2].max():.1f}] mm (hand frame)")
    blk_wp = B.franka_block(STEP)                 # the rev-5 block (tongue 5.6 proud)
    Bt = mesh_triangles(blk_wp)
    sx = -1.0 if a.side < 0 else 1.0
    Bt_h = Bt * np.array([sx, 1.0, 1.0]) + np.array([0, 0, a.ring_top])          # block -> hand frame
    rt = a.ring_top

    # --- the hand's shape where the block goes (section at y = 0, the block's side)
    S0 = plane_section(H, 1, 0.0)
    prof = profile(S0, sx, -1, 40)
    ring_rows = [(z, r) for z, r in prof if r > 29]
    ring_bottom, ring_top_m = (min(z for z, _ in ring_rows), max(z for z, _ in ring_rows) + 0.5) if ring_rows else (None, None)
    body = [(z, r) for z, r in prof if 10 < r < 25 and z > (ring_top_m or 0)]
    face_x = np.median([r for _, r in body if r > 17]) if body else float("nan")
    recess_rows = [(z, r) for z, r in body if r < face_x - 1.0]
    recess_floor = np.median([r for z, r in recess_rows if TONGUE_Z[0] + rt <= z <= TONGUE_Z[1] + rt] or [r for _, r in recess_rows]) if recess_rows else float("nan")
    recess_z = (min(z for z, _ in recess_rows), max(z for z, _ in recess_rows) + 0.5) if recess_rows else (None, None)
    tongue_h = (TONGUE_Z[0] + rt, TONGUE_Z[1] + rt)
    # recess floor under the whole tongue footprint, by probing the mesh (not the y = 0 section): the largest |x| at
    # which tongue-footprint points are inside the hand
    e = 0.1234                                   # grid shift off the mesh's own planes (also used by the penetration grid)
    yp = np.arange(-28.5, 29, 1.0) + e; zp = np.arange(TONGUE_Z[0] + 0.5 + rt, TONGUE_Z[1] + rt, 1.0) + e
    lo, hi = 12.0, 18.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        P = np.array([[-sx * mid, y, z] for y in yp for z in zp])
        if inside_mesh(P, H).mean() > 0.5: lo = mid
        else: hi = mid
    floor_probe = 0.5 * (lo + hi)
    print(f"recess floor under the tongue footprint (mesh probe): |x| = {floor_probe:.2f}; tongue tip |x| {-TONGUE_X:.1f} -> "
          f"{floor_probe + TONGUE_X:+.2f} mm ({'tip is PAST the floor, into the hand' if floor_probe + TONGUE_X > 0 else 'clearance'}); "
          f"Franka's own 5.2 tongue (tip 15.0): {floor_probe - 15.0:+.2f} mm")
    print(f"\nhand at y = 0, block side: base ring |x| up to {max(r for _, r in ring_rows):.2f} from z {ring_bottom:.1f} to ~{ring_top_m:.1f}; "
          f"broad face at |x| = {face_x:.2f}; recess floor |x| = {recess_floor:.2f} from z ~{recess_z[0]:.1f} to ~{recess_z[1]:.1f}")
    print(f"block (ring top at hand z {rt:g}): lip R{ARC_R} over ring r {max(r for _, r in ring_rows):.2f} -> {ARC_R - max(r for _, r in ring_rows):+.2f} mm; "
          f"tongue tip |x| {-TONGUE_X} vs recess floor {recess_floor:.2f} -> {recess_floor + TONGUE_X:+.2f} mm; "
          f"block face |x| {-FACE_X} vs broad face {face_x:.2f} -> {-FACE_X - face_x:+.2f} mm gap; "
          f"tongue z {tongue_h[0]:.1f}..{tongue_h[1]:.1f} vs recess z {recess_z[0]:.1f}..{recess_z[1]:.1f}")

    # --- penetration: block grid points inside the hand mesh
    g = 1.0
    e = 0.1234                                                   # off-grid shift: no sample lies exactly on a mesh plane or edge
    # x grid to the actual tongue tip, 0.1 mm steps over the last 2 mm: a 1 mm grid ending at -15.4 missed the tongue's
    # last 0.4 mm entirely (2026-12-02: it reported 0 penetration while the tip sits past the mesh's recess floor)
    xs = np.concatenate([np.arange(-40 + g / 2, TONGUE_X - 2.0, g) + e, np.arange(TONGUE_X - 2.0, TONGUE_X, 0.1) + 0.05])
    ys = np.arange(-30 + g / 2, 30, g) + e; zs = np.arange(-7.5 + g / 2, 49.5, g) + e
    G = np.array(np.meshgrid(xs, ys, zs, indexing="ij")).reshape(3, -1).T
    in_block = inside_mesh(G, Bt)
    P = G[in_block]
    Ph = P * np.array([sx, 1.0, 1.0]) + np.array([0, 0, rt])
    pen = inside_mesh(Ph, H)
    # volume: each point stands for g x g x (its x spacing); the fine band near the tongue tip is 0.1 mm apart
    dx = np.where(P[:, 0] >= TONGUE_X - 2.0 - 1e-9, 0.1, g)
    vol = float((dx[pen] * g * g).sum()) / 1000
    print(f"\npenetration: {pen.sum()} of {len(P)} block points ({g} mm grid, 0.1 mm in x over the tongue's last 2 mm) inside the hand mesh = {vol:.2f} cm3")
    if pen.any():
        Q = P[pen]
        for lab, m in (("tongue (x > -20.2)", Q[:, 0] > FACE_X), ("lip (z < 0)", Q[:, 2] < 0), ("body", (Q[:, 0] <= FACE_X) & (Q[:, 2] >= 0))):
            if m.any():
                print(f"   {lab}: {m.sum()} pts, x[{Q[m,0].min():.1f},{Q[m,0].max():.1f}] y[{Q[m,1].min():.1f},{Q[m,1].max():.1f}] z(block)[{Q[m,2].min():.1f},{Q[m,2].max():.1f}]")

    # --- figure
    sh = D.Sheet(1500, 860, f"Franka's block on Franka's hand mesh (ring top at hand z {rt:g}). Grey = hand mesh section, blue = block, "
                 "orange = block faces that touch the hand.")
    k = 7.0
    fa = sh.frame(520, 640, k, -45, -10)                       # side: u = hand x, v = hand z
    for s in S0:
        if abs(s[0, 0]) < 60 and abs(s[1, 0]) < 60 and -12 < s[0, 2] < 70:
            fa.poly(s[:, [0, 2]], "#9a9a9a", 1.4)
    Sb = plane_section(Bt_h, 1, 0.0)
    for s in Sb:
        x_b = s[:, 0].mean() * sx
        z_b = s[:, 2].mean() - rt
        touch = (abs(x_b - TONGUE_X) < 0.1 or (abs(s[:, 2].mean() - rt - TONGUE_Z[0]) < 0.1 and x_b > FACE_X) or
                 (abs(s[:, 2].mean() - rt - TONGUE_Z[1]) < 0.1 and x_b > FACE_X) or (abs(z_b) < 0.1 and -ARC_R - 0.1 < x_b < FACE_X + 0.1)
                 or (abs(np.hypot(s[:, 0], s[:, 1]).mean() - ARC_R) < 0.1 and z_b <= 0.01))
        fa.poly(s[:, [0, 2]], D.HAND if touch else "#1f5fbf", 3.0 if touch else 1.6)
    sh.text(130, 70, "side section at y = 0 (hand's centre plane), fingers up, flange face at z = 0", 13, D.INK, weight="bold")
    fa.line((-45, 0), (45, 0), "#d04040", 1.0, dash="6,4")
    fa.label(46, 0, "flange face z = 0", 10, "#d04040", "start", dy=4)
    fa.line((-45, rt), (-28, rt), D.HAND, 0.8, dash="3,3")
    fa.label(-46, rt, f"ring top z = {rt:g}", 10, D.HAND, "end", dy=4)
    notes = [f"ring: |x| up to {max(r for _, r in ring_rows):.1f} (Ø{2 * max(r for _, r in ring_rows):.1f}), z {ring_bottom:.1f} to {ring_top_m:.1f}; block lip R{ARC_R}, 7.5 tall",
             f"broad face |x| {face_x:.2f}; block face |x| {-FACE_X}: gap {-FACE_X - face_x:.2f} (the block touches the recess, not the face)",
             f"recess floor |x| {recess_floor:.2f}, z {recess_z[0]:.1f} to {recess_z[1]:.1f}; tongue tip |x| {-TONGUE_X}, z {tongue_h[0]:.1f} to {tongue_h[1]:.1f}: "
             f"{recess_floor + TONGUE_X:+.2f} to the floor",
             f"penetration (block inside hand): {pen.sum() * g ** 3 / 1000:.2f} cm3 on a {g} mm grid"]
    for i, t in enumerate(notes):
        sh.text(130, 740 + 20 * i, t, 12, D.NOTE)
    # top section through the tongue
    zc = rt + (TONGUE_Z[0] + TONGUE_Z[1]) / 2
    fb = sh.frame(1000, 520, 5.0, -40, -45)                   # u = hand y, v = hand x
    for s in plane_section(H, 2, zc):
        if abs(s[:, 1]).max() < 45:
            fb.poly(s[:, [1, 0]], "#9a9a9a", 1.4)
    for s in plane_section(Bt_h, 2, zc):
        fb.poly(s[:, [1, 0]], "#1f5fbf", 1.6)
    for s in plane_section(Bt_h, 2, rt - 3.75):
        fb.poly(s[:, [1, 0]], "#7fa6e0", 1.0, dash="3,3")
    sh.text(1000, 70, f"top section at hand z {zc:.2f} (mid-tongue); dashed = the lip at z {rt - 3.75:.2f}", 13, D.INK, weight="bold")
    D.write(sh, os.path.join(a.out, "hand_fit.svg"))


if __name__ == "__main__":
    main()
