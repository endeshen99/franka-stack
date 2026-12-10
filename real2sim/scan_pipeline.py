"""Wrist-camera scan -> point cloud -> primitives -> scene asset, with scores for an agent-in-the-loop refinement.

Library behind scripts/scan_object.py (the CLI, which also drives the capture through the robot server).  Inputs are
RGB-D views as the server's ``rgbd`` op returns them (saved as .npz by the CLI): rgb, depth [m, NaN invalid], K,
T_cam_base (camera -> base, OpenCV axes), q.  Everything here is in the robot base frame; the table top is the
plane z = c + a x + b y of scripts/robot_server.py's TablePlane.

Stages
  unproject_view   depth -> points (depth-edge pixels dropped: stereo leaves stray points along outlines)
  segment          points above the table plane, voxel-clustered, the cluster nearest the sweep centre
  view_consistency per view: median distance of its object points to the other views' (a calibration reading)
  summarise        extents, height from the plane, radius profile by height: what the agent reads
  fit_auto         box | cylinder | sphere by point-to-surface distance; yaw up to the shape's symmetry
  score            point-to-surface distance, and per view the silhouette overlap and depth error of the candidate
                   rendered from that view's camera pose
  emit             primitives -> sim/assets/<name>/<name>.xml (same conventions as scan_to_mjcf.py)
  check            the asset in the bench scene at its pose: drop and tilt after settling
  pose_from_views  pose only, shape known: one view is enough (per-episode object pose for a controller)

Primitives file (JSON): {"name", "pose": {"pos": [x, y, z_table], "yaw_deg", "symmetry_deg"}, "parts": [{"type":
box|cylinder|sphere|capsule, "size": MuJoCo size (half-extents; radius, half-length), "pos", "quat" (wxyz), "rgb"}],
"height_m", "mass_g", "fit": {...}}.  Parts are in the object frame: origin on the table under the object, z up,
rotated by yaw about z.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(REPO, "sim", "assets")
PRIMITIVE_TYPES = ("box", "cylinder", "sphere", "capsule")


# --------------------------------------------------------------------------------------------- views
def load_view(path: str) -> Dict[str, Any]:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files} | {"path": path}


def load_views(dir_or_files) -> List[Dict[str, Any]]:
    if isinstance(dir_or_files, str) and os.path.isdir(dir_or_files):
        files = sorted(os.path.join(dir_or_files, f) for f in os.listdir(dir_or_files) if f.endswith(".npz"))
    else:
        files = list(dir_or_files)
    return [load_view(f) for f in files]


def depth_edge_mask(depth: np.ndarray, jump_m: float = 0.015) -> np.ndarray:
    """True where the depth differs from a 4-neighbour by more than ``jump_m`` (outline pixels, mixed in stereo)."""
    d = depth
    edge = np.zeros(d.shape, dtype=bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        n = np.roll(d, (dy, dx), axis=(0, 1))
        diff = np.abs(d - n)
        edge |= np.isfinite(diff) & (diff > jump_m)
    return edge


MIN_DEPTH = {"wrist": 0.12, "shoulder": 0.30}        # the wrist camera sees its own fingers at 7-10 cm


def unproject_view(view: Dict[str, Any], edge_jump_m: float = 0.015, z_range: Optional[Tuple[float, float]] = None,
                   stride: int = 1) -> Dict[str, np.ndarray]:
    """Base-frame points of one view: ``xyz`` (N, 3), ``rgb`` (N, 3) uint8, ``uv`` (N, 2) int pixel, ``view`` index."""
    if z_range is None:
        z_range = (MIN_DEPTH.get(str(view.get("camera", "")), 0.05), 1.5)
    depth = np.asarray(view["depth"], dtype=np.float64)
    K = np.asarray(view["K"], dtype=np.float64)
    T = np.asarray(view["T_cam_base"], dtype=np.float64)
    ok = np.isfinite(depth) & (depth > z_range[0]) & (depth < z_range[1]) & ~depth_edge_mask(depth, edge_jump_m)
    if stride > 1:
        keep = np.zeros_like(ok)
        keep[::stride, ::stride] = True
        ok &= keep
    v, u = np.nonzero(ok)
    z = depth[v, u]
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    p_cam = np.stack([x, y, z], axis=1)
    xyz = p_cam @ T[:3, :3].T + T[:3, 3]
    rgb = np.asarray(view["rgb"])[v, u]
    return {"xyz": xyz, "rgb": rgb, "uv": np.stack([u, v], axis=1)}


# --------------------------------------------------------------------------------------------- plane + segmentation
class Plane:
    """z = c + a x + b y (the table top)."""
    def __init__(self, c: float, a: float = 0.0, b: float = 0.0) -> None:
        self.c, self.a, self.b = float(c), float(a), float(b)

    def z(self, x, y):
        return self.c + self.a * np.asarray(x, dtype=float) + self.b * np.asarray(y, dtype=float)

    def height(self, xyz: np.ndarray) -> np.ndarray:
        return xyz[:, 2] - self.z(xyz[:, 0], xyz[:, 1])

    def as_dict(self) -> Dict[str, float]:
        return {"c": self.c, "a": self.a, "b": self.b}

    @classmethod
    def from_dict(cls, d) -> "Plane":
        return cls(d["c"], d.get("a", 0.0), d.get("b", 0.0))


def table_plane_from_station(path: Optional[str] = None) -> Plane:
    """The station's table top from the fingertip touches (robot_server.TablePlane.top_z)."""
    import sys
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    from robot_server import PAD_BELOW_EE_M, TablePlane
    tp = TablePlane.from_station_points(path) if path else TablePlane.from_station_points()
    return Plane(tp.c - PAD_BELOW_EE_M, tp.a, tp.b)


def refine_plane(xyz: np.ndarray, plane: Plane, centre_xy: Sequence[float], radius: float = 0.25, band_m: float = 0.015,
                 iters: int = 3) -> Tuple[Plane, Dict[str, Any]]:
    """The table as the cameras see it: a least-squares plane through the points within ``radius`` of the centre
    that lie within ``band_m`` of the nominal plane, tightened over ``iters`` passes (the object's points fall out
    of the band).  The nominal plane comes from fingertip touches; the cameras' table differs from it by the depth
    calibration, so heights are measured from this one.  Returns the plane and the offset at the centre."""
    cxy = np.asarray(centre_xy, dtype=float)[:2]
    near = np.linalg.norm(xyz[:, :2] - cxy, axis=1) < radius
    cur = plane
    band = band_m
    n_used = 0
    for _ in range(iters):
        h = cur.height(xyz)
        sel = near & (np.abs(h) < band)
        n_used = int(sel.sum())
        if n_used < 200:
            break
        P = xyz[sel]
        A = np.c_[np.ones(len(P)), P[:, 0], P[:, 1]]
        (c, a, b), *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
        cur = Plane(c, a, b)
        band = max(0.004, band / 2)
    h_near = cur.height(xyz[near])
    resid = h_near[np.abs(h_near) < 0.02]
    # the table's depth noise: MAD-based sigma of the heights of the near-plane points (objects are outside +-2 cm
    # or a small minority); the object threshold is set from it
    sigma = float(1.4826 * np.median(np.abs(resid - np.median(resid)))) if len(resid) > 100 else None
    info = {"n_points": n_used, "offset_at_centre_m": float(cur.z(*cxy) - plane.z(*cxy)),
            "tilt_deg_about_y": math.degrees(math.atan(cur.a)), "tilt_deg_about_x": math.degrees(math.atan(cur.b)),
            "residual_rms_m": float(np.sqrt(np.mean(resid ** 2))) if len(resid) else None, "noise_sigma_m": sigma,
            "nominal": plane.as_dict(), "refined": cur.as_dict()}
    return cur, info


def segment(xyz: np.ndarray, plane: Plane, centre_xy: Sequence[float], radius: float = 0.15, above_m: float = 0.006,
            voxel_m: float = 0.004, min_points: int = 30, min_neighbours: int = 8, neighbour_r: float = 0.006) -> Dict[str, Any]:
    """The object: points above the table within ``radius`` of ``centre_xy``, sparse points dropped (table noise
    that clears the height threshold is isolated; a surface is dense), voxel-clustered (26-connectivity), and the
    grounded cluster (its lowest point within 2 cm of the table; the arm's own fingers float) nearest the centre.
    Returns the index array into ``xyz`` and the cluster list."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    h = plane.height(xyz)
    cxy = np.asarray(centre_xy, dtype=float)[:2]
    near = np.linalg.norm(xyz[:, :2] - cxy, axis=1) < radius
    cand = np.nonzero((h > above_m) & near)[0]
    if cand.size >= min_points and min_neighbours > 0:
        tree = cKDTree(xyz[cand])
        counts = np.asarray([len(x) for x in tree.query_ball_point(xyz[cand], neighbour_r, return_length=False)]) if cand.size < 20000 \
            else tree.query_ball_point(xyz[cand], neighbour_r, return_length=True)
        cand = cand[counts > min_neighbours]
    if cand.size < min_points:
        return {"index": cand[:0], "clusters": [], "n_candidates": int(cand.size)}
    P = xyz[cand]
    lo = P.min(axis=0) - voxel_m
    ijk = np.floor((P - lo) / voxel_m).astype(int)
    grid = np.zeros(ijk.max(axis=0) + 2, dtype=np.uint8)
    grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = 1
    labels, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    lab = labels[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    clusters = []
    for k in range(1, n + 1):
        sel = lab == k
        if sel.sum() < min_points:
            continue
        pts = P[sel]
        c = pts.mean(axis=0)
        hh = plane.height(pts)
        clusters.append({"label": k, "n": int(sel.sum()), "centre": c.tolist(),
                         "dist_to_centre": float(np.linalg.norm(c[:2] - cxy)), "height": float(hh.max()),
                         "base_height": float(hh.min()), "grounded": bool(hh.min() < 0.02)})
    if not clusters:
        return {"index": cand[:0], "clusters": [], "n_candidates": int(cand.size)}
    grounded = [c for c in clusters if c["grounded"]] or clusters
    best = min(grounded, key=lambda c: c["dist_to_centre"])
    return {"index": cand[lab == best["label"]], "clusters": clusters, "chosen": best, "n_candidates": int(cand.size)}


def fuse(views: Sequence[Dict[str, Any]], plane: Plane, centre_xy: Sequence[float], radius: float = 0.15,
         edge_jump_m: float = 0.015, voxel_m: float = 0.004, above_m: float = 0.006) -> Dict[str, Any]:
    """All views -> one object cloud.  Returns xyz/rgb/view_id of the object points, the per-view pixel masks of
    the object (for the silhouette score) and the view-consistency figures."""
    per_view = []
    for i, v in enumerate(views):
        u = unproject_view(v, edge_jump_m=edge_jump_m)
        per_view.append(u)
    xyz = np.concatenate([u["xyz"] for u in per_view]) if per_view else np.zeros((0, 3))
    rgb = np.concatenate([u["rgb"] for u in per_view]) if per_view else np.zeros((0, 3), np.uint8)
    vid = np.concatenate([np.full(len(u["xyz"]), i) for i, u in enumerate(per_view)]) if per_view else np.zeros(0, int)
    plane_seen, plane_info = refine_plane(xyz, plane, centre_xy) if len(xyz) else (plane, {})
    sigma = plane_info.get("noise_sigma_m") or 0.0
    above = max(above_m, 4.0 * sigma)              # table noise must not reach the threshold (it percolates into the object)
    plane_info["above_m"] = above
    seg = segment(xyz, plane_seen, centre_xy, radius=radius, above_m=above, voxel_m=voxel_m)
    idx = seg["index"]
    masks = []
    for i, (v, u) in enumerate(zip(views, per_view)):
        m = np.zeros(np.asarray(v["depth"]).shape, dtype=bool)
        sel = idx[vid[idx] == i]
        if sel.size:
            local = sel - sum(len(per_view[j]["xyz"]) for j in range(i))      # into this view's own point list
            uv = u["uv"][local]
            m[uv[:, 1], uv[:, 0]] = True
        masks.append(m)
    return {"xyz": xyz[idx], "rgb": rgb[idx], "view_id": vid[idx], "masks": masks, "segmentation": seg,
            "plane": plane_seen, "plane_info": plane_info,
            "consistency": view_consistency(xyz[idx], vid[idx], len(views))}


def view_consistency(xyz: np.ndarray, vid: np.ndarray, n_views: int) -> List[Dict[str, Any]]:
    """Per view: median and 90th-percentile distance from its object points to the nearest point of any other
    view.  With exact camera poses this is the voxel scale; a hand-eye error shows as a larger figure."""
    from scipy.spatial import cKDTree
    out = []
    for i in range(n_views):
        mine, others = xyz[vid == i], xyz[vid != i]
        if len(mine) < 10 or len(others) < 10:
            out.append({"view": i, "n": int(len(mine)), "median_m": None, "p90_m": None})
            continue
        d, _ = cKDTree(others).query(mine, k=1)
        out.append({"view": i, "n": int(len(mine)), "median_m": float(np.median(d)), "p90_m": float(np.percentile(d, 90))})
    return out


# --------------------------------------------------------------------------------------------- summary
def _yaw_frame(xy: np.ndarray) -> Tuple[float, np.ndarray]:
    """PCA yaw of a footprint and its centre."""
    c = xy.mean(axis=0)
    cov = np.cov((xy - c).T)
    w, V = np.linalg.eigh(cov)
    ax = V[:, int(np.argmax(w))]
    yaw = math.atan2(ax[1], ax[0])
    return yaw, c


def min_area_yaw(xy: np.ndarray, step_deg: float = 0.5) -> Tuple[float, np.ndarray, np.ndarray]:
    """Yaw (rad, in [0, 90)) of the smallest-area axis-aligned rectangle round the footprint's convex hull, its
    centre and its half-extents.  Rotating calipers on a grid; the hull keeps it cheap."""
    from scipy.spatial import ConvexHull
    pts = xy
    if len(xy) > 50:
        try:
            pts = xy[ConvexHull(xy).vertices]
        except Exception:  # noqa: BLE001 - degenerate footprint: use all points
            pts = xy
    best = None
    for deg in np.arange(0.0, 90.0, step_deg):
        yaw = math.radians(deg)
        R = rot_z(yaw)[:2, :2]
        local = pts @ R
        lo, hi = local.min(axis=0), local.max(axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, yaw, lo, hi)
    _, yaw, lo, hi = best
    R = rot_z(yaw)[:2, :2]
    centre = R @ ((lo + hi) / 2)
    return yaw, centre, (hi - lo) / 2


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def summarise(xyz: np.ndarray, plane: Plane, slices: int = 8) -> Dict[str, Any]:
    """What the agent reads before proposing shapes: centroid, height from the table to the top surface (the
    points near the table were removed with it, so the height is not the point range), the footprint's yaw and
    extents, and a radius profile: per height band, the median and 95th-percentile horizontal distance of the
    points from the vertical axis through the footprint centre."""
    if len(xyz) < 10:
        return {"n": int(len(xyz))}
    h = plane.height(xyz)
    # the top surface: the median height of the top band (a percentile of noisy heights overestimates by ~2 sigma)
    p98 = float(np.percentile(h, 98))
    band = h > p98 - 0.012
    top = float(np.median(h[band])) if band.sum() >= 20 else p98
    yaw, cxy = _yaw_frame(xyz[:, :2])
    local = (xyz[:, :2] - cxy) @ rot_z(yaw)[:2, :2]
    ext = np.percentile(local, [1, 99], axis=0)
    r = np.linalg.norm(xyz[:, :2] - cxy, axis=1)
    bands = np.linspace(0.0, top, slices + 1)
    profile = []
    for lo, hi in zip(bands[:-1], bands[1:]):
        sel = (h >= lo) & (h < hi)
        if sel.sum() < 5:
            profile.append({"h_lo": float(lo), "h_hi": float(hi), "n": int(sel.sum())})
            continue
        profile.append({"h_lo": float(lo), "h_hi": float(hi), "n": int(sel.sum()), "r_median": float(np.median(r[sel])),
                        "r_p95": float(np.percentile(r[sel], 95)),
                        "xy_extent": (np.percentile(local[sel], 99, axis=0) - np.percentile(local[sel], 1, axis=0)).tolist()})
    return {"n": int(len(xyz)), "centroid": xyz.mean(axis=0).tolist(), "footprint_centre": cxy.tolist(),
            "table_z_at_centre": float(plane.z(cxy[0], cxy[1])), "height_m": top, "yaw_deg": math.degrees(yaw),
            "extent_along_yaw_m": float(ext[1, 0] - ext[0, 0]), "extent_across_yaw_m": float(ext[1, 1] - ext[0, 1]),
            "radius_profile": profile}


# --------------------------------------------------------------------------------------------- primitives
def part_distance(p_obj: np.ndarray, part: Dict[str, Any]) -> np.ndarray:
    """Unsigned distance from points (object frame) to a part's surface (closed form; box exact outside, inner
    distance to the nearest face inside)."""
    q = np.zeros(4)
    import mujoco
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(part.get("quat", [1, 0, 0, 0]), dtype=float))
    R = R.reshape(3, 3)
    p = (p_obj - np.asarray(part["pos"], dtype=float)) @ R          # into the part frame
    size = np.asarray(part["size"], dtype=float)
    t = part["type"]
    if t == "box":
        d = np.abs(p) - size
        outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
        inside = np.minimum(np.max(d, axis=1), 0.0)
        return outside + np.abs(inside)
    if t == "sphere":
        return np.abs(np.linalg.norm(p, axis=1) - size[0])
    if t == "cylinder":
        rad = np.linalg.norm(p[:, :2], axis=1) - size[0]
        axial = np.abs(p[:, 2]) - size[1]
        outside = np.linalg.norm(np.stack([np.maximum(rad, 0.0), np.maximum(axial, 0.0)], axis=1), axis=1)
        inside = np.abs(np.minimum(np.maximum(rad, axial), 0.0))
        return outside + inside
    if t == "capsule":
        z = np.clip(p[:, 2], -size[1], size[1])
        return np.abs(np.linalg.norm(p - np.stack([np.zeros(len(p)), np.zeros(len(p)), z], axis=1), axis=1) - size[0])
    raise ValueError(f"unknown part type {t!r}")


def to_object_frame(xyz: np.ndarray, pose: Dict[str, Any]) -> np.ndarray:
    R = rot_z(math.radians(pose.get("yaw_deg", 0.0)))
    return (xyz - np.asarray(pose["pos"], dtype=float)) @ R


def distance_to_parts(xyz: np.ndarray, prims: Dict[str, Any]) -> np.ndarray:
    p = to_object_frame(xyz, prims["pose"])
    return np.min(np.stack([part_distance(p, part) for part in prims["parts"]], axis=1), axis=1)


def part_colours(xyz: np.ndarray, rgb: np.ndarray, prims: Dict[str, Any]) -> None:
    """Mean colour of the points nearest each part, written into the parts (``rgb``)."""
    if len(xyz) == 0:
        return
    p = to_object_frame(xyz, prims["pose"])
    D = np.stack([part_distance(p, part) for part in prims["parts"]], axis=1)
    owner = np.argmin(D, axis=1)
    for i, part in enumerate(prims["parts"]):
        sel = owner == i
        if sel.sum() >= 5:
            part["rgb"] = np.asarray(rgb[sel], dtype=float).mean(axis=0).round(1).tolist()


def _circle_fit(xy: np.ndarray) -> Tuple[np.ndarray, float]:
    """Algebraic (Kasa) circle fit."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    r = math.sqrt(max(sol[2] + c @ c, 1e-12))
    return c, r


def refine_candidate(xyz: np.ndarray, prims: Dict[str, Any], max_points: int = 20000) -> None:
    """Nelder-Mead on the candidate's free parameters (xy centre, yaw and horizontal half-sizes of a box; xy centre
    and radius of a cylinder or sphere) minimising the mean point-to-surface distance; the height stays as
    measured from the table.  In place."""
    from scipy.optimize import minimize
    part = prims["parts"][0]
    P = xyz if len(xyz) <= max_points else xyz[np.random.default_rng(0).choice(len(xyz), max_points, replace=False)]
    pose = prims["pose"]
    t = part["type"]
    if t == "box":
        x0 = [pose["pos"][0], pose["pos"][1], math.radians(pose["yaw_deg"]), part["size"][0], part["size"][1]]
    else:
        x0 = [pose["pos"][0], pose["pos"][1], part["size"][0]]

    def apply(x):
        pose["pos"][0], pose["pos"][1] = float(x[0]), float(x[1])
        if t == "box":
            pose["yaw_deg"] = math.degrees(float(x[2]))
            part["size"][0], part["size"][1] = float(abs(x[3])), float(abs(x[4]))
        else:
            part["size"][0] = float(abs(x[2]))

    def cost(x):
        apply(x)
        return float(distance_to_parts(P, prims).mean())

    r = minimize(cost, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 400})
    apply(r.x if r.fun <= cost(np.asarray(x0)) else np.asarray(x0))
    if t == "box":
        sx, sy = part["size"][0], part["size"][1]
        pose["symmetry_deg"] = 90.0 if abs(sx - sy) < 0.1 * max(sx, sy) else 180.0
        pose["yaw_deg"] = (pose["yaw_deg"] + 45.0) % 90.0 - 45.0 if pose["symmetry_deg"] == 90.0 else (pose["yaw_deg"] + 90.0) % 180.0 - 90.0


def fit_auto(xyz: np.ndarray, plane: Plane, rgb: Optional[np.ndarray] = None, name: str = "object",
             candidates: Sequence[str] = ("box", "cylinder", "sphere")) -> Dict[str, Any]:
    """First fit: a box (PCA yaw, extents), a vertical cylinder (circle fit of the footprint) and a sphere, each
    standing on the table; the one with the smallest mean point-to-surface distance wins.  Height is measured
    from the table plane to the top surface."""
    s = summarise(xyz, plane)
    h = s["height_m"]
    cxy = np.asarray(s["footprint_centre"])
    z0 = s["table_z_at_centre"]
    yaw = math.radians(s["yaw_deg"])
    results = []
    if "box" in candidates:
        # the footprint's 1-99 percentile band in the min-area frame (the hull alone is noise-sensitive)
        byaw, _, _ = min_area_yaw(xyz[:, :2])
        R2 = rot_z(byaw)[:2, :2]
        local = xyz[:, :2] @ R2
        lo, hi = np.percentile(local, 1, axis=0), np.percentile(local, 99, axis=0)
        centre = R2 @ ((lo + hi) / 2)
        sx, sy = (hi - lo) / 2
        sym = 90.0 if abs(sx - sy) < 0.1 * max(sx, sy) else 180.0
        results.append({"name": name, "pose": {"pos": [float(centre[0]), float(centre[1]), float(z0)], "yaw_deg": math.degrees(byaw),
                                               "symmetry_deg": sym},
                        "parts": [{"type": "box", "size": [float(sx), float(sy), float(h / 2)], "pos": [0.0, 0.0, float(h / 2)],
                                   "quat": [1.0, 0.0, 0.0, 0.0]}]})
    if "cylinder" in candidates:
        c, r = _circle_fit(xyz[:, :2])
        results.append({"name": name, "pose": {"pos": [float(c[0]), float(c[1]), float(z0)], "yaw_deg": 0.0, "symmetry_deg": 0.0},
                        "parts": [{"type": "cylinder", "size": [float(r), float(h / 2)], "pos": [0.0, 0.0, float(h / 2)],
                                   "quat": [1.0, 0.0, 0.0, 0.0]}]})
    if "sphere" in candidates:
        r = h / 2
        results.append({"name": name, "pose": {"pos": [float(cxy[0]), float(cxy[1]), float(z0)], "yaw_deg": 0.0, "symmetry_deg": 0.0},
                        "parts": [{"type": "sphere", "size": [float(r)], "pos": [0.0, 0.0, float(r)], "quat": [1.0, 0.0, 0.0, 0.0]}]})
    for res in results:
        refine_candidate(xyz, res)
        d = distance_to_parts(xyz, res)
        res["fit"] = {"mean_dist_m": float(d.mean()), "p95_dist_m": float(np.percentile(d, 95)), "n_points": int(len(xyz))}
        res["height_m"] = float(h)
    best = min(results, key=lambda r: r["fit"]["mean_dist_m"])
    best["fit"]["candidates"] = {r["parts"][0]["type"]: r["fit"]["mean_dist_m"] for r in results}
    best["summary"] = s
    if rgb is not None:
        part_colours(xyz, rgb, best)
    return best


# --------------------------------------------------------------------------------------------- rendering + score
def _mjcf_parts(prims: Dict[str, Any], name: str, rgba_from_colour: bool = True, group_visual: int = 1) -> List[str]:
    lines = []
    for i, part in enumerate(prims["parts"]):
        rgb = part.get("rgb")
        rgba = "0.8 0.8 0.8 1" if not (rgba_from_colour and rgb) else " ".join(f"{v / 255.0:.3f}" for v in rgb) + " 1"
        size = " ".join(f"{v:.6g}" for v in part["size"])
        pos = " ".join(f"{v:.6g}" for v in part["pos"])
        quat = " ".join(f"{v:.6g}" for v in part.get("quat", [1, 0, 0, 0]))
        lines.append(f'      <geom name="{name}_p{i:02d}" type="{part["type"]}" size="{size}" pos="{pos}" quat="{quat}" '
                     f'rgba="{rgba}" friction="0.8 0.005 0.0001" condim="4" priority="1" group="{group_visual}"/>')
    return lines


def render_candidate(prims: Dict[str, Any], view: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Silhouette and depth of the candidate alone, from the view's camera (K -> fovy; the principal point is
    assumed central, which the ZEDs are within a few px)."""
    import mujoco
    os.environ.setdefault("MUJOCO_GL", "egl")
    K = np.asarray(view["K"], dtype=float)
    T = np.asarray(view["T_cam_base"], dtype=float)
    h, w = np.asarray(view["depth"]).shape[:2]
    fovy = math.degrees(2.0 * math.atan(h / (2.0 * K[1, 1])))
    R_mj = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_mj.reshape(9))
    pose = prims["pose"]
    yaw = pose.get("yaw_deg", 0.0)
    body_quat = np.array([math.cos(math.radians(yaw) / 2), 0.0, 0.0, math.sin(math.radians(yaw) / 2)])
    xml = "\n".join([
        '<mujoco model="candidate">', f'  <visual><map znear="0.01" zfar="5"/><quality shadowsize="0" offsamples="0"/>'
        f'<global offwidth="{w}" offheight="{h}"/></visual>', '  <statistic extent="2" center="0 0 0"/>',
        '  <worldbody>',
        f'    <camera name="view" pos="{T[0, 3]:.6g} {T[1, 3]:.6g} {T[2, 3]:.6g}" quat="{q[0]:.6g} {q[1]:.6g} {q[2]:.6g} {q[3]:.6g}" '
        f'fovy="{fovy:.6g}" resolution="{w} {h}"/>',
        f'    <body name="obj" pos="{pose["pos"][0]:.6g} {pose["pos"][1]:.6g} {pose["pos"][2]:.6g}" '
        f'quat="{body_quat[0]:.6g} {body_quat[1]:.6g} {body_quat[2]:.6g} {body_quat[3]:.6g}">',
        *_mjcf_parts(prims, "obj", rgba_from_colour=False, group_visual=0),
        '    </body>', '  </worldbody>', '</mujoco>'])
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, height=h, width=w)
    r.enable_segmentation_rendering()
    r.update_scene(d, camera="view")
    seg = r.render()[..., 0]
    r.disable_segmentation_rendering()
    r.enable_depth_rendering()
    r.update_scene(d, camera="view")
    depth = r.render().astype(np.float32).copy()
    r.disable_depth_rendering()
    r.close()
    mask = seg >= 0
    depth[~mask] = np.nan
    return {"mask": mask, "depth": depth}


def score(prims: Dict[str, Any], xyz: np.ndarray, views: Sequence[Dict[str, Any]], masks: Sequence[np.ndarray],
          render: bool = True) -> Dict[str, Any]:
    """Point-to-surface distance of the object cloud, and per view the silhouette IoU and depth error of the
    candidate rendered from that view's pose against the view's object pixels (the fused cloud's pixels: the real
    mask comes from the same depth that made the fit, so IoU rewards consistency, not independent truth)."""
    d = distance_to_parts(xyz, prims)
    out = {"n_points": int(len(xyz)), "mean_dist_m": float(d.mean()) if len(d) else None,
           "p95_dist_m": float(np.percentile(d, 95)) if len(d) else None,
           "frac_within_5mm": float((d < 0.005).mean()) if len(d) else None, "views": []}
    if not render:
        return out
    ious, derrs = [], []
    for i, (v, m_real) in enumerate(zip(views, masks)):
        r = render_candidate(prims, v)
        m_sim = r["mask"]
        inter, union = (m_sim & m_real).sum(), (m_sim | m_real).sum()
        iou = float(inter / union) if union else None
        depth = np.asarray(v["depth"], dtype=float)
        both = m_sim & m_real & np.isfinite(depth)
        derr = float(np.abs(r["depth"][both] - depth[both]).mean()) if both.sum() > 20 else None
        row = {"view": i, "camera": str(v.get("camera", "")), "iou": iou, "depth_err_m": derr,
               "real_px": int(m_real.sum()), "sim_px": int(m_sim.sum())}
        out["views"].append(row)
        if iou is not None:
            ious.append(iou)
        if derr is not None:
            derrs.append(derr)
    out["iou_mean"] = float(np.mean(ious)) if ious else None
    out["depth_err_mean_m"] = float(np.mean(derrs)) if derrs else None
    return out


# --------------------------------------------------------------------------------------------- emit + check
def _part_volume(part: Dict[str, Any]) -> float:
    s = np.asarray(part["size"], dtype=float)
    t = part["type"]
    if t == "box":
        return float(8 * s[0] * s[1] * s[2])
    if t == "cylinder":
        return float(math.pi * s[0] ** 2 * 2 * s[1])
    if t == "sphere":
        return float(4 / 3 * math.pi * s[0] ** 3)
    if t == "capsule":
        return float(math.pi * s[0] ** 2 * 2 * s[1] + 4 / 3 * math.pi * s[0] ** 3)
    raise ValueError(t)


def emit(prims: Dict[str, Any], name: Optional[str] = None, out_dir: str = ASSETS_DIR, mass_g: Optional[float] = None,
         density: float = 600.0) -> str:
    """Primitives -> sim/assets/<name>/<name>.xml in scan_to_mjcf.py's layout (body = base centre on the table,
    freejoint <name>_free); each part is both the visual and the collision geom.  Mass: ``mass_g`` split by
    volume, else ``density`` kg/m^3 per part."""
    name = name or prims["name"]
    adir = os.path.join(out_dir, name)
    os.makedirs(adir, exist_ok=True)
    vols = [_part_volume(p) for p in prims["parts"]]
    lines = [f'<mujoco model="{name}">',
             "  <!-- generated by real2sim/scan_pipeline.py (wrist-camera scan -> primitives); attach with",
             "       sim.sim_robot.build_model(scene, extra_assets=[this file]) -->",
             "  <worldbody>", f'    <body name="{name}" pos="0.1853 0.3738 0">', f'      <freejoint name="{name}_free"/>']
    for i, (part, vol) in enumerate(zip(prims["parts"], vols)):
        rgb = part.get("rgb") or [200, 200, 200]
        rgba = " ".join(f"{v / 255.0:.3f}" for v in rgb) + " 1"
        size = " ".join(f"{v:.6g}" for v in part["size"])
        pos = " ".join(f"{v:.6g}" for v in part["pos"])
        quat = " ".join(f"{v:.6g}" for v in part.get("quat", [1, 0, 0, 0]))
        mass = f'mass="{(mass_g / 1000.0) * vol / sum(vols):.6g}"' if mass_g else f'density="{density:.6g}"'
        lines.append(f'      <geom name="{name}_p{i:02d}" type="{part["type"]}" size="{size}" pos="{pos}" quat="{quat}" '
                     f'rgba="{rgba}" {mass} friction="0.8 0.005 0.0001" condim="4" priority="1" group="1"/>')
    lines += ["    </body>", "  </worldbody>", "</mujoco>", ""]
    xml_path = os.path.join(adir, f"{name}.xml")
    with open(xml_path, "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(adir, "meta.json"), "w") as f:
        json.dump({"name": name, "source": "scan_pipeline", "primitives": prims, "mass_g": mass_g, "density": density}, f, indent=1)
    return xml_path


def check(xml_path: str, prims: Dict[str, Any], seconds: float = 1.0) -> Dict[str, Any]:
    """The asset in the bench scene at the fitted pose: how far it drops or tilts after ``seconds`` of physics."""
    import sys
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import mujoco
    import robot_server as rs
    from sim.sim_robot import SimRobot
    name = os.path.splitext(os.path.basename(xml_path))[0]
    robot = SimRobot(scene_path=rs.BENCH_SCENE, extra_assets=[xml_path], realtime=False, verbose=False)
    m, d = robot.model, robot.data
    pose = prims["pose"]
    yaw = math.radians(pose.get("yaw_deg", 0.0))
    quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    robot.reset()
    robot.place_asset(name, [pose["pos"][0], pose["pos"][1], pose["pos"][2] + 0.002], quat)
    mujoco.mj_forward(m, d)
    bid = m.body(f"{name}/{name}").id
    p0, R0 = d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy()
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    p1, R1 = d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy()
    tilt = math.degrees(math.acos(np.clip((R0.T @ R1).trace() / 2 - 0.5, -1, 1)))
    return {"drop_m": float(p0[2] - p1[2]), "slide_m": float(np.linalg.norm(p1[:2] - p0[:2])), "tilt_deg": float(tilt),
            "settled_pos": p1.tolist(), "stable": bool(abs(p0[2] - p1[2]) < 0.01 and tilt < 5.0)}


# --------------------------------------------------------------------------------------------- pose only
def pose_from_views(views: Sequence[Dict[str, Any]], known: Dict[str, Any], plane: Plane, centre_xy: Sequence[float],
                    radius: float = 0.15) -> Dict[str, Any]:
    """Object pose with the shape known (one view is enough): position from the footprint of the top surface
    (the part of a box or cylinder every view sees), yaw from the footprint's PCA reduced by the shape's symmetry."""
    f = fuse(views, plane, centre_xy, radius=radius)
    xyz = f["xyz"]
    if len(xyz) < 10:
        return {"ok": False, "reason": "no object points", "segmentation": f["segmentation"]}
    plane = f["plane"]
    h = plane.height(xyz)
    top = np.percentile(h, 98)
    cap = xyz[h > top - 0.012]
    cxy = cap[:, :2].mean(axis=0) if len(cap) >= 10 else xyz[:, :2].mean(axis=0)
    sym = float(known["pose"].get("symmetry_deg", 0.0))
    yaw_deg = 0.0
    if sym > 0:
        yaw, _, _ = min_area_yaw(xyz[:, :2])
        yaw_deg = (math.degrees(yaw) + sym / 2) % sym - sym / 2
    pose = {"pos": [float(cxy[0]), float(cxy[1]), float(plane.z(cxy[0], cxy[1]))], "yaw_deg": float(yaw_deg), "symmetry_deg": sym}
    cand = dict(known) | {"pose": pose}
    d = distance_to_parts(xyz, cand)
    return {"ok": True, "pose": pose, "height_m": float(top), "n_points": int(len(xyz)), "mean_dist_m": float(d.mean()),
            "consistency": f["consistency"]}


def save_prims(prims: Dict[str, Any], path: str) -> None:
    with open(path, "w") as f:
        json.dump(prims, f, indent=1)


def load_prims(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)
