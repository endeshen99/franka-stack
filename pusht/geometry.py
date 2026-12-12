"""Push-T geometry: the block's footprint, its outline with inward normals, point clouds, and pose metrics.

All of this is derived from the block's 3D model (two boxes, see real2sim/make_tblock.py); the controller and
the student never see the simulator's state other than through poses and these shape functions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Rect:
    cx: float
    cy: float
    w: float   # extent along x
    h: float   # extent along y

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (np.abs(x - self.cx) <= self.w / 2) & (np.abs(y - self.cy) <= self.h / 2)


# Classic Push-T proportions, footprint centroid at the origin (bar at +y, along x).
_BAR_W, _BAR_H, _STEM_W, _STEM_H = 0.120, 0.030, 0.030, 0.090
_A_BAR, _A_STEM = _BAR_W * _BAR_H, _STEM_W * _STEM_H
_YB = (_A_STEM * (_BAR_H / 2 + _STEM_H / 2)) / (_A_BAR + _A_STEM)      # bar centre y so that the centroid is 0
BAR = Rect(0.0, _YB, _BAR_W, _BAR_H)
STEM = Rect(0.0, _YB - _BAR_H / 2 - _STEM_H / 2, _STEM_W, _STEM_H)
T_HEIGHT = 0.025
T_MASS = 0.095          # kg, wood density ~600 kg/m^3 over 157.5 cm^3
T_FRICTION = 0.7
PUSHER_RADIUS = 0.010   # closed Franka fingertips seen from above, approximated as a disc
PUSHER_Z = 0.012        # EE height while pushing: pads span EE +-1 cm -> 2..22 mm above the table on a 25 mm block


def outline(step: float = 0.005) -> Tuple[np.ndarray, np.ndarray]:
    """Points on the T's footprint boundary (T frame, xy) with INWARD unit normals, ``step`` apart.

    Built from the two rectangles: edge segments, with the parts of the bar's bottom edge and the stem's top
    edge that lie inside the other rectangle removed (they are interior)."""
    pts: List[np.ndarray] = []
    nrm: List[np.ndarray] = []

    def add_edge(p0, p1, inward):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = float(np.linalg.norm(p1 - p0))
        if L < 1e-9:                                        # degenerate piece (e.g. the stem's top edge outside the bar)
            return
        n = max(2, int(round(L / step)) + 1)
        for s in (np.arange(n) + 0.5) / n:                 # mid-step samples: never land on a corner
            pts.append(p0 + s * (p1 - p0))
            nrm.append(np.asarray(inward, float))

    def rect_edges(r: Rect, skip_bottom_x=None, skip_top_x=None):
        x0, x1 = r.cx - r.w / 2, r.cx + r.w / 2
        y0, y1 = r.cy - r.h / 2, r.cy + r.h / 2
        add_edge((x1, y0), (x1, y1), (-1, 0))          # right edge, inward = -x
        add_edge((x0, y1), (x0, y0), (1, 0))           # left edge
        # top edge (y1), inward = -y
        if skip_top_x is None:
            add_edge((x1, y1), (x0, y1), (0, -1))
        else:
            a, b = skip_top_x
            add_edge((x1, y1), (b, y1), (0, -1))
            add_edge((a, y1), (x0, y1), (0, -1))
        # bottom edge (y0), inward = +y
        if skip_bottom_x is None:
            add_edge((x0, y0), (x1, y0), (0, 1))
        else:
            a, b = skip_bottom_x
            add_edge((x0, y0), (a, y0), (0, 1))
            add_edge((b, y0), (x1, y0), (0, 1))

    sx0, sx1 = STEM.cx - STEM.w / 2, STEM.cx + STEM.w / 2
    rect_edges(BAR, skip_bottom_x=(sx0, sx1))
    rect_edges(STEM, skip_top_x=(sx0, sx1))
    P, N = np.array(pts), np.array(nrm)
    keep = ~inside(P[:, 0], P[:, 1], shrink=1e-6)      # drop any sample that fell strictly inside
    return P[keep], N[keep]


def inside(x: np.ndarray, y: np.ndarray, shrink: float = 0.0) -> np.ndarray:
    """Membership test for footprint points (T frame). ``shrink`` tightens the rectangles."""
    b = Rect(BAR.cx, BAR.cy, BAR.w - 2 * shrink, BAR.h - 2 * shrink)
    s = Rect(STEM.cx, STEM.cy, STEM.w - 2 * shrink, STEM.h - 2 * shrink)
    return b.contains(x, y) | s.contains(x, y)


def pose_matrix(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def transform_xy(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    P = np.atleast_2d(P)
    return P @ T[:2, :2].T + T[:2, 2]


def rotate_xy(T: np.ndarray, V: np.ndarray) -> np.ndarray:
    return np.atleast_2d(V) @ T[:2, :2].T


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def pose_error(pose: Tuple[float, float, float], goal: Tuple[float, float, float]) -> Tuple[float, float]:
    """(position error [m], |yaw error| [rad])."""
    d = math.hypot(pose[0] - goal[0], pose[1] - goal[1])
    return d, abs(wrap(pose[2] - goal[2]))


def footprint_iou(pose: Tuple[float, float, float], goal: Tuple[float, float, float], res: float = 0.002) -> float:
    """Intersection over union of the two T footprints on a raster of ``res`` metres (the Push-T coverage metric)."""
    half = 0.16
    cx, cy = goal[0], goal[1]
    xs = np.arange(cx - half, cx + half, res)
    ys = np.arange(cy - half, cy + half, res)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel()], 1)

    def mask(p):
        Ti = np.linalg.inv(pose_matrix(*p))
        q = transform_xy(Ti, pts)
        return inside(q[:, 0], q[:, 1])

    a, b = mask(pose), mask(goal)
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def sample_surface_points(mesh, n: int, seed: int = 0) -> np.ndarray:
    """Deterministic area-weighted surface sample of the block mesh (T frame, metres, n x 3)."""
    rng = np.random.default_rng(seed)
    tri = mesh.triangles
    areas = mesh.area_faces
    idx = rng.choice(len(tri), size=n, p=areas / areas.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    a, b, c = tri[idx, 0], tri[idx, 1], tri[idx, 2]
    return (1 - s)[:, None] * a + (s * (1 - r2))[:, None] * b + (s * r2)[:, None] * c


def points_in_world(points_T: np.ndarray, pose: Tuple[float, float, float], z0: float = 0.0) -> np.ndarray:
    """T-frame points (n x 3, base at z=0) -> base frame for a block at (x, y, yaw) on a table at z0."""
    T = pose_matrix(*pose)
    xy = transform_xy(T, points_T[:, :2])
    return np.column_stack([xy, points_T[:, 2] + z0])


def yaw_from_quat_xyzw(q) -> float:
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_to_quat_wxyz(yaw: float) -> List[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
