"""Hand-eye calibration for the station cameras (ZED 2i shoulder; wrist: RealSense D405 or ZED Mini, ``--wrist-camera``).

Frames (DROID convention, real2sim/cameras.md): a "pose" is ``[x, y, z, rx, ry, rz]`` metres / radians with
``R = Rz(rz) Ry(ry) Rx(rx)`` (scipy ``R.from_euler("xyz")``, extrinsic). For the wrist camera the pose is
cam -> gripper (``T_ee_cam``: ``p_ee = R p_cam + t``); for the shoulder camera cam -> base (``T_base_cam``).
Camera frames are OpenCV optical frames (+z forward, +y down). "Gripper"/EE is O_T_EE (fingertip centre).

Board: ChArUco 4 x 3 squares, 50 mm squares, 38 mm markers, DICT_4X4_50 (``--print-board`` writes it at
300 dpi with a 100 mm ruler; measure the printed ruler and pass ``--ruler-mm <measured>`` so the board
geometry is scaled by what the printer actually did). Board frame: origin at the outer corner of square
(0, 0) (top-left of the print), x along the long edge (4 squares = 200 mm), y along the short edge (150 mm),
z = x cross y, i.e. INTO the table when the board lies face up. Intrinsics come from each SDK (ZED left
camera, rectified; D405 colour stream, which is the left imager the depth is aligned to); nothing is estimated.

Modes
-----
``--wrist``: board fixed on the table. The arm visits ``--n-poses`` scripted poses over the board (height
0.25-0.45 m, tilt +-25 deg, yaw +-20 deg), each a slow ``move_ee`` (``--dyn``), pauses, captures a wrist frame and
the EE pose. The poses are planned for the CAMERA (looking down at the board centre); with ``--wrist-camera
zedmini`` the EE poses are derived through the bracket's nominal camera pose (62 mm outboard of the hand, optical
axis tilted 30 deg toward the fingers, ``ZEDMINI_T_EE_CAM_NOMINAL``), so the board stays centred in the tilted
camera. The nominal pose only aims the poses; the solution does not depend on it. ``CharucoDetector`` -> board pose; AX = XB hand-eye (Daniilidis; Tsai and Park reported for
agreement) -> ``T_ee_cam``.
``--shoulder``: a single ArUco marker (``--gripper-marker-id``, ``--gripper-marker-mm``) on the gripper, the ZED
watches the same poses. The marker offset ``T_ee_marker`` is solved (same AX = XB problem) unless
``--marker-offset`` gives it; then ``T_base_cam = T_base_ee T_ee_marker T_cam_marker^-1`` averaged over poses.
``--shoulder-from-board``: the board's pose in the base frame is known (``--board-pose`` from ``--touch``, which
records the EE position at three board corners on Enter), so ``--frames`` ZED frames give ``T_base_cam``
directly. This is the per-session quick recalibration.

Residuals: per frame the reprojection RMS [px]; for the hand-eye solution the consistency error, i.e. the
spread (RMS and max over poses) of the implied constant transform (``T_base_board`` for --wrist,
``T_base_cam`` for --shoulder) in mm and deg. Frames with no board / fewer than ``--min-corners`` (4) corners
are rejected. The result is NOT written when the consistency RMS exceeds ``--max-mm`` (5) or ``--max-deg`` (1).

Output: ``real2sim/calibration.json`` in DROID's format (``"<serial>_left": {"pose": [...], "timestamp": t}``)
plus a ``matrices`` block (4x4, residuals, intrinsics, n poses, solver), an append-only ``history`` and the
board description. ``--apply-to-sim`` rewrites the ``shoulder`` camera of ``sim/scenes/table_cup.xml`` from
``T_base_cam`` and stores the wrist camera's pose in the hand frame under ``sim`` (``sim/sim_robot.py``
reads it when building the model).

Safety: nothing connects to 172.16.0.2 unless ``--robot-run`` is given (FakeRobot otherwise); real cameras open
only without ``--fake``. ``--fake`` runs the whole pipeline on a synthetic rig: FakeRobot poses and board /
marker images rendered by projective warping (GL-free, the default) or by MuJoCo (``--fake-renderer mujoco``,
board textured into the scene, SimRobot cameras; needs an OpenGL context).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
import zlib
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from robot import BOARD_TOP_Z, BOARD_XY, HOME_POSE, HOME_Q, ROBOT_IP, WORKSPACE_YAW, FakeRobot, FrankaArm, rot_z  # noqa: E402

ZED_SERIAL = "38898172"            # Stereolabs ZED 2i, shoulder / tabletop
D405_SERIAL = "412622272773"       # Intel RealSense D405, wrist (until 2026-12-03)
ZEDMINI_SERIAL = "15750990"        # Stereolabs ZED Mini, wrist (real2sim/hardware/zedmini_wrist bracket, from 2026-12-03)
WRIST_CAMERAS = ("d405", "zedmini")
BOARD_SQUARES = (4, 3)             # (columns along x, rows along y)
SQUARE_MM = 50.0
MARKER_MM = 38.0
ARUCO_DICT = "DICT_4X4_50"
RULER_MM = 100.0                   # nominal length of the printed ruler
MIN_CORNERS = 4
AMBIGUITY_MIN = 3.0        # planar PnP: reject a frame whose alternative tilt fits within this factor of the chosen one (4.0 rejected too many poses on the rig: net worse)
TILT_FLOOR = 0.4           # scripted poses: smallest tilt as a fraction of --tilt-deg (avoids ambiguous views)
RESIDUAL_MAX_MM = 5.0
RESIDUAL_MAX_DEG = 1.0
CALIB_PATH = os.path.join(HERE, "calibration.json")
BOARD_POSE_PATH = os.path.join(HERE, "board_pose.json")
SCENE_XML = os.path.join(REPO, "sim", "scenes", "table_cup.xml")
BENCH_XML = os.path.join(REPO, "sim", "scenes", "table_bench.xml")   # the server's bench scene: rewritten too
EE_OFFSET_HAND = 0.1034            # sim: EE site is this far along the hand body's z (sim/sim_robot.py EE_OFFSET)
HANDEYE_METHODS = ("daniilidis", "tsai", "park")


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------
def make_T(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rotvec_to_matrix(rv: np.ndarray) -> np.ndarray:
    rv = np.asarray(rv, dtype=float).reshape(3)
    a = float(np.linalg.norm(rv))
    if a < 1e-12:
        return np.eye(3)
    k = rv / a
    K = skew(k)
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    cos = (np.trace(R) - 1.0) / 2.0
    a = math.acos(max(-1.0, min(1.0, cos)))
    if a < 1e-9:
        return np.zeros(3)
    if math.pi - a < 1e-6:
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.maximum(np.diag(A), 0.0))
        if A[0, 1] < 0:
            axis[1] = -axis[1]
        if A[0, 2] < 0:
            axis[2] = -axis[2]
        return axis / np.linalg.norm(axis) * a
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(a))
    return axis * a


def rot_angle_deg(R: np.ndarray) -> float:
    return math.degrees(float(np.linalg.norm(matrix_to_rotvec(R))))


def nearest_rotation(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def euler_xyz_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """DROID / scipy ``from_euler("xyz")``: extrinsic rotations about fixed x, then y, then z."""
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def matrix_to_euler_xyz(R: np.ndarray) -> Tuple[float, float, float]:
    R = np.asarray(R, dtype=float)
    ry = math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))
    if abs(math.cos(ry)) < 1e-9:                    # gimbal lock: put everything into rx
        rx = math.atan2(R[1, 2], R[1, 1]) if ry > 0 else -math.atan2(R[1, 2], R[1, 1])
        return rx, ry, 0.0
    rx = math.atan2(R[2, 1], R[2, 2])
    rz = math.atan2(R[1, 0], R[0, 0])
    return rx, ry, rz


def T_to_pose6(T: np.ndarray) -> List[float]:
    rx, ry, rz = matrix_to_euler_xyz(T[:3, :3])
    return [float(v) for v in (*T[:3, 3], rx, ry, rz)]


def pose6_to_T(p: Sequence[float]) -> np.ndarray:
    p = [float(v) for v in p]
    return make_T(euler_xyz_to_matrix(p[3], p[4], p[5]), p[:3])


def quat_wxyz_from_matrix(R: np.ndarray) -> np.ndarray:
    rv = matrix_to_rotvec(R)
    a = float(np.linalg.norm(rv))
    if a < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.array([math.cos(a / 2), *(math.sin(a / 2) * rv / a)])


def matrix_from_quat_wxyz(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def mean_transform(Ts: Sequence[np.ndarray]) -> np.ndarray:
    """Chordal mean rotation (nearest rotation to the summed matrices) and mean translation."""
    Ts = list(Ts)
    R = nearest_rotation(sum(T[:3, :3] for T in Ts))
    t = np.mean([T[:3, 3] for T in Ts], axis=0)
    return make_T(R, t)


def transform_spread(Ts: Sequence[np.ndarray], ref: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Deviation of each transform from the (given or mean) reference: RMS and max, mm and deg."""
    Ts = list(Ts)
    ref = mean_transform(Ts) if ref is None else ref
    dmm = [1000.0 * float(np.linalg.norm(T[:3, 3] - ref[:3, 3])) for T in Ts]
    ddeg = [rot_angle_deg(T[:3, :3] @ ref[:3, :3].T) for T in Ts]
    return dict(rms_mm=float(np.sqrt(np.mean(np.square(dmm)))) if dmm else float("nan"),
                max_mm=float(max(dmm)) if dmm else float("nan"),
                rms_deg=float(np.sqrt(np.mean(np.square(ddeg)))) if ddeg else float("nan"),
                max_deg=float(max(ddeg)) if ddeg else float("nan"), n=len(Ts))


# --------------------------------------------------------------------------------------
# Hand-eye: solve A X = X B for X (all pairs i < j)
# --------------------------------------------------------------------------------------
def motion_pairs(T_a: Sequence[np.ndarray], T_b: Sequence[np.ndarray], eye_in_hand: bool) -> Tuple[List, List]:
    """Relative motions for the two classic set-ups, both as A X = X B.

    eye-in-hand (camera on the gripper, object fixed): T_base_ee_i X T_cam_obj_i = const
        A_ij = T_be_j^-1 T_be_i,  B_ij = T_co_j T_co_i^-1,  X = T_ee_cam
    eye-to-hand (camera fixed, marker on the gripper): T_base_cam = T_base_ee_i X T_cam_m_i^-1
        A_ij = T_be_j^-1 T_be_i,  B_ij = T_cm_j^-1 T_cm_i,  X = T_ee_marker
    """
    As, Bs = [], []
    n = len(T_a)
    for i in range(n):
        for j in range(i + 1, n):
            A = inv_T(T_a[j]) @ T_a[i]
            B = (T_b[j] @ inv_T(T_b[i])) if eye_in_hand else (inv_T(T_b[j]) @ T_b[i])
            if rot_angle_deg(A[:3, :3]) < 1.0:          # a pair without rotation carries no information
                continue
            As.append(A)
            Bs.append(B)
    return As, Bs


def _translation_ls(As: Sequence[np.ndarray], Bs: Sequence[np.ndarray], R_X: np.ndarray) -> np.ndarray:
    """(R_A - I) t_X = R_X t_B - t_A, least squares over all pairs."""
    M = np.vstack([A[:3, :3] - np.eye(3) for A in As])
    rhs = np.concatenate([R_X @ B[:3, 3] - A[:3, 3] for A, B in zip(As, Bs)])
    t, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    return t


def solve_tsai(As: Sequence[np.ndarray], Bs: Sequence[np.ndarray]) -> np.ndarray:
    """Tsai & Lenz (1989): rotation from the modified-Rodrigues vectors of the paired motions."""
    rows, rhs = [], []
    for A, B in zip(As, Bs):
        for R, store in ((A[:3, :3], "g"), (B[:3, :3], "c")):
            rv = matrix_to_rotvec(R)
            a = float(np.linalg.norm(rv))
            P = 2.0 * math.sin(a / 2.0) * (rv / a if a > 1e-12 else rv)
            if store == "g":
                Pg = P
            else:
                Pc = P
        rows.append(skew(Pg + Pc))
        rhs.append(Pc - Pg)
    Pp, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
    Pcg = 2.0 * Pp / math.sqrt(1.0 + float(Pp @ Pp))
    n2 = float(Pcg @ Pcg)
    R_X = (1.0 - n2 / 2.0) * np.eye(3) + 0.5 * (np.outer(Pcg, Pcg) + math.sqrt(max(4.0 - n2, 0.0)) * skew(Pcg))
    R_X = nearest_rotation(R_X)
    return make_T(R_X, _translation_ls(As, Bs, R_X))


def solve_park(As: Sequence[np.ndarray], Bs: Sequence[np.ndarray]) -> np.ndarray:
    """Park & Martin (1994): rotation from the Lie-algebra vectors alpha = R_X beta (orthogonal Procrustes)."""
    M = np.zeros((3, 3))
    for A, B in zip(As, Bs):
        M += np.outer(matrix_to_rotvec(A[:3, :3]), matrix_to_rotvec(B[:3, :3]))
    R_X = nearest_rotation(M)
    return make_T(R_X, _translation_ls(As, Bs, R_X))


def _dual_quat(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    q = quat_wxyz_from_matrix(T[:3, :3])
    qd = 0.5 * quat_mul(np.array([0.0, *T[:3, 3]]), q)
    return q, qd


def solve_daniilidis(As: Sequence[np.ndarray], Bs: Sequence[np.ndarray]) -> np.ndarray:
    """Daniilidis (1999): simultaneous rotation + translation from the dual-quaternion null space."""
    blocks = []
    for A, B in zip(As, Bs):
        qa, qad = _dual_quat(A)
        qb, qbd = _dual_quat(B)
        if float(qa @ qb) < 0:                       # same hemisphere (q and -q are the same rotation)
            qb, qbd = -qb, -qbd
        a, ad, b, bd = qa[1:], qad[1:], qb[1:], qbd[1:]
        S = np.zeros((6, 8))
        S[:3, 0] = a - b
        S[:3, 1:4] = skew(a + b)
        S[3:, 0] = ad - bd
        S[3:, 1:4] = skew(ad + bd)
        S[3:, 4] = a - b
        S[3:, 5:8] = skew(a + b)
        blocks.append(S)
    _, _, Vt = np.linalg.svd(np.vstack(blocks))
    v7, v8 = Vt[-2], Vt[-1]
    u1, v1, u2, v2 = v7[:4], v7[4:], v8[:4], v8[4:]
    # q = l1 u1 + l2 u2, q' = l1 v1 + l2 v2 with |q| = 1 and q . q' = 0
    a = float(u1 @ v1)
    b = float(u1 @ v2 + u2 @ v1)
    c = float(u2 @ v2)
    if abs(a) < 1e-12:
        roots = [-c / b] if abs(b) > 1e-12 else [0.0]
    else:
        disc = max(b * b - 4 * a * c, 0.0)
        roots = [(-b + math.sqrt(disc)) / (2 * a), (-b - math.sqrt(disc)) / (2 * a)]
    best, best_val = None, -1.0
    for s in roots:
        val = s * s * float(u1 @ u1) + 2 * s * float(u1 @ u2) + float(u2 @ u2)
        if val > best_val:
            best, best_val = s, val
    l2 = math.sqrt(1.0 / best_val)
    l1 = best * l2
    q = l1 * u1 + l2 * u2
    qd = l1 * v1 + l2 * v2
    q /= np.linalg.norm(q)
    R_X = matrix_from_quat_wxyz(q)
    t = 2.0 * quat_mul(qd, np.array([q[0], -q[1], -q[2], -q[3]]))[1:]
    return make_T(R_X, t)


SOLVERS: Dict[str, Callable] = {"daniilidis": solve_daniilidis, "tsai": solve_tsai, "park": solve_park}


def solve_handeye(As, Bs, method: str = "daniilidis") -> Dict[str, np.ndarray]:
    """All three solutions keyed by method (the caller picks ``method`` and reports the agreement)."""
    if len(As) < 3:
        raise ValueError(f"need at least 3 informative motion pairs, got {len(As)}")
    return {m: SOLVERS[m](As, Bs) for m in HANDEYE_METHODS}


def refine_eye_to_hand_points(T_be: Sequence[np.ndarray], t_cm: Sequence[np.ndarray], R0: np.ndarray, t0: np.ndarray,
                              tm0: np.ndarray, iters: int = 30) -> Tuple[np.ndarray, np.ndarray, List[float], float]:
    """Eye-to-hand refinement that uses only the marker CENTRE positions: solve
    ``R t_cm_i + t = R_be_i t_m + p_be_i`` for the camera pose (R, t) and the marker offset t_m (Gauss-Newton
    from the hand-eye initial guess). A single small marker's orientation from PnP is poor (its tilt is only
    second order in the image), but its centre is good to a few mm, so this is what the camera pose should rest
    on. Returns (T_base_cam, t_ee_marker, per-pose residuals [m], lever arm [m] of the marker positions)."""
    R, t, tm = np.asarray(R0, dtype=float).copy(), np.asarray(t0, dtype=float).copy(), np.asarray(tm0, dtype=float).copy()
    for _ in range(iters):
        rows, res = [], []
        for Tb, pc in zip(T_be, t_cm):
            Rb, pb = Tb[:3, :3], Tb[:3, 3]
            r = R @ pc + t - (Rb @ tm + pb)
            J = np.zeros((3, 9))
            J[:, 0:3] = -skew(R @ pc)
            J[:, 3:6] = np.eye(3)
            J[:, 6:9] = -Rb
            rows.append(J)
            res.append(r)
        dx, *_ = np.linalg.lstsq(np.vstack(rows), -np.concatenate(res), rcond=None)
        R = rotvec_to_matrix(dx[:3]) @ R
        t = t + dx[3:6]
        tm = tm + dx[6:9]
        if float(np.linalg.norm(dx)) < 1e-12:
            break
    resid = [float(np.linalg.norm(R @ pc + t - (Tb[:3, :3] @ tm + Tb[:3, 3]))) for Tb, pc in zip(T_be, t_cm)]
    pts = np.array([Tb[:3, :3] @ tm + Tb[:3, 3] for Tb in T_be])
    lever = float(np.sqrt(np.mean(np.sum((pts - pts.mean(0)) ** 2, axis=1)))) if len(pts) else 0.0
    return make_T(R, t), tm, resid, lever


def solver_agreement(sols: Dict[str, np.ndarray]) -> Dict[str, float]:
    names = list(sols)
    dmm, ddeg = 0.0, 0.0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            Ti, Tj = sols[names[i]], sols[names[j]]
            dmm = max(dmm, 1000.0 * float(np.linalg.norm(Ti[:3, 3] - Tj[:3, 3])))
            ddeg = max(ddeg, rot_angle_deg(Ti[:3, :3] @ Tj[:3, :3].T))
    return dict(max_mm=dmm, max_deg=ddeg)


# --------------------------------------------------------------------------------------
# Board / marker detection
# --------------------------------------------------------------------------------------
@dataclass
class Board:
    squares: Tuple[int, int] = BOARD_SQUARES
    square_m: float = SQUARE_MM / 1000.0
    marker_m: float = MARKER_MM / 1000.0
    dictionary: str = ARUCO_DICT
    ruler_mm: float = RULER_MM

    @classmethod
    def scaled(cls, ruler_mm: float = RULER_MM) -> "Board":
        return cls.make(BOARD_SQUARES, SQUARE_MM, MARKER_MM, ruler_mm)

    @classmethod
    def make(cls, squares: Tuple[int, int] = BOARD_SQUARES, square_mm: float = SQUARE_MM, marker_mm: float = MARKER_MM,
             ruler_mm: float = RULER_MM) -> "Board":
        """Board as designed (``square_mm``/``marker_mm`` nominal) corrected by the printed ruler's measured length."""
        s = float(ruler_mm) / RULER_MM
        if not (0 < marker_mm < square_mm):
            raise ValueError(f"marker ({marker_mm} mm) must be smaller than the square ({square_mm} mm)")
        if min(squares) < 2 or len(squares) != 2:
            raise ValueError(f"squares must be two counts >= 2, got {squares}")
        return cls(squares=(int(squares[0]), int(squares[1])), square_m=square_mm / 1000.0 * s,
                   marker_m=marker_mm / 1000.0 * s, ruler_mm=float(ruler_mm))

    @property
    def n_inner_corners(self) -> int:
        return (self.squares[0] - 1) * (self.squares[1] - 1)

    @property
    def size_m(self) -> Tuple[float, float]:
        return self.squares[0] * self.square_m, self.squares[1] * self.square_m

    def cv(self):
        import cv2
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        return cv2.aruco.CharucoBoard(self.squares, self.square_m, self.marker_m, d), d

    def corners_base(self, T_base_board: np.ndarray) -> np.ndarray:
        """The three touch corners in the base frame: origin, +x end (long edge), +y end (short edge)."""
        w, h = self.size_m
        pts = np.array([[0, 0, 0], [w, 0, 0], [0, h, 0]], dtype=float)
        return (T_base_board[:3, :3] @ pts.T).T + T_base_board[:3, 3]


def board_pose_from_corners(p_origin, p_x, p_y) -> np.ndarray:
    """T_base_board from three touched corners (origin, far corner along x, far corner along y)."""
    o, px, py = (np.asarray(v, dtype=float).reshape(3) for v in (p_origin, p_x, p_y))
    x = px - o
    x /= np.linalg.norm(x)
    y = py - o
    y -= x * float(x @ y)                            # orthogonalise against x
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    return make_T(np.column_stack([x, y, z]), o)


@dataclass
class Detection:
    ok: bool
    T_cam_obj: Optional[np.ndarray] = None
    n_corners: int = 0
    rms_px: float = float("nan")
    reason: str = ""
    ambiguity: float = float("inf")   # planar PnP: reprojection RMS of the alternative pose / that of the chosen one


def _reprojection_rms(obj, img, rvec, tvec, K, dist) -> float:
    import cv2
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))


def detect_board(gray: np.ndarray, board: Board, K: np.ndarray, dist: Optional[np.ndarray],
                 min_corners: int = MIN_CORNERS, use_markers: bool = False) -> Detection:
    """ChArUco board pose in the camera frame from one image (planar PnP + LM refinement).

    Planar targets have a two-fold pose ambiguity near fronto-parallel views (the board tilted the other way
    projects almost identically). IPPE returns both; a frame where the alternative fits within
    ``AMBIGUITY_MIN`` x the chosen one's reprojection RMS cannot tell them apart and is rejected."""
    import cv2
    cb, _ = board.cv()
    params = cv2.aruco.CharucoParameters()
    params.cameraMatrix = np.asarray(K, dtype=float)
    params.distCoeffs = np.zeros(5) if dist is None else np.asarray(dist, dtype=float)
    dparams = cv2.aruco.DetectorParameters()
    dparams.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # marker corners seed the chessboard-corner search
    dparams.cornerRefinementWinSize = 5
    det = cv2.aruco.CharucoDetector(cb, params, dparams)
    ch_corners, ch_ids, mk_corners, mk_ids = det.detectBoard(gray)
    n = 0 if ch_ids is None else len(ch_ids)
    if n < min_corners:
        return Detection(False, None, n, float("nan"), f"{n} ChArUco corners (< {min_corners})" if n else "board not detected")
    obj, img = cb.matchImagePoints(ch_corners, ch_ids)
    obj, img = np.asarray(obj, dtype=float).reshape(-1, 3), np.asarray(img, dtype=float).reshape(-1, 2)
    if use_markers and mk_ids is not None:
        # the marker corners span the whole board (the chessboard corners only its interior): worth their lower
        # per-corner precision when the board is small in the image, e.g. the shoulder camera a metre away
        mk_obj = {int(i): np.asarray(p, dtype=float).reshape(-1, 3) for i, p in zip(cb.getIds().ravel(), cb.getObjPoints())}
        for mid, c in zip(mk_ids.ravel(), mk_corners):
            if int(mid) not in mk_obj:          # a marker that is not on the board (e.g. the gripper marker)
                continue
            obj = np.vstack([obj, mk_obj[int(mid)]])
            img = np.vstack([img, np.asarray(c, dtype=float).reshape(-1, 2)])
    dist_arr = params.distCoeffs
    ok, rvecs, tvecs, reproj = cv2.solvePnPGeneric(obj, img, K, dist_arr, flags=cv2.SOLVEPNP_IPPE)
    if not ok or len(rvecs) == 0:
        # IPPE needs a non-degenerate homography; 4 corners with 3 in a row defeat it. SQPnP has no such limit.
        ok, rvecs, tvecs, reproj = cv2.solvePnPGeneric(obj, img, K, dist_arr, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or len(rvecs) == 0:
            return Detection(False, None, n, float("nan"), "solvePnP failed")
    reproj = np.asarray(reproj, dtype=float).ravel()
    ambiguity = float(reproj[1] / max(reproj[0], 1e-9)) if len(reproj) > 1 else float("inf")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist_arr, rvecs[0], tvecs[0])
    T = make_T(rotvec_to_matrix(rvec.ravel()), tvec.ravel())
    rms = _reprojection_rms(obj, img, rvec, tvec, K, dist_arr)
    if ambiguity < AMBIGUITY_MIN:
        return Detection(False, T, n, rms, f"ambiguous planar pose (alternative tilt fits within {ambiguity:.1f}x; "
                                           "view too close to fronto-parallel)", ambiguity)
    return Detection(True, T, n, rms, "", ambiguity)


def marker_object_points(size_m: float) -> np.ndarray:
    """Marker frame: centre origin, x right, y up, z out of the marker toward the viewer (OpenCV classic)."""
    s = size_m / 2.0
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=float)


def detect_marker(gray: np.ndarray, board: Board, marker_id: int, size_m: float, K: np.ndarray,
                  dist: Optional[np.ndarray]) -> Detection:
    import cv2
    _, d = board.cv()
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX    # polygon corners alone are ~0.5 px off
    params.cornerRefinementWinSize = 5
    det = cv2.aruco.ArucoDetector(d, params)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or marker_id not in ids.ravel().tolist():
        return Detection(False, None, 0, float("nan"), f"marker {marker_id} not detected")
    img = np.asarray(corners[ids.ravel().tolist().index(marker_id)], dtype=float).reshape(4, 2)
    obj = marker_object_points(size_m)
    dist_arr = np.zeros(5) if dist is None else np.asarray(dist, dtype=float)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist_arr, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return Detection(False, None, 4, float("nan"), "solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist_arr, rvec, tvec)
    return Detection(True, make_T(rotvec_to_matrix(rvec.ravel()), tvec.ravel()), 4,
                     _reprojection_rms(obj, img, rvec, tvec, K, dist_arr))


# --------------------------------------------------------------------------------------
# Scripted poses
# --------------------------------------------------------------------------------------
SPREAD_M = 0.06   # scripted_poses: lateral spread of the EE positions around the board centre (--spread-m)


def scripted_poses(center: Sequence[float], n: int = 20, height_m: Tuple[float, float] = (0.25, 0.45),
                   tilt_deg: float = 25.0, yaw_deg: float = 20.0, lateral_m: float = SPREAD_M,
                   tilt_floor: float = TILT_FLOOR) -> List[np.ndarray]:
    """EE poses looking down at ``center`` (base frame): heights swept over the range, tilts between
    tilt_floor*tilt_deg and tilt_deg about both horizontal axes (a near fronto-parallel view of a planar board
    has an ambiguous tilt, see detect_board), yaw +-yaw_deg, lateral offsets up to ``lateral_m`` on a golden-angle
    spiral. The lateral spread is independent of the tilt (``--spread-m``), so a low-tilt run still covers the
    board from different positions; the tilt is what gives different viewing DIRECTIONS, which the hand-eye
    depth needs. Deterministic."""
    R_down = HOME_POSE[:3, :3].copy()                # gripper pointing down, EE x = base x
    out = []
    phi = math.pi * (3.0 - math.sqrt(5.0))
    c = np.asarray(center, dtype=float)
    for k in range(n):
        u = (k + 0.5) / n
        h = height_m[0] + (height_m[1] - height_m[0]) * (0.5 * (1 - math.cos(math.pi * u)))
        ang = k * phi
        tilt = math.radians(tilt_deg) * (tilt_floor + (1.0 - tilt_floor) * math.sqrt(u))
        tx = tilt * math.sin(ang)
        ty = tilt * math.cos(ang)
        yaw = math.radians(yaw_deg) * math.sin(2.3 * ang)
        R = euler_xyz_to_matrix(tx, ty, yaw) @ R_down
        approach = R[:, 2]                           # EE z: the gripper approach axis, pointing down-ish
        p = c - approach * (h / max(-approach[2], 0.5))
        p[:2] += lateral_m * math.sqrt(u) * np.array([math.cos(ang), math.sin(ang)])
        out.append(make_T(R, p))
    return out


def zedmini_nominal_T_ee_cam(tilt_deg: float = 30.0, cam_x_m: float = -0.062, cam_z_hand_m: float = 0.0455,
                             eye_y_m: float = 0.0315) -> np.ndarray:
    """Nominal pose of the ZED Mini's LEFT eye in the EE frame, from the deployed bracket (pair-centred rev 5:
    ``bracket.py --lens-centre pair --tilt 30 --cam-x -62 --cam-z 38``, on the hand's -x face). Hand frame: camera
    body 62 mm outboard (-x), 45.5 mm along z from the flange (38 + the 7.5 mm base ring); the baseline runs along
    the finger axis (hand y) with the pair centred on the finger plane, so the left eye sits +31.5 mm along y (image
    right = -y_hand, see wrist_view_sim.camera_quat_wxyz). Optical axis (sin t, 0, cos t): tilted inboard-and-down
    toward the fingers. OpenCV frame: z = optical axis, x = image right = -y_hand, y = image down. EE = hand +
    EE_OFFSET_HAND along z. Used to AIM the calibration poses only; the hand-eye solution is independent of it."""
    t = math.radians(tilt_deg)
    z = np.array([math.sin(t), 0.0, math.cos(t)])
    x = np.array([0.0, -1.0, 0.0])
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    return make_T(R, [cam_x_m, eye_y_m, cam_z_hand_m - EE_OFFSET_HAND])


ZEDMINI_T_EE_CAM_NOMINAL = zedmini_nominal_T_ee_cam()


def ee_poses_for_camera(cam_poses: Sequence[np.ndarray], T_ee_cam_nominal: np.ndarray) -> List[np.ndarray]:
    """EE poses that put the camera (nominally at ``T_ee_cam_nominal`` in the EE frame) at each of ``cam_poses``:
    ``T_base_ee = T_base_cam T_ee_cam^-1``. scripted_poses() produces frames whose z axis points at the board
    centre, which is exactly a camera's optical axis (OpenCV), so they serve as camera poses directly."""
    T_cam_ee = inv_T(T_ee_cam_nominal)
    return [T @ T_cam_ee for T in cam_poses]


# --------------------------------------------------------------------------------------
# Cameras (real)
# --------------------------------------------------------------------------------------
class ZedCamera:
    """A ZED through the ZED SDK (2i shoulder, or the Mini wrist camera by serial): rectified LEFT image and its
    intrinsics (calibration_parameters.left_cam)."""

    def __init__(self, serial: str = ZED_SERIAL, resolution: str = "HD2K", fps: int = 15) -> None:
        import pyzed.sl as sl
        self.sl = sl
        init = sl.InitParameters()
        init.camera_resolution = getattr(sl.RESOLUTION, resolution)
        init.camera_fps = fps
        init.depth_mode = sl.DEPTH_MODE.NONE
        init.coordinate_units = sl.UNIT.METER
        if serial:
            init.set_from_serial_number(int(serial))
        self.cam = sl.Camera()
        err = self.cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED open failed: {err}")
        info = self.cam.get_camera_information()
        self.serial = str(info.serial_number)
        left = info.camera_configuration.calibration_parameters.left_cam
        self.K = np.array([[left.fx, 0.0, left.cx], [0.0, left.fy, left.cy], [0.0, 0.0, 1.0]])
        self.dist = np.asarray(left.disto, dtype=float)[:5]      # rectified view: effectively zero
        self.size = (int(left.image_size.width), int(left.image_size.height))
        self.mat = sl.Mat()
        self.runtime = sl.RuntimeParameters()

    def grab(self) -> np.ndarray:
        import cv2
        for _ in range(30):
            if self.cam.grab(self.runtime) == self.sl.ERROR_CODE.SUCCESS:
                self.cam.retrieve_image(self.mat, self.sl.VIEW.LEFT)
                bgra = self.mat.get_data()
                return cv2.cvtColor(bgra, cv2.COLOR_BGRA2GRAY)
        raise RuntimeError("ZED grab failed 30 times")

    def intrinsics(self) -> Dict[str, Any]:
        return dict(K=self.K.tolist(), dist=self.dist.tolist(), size=list(self.size), source="ZED SDK left_cam (rectified)")

    def close(self) -> None:
        self.cam.close()


class D405Camera:
    """RealSense D405 colour stream (the left imager, to which the depth is aligned) and its intrinsics."""

    def __init__(self, serial: str = D405_SERIAL, width: int = 1280, height: int = 720, fps: int = 30) -> None:
        import pyrealsense2 as rs
        self.rs = rs
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self.pipeline = rs.pipeline()
        self.profile = self.pipeline.start(cfg)
        dev = self.profile.get_device()
        self.serial = dev.get_info(rs.camera_info.serial_number)
        intr = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]])
        self.dist = np.asarray(intr.coeffs, dtype=float)[:5]
        self.size = (int(intr.width), int(intr.height))
        self.model = str(intr.model)
        for _ in range(15):                          # let exposure settle
            self.pipeline.wait_for_frames()

    def grab(self) -> np.ndarray:
        import cv2
        frames = self.pipeline.wait_for_frames(5000)
        color = frames.get_color_frame()
        return cv2.cvtColor(np.asanyarray(color.get_data()), cv2.COLOR_RGB2GRAY)

    def intrinsics(self) -> Dict[str, Any]:
        return dict(K=self.K.tolist(), dist=self.dist.tolist(), size=list(self.size),
                    source=f"pyrealsense2 color stream ({self.model})")

    def close(self) -> None:
        self.pipeline.stop()


# --------------------------------------------------------------------------------------
# Fake rig (--fake): synthetic board / marker images, GL-free by default
# --------------------------------------------------------------------------------------
def render_plane(canvas: np.ndarray, plane_img: np.ndarray, plane_size_m: Tuple[float, float], T_cam_plane: np.ndarray,
                 K: np.ndarray, origin_px: Tuple[float, float] = (0.0, 0.0), y_down: bool = True) -> np.ndarray:
    """Draw a planar texture whose metric frame is ``T_cam_plane`` into the camera image by homography.

    ``plane_img`` pixel (u, v) maps to metres (x, y) = ((u - ox) / ppm, +-(v - oy) / ppm) with
    ppm = pixels per metre from ``plane_size_m``; ``y_down`` says whether the plane's y axis follows image rows
    (ChArUco board: yes, and its z points AWAY from the viewer; classic ArUco marker frame: no, y up and z
    TOWARD the viewer). A plane seen from its back is not drawn (the detector could not read it either)."""
    import cv2
    h_px, w_px = plane_img.shape[:2]
    ppm = w_px / plane_size_m[0]
    R, t = T_cam_plane[:3, :3], T_cam_plane[:3, 3]
    toward_plane = t / max(float(np.linalg.norm(t)), 1e-9)
    visible_normal = R[:, 2] if y_down else -R[:, 2]          # the printed face's outward normal, camera frame
    if float(visible_normal @ toward_plane) <= 0.05:             # the face points away from the camera
        return canvas
    sy = 1.0 if y_down else -1.0
    px_to_m = np.array([[1.0 / ppm, 0.0, -origin_px[0] / ppm], [0.0, sy / ppm, -sy * origin_px[1] / ppm], [0.0, 0.0, 1.0]])
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t])
    H = Hm @ px_to_m
    H_out = cv2.warpPerspective(plane_img, H, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.warpPerspective(np.full(plane_img.shape[:2], 255, np.uint8), H, (canvas.shape[1], canvas.shape[0]),
                               flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out = canvas.copy()
    out[mask > 0] = H_out[mask > 0]
    return out


@dataclass
class FakeRig:
    """Ground truth for --fake: board on the table, wrist camera on the EE, shoulder camera on the table, a
    marker on the gripper. Renders the camera images by projective warping (no GL)."""

    board: Board
    seed: int = 0
    noise_px: float = 0.3          # image noise (grey levels, scaled) -> sub-pixel corner jitter
    ee_noise_mm: float = 0.0       # error added to the reported EE pose (to exercise the residual gate)
    marker_id: int = 7
    marker_m: float = 0.04
    wrist_size: Tuple[int, int] = (1280, 720)
    shoulder_size: Tuple[int, int] = (2208, 1242)
    wrist_camera: str = "d405"     # "zedmini": the Mini's nominal bracket pose plus a deliberate offset, 1920x1080, 90 deg HFOV

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        if self.wrist_camera not in WRIST_CAMERAS:
            raise ValueError(f"wrist_camera must be one of {WRIST_CAMERAS}, got {self.wrist_camera!r}")
        # board face-up where the real one is (robot.py BOARD_XY / BOARD_TOP_Z, centre): x along base x,
        # y along base -y, z down; the board origin is its top-left corner
        bw, bh = self.board.size_m
        self.T_base_board = make_T(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float),
                                   [BOARD_XY[0] - bw / 2, BOARD_XY[1] + bh / 2, BOARD_TOP_Z])
        if self.wrist_camera == "zedmini":
            # the true camera is NOT where the bracket drawing says: 5 mm / 2.5 deg off the nominal, which the
            # calibration must recover although the poses were aimed with the nominal
            dT = make_T(rotvec_to_matrix([0.025, -0.03, 0.015]), [0.004, -0.003, 0.006])
            self.T_ee_cam = ZEDMINI_T_EE_CAM_NOMINAL @ dT
            self.wrist_size, wrist_hfov = (1920, 1080), 90.0
        else:
            # wrist camera in the EE frame: 6 cm to the side, 15 cm back along the approach axis, looking along it
            self.T_ee_cam = make_T(rotvec_to_matrix([0.03, -0.05, 0.02]), [0.06, 0.012, -0.153])
            wrist_hfov = 87.0
        # shoulder camera 0.55 m beyond the board and 0.35 m to its left (workspace frame, i.e. across the table
        # from the base like the real ZED), 0.6 m up, looking 10 cm short of the board centre (OpenCV frame)
        centre = np.array([BOARD_XY[0], BOARD_XY[1], BOARD_TOP_Z])
        look_at = centre + rot_z(WORKSPACE_YAW) @ np.array([-0.10, 0.0, 0.0])
        look_from = centre + rot_z(WORKSPACE_YAW) @ np.array([0.55, 0.35, 0.0]) + np.array([0.0, 0.0, 0.6])
        z = look_at - look_from
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        self.T_base_cam = make_T(np.column_stack([x, y, z]), look_from)
        # marker on the gripper, 9 cm up the hand, its face (+z) toward EE +x-y = workspace forward-left (where the
        # shoulder camera is) when the gripper points down at home (EE frame = workspace frame with y, z flipped)
        mx = np.array([0.0, 0.0, -1.0])
        my = np.array([1.0, 1.0, 0.0]) / math.sqrt(2)
        self.T_ee_marker = make_T(np.column_stack([mx, my, np.cross(mx, my)]), [0.03, -0.03, -0.09])
        f_w = 0.5 * self.wrist_size[0] / math.tan(math.radians(wrist_hfov / 2))
        self.K_wrist = np.array([[f_w, 0, self.wrist_size[0] / 2], [0, f_w, self.wrist_size[1] / 2], [0, 0, 1.0]])
        f_s = 0.5 * self.shoulder_size[0] / math.tan(math.radians(110 / 2))
        self.K_shoulder = np.array([[f_s, 0, self.shoulder_size[0] / 2], [0, f_s, self.shoulder_size[1] / 2], [0, 0, 1.0]])
        import cv2
        cb, d = self.board.cv()
        w, h = self.board.size_m
        self.board_img = cb.generateImage((int(round(w * 4000)), int(round(h * 4000))), marginSize=0)
        self.marker_img = cv2.aruco.generateImageMarker(d, self.marker_id, 400)

    def _finish(self, img: np.ndarray) -> np.ndarray:
        import cv2
        img = cv2.GaussianBlur(img, (3, 3), 0)
        if self.noise_px > 0:
            img = np.clip(img.astype(np.float32) + self.rng.normal(0, 12.0 * self.noise_px, img.shape), 0, 255)
        return img.astype(np.uint8)

    def reported_ee(self, T_base_ee: np.ndarray) -> np.ndarray:
        if self.ee_noise_mm <= 0:
            return T_base_ee
        T = T_base_ee.copy()
        T[:3, 3] += self.rng.normal(0, self.ee_noise_mm / 1000.0, 3)
        return T

    def wrist_image(self, T_base_ee: np.ndarray) -> np.ndarray:
        canvas = np.full((self.wrist_size[1], self.wrist_size[0]), 110, np.uint8)
        T_cam_board = inv_T(T_base_ee @ self.T_ee_cam) @ self.T_base_board
        return self._finish(render_plane(canvas, self.board_img, self.board.size_m, T_cam_board, self.K_wrist))

    def shoulder_image(self, T_base_ee: Optional[np.ndarray], with_board: bool = True, with_marker: bool = True) -> np.ndarray:
        canvas = np.full((self.shoulder_size[1], self.shoulder_size[0]), 100, np.uint8)
        if with_board:
            canvas = render_plane(canvas, self.board_img, self.board.size_m, inv_T(self.T_base_cam) @ self.T_base_board, self.K_shoulder)
        if with_marker and T_base_ee is not None:
            T_cam_marker = inv_T(self.T_base_cam) @ T_base_ee @ self.T_ee_marker
            canvas = render_plane(canvas, self.marker_img, (self.marker_m, self.marker_m), T_cam_marker, self.K_shoulder,
                                  origin_px=(self.marker_img.shape[1] / 2.0, self.marker_img.shape[0] / 2.0), y_down=False)
        return self._finish(canvas)


class FakeWristCamera:
    def __init__(self, rig: FakeRig, robot) -> None:
        self.rig, self.robot = rig, robot
        self.serial = ZEDMINI_SERIAL if rig.wrist_camera == "zedmini" else D405_SERIAL
        self.K, self.dist, self.size = rig.K_wrist, None, rig.wrist_size

    def grab(self) -> np.ndarray:
        return self.rig.wrist_image(np.asarray(self.robot.get_state()["ee_pose"], dtype=float))

    def intrinsics(self) -> Dict[str, Any]:
        return dict(K=self.K.tolist(), dist=[0.0] * 5, size=list(self.size), source="fake rig")

    def close(self) -> None:
        pass


class FakeShoulderCamera(FakeWristCamera):
    def __init__(self, rig: FakeRig, robot) -> None:
        super().__init__(rig, robot)
        self.serial = ZED_SERIAL
        self.K, self.size = rig.K_shoulder, rig.shoulder_size

    def grab(self) -> np.ndarray:
        return self.rig.shoulder_image(np.asarray(self.robot.get_state()["ee_pose"], dtype=float))


class MujocoRig:
    """--fake-renderer mujoco: the board as a textured box in the MuJoCo scene, SimRobot's wrist / shoulder cameras.
    Truth: T_ee_cam from the sim's true wrist camera pose, T_base_cam from the true shoulder camera pose.
    The board is a box standing on the table with its top face at robot.py BOARD_TOP_Z, centred on BOARD_XY
    (the real board; a face coplanar with the table would z-fight with its texture), and the scene's cup is
    parked under the table so nothing stands on the markers. The shoulder camera is rendered at the
    ZED 2i's HD2K resolution (the scene's 640x360 leaves a 38 mm marker at 1 m under 10 px, undetectable)."""

    BOARD_TOP_Z = BOARD_TOP_Z        # board surface height above the table top (z = 0 in the scene), robot.py
    CUP_PARK = (0.35, 0.0, -0.5)     # where the scene's free cup is moved (under the table) so it is not on the board
    SHOULDER_SIZE = (2208, 1242)  # render size for the shoulder camera (ZED 2i HD2K); K is scaled to match

    def __init__(self, board: Board, offset_mm: Tuple[float, float, float] = (8.0, -6.0, 10.0), offset_deg: float = 3.0,
                 seed: int = 0) -> None:
        import cv2
        # headless Linux: MuJoCo's default GLFW backend needs a display; EGL renders on the GPU without one
        if (sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY")
                and not os.environ.get("WAYLAND_DISPLAY")):
            os.environ["MUJOCO_GL"] = "egl"
        import mujoco
        from sim.sim_robot import SimRobot
        self.board = board
        w, h = board.size_m
        self.T_base_board = make_T(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float),
                                   [BOARD_XY[0] - w / 2, BOARD_XY[1] + h / 2, self.BOARD_TOP_Z])
        cb, _ = board.cv()
        img = cb.generateImage((int(round(w * 8000)), int(round(h * 8000))), marginSize=0)   # 0.125 mm per texel
        self.tmp = tempfile.mkdtemp(prefix="calib_board_")
        # written as generated: on a box's +z face MuJoCo maps texture columns along the box's +x and texture rows
        # (top to bottom) along -y, which with the quaternion below is exactly the board frame (verified by
        # detecting the rendered board and comparing its pose with T_base_board; a vertical flip mirrors it and
        # no marker is recognised)
        cv2.imwrite(os.path.join(self.tmp, "board.png"), img)
        # box centre: board origin + (w/2, h/2) in the board frame, half-thickness below the surface (the box
        # stands on the table: thickness = BOARD_TOP_Z)
        R, o = self.T_base_board[:3, :3], self.T_base_board[:3, 3]
        half_t = self.BOARD_TOP_Z / 2
        centre = o + R @ np.array([w / 2, h / 2, half_t])
        q = quat_wxyz_from_matrix(R @ np.diag([1.0, -1.0, -1.0]))   # box x = board x, box y = -board y, box z = up
        xml = f"""<mujoco model="calib_board">
  <asset>
    <texture name="board_tex" type="2d" file="board.png"/>
    <material name="board_mat" texture="board_tex" texrepeat="1 1" texuniform="false" specular="0" shininess="0"/>
  </asset>
  <worldbody>
    <geom name="calib_board" type="box" size="{w / 2:.4f} {h / 2:.4f} {half_t:.4f}" pos="{centre[0]:.4f} {centre[1]:.4f} {centre[2]:.4f}"
          quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" material="board_mat" contype="0" conaffinity="0"/>
  </worldbody>
</mujoco>"""
        with open(os.path.join(self.tmp, "calib_board.xml"), "w") as f:
            f.write(xml)
        self.robot = SimRobot(realtime=False, verbose=False, extra_assets=[os.path.join(self.tmp, "calib_board.xml")])
        self.robot.connect()
        self._park_cup(mujoco)
        m = self.robot.model
        # offscreen framebuffer large enough for the shoulder camera's render size (must be set before any render)
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), self.SHOULDER_SIZE[0])
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), self.SHOULDER_SIZE[1])
        # the TRUE camera poses differ from the nominal ones by a fixed, known offset (the sim keeps reporting the
        # nominal pose, as a mis-calibrated real system would); the calibration must recover the true one
        for name in ("wrist", "shoulder"):
            cid = m.camera(name).id
            m.cam_pos[cid] = m.cam_pos[cid] + np.asarray(offset_mm, dtype=float) / 1000.0
            dq = quat_wxyz_from_matrix(rotvec_to_matrix(np.array([0.6, -0.3, 0.74]) / np.linalg.norm([0.6, -0.3, 0.74]) * math.radians(offset_deg)))
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, dq, m.cam_quat[cid])
            m.cam_quat[cid] = q
        mujoco.mj_forward(m, self.robot.data)

    def close(self) -> None:
        """Free the MuJoCo renderers while the EGL display is still alive (left to interpreter teardown they
        report EGL errors from __del__), then stop the sim."""
        for r in list(getattr(self.robot, "_renderers", {}).values()):
            try:
                r.close()
            except Exception:  # noqa: BLE001
                pass
        if hasattr(self.robot, "_renderers"):
            self.robot._renderers.clear()
        self.robot.close()

    def _park_cup(self, mujoco) -> None:
        """Move the scene's free-floating cup under the table (its default spot is on the board)."""
        m, d = self.robot.model, self.robot.data
        try:
            j = m.joint("cup_free")
        except KeyError:
            return
        adr = m.jnt_qposadr[j.id]
        d.qpos[adr:adr + 3] = self.CUP_PARK
        d.qvel[m.jnt_dofadr[j.id]:m.jnt_dofadr[j.id] + 6] = 0.0
        mujoco.mj_forward(m, d)

    def render_size(self, name: str) -> Tuple[int, int]:
        """Image size the rig renders the camera at (the scene's own size for the wrist, HD2K for the shoulder)."""
        return tuple(self.SHOULDER_SIZE) if name == "shoulder" else tuple(self.robot.camera_resolution(name))

    def intrinsics(self, name: str) -> np.ndarray:
        """Pinhole K at the rig's render size (the scene's fovy K scaled from its native resolution), in OpenCV's
        pixel convention. MuJoCo's principal point sits at the image centre measured from the pixel-grid edge
        (w/2, h/2); OpenCV puts integer coordinates at pixel centres, so it is (w/2 - 0.5, h/2 - 0.5) there.
        Verified: with this K the true board corners project onto the detected ones to 0.04 px; without the
        half pixel there is a uniform 0.5 px offset that planar PnP turns into about 1 deg of tilt."""
        K = np.array(self.robot.camera_intrinsics(name), dtype=float)
        w0, h0 = self.robot.camera_resolution(name)
        w, h = self.render_size(name)
        K[0] *= w / w0
        K[1] *= h / h0
        K[0, 2] = w / 2.0 - 0.5
        K[1, 2] = h / 2.0 - 0.5
        return K

    def board_in_view(self, name: str, margin_px: float = 0.0) -> bool:
        """True if every board corner projects inside the named camera's image (no rendering needed)."""
        K = self.intrinsics(name)
        w, h = self.render_size(name)
        T_cam_base = inv_T(self.robot.camera_extrinsics(name, nominal=False))
        pts = self.board.corners_base(self.T_base_board)
        pc = (T_cam_base[:3, :3] @ pts.T).T + T_cam_base[:3, 3]
        if np.any(pc[:, 2] <= 0):
            return False
        uv = (K @ pc.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        return bool(np.all((uv[:, 0] >= margin_px) & (uv[:, 0] <= w - margin_px)
                           & (uv[:, 1] >= margin_px) & (uv[:, 1] <= h - margin_px)))

    @property
    def T_base_cam(self) -> np.ndarray:
        return self.robot.camera_extrinsics("shoulder", nominal=False)

    @property
    def T_ee_cam(self) -> np.ndarray:
        T_base_ee = np.asarray(self.robot.get_state()["ee_pose"], dtype=float)
        return inv_T(T_base_ee) @ self.robot.camera_extrinsics("wrist", nominal=False)

    def camera(self, name: str):
        rig = self

        class Cam:
            serial = D405_SERIAL if name == "wrist" else ZED_SERIAL
            K = rig.intrinsics(name)
            dist = None
            size = rig.render_size(name)

            def grab(self):
                import cv2
                w, h = self.size
                return cv2.cvtColor(rig.robot.render(name, width=w, height=h), cv2.COLOR_RGB2GRAY)

            def intrinsics(self):
                return dict(K=self.K.tolist(), dist=[0.0] * 5, size=list(self.size), source="MuJoCo camera (fovy)")

            def close(self):
                pass

        return Cam()


# --------------------------------------------------------------------------------------
# Calibration runs
# --------------------------------------------------------------------------------------
@dataclass
class PoseSample:
    index: int
    T_base_ee: np.ndarray
    detection: Detection


@dataclass
class Result:
    camera: str                     # "wrist" | "shoulder"
    mode: str
    serial: str
    T: np.ndarray                   # T_ee_cam (wrist) or T_base_cam (shoulder)
    frame: str                      # "cam->gripper" | "cam->base"
    residual: Dict[str, float]
    rms_px_mean: float
    n_used: int
    n_rejected: int
    rejected: List[str]
    solutions: Dict[str, List[List[float]]] = field(default_factory=dict)
    agreement: Dict[str, float] = field(default_factory=dict)
    method: str = ""
    intrinsics: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def within(self, max_mm: float, max_deg: float) -> bool:
        r = self.residual
        return bool(r.get("rms_mm", 0.0) <= max_mm and r.get("rms_deg", 0.0) <= max_deg)


SIM_SETTLE_S = 0.3      # visit_poses: sim time to settle after each move on a non-realtime SimRobot
HOVER_M = 0.35          # approach_board: hover height above the board centre before the first calibration pose
MAX_JOINT_DELTA_DEG = 45.0   # plan_joint_poses: largest single-joint change allowed between consecutive poses


def _is_reflex(exc: BaseException) -> bool:
    """A libfranka reflex / rejected command (as opposed to an unreachable target in the sim's IK)."""
    s = str(exc).lower()
    return any(k in s for k in ("reflex", "discontinuity", "not possible in the current mode", "command rejected",
                                "communication_constraints", "violation"))


class JointPlanner:
    """IK on the MuJoCo FR3 model (sim/sim_robot.py) for driving the real arm in JOINT space.

    The real arm's Cartesian motion generator tripped velocity / acceleration discontinuity reflexes on short
    hops between calibration poses (2026-10-30, three runs) while every joint-space move succeeded, so the
    calibration poses are converted to joint targets here and sent with ``move_joints``. The sim model
    reproduces O_T_EE to 0.1 mm at HOME_Q, so the EE lands where the pose says; the EE pose used for the
    hand-eye solve is still read back from the robot after each move."""

    def __init__(self) -> None:
        from sim.sim_robot import SimRobot
        self.kin = SimRobot(realtime=False, verbose=False)
        self.q_min, self.q_max = self.kin.q_min.copy(), self.kin.q_max.copy()

    def ik(self, T: np.ndarray, q_seed: Sequence[float]) -> Optional[np.ndarray]:
        """Joint configuration reaching ``T`` from ``q_seed``, or None (unreachable / at a limit)."""
        try:
            q = self.kin.solve_ik(np.asarray(T, dtype=float), q0=np.asarray(q_seed, dtype=float))
        except ValueError:
            return None
        if np.any(q <= self.q_min + 1e-6) or np.any(q >= self.q_max - 1e-6):
            return None
        return q

    def fk(self, q: Sequence[float]) -> np.ndarray:
        p, R, _ = self.kin._fk(np.asarray(q, dtype=float))
        return make_T(R, p)

    def close(self) -> None:
        self.kin.close()


def _pose_variants(T: np.ndarray, center: np.ndarray, k: int) -> np.ndarray:
    """Alternative k-th pose when the sampled one has no acceptable joint solution: shrink the tilt and the lateral
    offset toward the straight-down view over ``center`` (0 = the pose itself, 4 = almost straight down)."""
    if k == 0:
        return T
    f = 0.7 ** k
    R_down = HOME_POSE[:3, :3]
    rv = matrix_to_rotvec(T[:3, :3] @ R_down.T)              # tilt + yaw relative to the straight-down orientation
    R = rotvec_to_matrix(rv * f) @ R_down
    p = center + (T[:3, 3] - center) * np.array([f, f, 1.0])
    return make_T(R, p)


def plan_joint_poses(planner: JointPlanner, poses: Sequence[np.ndarray], q_start: Sequence[float],
                     center: Sequence[float], max_delta_deg: float = MAX_JOINT_DELTA_DEG,
                     log: Callable[[str], None] = print) -> List[Tuple[np.ndarray, Optional[List[np.ndarray]]]]:
    """Joint-space waypoints for the scripted poses, each pose solved from the previous configuration.

    Every single joint move stays within ``max_delta_deg`` on every joint: a pose farther than that from the
    previous one is reached through intermediate joint-space waypoints (straight line in joint space, each
    step within the bound), NOT by weakening the pose, because the tilt and yaw diversity of the poses is what
    determines the hand-eye depth. A pose with no solution inside the joint limits is replaced by a milder
    variant (less tilt / offset); if none works it is skipped (None). Returns [(pose, [q1, .., qn] or None)]."""
    c = np.asarray(center, dtype=float).reshape(3)
    out: List[Tuple[np.ndarray, Optional[List[np.ndarray]]]] = []
    q_prev = np.asarray(q_start, dtype=float)
    q_turn = np.asarray(HOME_Q, dtype=float).copy()
    q_turn[0] = math.atan2(c[1], c[0])
    bound = math.radians(max_delta_deg)
    for i, T in enumerate(poses):
        T = np.asarray(T, dtype=float)
        chosen = None
        for k in range(5):
            Tk = _pose_variants(T, c, k)
            # the damped-least-squares IK is local: try a few seeds before giving up on a pose
            q = None
            for seed in (q_prev, np.asarray(q_start, dtype=float), q_turn):
                q = planner.ik(Tk, seed)
                if q is not None:
                    break
            if q is not None:
                chosen = (Tk, q, k)
                break
        if chosen is None:
            log(f"[calib] plan pose {i + 1:2d}/{len(poses)}: no joint solution inside the joint limits (also tried 4 milder "
                "variants): SKIPPED")
            out.append((T, None))
            continue
        Tk, q, k = chosen
        dmax = float(np.max(np.abs(q - q_prev)))
        n_via = max(1, int(math.ceil(dmax / bound)))
        waypoints = [q_prev + (q - q_prev) * (j / n_via) for j in range(1, n_via + 1)]
        log(f"[calib] plan pose {i + 1:2d}/{len(poses)}: q={np.round(np.degrees(q), 1).tolist()} deg"
            f"{'' if k == 0 else f' (variant {k}: tilt/offset x {0.7 ** k:.2f})'}, largest joint change {math.degrees(dmax):.1f} deg"
            f"{'' if n_via == 1 else f' -> {n_via} joint-space steps of <= {max_delta_deg:.0f} deg'}")
        out.append((Tk, waypoints))
        q_prev = q
    return out


def approach_board(robot, center: Sequence[float], dyn: float, planner: Optional[JointPlanner] = None,
                   hover_m: float = HOVER_M, log: Callable[[str], None] = print) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Get from wherever the arm is to a hover pose above the board, in JOINT space.

    A single Cartesian move from home to a board 70 deg around the base tripped
    ``cartesian_motion_generator_acceleration_discontinuity`` on the real arm (2026-10-30), and short Cartesian
    hops between the poses did too. So: clear any error, joint-space move to HOME_Q, joint-space turn of joint 1
    toward the board's azimuth, then a joint-space move to the IK solution of the hover pose (camera looking
    down). Without a planner (FakeRobot, no kinematics) the hover is a Cartesian move. Returns (hover_T, q)."""
    c = np.asarray(center, dtype=float).reshape(3)
    rec = getattr(robot, "recover", None)
    if rec is not None:
        log("[calib] approach: recover_from_errors()")
        rec()
    log("[calib] approach: joint-space move to HOME_Q")
    robot.home(blocking=True, dynamics=dyn)
    q = np.asarray(HOME_Q, dtype=float).copy()
    q[0] = math.atan2(c[1], c[0])
    log(f"[calib] approach: joint-space turn of joint 1 to {math.degrees(q[0]):.1f} deg (the board's azimuth)")
    robot.move_joints(q, blocking=True, dynamics=dyn)
    hover = make_T(HOME_POSE[:3, :3].copy(), c + np.array([0.0, 0.0, hover_m]))
    if planner is None:
        log(f"[calib] approach: Cartesian move to the hover pose {np.round(hover[:3, 3], 3).tolist()} (no kinematic model)")
        robot.move_ee(hover, blocking=True, dynamics=dyn)
        return hover, None
    q_h = planner.ik(hover, q)
    if q_h is None:
        raise RuntimeError(f"approach: no joint solution for the hover pose {np.round(hover[:3, 3], 3).tolist()} above "
                           f"--board-center; move the board or lower --hover-m")
    log(f"[calib] approach: joint-space move to the hover pose {np.round(hover[:3, 3], 3).tolist()} "
        f"q={np.round(np.degrees(q_h), 1).tolist()} deg")
    robot.move_joints(q_h, blocking=True, dynamics=dyn)
    return hover, q_h


def _move_with_recovery(robot, do_move: Callable[[], None], what: str, rec, log) -> bool:
    """Run ``do_move``; on a reflex / rejected command recover and retry once. Returns False to abort the run."""
    try:
        do_move()
        return True
    except Exception as exc:  # noqa: BLE001
        if not (_is_reflex(exc) and rec is not None):
            raise
        log(f"[calib] {what}: robot error:\n      {str(exc).strip()}\n      -> recover_from_errors() and retrying once")
        try:
            rec()
            do_move()
            return True
        except Exception as exc2:  # noqa: BLE001
            log(f"[calib] {what}: failed again:\n      {str(exc2).strip()}\n      -> ABORTING the run")
            try:
                rec()
            except Exception:  # noqa: BLE001
                pass
            return False


def visit_poses(robot, poses: Sequence[np.ndarray], camera, detect: Callable[[np.ndarray], Detection], dyn: float,
                pause_s: float, reported_ee: Callable[[np.ndarray], np.ndarray] = lambda T: T,
                save_dir: Optional[str] = None, log: Callable[[str], None] = print,
                joint_targets: Optional[Sequence[Optional[np.ndarray]]] = None) -> List[PoseSample]:
    """Move through the poses and capture. With ``joint_targets`` (from plan_joint_poses) every move is a
    ``move_joints``; without (FakeRobot) a ``move_ee``. A reflex / rejected command is recovered once and the
    pose retried (the libfranka message is logged in full); a second failure aborts the run cleanly with the
    samples so far. A pose without a joint solution, or an unreachable target in the sim's IK, is skipped."""
    samples = []
    rec = getattr(robot, "recover", None)
    for i, T in enumerate(poses):
        what = f"pose {i + 1:2d}/{len(poses)}"
        if joint_targets is not None:
            wps = joint_targets[i]
            if wps is None:
                samples.append(PoseSample(i, np.asarray(T, dtype=float), Detection(False, None, 0, float("nan"), "no joint solution")))
                continue
            wps = [np.asarray(w, dtype=float) for w in (wps if isinstance(wps, (list, tuple)) else [wps])]

            def do_move(wps=wps):
                for w in wps:                       # joint-space waypoints, each within the per-move joint bound
                    robot.move_joints(w, blocking=True, dynamics=dyn)
        else:
            do_move = lambda T=T: robot.move_ee(T, blocking=True, dynamics=dyn)       # noqa: E731
        try:
            ok = _move_with_recovery(robot, do_move, what, rec, log)
        except Exception as exc:  # noqa: BLE001 - IK / reach / limit failure for this scripted pose: skip it, continue
            log(f"[calib] {what} target={np.round(T[:3, 3], 3).tolist()} -> REJECT (unreachable: {str(exc).splitlines()[0]})")
            samples.append(PoseSample(i, np.asarray(T, dtype=float), Detection(False, None, 0, float("nan"), "unreachable")))
            continue
        if not ok:
            break
        if pause_s > 0:
            time.sleep(pause_s)
        if hasattr(robot, "step") and not getattr(robot, "_realtime", True):
            robot.step(SIM_SETTLE_S)            # non-realtime sim: let the controller settle on the target
        T_ee = reported_ee(np.asarray(robot.get_state()["ee_pose"], dtype=float))
        gray = camera.grab()
        det = detect(gray)
        if save_dir:
            import cv2
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f"pose_{i:02d}.png"), gray)
        tag = f"OK  corners={det.n_corners:2d} rms={det.rms_px:.2f} px" if det.ok else f"REJECT ({det.reason})"
        log(f"[calib] pose {i + 1:2d}/{len(poses)} ee={np.round(T_ee[:3, 3], 3).tolist()} -> {tag}")
        samples.append(PoseSample(i, T_ee, det))
    return samples


def _report_solutions(sols: Dict[str, np.ndarray], label: str, log) -> None:
    for m in HANDEYE_METHODS:
        T = sols[m]
        log(f"[calib] {label} {m:10s} t={np.round(T[:3, 3] * 1000, 1).tolist()} mm  rotvec={np.round(np.degrees(matrix_to_rotvec(T[:3, :3])), 2).tolist()} deg")
    agr = solver_agreement(sols)
    log(f"[calib] solver agreement: max {agr['max_mm']:.2f} mm / {agr['max_deg']:.3f} deg between methods")


def calibrate_wrist(samples: List[PoseSample], method: str, log=print, serial: str = D405_SERIAL) -> Tuple[Result, Dict]:
    ok = [s for s in samples if s.detection.ok]
    rejected = [f"pose {s.index + 1}: {s.detection.reason}" for s in samples if not s.detection.ok]
    T_be = [s.T_base_ee for s in ok]
    T_cb = [s.detection.T_cam_obj for s in ok]
    As, Bs = motion_pairs(T_be, T_cb, eye_in_hand=True)
    sols = solve_handeye(As, Bs, method)
    _report_solutions(sols, "T_ee_cam", log)
    X = sols[method]
    T_bb = [a @ X @ b for a, b in zip(T_be, T_cb)]           # should be one constant: the board in the base
    res = transform_spread(T_bb)
    rms_px = float(np.mean([s.detection.rms_px for s in ok]))
    r = Result("wrist", "wrist", serial, X, "cam->gripper", res, rms_px, len(ok), len(rejected), rejected,
               {m: sols[m].tolist() for m in sols}, solver_agreement(sols), method,
               extra=dict(T_base_board=mean_transform(T_bb).tolist(), n_pairs=len(As)))
    return r, sols


def calibrate_shoulder_marker(samples: List[PoseSample], method: str, T_ee_marker: Optional[np.ndarray], log=print) -> Result:
    ok = [s for s in samples if s.detection.ok]
    rejected = [f"pose {s.index + 1}: {s.detection.reason}" for s in samples if not s.detection.ok]
    T_be = [s.T_base_ee for s in ok]
    T_cm = [s.detection.T_cam_obj for s in ok]
    sols: Dict[str, np.ndarray] = {}
    if T_ee_marker is None:
        As, Bs = motion_pairs(T_be, T_cm, eye_in_hand=False)
        sols = solve_handeye(As, Bs, method)
        _report_solutions(sols, "T_ee_marker", log)
        T_ee_marker = sols[method]
        marker_src = f"solved ({method})"
    else:
        marker_src = "given (--marker-offset)"
    T_bc = [a @ T_ee_marker @ inv_T(c) for a, c in zip(T_be, T_cm)]
    T_init = mean_transform(T_bc)
    spread_full = transform_spread(T_bc, T_init)          # full-pose spread: dominated by the marker's tilt noise
    # the camera pose rests on the marker centres only (see refine_eye_to_hand_points)
    T_base_cam, tm, resid, lever = refine_eye_to_hand_points(T_be, [c[:3, 3] for c in T_cm], T_init[:3, :3], T_init[:3, 3],
                                                             T_ee_marker[:3, 3])
    rms_m = float(np.sqrt(np.mean(np.square(resid))))
    deg_per_m = math.degrees(1.0 / lever) if lever > 1e-6 else float("inf")   # a residual this size could hide this much tilt
    res = dict(rms_mm=1000.0 * rms_m, max_mm=1000.0 * max(resid), rms_deg=rms_m * deg_per_m, max_deg=max(resid) * deg_per_m,
               n=len(resid), lever_m=lever, metric="marker-centre point residual; deg = mm / lever arm",
               handeye_full_pose_spread=spread_full)
    log(f"[calib] marker centres: point residual RMS {res['rms_mm']:.2f} mm (max {res['max_mm']:.2f}) over a {lever * 1000:.0f} mm lever "
        f"-> {res['rms_deg']:.3f} deg equivalent; full-pose spread before refinement {spread_full['rms_mm']:.1f} mm / {spread_full['rms_deg']:.2f} deg")
    T_ee_marker = make_T(T_ee_marker[:3, :3], tm)
    rms_px = float(np.mean([s.detection.rms_px for s in ok]))
    return Result("shoulder", "shoulder", ZED_SERIAL, T_base_cam, "cam->base", res, rms_px, len(ok), len(rejected), rejected,
                  {m: sols[m].tolist() for m in sols}, solver_agreement(sols) if sols else {}, method if sols else "",
                  extra=dict(T_ee_marker=T_ee_marker.tolist(), marker_offset=marker_src, T_base_cam_handeye_init=T_init.tolist()))


def calibrate_shoulder_from_board(dets: List[Detection], T_base_board: np.ndarray) -> Result:
    ok = [d for d in dets if d.ok]
    rejected = [f"frame {i + 1}: {d.reason}" for i, d in enumerate(dets) if not d.ok]
    T_bc = [T_base_board @ inv_T(d.T_cam_obj) for d in ok]
    if not T_bc:
        raise RuntimeError("the board was not detected in any frame")
    T_base_cam = mean_transform(T_bc)
    res = transform_spread(T_bc, T_base_cam) if len(T_bc) > 1 else dict(rms_mm=0.0, max_mm=0.0, rms_deg=0.0, max_deg=0.0, n=1)
    return Result("shoulder", "shoulder-from-board", ZED_SERIAL, T_base_cam, "cam->base", res,
                  float(np.mean([d.rms_px for d in ok])), len(ok), len(rejected), rejected,
                  extra=dict(T_base_board=T_base_board.tolist(), frames=len(dets)))


# --------------------------------------------------------------------------------------
# calibration.json (DROID format + matrices + history)
# --------------------------------------------------------------------------------------
def load_calibration(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def write_calibration(path: str, result: Result, board: Board, note: str = "") -> Dict[str, Any]:
    """Merge ``result`` into the file: DROID key ``<serial>_left`` -> {pose, timestamp}; 4x4 under ``matrices``;
    the previous entry for the same key moves to ``history`` (append-only)."""
    data = load_calibration(path)
    key = f"{result.serial}_left"
    now = time.time()
    stamp = datetime.now().isoformat(timespec="seconds")
    history = data.setdefault("history", [])
    if key in data:
        history.append(dict(key=key, replaced_at=stamp, pose=data[key].get("pose"), timestamp=data[key].get("timestamp"),
                            matrices=data.get("matrices", {}).get(key)))
    data[key] = {"pose": T_to_pose6(result.T), "timestamp": now}
    mats = data.setdefault("matrices", {})
    mats[key] = dict(T=result.T.tolist(), frame=result.frame, camera=result.camera, mode=result.mode, written_at=stamp,
                     residual=result.residual, reprojection_rms_px_mean=result.rms_px_mean, n_poses_used=result.n_used,
                     n_rejected=result.n_rejected, rejected=result.rejected, method=result.method,
                     solutions=result.solutions, solver_agreement=result.agreement, intrinsics=result.intrinsics,
                     note=note, **result.extra)
    data["board"] = dict(squares=list(board.squares), square_m=board.square_m, marker_m=board.marker_m,
                         dictionary=board.dictionary, ruler_mm=board.ruler_mm,
                         frame="origin at the outer corner of square (0,0), x along the long edge, y along the short edge, z into the table")
    data["format"] = ("DROID: <serial>_left -> pose [x y z rx ry rz] (m, rad; R = Rz Ry Rx, scipy 'xyz'), "
                      "wrist = cam->gripper (T_ee_cam), shoulder = cam->base (T_base_cam)")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    return data


# --------------------------------------------------------------------------------------
# --apply-to-sim
# --------------------------------------------------------------------------------------
def mujoco_pos_xyaxes(T_base_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """OpenCV camera (z forward, y down) -> MuJoCo camera (x right, y up, -z forward): pos and xyaxes."""
    R_mj = T_base_cam[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    return T_base_cam[:3, 3].copy(), np.concatenate([R_mj[:, 0], R_mj[:, 1]])


def apply_shoulder_to_scene(xml_path: str, T_base_cam: np.ndarray) -> str:
    with open(xml_path) as f:
        xml = f.read()
    m = re.search(r'<camera name="shoulder"[^>]*>', xml)
    if not m:
        raise RuntimeError(f'no <camera name="shoulder" .../> in {xml_path}')
    pos, xy = mujoco_pos_xyaxes(T_base_cam)
    tag = m.group(0)
    tag = re.sub(r'pos="[^"]*"', 'pos="%.4f %.4f %.4f"' % tuple(pos), tag)
    tag = re.sub(r'xyaxes="[^"]*"', 'xyaxes="%s"' % " ".join(f"{v:.4f}" for v in xy), tag)
    new = xml[:m.start()] + tag + xml[m.end():]
    with open(xml_path, "w") as f:
        f.write(new)
    return tag


def wrist_sim_pose(T_ee_cam: np.ndarray) -> Dict[str, List[float]]:
    """Camera pose in the sim's hand body frame (EE site = hand + EE_OFFSET along z, same orientation)."""
    T_hand_ee = make_T(np.eye(3), [0.0, 0.0, EE_OFFSET_HAND])
    T_hand_cam = T_hand_ee @ T_ee_cam
    R_mj = T_hand_cam[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    return dict(wrist_cam_pos_hand=[float(v) for v in T_hand_cam[:3, 3]],
                wrist_cam_quat_hand=[float(v) for v in quat_wxyz_from_matrix(R_mj)])


def latest_wrist_key(data: Dict[str, Any]) -> Optional[str]:
    """The wrist entry written most recently (D405 or ZED Mini, by the DROID entry's float timestamp): the sim gets
    the camera that is on the hand now."""
    keys = [k for k in (f"{D405_SERIAL}_left", f"{ZEDMINI_SERIAL}_left") if k in data.get("matrices", {})]
    return max(keys, key=lambda k: float(data.get(k, {}).get("timestamp", 0.0)), default=None)


def apply_to_sim(calib_path: str, xml_path, log=print, wrist_serial: Optional[str] = None) -> None:
    """``xml_path``: one scene file or a list of them (2026-12-04: the bench scene had kept the pre-calibration
    shoulder camera because only table_cup.xml was rewritten)."""
    xml_paths = [xml_path] if isinstance(xml_path, str) else list(xml_path)
    data = load_calibration(calib_path)
    mats = data.get("matrices", {})
    shoulder = mats.get(f"{ZED_SERIAL}_left")
    wrist_key = f"{wrist_serial}_left" if wrist_serial else latest_wrist_key(data)
    wrist = mats.get(wrist_key) if wrist_key else None
    sim = data.setdefault("sim", {})
    if shoulder:
        for xp in xml_paths:
            tag = apply_shoulder_to_scene(xp, np.asarray(shoulder["T"], dtype=float))
            sim["shoulder_scene_camera"] = tag
            log(f"[calib] {os.path.relpath(xp, REPO)}: {tag}")
    if wrist:
        sim.update(wrist_sim_pose(np.asarray(wrist["T"], dtype=float)))
        sim["wrist_cam_serial"] = wrist_key.replace("_left", "")
        intr = wrist.get("intrinsics") or {}
        if intr.get("K") and intr.get("size"):
            sim["wrist_cam_fovy_deg"] = math.degrees(2 * math.atan(0.5 * intr["size"][1] / intr["K"][1][1]))
        log(f"[calib] sim wrist camera {sim['wrist_cam_serial']} (hand frame): pos={np.round(sim['wrist_cam_pos_hand'], 4).tolist()} "
            f"quat={np.round(sim['wrist_cam_quat_hand'], 4).tolist()} (sim/sim_robot.py reads this)")
    sim["applied_at"] = datetime.now().isoformat(timespec="seconds")
    with open(calib_path, "w") as f:
        json.dump(data, f, indent=2)


# --------------------------------------------------------------------------------------
# --print-board: PDF at 300 dpi with the ruler (hand-written PDF, no PIL/reportlab here)
# --------------------------------------------------------------------------------------
def write_board_pdf(path: str, board: Board, dpi: int = 300, ruler_mm: float = RULER_MM, margin_mm: float = 15.0) -> Dict[str, float]:
    import cv2
    w_mm, h_mm = board.size_m[0] * 1000.0, board.size_m[1] * 1000.0
    px_w, px_h = int(round(w_mm / 25.4 * dpi)), int(round(h_mm / 25.4 * dpi))
    cb, _ = board.cv()
    img = cb.generateImage((px_w, px_h), marginSize=0)
    page_w, page_h = w_mm + 2 * margin_mm, h_mm + 3 * margin_mm + 25.0
    pt = 72.0 / 25.4                                  # points per mm
    img_x, img_y = margin_mm, page_h - margin_mm - h_mm   # PDF origin is bottom-left
    ruler_y = img_y - 1.5 * margin_mm
    rx0 = margin_mm
    content = (
        f"q {w_mm * pt:.3f} 0 0 {h_mm * pt:.3f} {img_x * pt:.3f} {img_y * pt:.3f} cm /Im1 Do Q\n"
        f"0.6 w 0 G {rx0 * pt:.3f} {ruler_y * pt:.3f} m {(rx0 + ruler_mm) * pt:.3f} {ruler_y * pt:.3f} l S\n"
        + "".join(f"{(rx0 + k * 10) * pt:.3f} {(ruler_y - (3 if k % 5 else 5)) * pt:.3f} m {(rx0 + k * 10) * pt:.3f} {(ruler_y + (3 if k % 5 else 5)) * pt:.3f} l S\n"
                  for k in range(int(ruler_mm // 10) + 1))
        + f"BT /F1 9 Tf {(rx0 + ruler_mm + 4) * pt:.3f} {(ruler_y - 1.2) * pt:.3f} Td "
          f"({ruler_mm:.0f} mm ruler: measure it after printing and pass --ruler-mm <measured>) Tj ET\n"
        + f"BT /F1 8 Tf {rx0 * pt:.3f} {(ruler_y - 8) * pt:.3f} Td "
          f"(ChArUco {board.squares[0]}x{board.squares[1]}, {board.square_m * 1000:.0f} mm squares, {board.marker_m * 1000:.0f} mm markers, "
          f"{board.dictionary}; print at 100% / no scaling, {dpi} dpi. Board frame: origin top-left corner, x right, y down.) Tj ET\n"
    ).encode("latin-1")
    img_stream = zlib.compress(np.ascontiguousarray(img).tobytes())
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w * pt:.3f} {page_h * pt:.3f}] /Contents 4 0 R "
        f"/Resources << /XObject << /Im1 5 0 R >> /Font << /F1 6 0 R >> >> >>".encode(),
        f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream",
        f"<< /Type /XObject /Subtype /Image /Width {px_w} /Height {px_h} /ColorSpace /DeviceGray /BitsPerComponent 8 "
        f"/Filter /FlateDecode /Length {len(img_stream)} >>\nstream\n".encode() + img_stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(out)
    return dict(page_w_mm=page_w, page_h_mm=page_h, board_w_mm=w_mm, board_h_mm=h_mm, image_px=(px_w, px_h), dpi=dpi, ruler_mm=ruler_mm)


# --------------------------------------------------------------------------------------
# --touch helper
# --------------------------------------------------------------------------------------
def touch_board(robot, board: Board, out_path: str, ask: Callable[[str], str] = input, log=print,
                fake_T_base_board: Optional[np.ndarray] = None, fake_noise_mm: float = 0.0) -> np.ndarray:
    """Record the EE position at the board's origin corner, the far corner along x and the far corner along y
    (Enter after each touch; q aborts). In --fake the robot is moved to the true corners instead."""
    names = ["origin corner (square (0,0), top-left of the print)", "far corner along x (long edge, +200 mm)",
             "far corner along y (short edge, +150 mm)"]
    pts = []
    corners = board.corners_base(fake_T_base_board) if fake_T_base_board is not None else None
    rng = np.random.default_rng(0)
    for i, name in enumerate(names):
        if corners is not None:
            T = np.asarray(robot.get_state()["ee_pose"], dtype=float).copy()
            T[:3, 3] = corners[i] + rng.normal(0, fake_noise_mm / 1000.0, 3)
            robot.move_ee(T, blocking=True)
        else:
            ans = ask(f"[touch {i + 1}/3] Guide the fingertip centre to the {name}, then Enter (q = abort): ")
            if ans.strip().lower().startswith("q"):
                raise KeyboardInterrupt("touch aborted")
        p = np.asarray(robot.get_state()["ee_pose"], dtype=float)[:3, 3].copy()
        pts.append(p.tolist())
        log(f"[touch] {name}: {np.round(p, 4).tolist()}")
    T = board_pose_from_corners(*pts)
    w, h = board.size_m
    lx, ly = np.linalg.norm(np.subtract(pts[1], pts[0])), np.linalg.norm(np.subtract(pts[2], pts[0]))
    log(f"[touch] edge lengths {lx * 1000:.1f} / {ly * 1000:.1f} mm (board {w * 1000:.0f} / {h * 1000:.0f}); "
        f"T_base_board pose6={np.round(T_to_pose6(T), 4).tolist()}")
    with open(out_path, "w") as f:
        json.dump(dict(T_base_board=T.tolist(), pose6=T_to_pose6(T), corners=pts, edge_mm=[lx * 1000, ly * 1000],
                       board=dict(squares=list(board.squares), square_m=board.square_m),
                       recorded_at=datetime.now().isoformat(timespec="seconds")), f, indent=2)
    log(f"[touch] wrote {out_path}")
    return T


def load_board_pose(spec: Optional[str], default_path: str = BOARD_POSE_PATH) -> np.ndarray:
    """``--board-pose``: a JSON file from --touch, or 6 comma-separated numbers [x y z rx ry rz]."""
    if spec is None:
        spec = default_path
    if os.path.exists(spec):
        with open(spec) as f:
            d = json.load(f)
        return np.asarray(d["T_base_board"], dtype=float) if "T_base_board" in d else pose6_to_T(d["pose6"])
    vals = [float(v) for v in re.split(r"[,\s]+", spec.strip()) if v]
    if len(vals) != 6:
        raise ValueError(f"--board-pose needs a --touch JSON file or 6 numbers, got {spec!r}")
    return pose6_to_T(vals)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--wrist", action="store_true", help="wrist camera (--wrist-camera) vs the board on the table -> T_ee_cam")
    mode.add_argument("--shoulder", action="store_true", help="ZED vs the marker on the gripper -> T_base_cam")
    mode.add_argument("--shoulder-from-board", action="store_true", help="ZED vs the board at a known base pose -> T_base_cam")
    mode.add_argument("--touch", action="store_true", help="record the board pose from three gripper touches")
    mode.add_argument("--print-board", metavar="PDF", default=None, help="write the board PDF (300 dpi, with the ruler) and exit")
    mode.add_argument("--apply-to-sim-only", action="store_true", help="only apply the stored calibration to the sim scene")
    ap.add_argument("--wrist-camera", choices=WRIST_CAMERAS, default="d405",
                    help="--wrist: which camera is on the hand (zedmini = ZED Mini on the rev-5 bracket, poses aimed through its nominal pose)")
    ap.add_argument("--robot-run", action="store_true", help="REQUIRED to connect to the real arm (172.16.0.2)")
    ap.add_argument("--fake", action="store_true", help="synthetic rig: FakeRobot/SimRobot + rendered board, no hardware")
    ap.add_argument("--fake-renderer", choices=("cv2", "mujoco"), default="cv2",
                    help="--fake imaging: projective warp (GL-free, default) or MuJoCo (board textured into the scene)")
    ap.add_argument("--fake-noise-px", type=float, default=0.3, help="--fake: image noise level")
    ap.add_argument("--fake-ee-noise-mm", type=float, default=0.0, help="--fake: noise on the reported EE pose (residual gate test)")
    ap.add_argument("--fake-seed", type=int, default=0)
    ap.add_argument("--ip", default=ROBOT_IP)
    ap.add_argument("--dyn", type=float, default=0.1, help="relative dynamics factor of the calibration moves")
    ap.add_argument("--n-poses", type=int, default=20)
    ap.add_argument("--pause-s", type=float, default=0.5, help="settle time before each capture")
    ap.add_argument("--board-center", default=None,
                    help="base-frame point the scripted poses look at (x,y,z); default: the centre of the board touched with --touch (real2sim/board_pose.json), else robot.py BOARD_XY/BOARD_TOP_Z")
    ap.add_argument("--height-m", default="0.25,0.45", help="camera height range over the board")
    ap.add_argument("--tilt-deg", type=float, default=25.0, help="largest tilt of the camera from straight down (viewing directions)")
    ap.add_argument("--spread-m", type=float, default=SPREAD_M, help="lateral spread of the EE positions around the board (independent of the tilt)")
    ap.add_argument("--hover-m", type=float, default=HOVER_M, help="approach: hover height above --board-center before the first pose")
    ap.add_argument("--max-joint-delta-deg", type=float, default=MAX_JOINT_DELTA_DEG,
                    help="largest single-joint change allowed between consecutive poses (larger: milder variant or skip)")
    ap.add_argument("--cartesian", action="store_true",
                    help="drive the poses with Cartesian moves instead of joint-space IK targets (NOT recommended on the arm)")
    ap.add_argument("--ruler-mm", type=float, default=RULER_MM, help="measured length of the printed 100 mm ruler")
    ap.add_argument("--squares", default=f"{BOARD_SQUARES[0]}x{BOARD_SQUARES[1]}",
                    help="ChArUco squares along x and y (WxH); more squares = more corners = a better-conditioned pose")
    ap.add_argument("--square-mm", type=float, default=SQUARE_MM, help="square side as designed (before the ruler correction)")
    ap.add_argument("--marker-mm", type=float, default=MARKER_MM, help="marker side as designed")
    ap.add_argument("--min-corners", type=int, default=MIN_CORNERS)
    ap.add_argument("--method", choices=HANDEYE_METHODS, default="daniilidis", help="hand-eye solution written (all three reported)")
    ap.add_argument("--gripper-marker-id", type=int, default=7)
    ap.add_argument("--gripper-marker-mm", type=float, default=40.0)
    ap.add_argument("--marker-offset", default=None, help="--shoulder: T_ee_marker as 6 numbers x,y,z,rx,ry,rz (default: solved)")
    ap.add_argument("--board-pose", default=None, help="--shoulder-from-board: --touch JSON (default real2sim/board_pose.json) or 6 numbers")
    ap.add_argument("--frames", type=int, default=5, help="--shoulder-from-board: ZED frames to average")
    ap.add_argument("--zed-resolution", default="HD2K", help="ZED SDK resolution for calibration (HD2K | HD1080 | HD720)")
    ap.add_argument("--max-mm", type=float, default=RESIDUAL_MAX_MM, help="refuse to write above this consistency RMS")
    ap.add_argument("--max-deg", type=float, default=RESIDUAL_MAX_DEG)
    ap.add_argument("--out", default=CALIB_PATH, help="calibration.json path")
    ap.add_argument("--touch-out", default=BOARD_POSE_PATH)
    ap.add_argument("--scene", nargs="+", default=[SCENE_XML, BENCH_XML],
                    help="--apply-to-sim: scene XML(s) whose shoulder camera is rewritten (default: both scenes)")
    ap.add_argument("--apply-to-sim", action="store_true", help="after a successful write, update the sim scene / sim block")
    ap.add_argument("--save-frames", default=None, metavar="DIR", help="write every captured frame as PNG")
    ap.add_argument("--no-write", action="store_true", help="compute and report only")
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)

    try:
        sq = tuple(int(v) for v in args.squares.lower().split("x"))
        board = Board.make(sq, args.square_mm, args.marker_mm, args.ruler_mm)
    except ValueError as exc:
        ap.error(f"board: {exc}")
    if args.print_board:
        info = write_board_pdf(args.print_board, board)
        print(f"[calib] wrote {args.print_board}: page {info['page_w_mm']:.0f} x {info['page_h_mm']:.0f} mm, board "
              f"{info['board_w_mm']:.0f} x {info['board_h_mm']:.0f} mm at {info['dpi']} dpi, ruler {info['ruler_mm']:.0f} mm. "
              "Print at 100 % (no fit-to-page), measure the ruler, pass --ruler-mm <measured>.")
        return 0
    if args.apply_to_sim_only:
        apply_to_sim(args.out, args.scene)
        return 0
    if not (args.wrist or args.shoulder or args.shoulder_from_board or args.touch):
        ap.error("pick a mode: --wrist, --shoulder, --shoulder-from-board, --touch, --print-board or --apply-to-sim-only")
    if args.robot_run and args.fake:
        ap.error("--fake and --robot-run exclude each other")
    zedmini = bool(args.wrist and args.wrist_camera == "zedmini")
    if zedmini and args.fake and args.fake_renderer == "mujoco":
        ap.error("--wrist-camera zedmini: the MuJoCo rig's wrist camera is still the D405; use the default --fake-renderer cv2")

    # -- robot
    rig = None
    if args.fake and args.fake_renderer == "mujoco":
        rig = MujocoRig(board, seed=args.fake_seed)
        robot = rig.robot
        print("[calib] FAKE rig: MuJoCo (SimRobot, board textured into the scene)")
    elif args.fake:
        rig = FakeRig(board, seed=args.fake_seed, noise_px=args.fake_noise_px, ee_noise_mm=args.fake_ee_noise_mm,
                      marker_id=args.gripper_marker_id, marker_m=args.gripper_marker_mm / 1000.0,
                      wrist_camera=args.wrist_camera if args.wrist else "d405")
        robot = FakeRobot(verbose=False).connect()
        print("[calib] FAKE rig: FakeRobot + projective board/marker rendering (no hardware, no GL)")
    elif args.robot_run:
        print(f"*** REAL ROBOT at {args.ip}: brakes released, FCI active, hand on the E-stop. ***")
        robot = FrankaArm().connect(args.ip, relative_dynamics_factor=args.dyn)
    else:
        print("[calib] no --robot-run: FakeRobot stands in for the arm (poses are commanded, nothing moves)")
        robot = FakeRobot(verbose=False).connect()

    try:
        if args.touch:
            T = touch_board(robot, board, args.touch_out,
                            fake_T_base_board=rig.T_base_board if rig is not None else None)
            print(f"[calib] board pose recorded; use: --shoulder-from-board --board-pose {args.touch_out}")
            return 0

        # -- camera
        if rig is not None and isinstance(rig, MujocoRig):
            camera = rig.camera("wrist" if args.wrist else "shoulder")
        elif rig is not None:
            camera = FakeWristCamera(rig, robot) if args.wrist else FakeShoulderCamera(rig, robot)
        elif zedmini:
            camera = ZedCamera(serial=ZEDMINI_SERIAL, resolution=args.zed_resolution)
        elif args.wrist:
            camera = D405Camera()
        else:
            camera = ZedCamera(resolution=args.zed_resolution)
        K, dist = camera.K, camera.dist
        print(f"[calib] camera {camera.serial}: {camera.size[0]}x{camera.size[1]}, fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} "
              f"cx={K[0, 2]:.1f} cy={K[1, 2]:.1f} ({camera.intrinsics()['source']})")
        print(f"[calib] board {board.squares[0]}x{board.squares[1]} square {board.square_m * 1000:.2f} mm marker "
              f"{board.marker_m * 1000:.2f} mm (ruler {board.ruler_mm:.1f}/{RULER_MM:.0f} mm)")

        if args.shoulder_from_board:
            T_base_board = load_board_pose(args.board_pose) if not (rig is not None and args.board_pose is None) else rig.T_base_board
            dets = []
            for i in range(args.frames):
                # a metre away the board is small and oblique: use the marker corners too (see detect_board)
                d = detect_board(camera.grab(), board, K, dist, args.min_corners, use_markers=True)
                print(f"[calib] frame {i + 1}/{args.frames}: " + (f"OK corners={d.n_corners} rms={d.rms_px:.2f} px" if d.ok else f"REJECT ({d.reason})"))
                dets.append(d)
            result = calibrate_shoulder_from_board(dets, T_base_board)
        else:
            if args.board_center is not None:
                center = [float(v) for v in args.board_center.split(",")]
            elif rig is None and os.path.exists(args.board_pose or BOARD_POSE_PATH):
                # the board centre from the --touch result: origin corner + half the board along its own x and y
                T_touch = load_board_pose(args.board_pose)
                center = (T_touch @ np.array([*np.array(board.size_m) / 2, 0, 1]))[:3].tolist()
                print(f"[calib] board centre from the touched pose: {np.round(center, 4).tolist()} (override with --board-center)")
            else:
                center = [BOARD_XY[0], BOARD_XY[1], BOARD_TOP_Z]
            hmin, hmax = (float(v) for v in args.height_m.split(","))
            if rig is not None and not isinstance(rig, MujocoRig):
                center = (rig.T_base_board @ np.array([*np.array(board.size_m) / 2, 0, 1]))[:3].tolist()
            elif isinstance(rig, MujocoRig):
                center = (rig.T_base_board @ np.array([*np.array(board.size_m) / 2, 0, 1]))[:3].tolist()
            poses = scripted_poses(center, args.n_poses, (hmin, hmax), args.tilt_deg, lateral_m=args.spread_m)
            if zedmini:
                # the scripted frames are CAMERA poses; the EE goes where the tilted, outboard Mini looks at the board
                poses = ee_poses_for_camera(poses, ZEDMINI_T_EE_CAM_NOMINAL)
                print("[calib] ZED Mini wrist: EE poses derived through the bracket's nominal camera pose "
                      f"(cam in EE: {np.round(ZEDMINI_T_EE_CAM_NOMINAL[:3, 3], 4).tolist()}, optical axis 30 deg toward the fingers)")
            if args.robot_run:
                print(f"[calib] {len(poses)} poses over {np.round(center, 3).tolist()}, heights {hmin}-{hmax} m, tilt +-{args.tilt_deg} deg, "
                      f"dynamics {args.dyn}. The ARM WILL MOVE through them.")
                if input("Enter to start, q to quit: ").strip().lower().startswith("q"):
                    print("[calib] aborted before the first move")
                    return 4
            if args.wrist:
                detect = lambda g: detect_board(g, board, K, dist, args.min_corners)   # noqa: E731
            else:
                detect = lambda g: detect_marker(g, board, args.gripper_marker_id, args.gripper_marker_mm / 1000.0, K, dist)  # noqa: E731
            reported = rig.reported_ee if isinstance(rig, FakeRig) else (lambda T: T)
            # joint-space driving (the arm's Cartesian motion generator trips discontinuity reflexes on short hops):
            # every pose becomes an IK joint target on the MuJoCo FR3 model, seeded from the previous pose
            planner = None if (isinstance(robot, FakeRobot) or args.cartesian) else JointPlanner()
            joint_targets = None
            try:
                _, q_hover = approach_board(robot, center, args.dyn, planner, hover_m=args.hover_m)
                if planner is not None:
                    q0 = q_hover if q_hover is not None else np.asarray(robot.get_state()["q"], dtype=float)
                    planned = plan_joint_poses(planner, poses, q0, center, args.max_joint_delta_deg)
                    poses = [T for T, _ in planned]
                    joint_targets = [q for _, q in planned]
                    n_plan = sum(1 for q in joint_targets if q is not None)
                    n_moves = sum(len(q) for q in joint_targets if q is not None)
                    print(f"[calib] joint plan: {n_plan}/{len(poses)} poses have a joint solution, {n_moves} joint moves "
                          f"of <= {args.max_joint_delta_deg:.0f} deg per joint")
                    if n_plan < 3:
                        print("[calib] FAILED: fewer than 3 plannable poses; check --board-center / --height-m")
                        return 3
                samples = visit_poses(robot, poses, camera, detect, args.dyn, 0.0 if args.fake else args.pause_s, reported,
                                      args.save_frames, joint_targets=joint_targets)
            finally:
                if planner is not None:
                    planner.close()
            n_ok = sum(1 for s in samples if s.detection.ok)
            if n_ok < 3:
                print(f"[calib] FAILED: only {n_ok} usable poses")
                return 3
            if args.wrist:
                result, _ = calibrate_wrist(samples, args.method, serial=camera.serial)
            else:
                offs = None if args.marker_offset is None else pose6_to_T([float(v) for v in re.split(r"[,\s]+", args.marker_offset) if v])
                result = calibrate_shoulder_marker(samples, args.method, offs)
        result.intrinsics = camera.intrinsics()
        camera.close()
    finally:
        try:
            if isinstance(rig, MujocoRig):
                rig.close()
            else:
                robot.close()
        except Exception:  # noqa: BLE001
            pass

    # -- report
    r = result.residual
    print("=" * 78)
    print(f"[calib] {result.camera} ({result.mode}) serial {result.serial}: {result.frame}")
    print(f"[calib] T =\n{np.array2string(result.T, precision=5, suppress_small=True)}")
    print(f"[calib] pose6 (DROID) = {np.round(T_to_pose6(result.T), 5).tolist()}")
    print(f"[calib] poses used {result.n_used}, rejected {result.n_rejected}" + (": " + "; ".join(result.rejected) if result.rejected else ""))
    print(f"[calib] reprojection RMS mean {result.rms_px_mean:.2f} px; hand-eye consistency RMS {r['rms_mm']:.2f} mm / {r['rms_deg']:.3f} deg "
          f"(max {r['max_mm']:.2f} mm / {r['max_deg']:.3f} deg over {r['n']} poses)")
    if result.agreement:
        print(f"[calib] solver agreement max {result.agreement['max_mm']:.2f} mm / {result.agreement['max_deg']:.3f} deg; written: {result.method}")
    if rig is not None:
        truth = (rig.T_ee_cam if result.camera == "wrist" else rig.T_base_cam)
        print(f"[calib] FAKE truth error: {1000 * np.linalg.norm(result.T[:3, 3] - truth[:3, 3]):.2f} mm / "
              f"{rot_angle_deg(result.T[:3, :3] @ truth[:3, :3].T):.3f} deg")
    if not result.within(args.max_mm, args.max_deg):
        print(f"[calib] REFUSING TO WRITE: residual exceeds {args.max_mm:g} mm / {args.max_deg:g} deg. Check the board flatness and "
              "--ruler-mm, the camera exposure, and that the arm settled (--pause-s); re-run.")
        return 4
    if args.no_write:
        print("[calib] --no-write: nothing written")
        return 0
    write_calibration(args.out, result, board, note=args.note)
    print(f"[calib] wrote {args.out} ({result.serial}_left)")
    if args.apply_to_sim:
        apply_to_sim(args.out, args.scene, wrist_serial=result.serial if result.camera == "wrist" else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
