"""Calibrated camera geometry for the station, shared by the robot server and its tests.

``real2sim/calibration.json`` (written by ``calibrate.py``) holds, under ``matrices``, the ZED 2i left eye's
``T_base_cam`` (frame cam->base) and the D405's ``T_ee_cam`` (cam->gripper), both in the OpenCV camera convention
(+z forward, +y down), plus the intrinsics each was calibrated with. This module loads them, scales intrinsics to
the resolution a camera is actually served at, and intersects pixel rays with the table plane (fallback when a
camera has no depth at a pixel). The shoulder camera is normally opened through the ZED SDK (rectified image, the
calibration's frame, with depth); when it is opened over plain UVC the image is the RAW left image, and
``zed_raw_left_model`` provides that model (intrinsics + distortion from the ZED factory file) so pixels are
undistorted before the ray is cast.
"""
from __future__ import annotations

import json
import os
from typing import Callable, Dict, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIBRATION_JSON = os.path.join(REPO, "real2sim", "calibration.json")
SHOULDER_SERIAL = "38898172"        # ZED 2i
WRIST_SERIAL = "412622272773"       # RealSense D405 (the default wrist camera)
ZEDMINI_SERIAL = "15750990"         # ZED Mini on the DROID-style wrist bracket (calibrated 2026-12-03)
WRIST_SERIALS = {"realsense": WRIST_SERIAL, "zedmini": ZEDMINI_SERIAL}   # robot_server --wrist-camera -> serial
#: ZED 2i left eye at HD720 (rectified, zero distortion), from the SDK (real2sim/cameras.md)
ZED_HD720_K = np.array([[534.636, 0.0, 636.004], [0.0, 534.636, 365.374], [0.0, 0.0, 1.0]])
ZED_HD720_SIZE = (1280, 720)


def load_calibration(path: str = CALIBRATION_JSON) -> Dict:
    with open(path) as f:
        return json.load(f)


def _entry(calib: Dict, serial: str) -> Optional[Dict]:
    return (calib.get("matrices") or {}).get(f"{serial}_left")


def shoulder_T_base_cam(calib: Optional[Dict] = None) -> Optional[np.ndarray]:
    """4x4 cam->base of the exterior ZED, or None when uncalibrated."""
    e = _entry(calib if calib is not None else load_calibration(), SHOULDER_SERIAL)
    return None if e is None else np.asarray(e["T"], dtype=float).reshape(4, 4)


def wrist_T_ee_cam(calib: Optional[Dict] = None, serial: str = WRIST_SERIAL) -> Optional[np.ndarray]:
    """4x4 cam->gripper (EE frame) of the wrist camera with ``serial`` (D405 by default, ``ZEDMINI_SERIAL`` for
    the Mini), or None when that camera is uncalibrated."""
    e = _entry(calib if calib is not None else load_calibration(), serial)
    return None if e is None else np.asarray(e["T"], dtype=float).reshape(4, 4)


def scale_K(K: np.ndarray, from_size, to_size) -> np.ndarray:
    """Pinhole intrinsics for the same sensor served at another resolution (same aspect ratio, or a plain
    per-axis rescale otherwise, which is what a resized frame means)."""
    sx, sy = float(to_size[0]) / float(from_size[0]), float(to_size[1]) / float(from_size[1])
    S = np.diag([sx, sy, 1.0])
    return S @ np.asarray(K, dtype=float)


def shoulder_K(size=ZED_HD720_SIZE) -> np.ndarray:
    return scale_K(ZED_HD720_K, ZED_HD720_SIZE, size)


def wrist_K(size, calib: Optional[Dict] = None, serial: str = WRIST_SERIAL) -> Optional[np.ndarray]:
    """Wrist camera intrinsics scaled from the calibration's size to ``size``; at run time the server prefers
    the intrinsics the camera SDK reports for the active profile."""
    e = _entry(calib if calib is not None else load_calibration(), serial)
    if e is None or "intrinsics" not in e:
        return None
    K, sz = np.asarray(e["intrinsics"]["K"], dtype=float), e["intrinsics"]["size"]
    return scale_K(K, sz, size)


ZED_SETTINGS_DIRS = ("/usr/local/zed/settings", os.path.expanduser("~/zed/settings"))


def zed_raw_left_model(serial: str = SHOULDER_SERIAL, mode: str = "HD", size=ZED_HD720_SIZE):
    """(K, dist) of the ZED's RAW left image from its factory calibration file ``SN<serial>.conf``
    (section ``[LEFT_CAM_<mode>]``: fx fy cx cy k1 k2 p1 p2 k3, Brown-Conrady), scaled to ``size``; None if the
    file is not on this machine. HD = 1280x720."""
    for d in ZED_SETTINGS_DIRS:
        path = os.path.join(d, f"SN{serial}.conf")
        if os.path.exists(path):
            break
    else:
        return None
    vals: Dict[str, float] = {}
    section = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("["):
                section = line.strip("[]")
            elif "=" in line and section == f"LEFT_CAM_{mode}":
                k, v = line.split("=", 1)
                vals[k.strip()] = float(v)
    if not {"fx", "fy", "cx", "cy"} <= set(vals):
        return None
    K = np.array([[vals["fx"], 0.0, vals["cx"]], [0.0, vals["fy"], vals["cy"]], [0.0, 0.0, 1.0]])
    dist = np.array([vals.get(k, 0.0) for k in ("k1", "k2", "p1", "p2", "k3")])
    native = {"HD": (1280, 720), "FHD": (1920, 1080), "2K": (2208, 1242), "VGA": (672, 376)}[mode]
    return scale_K(K, native, size), dist


def undistort_pixel(K: np.ndarray, dist, u: float, v: float, iters: int = 8):
    """Normalised camera coordinates (x, y) of a pixel of a Brown-Conrady (k1 k2 p1 p2 k3) image: the inverse
    of the distortion by fixed-point iteration (what cv2.undistortPoints does)."""
    k1, k2, p1, p2, k3 = (list(dist) + [0.0] * 5)[:5]
    xd = (float(u) - K[0, 2]) / K[0, 0]
    yd = (float(v) - K[1, 2]) / K[1, 1]
    x, y = xd, yd
    for _ in range(iters):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / radial
        y = (yd - dy) / radial
    return x, y


def distort_point(K: np.ndarray, dist, x: float, y: float):
    """Pixel of a normalised point under the Brown-Conrady model (the forward map, for tests)."""
    k1, k2, p1, p2, k3 = (list(dist) + [0.0] * 5)[:5]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]


def pixel_ray(K: np.ndarray, T_base_cam: np.ndarray, u: float, v: float, dist=None):
    """(origin, unit direction) in the base frame of the line of sight through pixel (u right, v down);
    ``dist`` (k1 k2 p1 p2 k3) undistorts the pixel first for a raw image."""
    if dist is not None and np.any(np.asarray(dist) != 0):
        x, y = undistort_pixel(K, dist, u, v)
    else:
        x, y = (float(u) - K[0, 2]) / K[0, 0], (float(v) - K[1, 2]) / K[1, 1]
    d = T_base_cam[:3, :3] @ np.array([x, y, 1.0])
    return T_base_cam[:3, 3].copy(), d / np.linalg.norm(d)


def ray_plane_point(origin: np.ndarray, direction: np.ndarray, c: float, a: float = 0.0, b: float = 0.0) -> np.ndarray:
    """Where the ray meets the plane z = c + a x + b y (base frame); ValueError if it does not (looking up/parallel)."""
    o, d = np.asarray(origin, dtype=float), np.asarray(direction, dtype=float)
    denom = d[2] - a * d[0] - b * d[1]
    if abs(denom) < 1e-9:
        raise ValueError("line of sight is parallel to the table plane")
    t = (c + a * o[0] + b * o[1] - o[2]) / denom
    if t <= 0:
        raise ValueError("line of sight does not reach the table plane (it points above it)")
    return o + t * d


def unproject(K: np.ndarray, T_base_cam: np.ndarray, u: float, v: float, depth: float) -> np.ndarray:
    """Pixel (u right, v down) + z-depth [m] along the optical axis -> xyz in the base frame."""
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError(f"invalid depth {depth!r} at pixel ({u}, {v})")
    p_cam = np.array([(float(u) - K[0, 2]) / K[0, 0] * depth, (float(v) - K[1, 2]) / K[1, 1] * depth, float(depth)])
    return T_base_cam[:3, :3] @ p_cam + T_base_cam[:3, 3]


def project(K: np.ndarray, T_base_cam: np.ndarray, p_base) -> np.ndarray:
    """Base-frame point -> pixel (u, v) in the camera's image (the inverse of unproject); z must be positive."""
    T_cam_base = np.linalg.inv(T_base_cam)
    p = T_cam_base[:3, :3] @ np.asarray(p_base, dtype=float) + T_cam_base[:3, 3]
    if p[2] <= 0:
        raise ValueError("point is behind the camera")
    return np.array([K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]])
