#!/usr/bin/env python3
"""Robot server: our FrankaArm / SimRobot / FakeRobot behind a guarded JSON-lines TCP API (benchmark harness).

Why a server: the Inspect Robots harness runs in a Python 3.12 environment (``.venv312``) while franky and the
robot code live in the 3.14 venv; and one process holding the robot, with our guards in it, is the station rule.
The harness's embodiment plugin (``bench/franka_bench``) is a thin client of this process. The same server
drives the MuJoCo simulator (``--backend sim``) for development, so the plugin is identical for both.

Guards (authoritative, applied to every command whatever the client asked for):
  * Cartesian targets are clamped into a workspace box (x/y/z bounds, z floor = table height + margin) and to
    at most --max-step-m / --max-step-deg from the last commanded pose per call;
  * joint targets are clamped to the FR3 limits (margin) and to --max-joint-step-rad per call per joint;
  * the real arm is driven through FrankaArm.servo() (the impedance tracker with its error clips: the spring
    force is bounded, the arm stays compliant) or move_joints() preemption for joint streaming;
  * commands are paced to --hz: a command is sent, the control period is waited out, then the call returns, so
    the state read next reflects one period of motion (act, then observe). The simulator runs its physics in a
    real-time thread by default (--no-sim-realtime: sim time advances only inside commands, for deterministic
    tests), so, like the arm, it keeps converging on the reference while a policy thinks.

Takeover (``--takeover quest``, correction data for the fine-tuning loop): the Quest right controller is read
inside this process. While its side grip is squeezed the human drives the arm through teleop.Teleop (the same
clutch, leashes and guards as teleop.py; relative-on-engage, so no alignment at the switch) and every client
motion / gripper command is refused with ``{"takeover": true}``; releasing the grip hands control straight back
to the client's policy (nothing is held). The episode recorder stamps each step with who was in control
(``control`` column: policy / human) and logs the switches, so scripts/episodes_to_lerobot.py --frames human can
cut the human segments out as training episodes. The joystick click asks the client to end the trial
(``state()["operator_stop"]``). A/B (grasp / release) act only while the grip is held; the trigger-home is off.

MOVES THE ARM with --backend real --robot-run: hand on the E-stop. Refuses without --robot-run; the remote-session
guard in FrankaArm.connect() applies. One process per robot: check `pgrep -af 'arc run|franka|zed'` first.

Protocol: one JSON object per line, ``{"id": n, "op": NAME, ...args}`` -> ``{"id": n, "ok": true, "result": ...}``
or ``{"id": n, "ok": false, "error": "..."}``. Images travel as base64 JPEG. Ops: info, state, frames, servo_pose,
servo_joints, gripper, home, stop, place, bodies, settle, locate, close.

Usage:
  .venv/bin/python scripts/robot_server.py --backend sim                      # MuJoCo, bench scene, cube + marker
  .venv/bin/python scripts/robot_server.py --backend fake                     # no physics, synthetic cameras
  FRANKA_AT_STATION=1 .venv/bin/python scripts/robot_server.py --backend real --robot-run   # the arm (station)
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import socket
import socketserver
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from robot import (DEFAULT_COLLISION_FORCE_N, DEFAULT_COLLISION_TORQUE_NM, FR3_Q_MAX, FR3_Q_MIN,  # noqa: E402
                   HOME_Q, ROBOT_IP, FakeRobot, FrankaArm, matrix_to_quat, pos_quat_to_pose, quat_to_matrix,
                   rotvec_to_matrix)
from real2sim import extrinsics as ext  # noqa: E402
import recorder as rec_mod  # noqa: E402

BENCH_SCENE = os.path.join(REPO, "sim", "scenes", "table_bench.xml")
BENCH_ASSETS = [os.path.join(REPO, "sim", "assets", "red_cube", "red_cube.xml"),
                os.path.join(REPO, "sim", "assets", "target_marker", "target_marker.xml")]
GRIPPER_MAX_WIDTH = 0.08
#: lowest commandable EE z [m]: the EE point is between the fingertips and the finger pads reach ~8 mm below it
#: (measured on the sim hand; the real pads are similar), so 12 mm keeps the pads off the table top at z = 0
Z_FLOOR_DEFAULT = 0.012
IMAGE_SIZES_DEFAULT = {"shoulder": (640, 360), "wrist": (640, 480)}
JOINT_MARGIN_RAD = 0.05            # kept away from the FR3 position limits (same as inspect-robots-franka)
DEFAULT_PORT = 7447
# proven teleop impedance settings (README "Running on the arm")
SERVO_PARAMS = dict(translational_stiffness=600.0, rotational_stiffness=30.0, translational_error_clip=0.03,
                    rotational_error_clip=math.radians(10.0), posture_stiffness=2.0, tau_frac=1.5)


def _rot_error(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotation vector that takes R to R_target (base frame), via the log map."""
    dR = R_target @ R.T
    cos = max(-1.0, min(1.0, (np.trace(dR) - 1.0) / 2.0))
    ang = math.acos(cos)
    if ang < 1e-9:
        return np.zeros(3)
    ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
    n = np.linalg.norm(ax)
    if n < 1e-12:                       # 180 deg: take the axis from the symmetric part
        w, v = np.linalg.eigh(dR)
        return v[:, int(np.argmin(np.abs(w - 1.0)))] * ang
    return ax / n * ang


def _jpeg_b64(rgb: np.ndarray, quality: int = 85) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _depth_at(depth: np.ndarray, u: int, v: int, invalid: float, radius: int = 2, median: bool = False) -> Optional[float]:
    """Depth at a pixel, or the median of the valid values in a (2r+1)^2 patch when the pixel itself is invalid
    (``median=True``: always the patch median, for real sensors whose single pixels are noisy at object edges)."""
    h, w = depth.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return None
    z = float(depth[v, u])
    ok = np.isfinite(z) and z > 0 and not (np.isnan(invalid) and np.isnan(z)) and z != invalid
    if ok and not median:
        return z
    patch = depth[max(0, v - radius):v + radius + 1, max(0, u - radius):u + radius + 1].astype(float)
    good = patch[np.isfinite(patch) & (patch > 0) & (patch != invalid)]
    return float(np.median(good)) if good.size else None


def _resize(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    if rgb.shape[1] == width and rgb.shape[0] == height:
        return rgb
    import cv2
    return cv2.resize(rgb, (int(width), int(height)), interpolation=cv2.INTER_AREA)


STATION_POINTS = os.path.join(REPO, "real2sim", "station_points.json")
#: the sim hand's finger pads reach this far below the EE point; a fingertip touch of a surface reads surface + this
PAD_BELOW_EE_M = 0.008
FLOOR_MARGIN_M = 0.012


class TablePlane:
    """The table top as measured by fingertip touches, z = c + a x + b y in the base frame (EE-point reading).

    2026-11-30 station: the top rises 2.8 cm per metre along +x relative to the base (1.6 deg), level in y.
    ``touch_z`` is what the EE reads when the closed fingertips rest on the table; ``top_z`` is the surface itself
    (PAD_BELOW_EE_M lower), used to place simulated objects.
    """

    def __init__(self, c: float, a: float = 0.0, b: float = 0.0, source: str = "flat") -> None:
        self.c, self.a, self.b, self.source = float(c), float(a), float(b), source

    @classmethod
    def from_station_points(cls, path: str = STATION_POINTS) -> "TablePlane":
        with open(path) as f:
            pts = json.load(f)["points"]
        P = np.array([p for k, v in pts.items() if k == "table" or k.startswith("edge_") or k.startswith("reach_")
                      for p in v], dtype=float)
        P = P[P[:, 2] < 0.2]                                   # a home-pose reading taken before the arm moved is not the table
        if len(P) < 3:
            raise ValueError(f"{path}: need at least 3 table-surface touches, have {len(P)}")
        A = np.c_[np.ones(len(P)), P[:, 0], P[:, 1]]
        (c, a, b), *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
        return cls(c, a, b, source=os.path.relpath(path, REPO))

    def touch_z(self, x: float, y: float) -> float:
        return self.c + self.a * float(x) + self.b * float(y)

    def top_z(self, x: float, y: float) -> float:
        return self.touch_z(x, y) - PAD_BELOW_EE_M

    def as_dict(self) -> Dict[str, Any]:
        return {"c": self.c, "a": self.a, "b": self.b, "source": self.source,
                "tilt_deg_about_y": math.degrees(math.atan(self.a)), "tilt_deg_about_x": math.degrees(math.atan(self.b))}


class Box:
    """Workspace limits in the base frame [m]: an x/y/z box whose floor follows the table plane + margin."""

    def __init__(self, x: Sequence[float], y: Sequence[float], z: Sequence[float],
                 plane: Optional[TablePlane] = None, floor_margin: float = FLOOR_MARGIN_M) -> None:
        self.lo = np.array([x[0], y[0], z[0]], dtype=float)
        self.hi = np.array([x[1], y[1], z[1]], dtype=float)
        if np.any(self.lo >= self.hi):
            raise ValueError(f"workspace box must have lo < hi, got {self.lo} .. {self.hi}")
        self.plane, self.floor_margin = plane, float(floor_margin)

    def floor(self, x: float, y: float) -> float:
        """Lowest commandable EE z at (x, y): the plane's touch reading + margin, never below the box's z_min."""
        if self.plane is None:
            return float(self.lo[2])
        return max(float(self.lo[2]), self.plane.touch_z(x, y) + self.floor_margin)

    def clamp(self, p: np.ndarray) -> np.ndarray:
        q = np.minimum(np.maximum(np.asarray(p, dtype=float), self.lo), self.hi)
        q[2] = max(q[2], self.floor(q[0], q[1]))
        return q

    def as_dict(self) -> Dict[str, Any]:
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist(), "floor_margin": self.floor_margin,
                "plane": None if self.plane is None else self.plane.as_dict()}


class GuardedRobot:
    """The guarded command surface over a robot backend; transport-agnostic (tests call it directly)."""

    def __init__(self, robot, backend: str, cameras=None, hz: float = 15.0, box: Optional[Box] = None, realtime: bool = True,
                 max_step_m: float = 0.05, max_step_rad: float = math.radians(15.0),
                 max_joint_step_rad: float = 0.2, home_dyn: float = 2.0, image_sizes=None,
                 sim_camera_names=("shoulder", "wrist"), real_camera_map=None, gripper_speed: float = 0.1,
                 gripper_force: float = 20.0, calibration: Optional[Dict[str, Any]] = None) -> None:
        self.robot, self.backend = robot, backend
        #: real/fake: {"T_base_cam": 4x4 (shoulder, cam->base), "T_ee_cam": 4x4 (wrist, cam->gripper)} from
        #: real2sim/calibration.json; the pointing op ``locate`` needs it. Sim uses the simulator's own cameras.
        self.calibration = calibration or {}
        self._frame_cache: Dict[str, Dict[str, Any]] = {}  # per camera: what the last served frame showed
        self.sim = backend == "sim"
        # sim time advances on its own (physics thread) or only inside commands; real/fake are always "realtime"
        self.realtime = bool(realtime) or not self.sim
        self._rt_wall0, self._rt_sim0 = time.perf_counter(), (float(robot.sim_time) if self.sim else 0.0)
        self.cameras = cameras
        self.hz = float(hz)
        self.box = box or Box((0.20, 0.75), (-0.45, 0.45), (Z_FLOOR_DEFAULT, 0.70))
        self.plane = self.box.plane
        self.max_step_m, self.max_step_rad, self.max_joint_step_rad = float(max_step_m), float(max_step_rad), float(max_joint_step_rad)
        self.home_dyn = float(home_dyn)
        # per-camera (width, height): the ZED left eye is 16:9 (1280x720 -> 640x360), the D405 colour 4:3 (640x480)
        self.image_sizes = {k: (int(v[0]), int(v[1])) for k, v in (image_sizes or IMAGE_SIZES_DEFAULT).items()}
        self.sim_camera_names = tuple(sim_camera_names)
        self.real_camera_map = dict(real_camera_map or {"shoulder": "zed_left", "wrist": "realsense"})
        self.gripper_speed, self.gripper_force = float(gripper_speed), float(gripper_force)
        self.q_min = FR3_Q_MIN + JOINT_MARGIN_RAD
        self.q_max = FR3_Q_MAX - JOINT_MARGIN_RAD
        self._lock = threading.RLock()
        self._cam_lock = threading.Lock()     # camera adapter reads: the frames op and the episode recorder share them
        #: recorder.EpisodeRecorder (``--record``): every command is reported to it; the harness / an operator starts
        #: and ends episodes through the record_start / record_stop ops
        self.recorder: Optional[rec_mod.EpisodeRecorder] = None
        self._cmd_pose: Optional[np.ndarray] = None       # last commanded Cartesian target (4x4)
        self._cmd_q: Optional[np.ndarray] = None          # last commanded joint target
        self._last_cmd_t = 0.0
        self._pace_deadline = 0.0                 # perf_counter at which the last command's period ended
        self._grip_cmd: Optional[float] = None
        self.clamp_count = 0
        #: --takeover: the human holds the grip (client motion / gripper ops are refused meanwhile)
        self.takeover: Optional["Takeover"] = None
        self._takeover_active = False
        self.takeover_count = 0
        self._operator_stop = False        # joystick click on the takeover controller: the client should end the trial

    # ----- helpers --------------------------------------------------------------------
    def _after_send(self) -> None:
        """Act, then observe: wait out one control period after a command so the next state read reflects it.

        Realtime (arm, fake, realtime sim): return one period after the previous command's release (deadline
        pacing), so the client's own work between commands is absorbed and the loop runs at exactly hz as long
        as that work takes less than a period; a client that comes back later than that starts a new schedule
        and still waits a full period, which keeps the command rate capped at hz. (Until 2026-12-09 the sleep was
        a fixed 1/hz after each command, so a 15 Hz policy client ran at 13.5 Hz and the pipelined wrapper, which
        picks rows by wall clock, skipped a row at every chunk switch: a visible jerk and a clamp by the
        delta-limit guard.) Non-realtime sim: advance 1/hz of sim time instead."""
        if not self.realtime:
            self.robot.step(1.0 / self.hz)
            return
        period = 1.0 / self.hz
        now = time.perf_counter()
        self._last_cmd_t = now
        if now <= self._pace_deadline + period:
            deadline = self._pace_deadline + period
        else:
            deadline = now + period
        self._pace_deadline = deadline
        time.sleep(max(0.0, deadline - time.perf_counter()))

    def rt_lag_s(self) -> Optional[float]:
        """Realtime sim only: how far sim time trails wall-clock since the server started (CPU starvation check)."""
        if not (self.sim and self.realtime):
            return None
        return (time.perf_counter() - self._rt_wall0) - (float(self.robot.sim_time) - self._rt_sim0)

    def _state_raw(self) -> Dict[str, Any]:
        return self.robot.get_state()

    def _measured_pose(self) -> np.ndarray:
        return np.asarray(self._state_raw()["ee_pose"], dtype=float)

    # ----- ops -------------------------------------------------------------------------
    def info(self) -> Dict[str, Any]:
        return {"backend": self.backend, "sim": self.sim, "realtime": self.realtime, "hz": self.hz, "box": self.box.as_dict(),
                "q_min": self.q_min.tolist(), "q_max": self.q_max.tolist(), "gripper_max_width": GRIPPER_MAX_WIDTH,
                "max_step_m": self.max_step_m, "max_step_rad": self.max_step_rad,
                "max_joint_step_rad": self.max_joint_step_rad, "cameras": list(self.camera_names()),
                "image_sizes": {k: list(v) for k, v in self.image_sizes.items()}, "home_q": HOME_Q.tolist()}

    def camera_names(self) -> Sequence[str]:
        if self.sim:
            return self.sim_camera_names
        if self.cameras is None:
            return ()
        have = set(self.cameras.names)
        return tuple(k for k, v in self.real_camera_map.items() if v in have)

    def state(self) -> Dict[str, Any]:
        with self._lock:
            s = self._state_raw()
            T = np.asarray(s["ee_pose"], dtype=float)
            f = s.get("f_ext")
            cmd = self._cmd_pose
            return {"q": np.asarray(s["q"], dtype=float).tolist(), "dq": np.asarray(s["dq"], dtype=float).tolist(),
                    "ee_pos": T[:3, 3].tolist(), "ee_quat": matrix_to_quat(T[:3, :3]).tolist(),
                    "gripper_width": float(s["gripper_width"]),
                    "f_ext": None if f is None else np.asarray(f, dtype=float).tolist(),
                    "has_errors": bool(s.get("has_errors", False)), "errors": str(s.get("errors", "")),
                    "moving": bool(self.robot.is_moving()) if hasattr(self.robot, "is_moving") else False,
                    "cmd_pos": None if cmd is None else cmd[:3, 3].tolist(),
                    "cmd_quat": None if cmd is None else matrix_to_quat(cmd[:3, :3]).tolist(),
                    "grip_cmd": self._grip_cmd, "time": float(s.get("robot_time", time.time())),
                    "clamp_count": self.clamp_count, "rt_lag_s": self.rt_lag_s(),
                    "takeover": self._takeover_active, "takeover_count": self.takeover_count,
                    "operator_stop": self._operator_stop}

    def frames(self, cameras: Optional[Sequence[str]] = None, sizes: Optional[Dict[str, Sequence[int]]] = None,
               quality: int = 85, with_depth: bool = False) -> Dict[str, Any]:
        """JPEG frames per camera at ``sizes[name]`` (width, height), else the server's per-camera default.

        Every served frame is remembered per camera (capture time, EE pose then, native size; the depth image
        on the real wrist camera; with ``with_depth`` in sim a physics snapshot to render depth from later) so
        that ``locate`` can answer for the image the policy actually saw."""
        names = list(cameras) if cameras else list(self.camera_names())
        out: Dict[str, Any] = {}

        def size_of(name: str) -> tuple:
            wh = (sizes or {}).get(name) or self.image_sizes.get(name) or (640, 480)
            return int(wh[0]), int(wh[1])

        with self._lock:
            ee_pose = self._measured_pose()
            if self.sim:
                snap = self.robot.snapshot() if with_depth else None
                for name in names:
                    if name not in self.sim_camera_names:
                        raise ValueError(f"unknown camera {name!r}; have {self.sim_camera_names}")
                    w, h = size_of(name)
                    rgb = self.robot.render(name, width=w, height=h)
                    ts = time.time()
                    out[name] = {"jpeg": _jpeg_b64(rgb, quality), "ts": ts, "width": w, "height": h}
                    self._frame_cache[name] = {"ts": ts, "ee_pose": ee_pose, "native": self.robot.camera_resolution(name),
                                               "snap": snap, "served": (w, h)}
            elif self.cameras is not None:
                with self._cam_lock:
                    raw = self.cameras.get_frames()
                for name in names:
                    src = self.real_camera_map.get(name)
                    if src is None or src not in raw:
                        continue
                    w, h = size_of(name)
                    full = np.asarray(raw[src]["rgb"])
                    rgb = _resize(full, w, h)
                    ts = float(raw[src]["timestamp"])
                    out[name] = {"jpeg": _jpeg_b64(rgb, quality), "ts": ts, "width": w, "height": h}
                    cam = self.cameras.cams.get(src)
                    depth = getattr(cam, "last_depth", None)
                    self._frame_cache[name] = {"ts": ts, "ee_pose": ee_pose, "native": (full.shape[1], full.shape[0]),
                                               "depth": None if depth is None else np.array(depth, copy=True),
                                               "intrinsics": getattr(cam, "intrinsics", None),
                                               "rectified": bool(getattr(cam, "rectified", True)), "served": (w, h)}
        return out

    def rgbd(self, camera: str, noise: bool = False) -> Dict[str, Any]:
        """One RGB-D frame of ``camera`` at its native size with the camera model: ``rgb`` (PNG, base64), ``depth``
        (16-bit PNG in mm, base64, 0 = invalid), ``K`` (3x3), ``T_cam_base`` (4x4, camera -> base, OpenCV axes),
        ``ee_pose``, ``q``, ``ts``.  The scan pipeline (scripts/scan_object.py) fuses these in the base frame.
        Sim: rendered from the live state (``noise`` applies sim/depth_noise.py).  Real: the camera's latest image
        and SDK depth, the pose from the calibration (wrist: the EE pose at capture through T_ee_cam)."""
        import cv2
        with self._lock:
            s = self._state_raw()
            ee_pose = np.asarray(s["ee_pose"], dtype=float)
            q = np.asarray(s["q"], dtype=float).tolist()
            if self.sim:
                if camera not in self.sim_camera_names:
                    raise ValueError(f"unknown camera {camera!r}; have {self.sim_camera_names}")
                d = self.robot.get_rgbd(camera, noise=bool(noise))
                rgb, depth, K, T_base_cam, ts = d["rgb"], d["depth"], d["K"], d["T_cam_base"], time.time()
            else:
                if self.cameras is None:
                    raise ValueError("no cameras on this server")
                src = self.real_camera_map.get(camera)
                with self._cam_lock:
                    raw = self.cameras.get_frames()
                if src is None or src not in raw:
                    raise ValueError(f"camera {camera!r} is not open; have {list(self.camera_names())}")
                rgb = np.asarray(raw[src]["rgb"])
                ts = float(raw[src]["timestamp"])
                cam = self.cameras.cams.get(src)
                depth = getattr(cam, "last_depth", None)
                if depth is None:
                    raise ValueError(f"camera {camera!r} has no depth (opened without the SDK?)")
                depth = np.array(depth, dtype=np.float32, copy=True)
                depth[~np.isfinite(depth) | (depth <= 0.0)] = np.nan
                nh, nw = rgb.shape[:2]
                if depth.shape[:2] != (nh, nw):
                    raise ValueError(f"camera {camera!r}: depth {depth.shape[1]}x{depth.shape[0]} is not on the image grid {nw}x{nh}")
                intr = getattr(cam, "intrinsics", None)
                if intr and intr.get("width") == nw and intr.get("height") == nh:
                    K = np.array([[intr["fx"], 0.0, intr["ppx"]], [0.0, intr["fy"], intr["ppy"]], [0.0, 0.0, 1.0]])
                elif camera == "shoulder":
                    K = ext.shoulder_K((nw, nh))
                else:
                    K = ext.wrist_K((nw, nh), self.calibration.get("raw"),
                                    serial=self.calibration.get("wrist_serial", ext.WRIST_SERIAL))
                if camera == "shoulder":
                    T_base_cam = self.calibration.get("T_base_cam")
                else:
                    T_ee_cam = self.calibration.get("T_ee_cam")
                    T_base_cam = None if T_ee_cam is None else ee_pose @ T_ee_cam
                if T_base_cam is None or K is None:
                    raise ValueError(f"camera {camera!r} is not calibrated (real2sim/calibration.json)")
        ok, png = cv2.imencode(".png", cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR))
        mm = np.where(np.isfinite(depth), np.clip(depth * 1000.0, 0, 65535), 0).astype(np.uint16)
        ok2, dpng = cv2.imencode(".png", mm)
        if not (ok and ok2):
            raise RuntimeError("PNG encoding failed")
        return {"camera": camera, "width": int(rgb.shape[1]), "height": int(rgb.shape[0]), "ts": float(ts),
                "rgb_png": base64.b64encode(png.tobytes()).decode("ascii"),
                "depth_png_mm": base64.b64encode(dpng.tobytes()).decode("ascii"),
                "K": np.asarray(K, dtype=float).tolist(), "T_cam_base": np.asarray(T_base_cam, dtype=float).tolist(),
                "ee_pose": ee_pose.tolist(), "q": q,
                "valid_fraction": float(np.isfinite(depth).mean())}

    def locate(self, camera: str, u: float, v: float, width: int, height: int) -> Dict[str, Any]:
        """Pointing: pixel (u, v) of the LAST frame served from ``camera`` at ``width`` x ``height`` -> base point.

        Sim: depth rendered from the physics snapshot taken with that frame (needs frames(with_depth=True)).
        Real wrist (D405): aligned depth at the pixel, camera pose = EE pose at capture @ T_ee_cam; falls back to
        the table plane when depth is invalid. Real shoulder (ZED through the SDK): SDK depth at the pixel in the
        rectified image, same fallback; over UVC (raw image, no depth) the pixel is undistorted with the factory raw
        model and the line of sight meets the table plane. Fake: the plane for both, with the real calibration."""
        entry = self._frame_cache.get(camera)
        if entry is None:
            raise ValueError(f"no frame from camera {camera!r} has been served yet; take a picture first")
        width, height = int(width), int(height)
        nw, nh = entry["native"]
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        un = (float(u) + 0.5) * nw / width - 0.5
        vn = (float(v) + 0.5) * nh / height - 0.5
        if not (0 <= float(u) < width and 0 <= float(v) < height):
            raise ValueError(f"pixel ({u}, {v}) is outside the {width}x{height} image of camera {camera!r}")
        ui, vi = int(round(un)), int(round(vn))
        method, p, cam_pos = None, None, None
        with self._lock:
            if self.sim:
                if entry.get("snap") is None:
                    raise ValueError("no depth was kept for that frame (frames(with_depth=True) is required)")
                d = self.robot.get_rgbd(camera, data=entry["snap"])
                z = _depth_at(d["depth"], ui, vi, invalid=np.nan)
                if z is None:
                    raise ValueError(f"no depth at pixel ({u}, {v}): nothing of the scene is there (background)")
                p = ext.unproject(d["K"], d["T_cam_base"], un, vn, z)
                cam_pos, method = d["T_cam_base"][:3, 3], "depth"
            else:
                dist = None
                if camera == "shoulder":
                    T_base_cam = self.calibration.get("T_base_cam")
                    intr = entry.get("intrinsics")
                    if intr and intr.get("width") == nw and intr.get("height") == nh:       # SDK: rectified image
                        K = np.array([[intr["fx"], 0.0, intr["ppx"]], [0.0, intr["fy"], intr["ppy"]], [0.0, 0.0, 1.0]])
                    elif not entry.get("rectified", True):                                   # UVC: raw image
                        raw = ext.zed_raw_left_model(size=(nw, nh))
                        K, dist = raw if raw is not None else (ext.shoulder_K((nw, nh)), None)
                    else:
                        K = ext.shoulder_K((nw, nh))
                elif camera == "wrist":
                    T_ee_cam = self.calibration.get("T_ee_cam")
                    T_base_cam = None if T_ee_cam is None else np.asarray(entry["ee_pose"], dtype=float) @ T_ee_cam
                    intr = entry.get("intrinsics")
                    if intr and intr.get("width") == nw and intr.get("height") == nh:
                        K = np.array([[intr["fx"], 0.0, intr["ppx"]], [0.0, intr["fy"], intr["ppy"]], [0.0, 0.0, 1.0]])
                    else:
                        K = ext.wrist_K((nw, nh), self.calibration.get("raw"),
                                        serial=self.calibration.get("wrist_serial", ext.WRIST_SERIAL))
                else:
                    raise ValueError(f"unknown camera {camera!r}")
                if T_base_cam is None or K is None:
                    raise ValueError(f"camera {camera!r} is not calibrated (real2sim/calibration.json)")
                cam_pos = T_base_cam[:3, 3]
                depth = entry.get("depth")
                if depth is not None and depth.shape[1] == nw and depth.shape[0] == nh:
                    z = _depth_at(depth, ui, vi, invalid=0.0, median=True)
                    if z is not None and z > 0.03:
                        p, method = ext.unproject(K, T_base_cam, un, vn, z), "depth"
                if p is None:
                    if self.plane is None:
                        raise ValueError(f"no depth at pixel ({u}, {v}) and no table plane to fall back on")
                    o, dvec = ext.pixel_ray(K, T_base_cam, un, vn, dist=dist)
                    p = ext.ray_plane_point(o, dvec, self.plane.c - PAD_BELOW_EE_M, self.plane.a, self.plane.b)
                    method = "table_plane" + ("_raw" if dist is not None else "")
        p = np.asarray(p, dtype=float)
        above = None if self.plane is None else float(p[2] - self.plane.top_z(p[0], p[1]))
        return {"point": p.tolist(), "method": method, "above_table_m": above,
                "camera_distance_m": float(np.linalg.norm(p - np.asarray(cam_pos, dtype=float))),
                "pixel_native": [float(un), float(vn)], "frame_age_s": float(time.time() - entry["ts"]),
                "camera": camera}

    def servo_pose(self, pos: Sequence[float], quat_xyzw: Sequence[float]) -> Dict[str, Any]:
        """Clamp the Cartesian target (box, per-call step from the last command) and stream it."""
        p = np.asarray(pos, dtype=float).reshape(3)
        R = quat_to_matrix(np.asarray(quat_xyzw, dtype=float).reshape(4))
        with self._lock:
            if self._takeover_active:
                refused = {"takeover": True, "clamped": False, "cmd_pos": None, "cmd_quat": None}
            else:
                refused = None
        if refused is not None:
            self._after_send()                      # keep the client paced while the human drives
            return refused
        with self._lock:
            ref = self._cmd_pose if self._cmd_pose is not None else self._measured_pose()
            clamped = False
            p_box = self.box.clamp(p)
            if np.any(np.abs(p_box - p) > 1e-9):
                clamped, p = True, p_box
            dp = p - ref[:3, 3]
            n = float(np.linalg.norm(dp))
            if n > self.max_step_m:
                p = ref[:3, 3] + dp / n * self.max_step_m
                clamped = True
            rv = _rot_error(R, ref[:3, :3])
            a = float(np.linalg.norm(rv))
            if a > self.max_step_rad:
                R = rotvec_to_matrix(rv / a * self.max_step_rad) @ ref[:3, :3]
                clamped = True
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
            self.robot.servo(T)
            self._cmd_pose = T
            self._cmd_q = None
            if clamped:
                self.clamp_count += 1
            if self.recorder is not None:
                self.recorder.set_command(ee_pose=T)
        self._after_send()
        return {"clamped": clamped, "cmd_pos": p.tolist(), "cmd_quat": matrix_to_quat(R).tolist()}

    def servo_joints(self, q: Sequence[float]) -> Dict[str, Any]:
        """Clamp a joint target (limits, per-call step) and stream it (JointMotion preemption / sim replanning)."""
        q = np.asarray(q, dtype=float).reshape(7)
        with self._lock:
            refused = self._takeover_active
        if refused:
            self._after_send()
            return {"takeover": True, "clamped": False, "cmd_q": None}
        with self._lock:
            ref = self._cmd_q if self._cmd_q is not None else np.asarray(self._state_raw()["q"], dtype=float)
            q_lim = np.clip(q, self.q_min, self.q_max)
            q_step = np.clip(q_lim, ref - self.max_joint_step_rad, ref + self.max_joint_step_rad)
            servo = getattr(self.robot, "servo_joints", None)      # real/fake: preemption-safe streaming
            if servo is not None:
                q_step = np.asarray(servo(q_step), dtype=float)     # continuity-clamped toward the measured joints
            else:                                                   # sim: replanning per command
                self.robot.move_joints(q_step, blocking=False, dynamics=1.0)
            clamped = bool(np.any(np.abs(q_step - q) > 1e-9))
            self._cmd_q = q_step
            self._cmd_pose = None
            if clamped:
                self.clamp_count += 1
            if self.recorder is not None:
                self.recorder.set_command(q=q_step)
        self._after_send()
        return {"clamped": clamped, "cmd_q": q_step.tolist()}

    def gripper(self, width: float, grasp: Optional[bool] = None) -> Dict[str, Any]:
        """Non-blocking finger command: closing uses grasp() (holds with force), opening uses move()."""
        w = float(min(max(width, 0.0), GRIPPER_MAX_WIDTH))
        with self._lock:
            if self._takeover_active:
                return {"takeover": True, "width": None, "grasp": None}
            cur = float(self._state_raw()["gripper_width"])
            if grasp is None:
                grasp = w < cur - 0.002
            if not grasp and getattr(self, "hold_guard", False) and 0.015 < cur < 0.055:
                z = float(self._measured_pose()[2, 3])
                if z > float(self.box.lo[2]) + 0.05:
                    # correction rounds: the policy asked to open while carrying something well above the table
                    # (2026-12-04: twice, 8 s after the hand-back, the cube dropped). Not sent; the policy's own frames
                    # are not training data, and the human places or takes over to place.
                    now = time.time()
                    if now - getattr(self, "_hold_said", 0.0) > 5.0:
                        self._hold_said = now
                        print(f"[robot_server] HOLD GUARD: client open refused while holding (width {cur:.3f}, z {z:.2f})", flush=True)
                    return {"held": True, "width": cur, "grasp": False}
            if grasp:
                self.robot.gripper_grasp(w, force=self.gripper_force, speed=self.gripper_speed)
            else:
                self.robot.gripper_move(w, speed=self.gripper_speed)
            self._grip_cmd = w
            if self.recorder is not None:
                self.recorder.set_command(gripper=w, grasp=bool(grasp))
            return {"width": w, "grasp": bool(grasp)}

    HOME_TOL_RAD = 0.02

    def _at_home(self) -> bool:
        q = np.asarray(self._state_raw()["q"], dtype=float)
        return bool(np.max(np.abs(q - HOME_Q)) < self.HOME_TOL_RAD)

    def _wait_still(self, timeout: float = 2.0, dq_max: float = 0.01) -> None:
        """After stopping the tracker: wait until every joint is slower than ``dq_max`` rad/s (a JointMotion must
        start from standstill, or libfranka's motion generator raises a discontinuity reflex)."""
        if self.sim and not self.realtime:
            return
        t0 = time.time()
        while time.time() - t0 < timeout:
            dq = np.asarray(self._state_raw().get("dq", [0.0]), dtype=float)
            if np.max(np.abs(dq)) < dq_max:
                return
            time.sleep(0.05)

    def recover(self) -> Dict[str, Any]:
        """Clear a robot reflex (collision, discontinuity, ...) with libfranka's automatic error recovery."""
        with self._lock:
            ok = bool(self.robot.recover()) if hasattr(self.robot, "recover") else False
            self._cmd_pose = None
            self._cmd_q = None
            st = self._state_raw()
            return {"recovered": ok, "has_errors": bool(st.get("has_errors", False)), "errors": str(st.get("errors", ""))}

    def home(self) -> Dict[str, Any]:
        """Stop streaming, slow blocking JointMotion to HOME_Q, open the fingers. MOVES THE ARM.

        A robot in a reflex error state is recovered first (the operator just pressed Enter at the homing gate,
        standing clear). If the motion itself ends in a reflex but the arm is at home (2026-12-01: the
        "acceleration discontinuity" reflex fired as the homing move finished, arm already at HOME_Q), the error is
        recovered and homing counts as done; any other failure is raised."""
        with self._lock:
            if self._takeover_active:
                raise RuntimeError("takeover active (the grip is held): release it before homing")
            self._operator_stop = False
            self.robot.stop()
            if self._state_raw().get("has_errors") and hasattr(self.robot, "recover"):
                print("[robot_server] home: robot reports errors; recovering before the homing move")
                self.robot.recover()
            self._wait_still()
            try:
                try:
                    self.robot.home(blocking=True, dynamics=self.home_dyn)
                except Exception as exc:
                    if "preempted" not in str(exc).lower():
                        raise
                    # franky rethrows a stopped streamed motion's "Move command preempted!" on the next move():
                    # the homing move itself was not at fault; issue it again
                    print(f"[robot_server] home: a stopped streamed motion reported '{str(exc)[:80]}'; retrying the homing move")
                    self._wait_still()
                    self.robot.home(blocking=True, dynamics=self.home_dyn)
            except Exception as exc:
                recovered = bool(self.robot.recover()) if hasattr(self.robot, "recover") else False
                self._wait_still()
                if recovered and self._at_home():
                    print(f"[robot_server] home: the homing move ended in a reflex ({str(exc)[:120]}); "
                          f"recovered, arm is at HOME_Q: continuing")
                elif recovered:
                    # 2026-12-01 evening: "Motion finished commanded, but the robot is still moving!" with the arm
                    # 0.05 rad from HOME_Q after a compliant (torque-tracker) trial; a second slow move from rest
                    # finishes it
                    print(f"[robot_server] home: the homing move ended in a reflex ({str(exc)[:120]}); recovered, "
                          f"arm is not at HOME_Q yet: one more homing move")
                    self.robot.home(blocking=True, dynamics=self.home_dyn)
                else:
                    raise
            fut = self.robot.gripper_open(speed=self.gripper_speed)
            if self.sim and not self.realtime:
                self.robot.step(1.5)
            elif hasattr(fut, "wait"):
                fut.wait(3.0)
            self._cmd_pose = None
            self._cmd_q = None
            self._grip_cmd = GRIPPER_MAX_WIDTH
            if self.recorder is not None:
                self.recorder.mark_reset()     # the next recorded episode starts from a clean reset
            return self.state()

    # ----- episode recording (--record) -----------------------------------------------------
    def record_start(self, task: str, subtask: Optional[str] = None, start_state: Optional[str] = None,
                     source: Optional[str] = None, note: Optional[str] = None, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Begin recording an episode (robot state, commands, cameras at the recorder's rate) until record_stop."""
        if self.recorder is None:
            raise RuntimeError("the server was started without --record")
        with self._lock:
            self._operator_stop = False
            self.recorder.set_control(getattr(self, "_takeover_who", "human") if self._takeover_active else "policy")
        d = self.recorder.start(task, subtask=subtask, start_state=start_state, source=source, note=note, extra=extra)
        return {"dir": d, **self.recorder.status()}

    # ----- takeover (--takeover): called from the controller's servo thread --------------------
    def takeover_begin(self, who: str = "human") -> None:
        """The human squeezed the grip (or the sim's scripted expert fired, ``who="expert"``): client motion and gripper
        ops are refused until takeover_end; the command references are dropped so the first client command after the
        hand-back is clamped from where the arm IS."""
        with self._lock:
            self._takeover_active = True
            self._takeover_who = who
            self.takeover_count += 1
            self._cmd_pose = None
            self._cmd_q = None
            if self.recorder is not None:
                self.recorder.set_control(who)
        print(f"[robot_server] TAKEOVER {self.takeover_count}: the {who} drives; client commands refused", flush=True)

    def takeover_end(self) -> None:
        with self._lock:
            self._takeover_active = False
            self._cmd_pose = None
            self._cmd_q = None
            try:
                self._grip_cmd = float(self._state_raw()["gripper_width"])
            except Exception:  # noqa: BLE001
                pass
            if self.recorder is not None:
                self.recorder.set_control("policy")
        print("[robot_server] takeover ended: control handed back to the client", flush=True)

    def operator_stop_request(self) -> None:
        """Joystick click on the takeover controller: reported in state() until the next home / record_start."""
        with self._lock:
            self._operator_stop = True
        print("[robot_server] operator asked to end the trial (joystick click)", flush=True)

    def record_stop(self, success: Optional[bool] = None, note: Optional[str] = None, discard: bool = False) -> Dict[str, Any]:
        if self.recorder is None:
            raise RuntimeError("the server was started without --record")
        if discard:
            return {"discarded": self.recorder.discard()}
        if not self.recorder.recording:
            return {"recording": False}
        return self.recorder.stop(success=success, note=note)

    def record_status(self) -> Dict[str, Any]:
        if self.recorder is None:
            return {"enabled": False, "recording": False}
        return {"enabled": True, **self.recorder.status()}

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self.robot.stop()
            self._cmd_pose = None
            self._cmd_q = None
            return {"stopped": True}

    def place(self, name: str, pos: Sequence[float], quat_wxyz: Sequence[float] = (1, 0, 0, 0)) -> Dict[str, Any]:
        """Sim only: put an attached asset (free joint) or a fixed body at ``pos``.

        A ``None`` z means "on the table": the body origin goes to the table top at (x, y) (2 mm up for a free
        body, which then settles), using the measured plane when the server has one."""
        if not self.sim:
            raise RuntimeError("place() is simulation-only; on the real robot the operator places the objects")
        pos = list(pos)
        with self._lock:
            m = self.robot.model
            joint = f"{name}/{name}_free"
            try:
                m.joint(joint)
                if pos[2] is None:
                    pos[2] = (self.plane.top_z(pos[0], pos[1]) if self.plane else 0.0) + 0.002
                self.robot.place_asset(name, pos, quat_wxyz)
            except KeyError:
                body = None
                for cand in (f"{name}/{name}", f"{name}/target", name):
                    try:
                        body = m.body(cand).id
                        break
                    except KeyError:
                        continue
                if body is None:
                    raise KeyError(f"no asset or body named {name!r} in the scene")
                if pos[2] is None:
                    pos[2] = self.plane.top_z(pos[0], pos[1]) if self.plane else 0.0
                self.robot.place_fixed_body(body, pos)
            return {"placed": name, "pos": list(map(float, pos))}

    def bodies(self, names: Sequence[str]) -> Dict[str, List[float]]:
        """Sim only: world positions of named bodies (privileged, used by sim success checks and tests)."""
        if not self.sim:
            raise RuntimeError("bodies() is simulation-only")
        with self._lock:
            return {n: np.asarray(self.robot.body_pos(n), dtype=float).tolist() for n in names}

    def poses(self, names: Sequence[str]) -> Dict[str, Dict[str, List[float]]]:
        """Sim only: world pose (``pos``, ``quat_wxyz``) of named bodies (privileged: the scripted controller's
        object state and the sim success checks; on the arm the client brings the pose from the scan stack)."""
        if not self.sim:
            raise RuntimeError("poses() is simulation-only; on the real robot the object pose comes from the scan stack")
        with self._lock:
            m, d = self.robot.model, self.robot.data
            out = {}
            for n in names:
                b = m.body(n).id
                out[n] = {"pos": np.asarray(d.xpos[b], dtype=float).tolist(), "quat_wxyz": np.asarray(d.xquat[b], dtype=float).tolist()}
            return out

    def settle(self, seconds: float) -> Dict[str, Any]:
        """Sim only: let physics run without a new command (objects settle after placement)."""
        if not self.sim:
            raise RuntimeError("settle() is simulation-only")
        if self.realtime:
            time.sleep(float(seconds))
        else:
            with self._lock:
                self.robot.step(float(seconds))
        return {"time": float(self.robot.sim_time)}

    def close(self) -> Dict[str, Any]:
        if self.takeover is not None:
            self.takeover.stop()
        with self._lock:
            try:
                self.robot.stop()
            finally:
                if self.recorder is not None:
                    self.recorder.close()
                if self.cameras is not None:
                    self.cameras.close()
                self.robot.close()
            return {"closed": True}

    def dispatch(self, op: str, args: Dict[str, Any]) -> Any:
        fn = {"info": self.info, "state": self.state, "frames": self.frames, "servo_pose": self.servo_pose,
              "servo_joints": self.servo_joints, "gripper": self.gripper, "home": self.home, "stop": self.stop,
              "recover": self.recover,
              "record_start": self.record_start, "record_stop": self.record_stop, "record_status": self.record_status,
              "place": self.place, "bodies": self.bodies, "poses": self.poses, "settle": self.settle, "locate": self.locate, "rgbd": self.rgbd,
              "close": self.close}.get(op)
        if fn is None:
            raise ValueError(f"unknown op {op!r}")
        return fn(**args)


# --------------------------------------------------------------------------------------
# takeover: the Quest controller inside the server
# --------------------------------------------------------------------------------------
class Takeover:
    """teleop.Teleop on the server's robot, watched from its servo thread: the clutch flips the GuardedRobot
    between client control and human control, the joystick click asks the client to end the trial.

    The teleop runs with ``release_mode="free"`` (a released grip commands nothing: the policy resumes at once),
    ``gripper_needs_clutch`` (A/B only while the grip is held), ``orientation_hold="latch"`` (4-DOF: the orientation
    held is the arm's at each grip, not the session's first; a policy tilts the wrist, and 2026-12-04 the snap back
    to vertical on every grip was felt as uncommanded motion) and no trigger-home. ``--takeover-dof 6`` lets the
    human untwist the wrist, which 4-DOF cannot. Its servo commands take the
    GuardedRobot's lock, so a client command and a human command never reach the arm at the same instant."""

    def __init__(self, guarded: GuardedRobot, controller, cfg, log_path: Optional[str] = None) -> None:
        import teleop as T
        cfg.release_mode, cfg.gripper_needs_clutch, cfg.home_hold_s = "free", True, 0.0
        cfg.orientation_hold = "latch"     # 4-DOF: keep the orientation the policy left, no snap back to the home pose
        logger = T.TeleopLogger(log_path) if log_path else None
        self.guarded, self.cfg = guarded, cfg
        self.tp = T.Teleop(guarded.robot, controller, cfg, verbose=False, logger=logger, recorder=guarded.recorder)
        self.tp.robot_lock = guarded._lock
        self.tp.on_tick = self._tick
        self._active = False
        guarded.takeover = self

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> None:
        self.tp.start()

    def run_checks(self, timeout: float = 30.0, attempts: int = 3) -> bool:
        """teleop.py's start-up checks against the real controller, the arm untouched: the tracking check (the headset
        is awake and tracking the controller) and the alignment check (forward / left / up come out as robot +x / +y /
        +z; a yawed headset frame is measured and the correction applied for the session). The grip cannot engage
        while they run. False = refuse to serve."""
        import teleop as T
        if not T.TrackingCheck(self.tp, timeout=timeout, attempts=attempts).run():
            return False
        return T.AlignmentCheck(self.tp, timeout=timeout, attempts=attempts).run()

    def stop(self) -> None:
        self.tp.on_tick = None
        if self._active:
            self._active = False
            self.guarded.takeover_end()
        self.tp.recorder = None            # the server's recorder is the server's to close
        self.tp.shutdown()

    def _tick(self, tp) -> None:
        active = bool(tp.s.clutch)
        if active != self._active:
            self._active = active
            if active:
                self.guarded.takeover_begin()
            else:
                self.guarded.takeover_end()
        if tp.s.stop_requested:
            tp.s.stop_requested = False    # the teleop would otherwise stay stopped; here it only flags the client
            self.guarded.operator_stop_request()


def attach_takeover(guarded: GuardedRobot, kind: str, quest_ip: Optional[str] = None, dof: int = 4,
                    axis_map: Optional[str] = None, headset_yaw_deg: float = 0.0, log: bool = True,
                    checks: Optional[bool] = None) -> Takeover:
    """``--takeover quest`` (the headset over adb) or ``fake`` (teleop.FakeController: a scripted hand that grips
    from t = 1 s, for a plumbing check without hardware). With a real controller the tracking and alignment checks
    run before the server serves (``checks``; default on for quest, off for fake); a failed check refuses to start."""
    guarded.hold_guard = True          # a correction round: the client may not drop what the human (or the expert) grasped
    if kind == "script":                  # the sim's scripted expert (scripts/sim_expert.py): no controller, no checks
        from sim_expert import ScriptedTakeover
        tk = ScriptedTakeover(guarded)
        tk.start()
        print(f"[robot_server] takeover enabled (script): the scripted expert corrects the policy's hover / stall / tilt "
              f"in the simulator and completes the task after {tk.cfg.finish_after:.0f} s; its frames are labelled "
              f"control=expert", flush=True)
        return tk
    import teleop as T
    if kind == "quest":
        controller = T.QuestController(ip_address=quest_ip)
    elif kind == "fake":
        controller = T.FakeController()
    else:
        raise ValueError(f"takeover must be quest, fake or script, got {kind!r}")
    cfg = T.TeleopConfig(dof=int(dof), headset_yaw=math.radians(headset_yaw_deg))
    if axis_map:
        cfg.axis_map = axis_map
    tk = Takeover(guarded, controller, cfg, log_path=T.default_log_path() if log else None)
    tk.start()
    if checks is None:
        checks = kind == "quest"
    if checks:
        print("[robot_server] takeover: controller checks before serving (nothing is commanded; stand where you will "
              "take over, grip NOT held)", flush=True)
        if not tk.run_checks():
            tk.stop()
            raise SystemExit("takeover controller checks failed: the server does not start (fix the headset / stance, or "
                             "--no-takeover-checks to skip them)")
    print(f"[robot_server] takeover enabled ({kind}, {dof}-DOF, headset yaw {math.degrees(cfg.headset_yaw):+.0f} deg): squeeze "
          f"the side grip to drive, release to hand back, joystick click to end the trial"
          + (f"; servo log {tk.tp.logger.path}" if tk.tp.logger else ""), flush=True)
    return tk


# --------------------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------------------
def load_plane(spec: Optional[str]) -> Optional[TablePlane]:
    """``--table-plane``: a station_points.json path ("" disables); the default file is used when it exists."""
    if spec == "":
        return None
    path = spec or STATION_POINTS
    if not os.path.exists(path):
        if spec:
            raise SystemExit(f"--table-plane {path}: no such file")
        return None
    return TablePlane.from_station_points(path)


def load_calibration(path: Optional[str], wrist_camera: str = "realsense") -> Dict[str, Any]:
    """Camera extrinsics for ``locate`` on the real/fake backends; an empty dict (op refuses) when absent.
    The wrist hand-eye is the entry of the camera actually on the hand (``--wrist-camera``): the D405's or the
    ZED Mini's (2026-12-03: the Mini's was calibrated but the server kept projecting through the D405's)."""
    path = path or ext.CALIBRATION_JSON
    if not os.path.exists(path):
        print(f"[robot_server] no camera calibration at {path}: the locate op is unavailable")
        return {}
    raw = ext.load_calibration(path)
    serial = ext.WRIST_SERIALS[wrist_camera]
    out = {"raw": raw, "T_base_cam": ext.shoulder_T_base_cam(raw), "T_ee_cam": ext.wrist_T_ee_cam(raw, serial=serial),
           "wrist_serial": serial}
    have = [k for k in ("T_base_cam", "T_ee_cam") if out[k] is not None]
    print(f"[robot_server] camera calibration from {os.path.relpath(path, REPO)}: {', '.join(have) or 'nothing usable'}"
          f" (wrist = {wrist_camera} {serial})")
    if out["T_ee_cam"] is None:
        print(f"[robot_server] WARNING: no hand-eye for the {wrist_camera} wrist camera ({serial}_left) in the "
              f"calibration: wrist pointing is unavailable until real2sim/calibrate.py --wrist --wrist-camera {wrist_camera}")
    return out


def attach_recorder(guarded: GuardedRobot, root: str, hz: float = 30.0, source: str = "harness") -> rec_mod.EpisodeRecorder:
    """Give the server an episode recorder (``--record``): camera frames come from the simulator's renders or the
    station cameras (serialised with the frames op), sized like the served images."""
    sizes = dict(guarded.image_sizes)
    if guarded.sim:
        frames = rec_mod.frames_from_sim(guarded.robot, names=guarded.sim_camera_names, sizes=sizes)
    elif guarded.cameras is not None:
        inv = {v: k for k, v in guarded.real_camera_map.items()}        # adapter name -> server name
        frames = rec_mod.frames_from_cameras(guarded.cameras, camera_map=inv, lock=guarded._cam_lock)
    else:
        frames = None
    guarded.recorder = rec_mod.EpisodeRecorder(root, robot=guarded.robot, frame_source=frames, hz=hz, camera_sizes=sizes,
                                               source=source, backend=guarded.backend,
                                               extra_meta={"server": {"hz": guarded.hz, "max_step_m": guarded.max_step_m,
                                                                      "max_joint_step_rad": guarded.max_joint_step_rad}})
    return guarded.recorder


def make_backend(args) -> GuardedRobot:
    plane = load_plane(args.table_plane)
    box = Box((args.x_min, args.x_max), (args.y_min, args.y_max), (args.z_floor, args.z_max), plane=plane,
              floor_margin=args.floor_margin)
    if plane is not None:
        print(f"[robot_server] table plane from {plane.source}: touch z = {plane.c:.4f} + {plane.a:.4f} x + {plane.b:.4f} y "
              f"(tilt {math.degrees(math.atan(plane.a)):.2f} deg about y); floor = plane + {args.floor_margin:g} m")
    common = dict(hz=args.hz, box=box, max_step_m=args.max_step_m, max_step_rad=math.radians(args.max_step_deg),
                  max_joint_step_rad=args.max_joint_step_rad, home_dyn=args.home_dyn,
                  image_sizes={"shoulder": _parse_wh(args.shoulder_size), "wrist": _parse_wh(args.wrist_size)})
    if args.backend in ("real", "fake"):
        common["calibration"] = load_calibration(args.calibration, wrist_camera=args.wrist_camera)
    if args.backend == "sim":
        if sys.platform.startswith("linux"):
            os.environ.setdefault("MUJOCO_GL", "egl")      # headless Linux; macOS uses its default GL
        from sim.sim_robot import SimRobot
        robot = SimRobot(scene_path=args.scene, verbose=False, servo_dt=1.0 / args.hz, realtime=args.sim_realtime,
                         extra_assets=list(args.asset or BENCH_ASSETS))
        robot.configure_servo("impedance", **SERVO_PARAMS)
        robot.connect(relative_dynamics_factor=1.0)   # starts the physics thread in realtime mode
        return GuardedRobot(robot, "sim", realtime=args.sim_realtime, **common)
    if args.backend == "fake":
        from cameras import Cameras
        robot = FakeRobot(verbose=False).connect(ROBOT_IP, relative_dynamics_factor=args.dyn)
        return GuardedRobot(robot, "fake", cameras=Cameras(dry_run=True), **common)
    if args.backend == "real":
        if not args.robot_run:
            raise SystemExit("--backend real needs --robot-run (connects to the arm and MOVES it on home). "
                             "Run only at the station with the E-stop in hand.")
        print(f"*** REAL ROBOT at {args.ip}: brakes released, FCI active, hand on the E-stop. ***")
        from cameras import Cameras
        robot = FrankaArm()
        robot.connect(args.ip, relative_dynamics_factor=args.dyn, collision_torque_nm=args.collision_nm,
                      collision_force_n=args.collision_n)
        robot.configure_servo("impedance", **SERVO_PARAMS)
        robot.joint_servo_stiffness = robot.joint_servo_stiffness * float(args.joint_servo_stiffness_scale)
        cams = None if args.no_cameras else Cameras(zed_uvc=args.zed_uvc, wrist=args.wrist_camera,
                                                     zed_serial=args.zed_serial, wrist_serial=args.wrist_serial)
        if args.wrist_camera == "zedmini":
            common["real_camera_map"] = {"shoulder": "zed_left", "wrist": "zed_mini"}
            if args.wrist_size == "640x480":          # the Mini's left eye is 16:9 like the 2i's
                common["image_sizes"]["wrist"] = (640, 360)
            print("[robot_server] wrist camera: ZED Mini (served 16:9); the pointing tool projects through the Mini's "
                  "own hand-eye (see the calibration line above)")
        if cams is not None:
            want = common.get("real_camera_map") or {"shoulder": "zed_left", "wrist": "realsense"}
            missing = [f"{name} ({dev})" for name, dev in want.items() if dev not in cams.cams]
            if missing:
                raise SystemExit(f"[robot_server] camera(s) not opened: {', '.join(missing)}. A policy trial or a recording "
                                 "needs both; replug the camera (ZED: check with pyzed's get_device_list) or pass --no-cameras "
                                 "for a run without images.")
        return GuardedRobot(robot, "real", cameras=cams, **common)
    raise SystemExit(f"unknown backend {args.backend!r}")


# --------------------------------------------------------------------------------------
# transport
# --------------------------------------------------------------------------------------
class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        guarded: GuardedRobot = self.server.guarded   # type: ignore[attr-defined]
        for raw in self.rfile:
            raw = raw.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw.decode("utf-8"))
                rid = req.get("id")
                op = req["op"]
                args = {k: v for k, v in req.items() if k not in ("id", "op")}
                result = guarded.dispatch(op, args)
                reply = {"id": rid, "ok": True, "result": result}
            except Exception as exc:  # noqa: BLE001  (every error goes back to the client as text)
                reply = {"id": req.get("id") if isinstance(req, dict) else None, "ok": False,
                         "error": f"{type(exc).__name__}: {exc}"}
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
            self.wfile.write((json.dumps(reply) + "\n").encode("utf-8"))
            self.wfile.flush()
            if isinstance(req, dict) and req.get("op") == "close":
                self.server.shutdown_requested = True   # type: ignore[attr-defined]
                return


class RobotServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr, guarded: GuardedRobot) -> None:
        super().__init__(addr, _Handler)
        self.guarded = guarded
        self.shutdown_requested = False


def serve(guarded: GuardedRobot, host: str, port: int) -> None:
    srv = RobotServer((host, port), guarded)
    actual = srv.server_address[1]
    print(f"[robot_server] {guarded.backend} backend ready on {host}:{actual} "
          f"(hz {guarded.hz:g}, {'realtime' if guarded.realtime else 'stepped'}, box {guarded.box.lo.tolist()} .. "
          f"{guarded.box.hi.tolist()}, cameras {list(guarded.camera_names())})", flush=True)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
    t.start()
    try:
        while t.is_alive() and not srv.shutdown_requested:
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n[robot_server] Ctrl-C: stopping the robot")
    finally:
        srv.shutdown()
        if guarded.takeover is not None:
            try:
                guarded.takeover.stop()
            except Exception as exc:  # noqa: BLE001
                print(f"[robot_server] takeover stop at exit failed: {exc}")
        try:
            guarded.robot.stop()
        except Exception as exc:  # noqa: BLE001
            print(f"[robot_server] stop() at exit failed: {exc}")
        print("[robot_server] closed")


def _parse_wh(spec: str) -> tuple:
    w, h = spec.lower().split("x")
    return int(w), int(h)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "fake", "real"], default="sim")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="0 = pick a free port (printed on the ready line)")
    ap.add_argument("--hz", type=float, default=15.0, help="command rate (paced on the real arm; sim time per command)")
    ap.add_argument("--scene", default=BENCH_SCENE, help="--backend sim: scene XML")
    ap.add_argument("--asset", action="append", default=None, help="--backend sim: MJCF asset to attach (repeatable; "
                    "default: the red cube and the target marker)")
    ap.add_argument("--sim-realtime", action=argparse.BooleanOptionalAction, default=True,
                    help="--backend sim: run the physics in a real-time thread like the arm (default); "
                         "--no-sim-realtime advances sim time only inside commands (deterministic tests)")
    ap.add_argument("--ip", default=ROBOT_IP)
    ap.add_argument("--robot-run", action="store_true", help="--backend real: REQUIRED to connect to the arm")
    ap.add_argument("--dyn", type=float, default=0.1, help="global relative dynamics factor (real/fake)")
    ap.add_argument("--home-dyn", type=float, default=2.0, help="per-motion factor of the homing move (x --dyn)")
    ap.add_argument("--collision-nm", type=float, default=DEFAULT_COLLISION_TORQUE_NM)
    ap.add_argument("--collision-n", type=float, default=DEFAULT_COLLISION_FORCE_N)
    ap.add_argument("--no-cameras", action="store_true", help="--backend real: do not open the cameras")
    ap.add_argument("--zed-uvc", action="store_true", help="--backend real: open the ZED over plain UVC (raw image, no depth) instead of the SDK")
    ap.add_argument("--wrist-camera", choices=("realsense", "zedmini"), default="realsense",
                    help="--backend real: the wrist camera served as 'wrist': the D405 (LLM runs, calibrated for the "
                         "pointing tool) or the ZED Mini through the SDK (DROID's wrist camera, for the VLA runs; the "
                         "wrist extrinsics in the calibration file are the D405's until recalibrated)")
    ap.add_argument("--zed-serial", type=int, default=None, help="serial of the exterior ZED (default: the non-Mini ZED the SDK lists)")
    ap.add_argument("--wrist-serial", type=int, default=None, help="serial of the wrist ZED Mini (default: the ZED_M the SDK lists)")
    ap.add_argument("--x-min", type=float, default=0.20); ap.add_argument("--x-max", type=float, default=0.75)
    ap.add_argument("--y-min", type=float, default=-0.45); ap.add_argument("--y-max", type=float, default=0.45)
    ap.add_argument("--z-floor", type=float, default=Z_FLOOR_DEFAULT,
                    help="absolute lowest commandable EE z [m]; with a table plane the floor is plane + --floor-margin, never lower than this")
    ap.add_argument("--floor-margin", type=float, default=FLOOR_MARGIN_M,
                    help="floor height above the fingertip-touch reading of the table plane [m]")
    ap.add_argument("--table-plane", default=None, metavar="JSON",
                    help="table plane from scripts/touch_points.py output (default: real2sim/station_points.json if present; '' = flat)")
    ap.add_argument("--calibration", default=None, metavar="JSON",
                    help="camera extrinsics for the locate op on real/fake (default real2sim/calibration.json)")
    ap.add_argument("--z-max", type=float, default=0.70)
    ap.add_argument("--max-step-m", type=float, default=0.05, help="per-command Cartesian step cap")
    ap.add_argument("--max-step-deg", type=float, default=15.0)
    ap.add_argument("--max-joint-step-rad", type=float, default=0.2)
    ap.add_argument("--joint-servo-stiffness-scale", type=float, default=1.0,
                    help="real: multiplies robot.py JOINT_SERVO_STIFFNESS for the joint impedance tracker that "
                         "follows streamed (VLA) joint targets")
    ap.add_argument("--record", default=None, metavar="DIR", nargs="?", const=rec_mod.DEFAULT_ROOT,
                    help="enable episode recording (recorder.py) under DIR (default data/episodes); clients start / end "
                         "episodes with the record_start / record_stop ops (the harness: -E record=<label>)")
    ap.add_argument("--record-hz", type=float, default=30.0, help="--record: sampling rate")
    ap.add_argument("--takeover", choices=("quest", "fake", "script"), default=None,
                    help="read the Quest right controller in this process: grip held = the human drives (client commands "
                         "refused), released = the policy resumes; with --record the steps are labelled policy / human. "
                         "'fake' = teleop.FakeController (plumbing check); 'script' = the sim's scripted expert "
                         "(scripts/sim_expert.py) corrects the policy's hover / stall / tilt, frames labelled expert")
    ap.add_argument("--takeover-dof", type=int, choices=(4, 6), default=4, help="--takeover: teleop DOF (teleop.py --dof)")
    ap.add_argument("--quest-ip", default=None, help="--takeover quest: headset IP for adb over wifi (default USB)")
    ap.add_argument("--axis-map", default=None, help="--takeover: headset -> workspace axis map (teleop.py --axis-map)")
    ap.add_argument("--headset-yaw", type=float, default=0.0, metavar="DEG",
                    help="--takeover: teleop.py --headset-yaw (the alignment check measures and applies it anyway)")
    ap.add_argument("--takeover-checks", action=argparse.BooleanOptionalAction, default=None,
                    help="--takeover: teleop's tracking + alignment checks before serving (default: on with quest, off with fake)")
    ap.add_argument("--shoulder-size", default="640x360", help="WxH served for the shoulder camera (ZED left eye, 16:9)")
    ap.add_argument("--wrist-size", default="640x480", help="WxH served for the wrist camera (D405 colour, 4:3)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    guarded = make_backend(args)
    if args.record is not None:
        rec = attach_recorder(guarded, args.record, hz=args.record_hz)
        print(f"[robot_server] episode recording enabled -> {rec.root} at {args.record_hz:g} Hz, cameras "
              f"{', '.join(f'{k} {v[0]}x{v[1]}' for k, v in rec.camera_sizes.items()) if rec.frame_source else 'none'} "
              f"(ops record_start / record_stop / record_status)")
    if args.takeover:
        attach_takeover(guarded, args.takeover, quest_ip=args.quest_ip, dof=args.takeover_dof, axis_map=args.axis_map,
                        headset_yaw_deg=args.headset_yaw, checks=args.takeover_checks)
    serve(guarded, args.host, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
