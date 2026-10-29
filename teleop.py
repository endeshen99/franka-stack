"""Meta Quest controller teleop for the Franka FR3 via FrankaArm/FakeRobot (robot.py).

Input is the right Touch controller read through ``oculus_reader`` (DROID's dependency,
``third_party/oculus_reader``): a 4x4 controller pose in the headset tracking frame plus
buttons.  OpenXR/Quest frame convention: x right, y up, z backward (so forward is -z).

Controls (right controller)
---------------------------
* Side grip (RG)      clutch. Motion is applied only while held. On press the controller
                      pose and the robot EE pose are latched as references.
* Index trigger (RTr) gripper: pressed -> grasp (0 m, 20 N), released -> open to 0.08 m.
* Joystick click (RJ) re-zero the headset->base yaw so the controller's current pointing
                      direction becomes robot +x ("forward").
* A or B              stop: robot.stop() and leave the loop.

Mapping
-------
Controller delta (headset frame) -> rotated into the robot base frame by R_hb -> scaled
(``--pos-scale``, ``--rot-scale``) -> applied to the latched EE pose with
``ee_delta_to_pose``.  R_hb = R_fixed(axis map) @ R_yaw(re-zero).  The target is
exponentially smoothed (``--alpha``) and the per-step change is clamped
(``--max-step-m``, ``--max-step-deg``).  ``robot.servo()`` is called at ``--servo-hz``.

Axis map syntax (``--axis-map``): ``x:-z,y:-x,z:y`` means base x = -headset z, base y =
-headset x, base z = +headset y (the default: operator behind the robot facing +x).  The
legacy signed-index form ``-3,-1,2`` is accepted too.  The last good map and yaw re-zero are
persisted to ``~/franka-stack/teleop_calib.json`` and loaded by default: a normal run saves
the yaw on every joystick click (and prints it), ``--check`` saves only the axis map and keeps
the file's yaw, ``--reset-yaw`` writes yaw=0 and exits.

``--check`` runs a guided calibration/verification: it walks the operator through grip,
forward/left/up moves, release, re-grip, trigger, joystick click and A/B, prints PASS/FAIL
per step with measured values, and suggests an axis map that would make all axis steps pass.
Each axis step starts with a 2 s countdown and then re-latches the reference to the
controller's current pose, so displacement is measured from wherever the hand is.

``--log PATH`` (default ``logs/teleop_YYYYmmdd_HHMMSS.csv``) writes one CSV row per servo
tick in both modes: timestamp, raw controller pos/quat, buttons, clutch, mapped delta,
target pose, actual EE pose, gripper width and (in check mode) the current step id.

Nothing talks to 172.16.0.2 or to adb unless the matching flag is passed:
``--robot-run`` connects to the arm, ``--fake-controller`` avoids OculusReader entirely.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from robot import (DEFAULT_COLLISION_FORCE_N, DEFAULT_COLLISION_TORQUE_NM, DEFAULT_K_ROT, DEFAULT_K_TRANS, DEFAULT_TAU_FRAC,
                   POSE_SERVO_MAX_EFFECTIVE_DYN, ROBOT_IP,
                   SERVO_MODES, FakeRobot, FrankaArm, ee_delta_to_pose, matrix_to_quat, rotvec_to_matrix)

RIGHT = "r"
DEFAULT_AXIS_MAP = "x:-z,y:-x,z:y"
DEFAULT_CALIB_FILE = os.path.expanduser("~/franka-stack/teleop_calib.json")
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOG_DIR = os.path.join(PROJECT_DIR, "logs")
AXIS_NAMES = "xyz"


# --------------------------------------------------------------------------------------
# Rotation helpers
# --------------------------------------------------------------------------------------
def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> rotation vector (axis * angle)."""
    R = np.asarray(R, dtype=float)
    cos = (np.trace(R) - 1.0) / 2.0
    angle = math.acos(max(-1.0, min(1.0, cos)))
    if angle < 1e-9:
        return np.zeros(3)
    if math.pi - angle < 1e-6:  # near 180 deg: axis from the symmetric part
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.maximum(np.diag(A), 0.0))
        if A[0, 1] < 0:
            axis[1] = -axis[1]
        if A[0, 2] < 0:
            axis[2] = -axis[2]
        return axis / np.linalg.norm(axis) * angle
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(angle))
    return axis * angle


def axis_map_to_matrix(spec: str) -> np.ndarray:
    """Parse an axis map into R_hb (v_base = R_hb @ v_headset).

    Accepts ``"x:-z,y:-x,z:y"`` (base axis : signed headset axis) or the legacy
    signed-index form ``"-3,-1,2"`` (per base x,y,z: headset axis 1=x 2=y 3=z with sign).
    """
    spec = spec.replace(" ", "")
    parts = spec.split(",")
    if len(parts) != 3:
        raise ValueError(f"axis map needs 3 entries, got {spec!r}")
    R = np.zeros((3, 3))
    cols = []
    for i, p in enumerate(parts):
        if ":" in p:
            base, h = p.split(":")
            if base not in AXIS_NAMES:
                raise ValueError(f"bad base axis {base!r} in {spec!r}")
            row = AXIS_NAMES.index(base)
            sign = -1.0 if h.startswith("-") else 1.0
            h = h.lstrip("+-")
            if h not in AXIS_NAMES:
                raise ValueError(f"bad headset axis {h!r} in {spec!r}")
            col = AXIS_NAMES.index(h)
        else:
            v = int(p)
            row, col, sign = i, abs(v) - 1, math.copysign(1.0, v)
        if not 0 <= col <= 2 or R[row].any():
            raise ValueError(f"axis map must be a signed permutation, got {spec!r}")
        R[row, col] = sign
        cols.append(col)
    if sorted(cols) != [0, 1, 2]:
        raise ValueError(f"axis map must use each headset axis once, got {spec!r}")
    return R


def matrix_to_axis_map(R: np.ndarray) -> str:
    """Inverse of axis_map_to_matrix for signed permutation matrices -> "x:-z,y:-x,z:y"."""
    out = []
    for row in range(3):
        col = int(np.argmax(np.abs(R[row])))
        if not np.isclose(abs(R[row, col]), 1.0) or np.count_nonzero(np.abs(R[row]) > 1e-9) != 1:
            raise ValueError("matrix is not a signed permutation")
        out.append(f"{AXIS_NAMES[row]}:{'-' if R[row, col] < 0 else ''}{AXIS_NAMES[col]}")
    return ",".join(out)


def yaw_about_y(angle: float) -> np.ndarray:
    """Rotation about the headset's vertical (+y) axis."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def yaw_from_matrix(R_yaw: np.ndarray) -> float:
    return math.atan2(R_yaw[0, 2], R_yaw[0, 0])


# --------------------------------------------------------------------------------------
# Calibration file
# --------------------------------------------------------------------------------------
def load_calib(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            d = json.load(f)
        axis_map_to_matrix(d["axis_map"])  # validate
        d.setdefault("yaw_rad", 0.0)
        return d
    except FileNotFoundError:
        return None
    except Exception as exc:
        print(f"[teleop] ignoring unreadable calib file {path}: {exc}")
        return None


def save_calib(path: str, axis_map: str, yaw_rad: float, note: str = "", verbose: bool = True) -> None:
    d = {"axis_map": axis_map, "yaw_rad": float(yaw_rad), "yaw_deg": round(math.degrees(yaw_rad), 2),
         "saved_at": datetime.now().isoformat(timespec="seconds"), "note": note}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(d, f, indent=2)
    if verbose:
        print(f"[teleop] saved calibration -> {path}: axis_map={axis_map} yaw={d['yaw_deg']} deg")


# --------------------------------------------------------------------------------------
# Controller sources
# --------------------------------------------------------------------------------------
class QuestController:
    """Thin adapter over oculus_reader.OculusReader (right controller)."""

    def __init__(self, ip_address: Optional[str] = None) -> None:
        # NOTE: OculusReader() talks to adb immediately and installs the APK if missing.
        from oculus_reader.reader import OculusReader

        self.reader = OculusReader(ip_address=ip_address)

    def get(self) -> Tuple[Optional[np.ndarray], Dict]:
        poses, buttons = self.reader.get_transformations_and_buttons()
        pose = poses.get(RIGHT) if poses else None
        return (np.asarray(pose, dtype=float) if pose is not None else None), (buttons or {})

    def close(self) -> None:
        try:
            self.reader.stop()
        except Exception:
            pass


def _buttons(grip=False, trig=False, rj=False, a=False, b=False) -> Dict:
    return {"A": a, "B": b, "RThU": False, "RJ": rj, "RG": grip, "RTr": trig,
            "rightJS": (0.0, 0.0), "rightGrip": (1.0 if grip else 0.0,), "rightTrig": (1.0 if trig else 0.0,)}


class FakeController:
    """Synthesizes a slow circular right-controller motion in the headset frame.

    Timeline: grip (clutch) held from t=1 s; the controller sweeps a circle of
    ``radius`` m in the horizontal (x, -z) plane with period ``period`` s while slowly
    yawing; the trigger toggles every ``trigger_period`` s; a joystick click fires once
    at ``rezero_at`` s; B is pressed at ``duration`` s to end the loop.
    """

    def __init__(self, radius: float = 0.08, period: float = 8.0, trigger_period: float = 2.5,
                 rezero_at: Optional[float] = 3.0, duration: Optional[float] = None) -> None:
        self.t0 = time.time()
        self.radius, self.period, self.trigger_period = radius, period, trigger_period
        self.rezero_at, self.duration = rezero_at, duration
        self._rezero_done = False

    def get(self) -> Tuple[np.ndarray, Dict]:
        t = time.time() - self.t0
        w = 2 * math.pi / self.period
        pose = np.eye(4)
        pose[:3, 3] = [0.1 + self.radius * math.cos(w * t), 1.2 + 0.02 * math.sin(2 * w * t),
                       -0.4 - self.radius * math.sin(w * t)]
        pose[:3, :3] = yaw_about_y(0.25 * math.sin(w * t))
        grip = t > 1.0
        trig = grip and (int(t / self.trigger_period) % 2 == 1)
        rj = False
        if self.rezero_at is not None and not self._rezero_done and t >= self.rezero_at:
            rj, self._rezero_done = True, True
        b = self.duration is not None and t >= self.duration
        return pose, _buttons(grip=grip, trig=trig, rj=rj, b=b)

    def close(self) -> None:
        pass


class ScriptedCheckController:
    """Fake operator for ``--check --fake-controller``: performs whatever the current step asks.

    The check driver calls ``set_phase(name)``; the controller then plays the matching
    hand motion in the *headset* frame (forward = -z, left = -x, up = +y), so a wrong
    axis map produces exactly the failures a real operator would see.  Every phase starts
    from wherever the hand currently is (no return to a home point), like a real operator
    reacting to the "GO" prompt.
    """

    HAND = 0.10  # m, requested hand travel per axis step

    def __init__(self, reaction_s: float = 0.4, jitter_m: float = 2e-4) -> None:
        self.phase, self.t_phase = "idle", time.time()
        self.reaction = reaction_s
        self.home = np.array([0.1, 1.2, -0.4])
        self.pos = self.home.copy()      # current (un-jittered) hand position
        self.anchor = self.home.copy()   # hand position when the current phase started
        self.grip = False
        self.trig = False
        # real tracking jitters at the sub-mm level; without it the stale-pose watchdog
        # (controller_timeout_s) would drop the clutch while the fake hand is still
        self.jitter = jitter_m
        self.rng = np.random.default_rng(0)

    def set_phase(self, name: str) -> None:
        self.phase, self.t_phase = name, time.time()
        self.anchor = self.pos.copy()

    @staticmethod
    def _ramp(t: float, t0: float, dur: float) -> float:
        return float(min(max((t - t0) / dur, 0.0), 1.0))

    def get(self) -> Tuple[np.ndarray, Dict]:
        t = time.time() - self.t_phase
        p = self.phase
        pos = self.anchor.copy()
        rj = a = b = False
        if p == "grip":
            self.grip = t > self.reaction
        elif p in ("forward", "left", "up"):
            axis = {"forward": np.array([0, 0, -1.0]), "left": np.array([-1.0, 0, 0]), "up": np.array([0, 1.0, 0])}[p]
            pos += axis * self.HAND * self._ramp(t, self.reaction, 1.5)
            self.grip = True
        elif p == "release":
            self.grip = t < self.reaction
            # wave the hand around while released (ramped in so the motion stays continuous)
            wave = np.array([0.05 * math.sin(3 * t), 0.0, 0.05 * math.cos(3 * t) - 0.05])
            pos += wave * self._ramp(t, self.reaction + 0.5, 0.5)
        elif p == "regrip":
            self.grip = t > self.reaction
        elif p == "trigger_press":
            self.trig = t > self.reaction
        elif p == "trigger_release":
            self.trig = t < self.reaction
        elif p == "rezero":
            rj = self.reaction < t < self.reaction + 0.25
        elif p == "exit":
            b = t > self.reaction
        self.pos = pos
        pose = np.eye(4)
        pose[:3, 3] = pos + self.rng.normal(scale=self.jitter, size=3)
        return pose, _buttons(grip=self.grip, trig=self.trig, rj=rj, a=a, b=b)

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------------------
# CSV logger (one row per servo tick)
# --------------------------------------------------------------------------------------
class TeleopLogger:
    """CSV log written from the servo loop in both normal and check mode.

    Poses are position + quaternion (xyzw). ``d_*``/``drot_*`` is the mapped delta in the
    base frame (raw target minus the latched EE pose; rotation as a rotation vector).
    Empty cells mean "not available" (no controller pose yet, clutch never engaged...).
    """

    COLUMNS = [
        "t", "t_rel", "step", "input_count", "servo_count", "clutch",
        "ctrl_px", "ctrl_py", "ctrl_pz", "ctrl_qx", "ctrl_qy", "ctrl_qz", "ctrl_qw",
        "btn_A", "btn_B", "btn_RJ", "btn_RG", "btn_RTr", "trig", "grip_analog", "js_x", "js_y",
        "gripper_cmd_closed",
        "d_x", "d_y", "d_z", "drot_x", "drot_y", "drot_z",
        "tgt_x", "tgt_y", "tgt_z", "tgt_qx", "tgt_qy", "tgt_qz", "tgt_qw",
        "ee_x", "ee_y", "ee_z", "ee_qx", "ee_qy", "ee_qz", "ee_qw",
        "gripper_width", "rezero_count", "latch_count", "has_errors", "errors",
    ]

    def __init__(self, path: str) -> None:
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._f = open(self.path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(self.COLUMNS)
        self.rows = 0
        self._lock = threading.Lock()

    @staticmethod
    def _fmt(v) -> str:
        if v is None:
            return ""
        if isinstance(v, (bool, np.bool_)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return "" if math.isnan(v) else f"{v:.6f}"
        return str(v)

    def write(self, row: List) -> None:
        with self._lock:
            if self._f.closed:
                return
            self._w.writerow([self._fmt(v) for v in row])
            self.rows += 1
            if self.rows % 30 == 0:
                self._f.flush()

    def close(self) -> None:
        with self._lock:
            if not self._f.closed:
                self._f.close()


def default_log_path() -> str:
    return os.path.join(DEFAULT_LOG_DIR, datetime.now().strftime("teleop_%Y%m%d_%H%M%S.csv"))


# --------------------------------------------------------------------------------------
# Teleop core
# --------------------------------------------------------------------------------------
@dataclass
class TeleopConfig:
    pos_scale: float = 0.5
    rot_scale: float = 1.0
    alpha: float = 0.3                 # smoothing weight on the newest raw target (1 = none)
    max_step_m: float = 0.02           # per servo tick
    max_step_deg: float = 5.0          # per servo tick
    axis_map: str = DEFAULT_AXIS_MAP   # headset -> base
    yaw_rad: float = 0.0               # initial re-zero yaw (from calib file)
    input_hz: float = 60.0
    servo_hz: float = 30.0
    gripper_force: float = 20.0
    gripper_open_width: float = 0.08
    gripper_debounce_s: float = 0.3    # applies to REPEAT toggles only; the first edge fires immediately
    trigger_on: float = 0.3            # hysteresis on the analog trigger (if provided)
    trigger_off: float = 0.2
    controller_timeout_s: float = 0.5  # stale pose => clutch released


@dataclass
class TeleopState:
    clutch: bool = False
    ref_ctrl_pos: Optional[np.ndarray] = None
    ref_ctrl_rot: Optional[np.ndarray] = None
    ref_ee: Optional[np.ndarray] = None
    raw_target: Optional[np.ndarray] = None       # unsmoothed (4x4)
    target: Optional[np.ndarray] = None           # smoothed + clamped, last commanded (4x4)
    R_yaw: np.ndarray = field(default_factory=lambda: np.eye(3))
    gripper_closed: bool = False
    gripper_last_cmd_t: float = 0.0
    gripper_cmd_count: int = 0
    trigger_pressed: bool = False
    stop_requested: bool = False
    grip_blocked: bool = False                    # after a servo error: ignore RG until it is released
    last_pose_change_t: float = 0.0
    last_pose: Optional[np.ndarray] = None
    last_buttons: Dict = field(default_factory=dict)
    input_count: int = 0
    servo_count: int = 0
    rezero_count: int = 0
    latch_count: int = 0
    last_latch_jump_m: float = 0.0                # |target before latch - actual EE| at last latch


class Teleop:
    def __init__(self, robot, controller, cfg: TeleopConfig, verbose: bool = True,
                 logger: Optional[TeleopLogger] = None,
                 on_rezero: Optional[Callable[[float], None]] = None) -> None:
        self.robot, self.ctrl, self.cfg = robot, controller, cfg
        self.logger = logger
        self.on_rezero = on_rezero       # called with the new yaw (rad) after every joystick click
        self._had_errors = False         # for the once-per-transition ROBOT ERROR print
        self.servo_error_count = 0
        self.step_id = ""              # set by CheckMode; written to the log
        self.t_start = time.time()
        self.R_fixed = axis_map_to_matrix(cfg.axis_map)
        self.s = TeleopState()
        self.s.R_yaw = yaw_about_y(cfg.yaw_rad)
        self._lock = threading.Lock()
        self._running = False
        self._threads: List[threading.Thread] = []
        self._rj_was_down = False
        self.verbose = verbose

    # ---- frame handling -----------------------------------------------------------------
    @property
    def R_hb(self) -> np.ndarray:
        return self.R_fixed @ self.s.R_yaw

    def _rezero_forward(self, ctrl_rot: np.ndarray) -> None:
        """Make the controller's current pointing direction (-z of the controller) 'forward'."""
        fwd = ctrl_rot @ np.array([0.0, 0.0, -1.0])
        fwd[1] = 0.0  # project to horizontal plane (headset y is up)
        if np.linalg.norm(fwd) < 1e-3:
            return  # pointing straight up/down: ignore
        fwd /= np.linalg.norm(fwd)
        psi = math.atan2(fwd[0], -fwd[2])
        self.s.R_yaw = yaw_about_y(psi)  # R_yaw @ fwd == (0, 0, -1)
        self.s.rezero_count += 1
        if self.on_rezero is not None:
            try:
                self.on_rezero(psi)
            except Exception as exc:  # a failed save must not kill teleop
                print(f"[teleop] on_rezero callback failed: {exc}")

    def _latch(self, ctrl_pos: np.ndarray, ctrl_rot: np.ndarray) -> None:
        self.s.ref_ctrl_pos = ctrl_pos.copy()
        self.s.ref_ctrl_rot = ctrl_rot.copy()
        # latch the current *actual* EE pose so the clutch never jumps
        actual = np.asarray(self.robot.get_state()["ee_pose"], dtype=float).copy()
        if self.s.target is not None:
            self.s.last_latch_jump_m = float(np.linalg.norm(self.s.target[:3, 3] - actual[:3, 3]))
        self.s.ref_ee = actual
        # restart smoothing from where the arm actually is (the per-step clamp bounds any jump)
        self.s.target = actual.copy()
        self.s.raw_target = actual.copy()
        self.s.latch_count += 1

    def _compute_raw_target(self, ctrl_pos: np.ndarray, ctrl_rot: np.ndarray) -> np.ndarray:
        R_hb = self.R_hb
        dpos_b = R_hb @ (ctrl_pos - self.s.ref_ctrl_pos) * self.cfg.pos_scale
        R_rel_h = ctrl_rot @ self.s.ref_ctrl_rot.T            # controller rotation since latch (headset frame)
        R_rel_b = R_hb @ R_rel_h @ R_hb.T                      # same rotation expressed in base frame
        drot_b = matrix_to_rotvec(R_rel_b) * self.cfg.rot_scale
        return ee_delta_to_pose(self.s.ref_ee, dpos_b, drot_b)

    # ---- input thread (~60 Hz) ------------------------------------------------------------
    def _input_step(self, now: float) -> None:
        pose, buttons = self.ctrl.get()
        s = self.s
        if pose is None or not buttons:
            if s.clutch and now - s.last_pose_change_t > self.cfg.controller_timeout_s:
                s.clutch = False
            return
        s.input_count += 1
        s.last_buttons = buttons
        if s.last_pose is None or not np.array_equal(pose, s.last_pose):
            s.last_pose, s.last_pose_change_t = pose.copy(), now
        stale = now - s.last_pose_change_t > self.cfg.controller_timeout_s

        if buttons.get("A") or buttons.get("B"):
            s.stop_requested, s.clutch = True, False  # clutch off: no further servo targets before robot.stop()
            return

        ctrl_pos, ctrl_rot = pose[:3, 3], pose[:3, :3]

        if buttons.get("RJ"):
            if not self._rj_was_down:
                self._rezero_forward(ctrl_rot)
                if s.clutch:
                    self._latch(ctrl_pos, ctrl_rot)  # avoid a jump after the frame change
            self._rj_was_down = True
        else:
            self._rj_was_down = False

        rg = bool(buttons.get("RG", False))
        if s.grip_blocked:
            if not rg:
                s.grip_blocked = False          # released: the next press may latch again
                print("[teleop] grip released; next press re-latches")
            rg = False                          # a held grip after a servo error never re-latches
        grip = rg and not stale
        if grip and not s.clutch:
            self._latch(ctrl_pos, ctrl_rot)
            s.clutch = True
        elif not grip and s.clutch:
            s.clutch = False
        if s.clutch:
            s.raw_target = self._compute_raw_target(ctrl_pos, ctrl_rot)

        # gripper via trigger: hysteresis on the analog value; the first edge fires immediately,
        # only a repeat toggle within gripper_debounce_s of the previous command is deferred
        trig_val = buttons.get("rightTrig")
        if trig_val:
            v = float(trig_val[0])
            pressed = v > self.cfg.trigger_on if not s.trigger_pressed else v > self.cfg.trigger_off
        else:
            pressed = bool(buttons.get("RTr", False))
        s.trigger_pressed = pressed
        want_change = pressed != s.gripper_closed
        debounced = s.gripper_cmd_count > 0 and now - s.gripper_last_cmd_t < self.cfg.gripper_debounce_s
        if want_change and not debounced:
            s.gripper_closed = pressed
            s.gripper_cmd_count += 1
            s.gripper_last_cmd_t = now
            try:
                if pressed:
                    self.robot.gripper_grasp(0.0, force=self.cfg.gripper_force)
                else:
                    self.robot.gripper_move(self.cfg.gripper_open_width)
            except Exception as exc:  # gripper errors must not kill teleop
                print(f"[teleop] gripper command failed: {exc}")

    def _input_loop(self) -> None:
        dt = 1.0 / self.cfg.input_hz
        next_t = time.perf_counter()
        while self._running:
            now = time.time()
            with self._lock:
                try:
                    self._input_step(now)
                except Exception as exc:
                    print(f"[teleop] input error: {exc}")
            next_t += dt
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()

    # ---- servo loop (30 Hz) ---------------------------------------------------------------
    def _servo_step(self) -> Optional[np.ndarray]:
        s, cfg = self.s, self.cfg
        with self._lock:
            if not s.clutch or s.raw_target is None or s.target is None:
                return None
            raw, prev = s.raw_target.copy(), s.target.copy()
        # exponential smoothing toward the raw target
        a = cfg.alpha
        pos = (1 - a) * prev[:3, 3] + a * raw[:3, 3]
        rv = matrix_to_rotvec(raw[:3, :3] @ prev[:3, :3].T) * a
        R = rotvec_to_matrix(rv) @ prev[:3, :3]
        # per-step clamps (safety)
        dp = pos - prev[:3, 3]
        n = np.linalg.norm(dp)
        if n > cfg.max_step_m:
            dp *= cfg.max_step_m / n
        rv_step = matrix_to_rotvec(R @ prev[:3, :3].T)
        ang = np.linalg.norm(rv_step)
        max_ang = math.radians(cfg.max_step_deg)
        if ang > max_ang:
            rv_step *= max_ang / ang
            R = rotvec_to_matrix(rv_step) @ prev[:3, :3]
        new = np.eye(4)
        new[:3, :3] = R
        new[:3, 3] = prev[:3, 3] + dp
        with self._lock:
            s.target = new
            s.servo_count += 1
        self.robot.servo(new)
        return new

    def _servo_loop(self) -> None:
        dt = 1.0 / self.cfg.servo_hz
        next_t = time.perf_counter()
        while self._running:
            self._servo_tick()
            next_t += dt
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()

    def _servo_tick(self) -> None:
        """One servo-loop iteration: command, read state once, report errors, log."""
        try:
            self._servo_step()
        except Exception as exc:
            # a franky exception (reflex, communication error...) must be visible and must not
            # keep streaming targets: drop the clutch so the next grip re-latches from the real pose
            self.servo_error_count += 1
            with self._lock:
                was_clutched, self.s.clutch = self.s.clutch, False
                self.s.grip_blocked = True       # a still-held grip must not re-latch into the error
            print(f"[teleop] servo error: {exc}" + (" -> clutch released; release and re-press the grip to continue"
                                                     if was_clutched else ""))
        try:
            st = self.robot.get_state()
        except Exception as exc:
            print(f"[teleop] get_state failed: {exc}")
            return
        self._check_robot_errors(st)
        if self.logger is not None:
            self._log_row(time.time(), st)

    def _check_robot_errors(self, st: Dict) -> None:
        has = bool(st.get("has_errors", False))
        if has and not self._had_errors:
            print(f"[teleop] ROBOT ERROR: {st.get('errors') or '(no detail)'}  -- release the grip; "
                  f"recover in Desk or call robot.recover()")
        elif self._had_errors and not has:
            print("[teleop] robot errors cleared")
        self._had_errors = has

    def _log_row(self, now: float, st: Optional[Dict] = None) -> None:
        """Append one CSV row describing this servo tick (no-op without a logger)."""
        if self.logger is None:
            return
        if st is None:
            st = self.robot.get_state()
        with self._lock:
            s = self.s
            pose = None if s.last_pose is None else s.last_pose.copy()
            btn = dict(s.last_buttons)
            raw = None if s.raw_target is None else s.raw_target.copy()
            ref = None if s.ref_ee is None else s.ref_ee.copy()
            tgt = None if s.target is None else s.target.copy()
            clutch, closed = s.clutch, s.gripper_closed
            counts = (s.input_count, s.servo_count, s.rezero_count, s.latch_count)

        def pq(T):
            return [None] * 7 if T is None else [*T[:3, 3], *matrix_to_quat(T[:3, :3])]

        def analog(key, i=0):
            v = btn.get(key)
            try:
                return float(v[i])
            except (TypeError, IndexError, ValueError):
                return None

        if raw is not None and ref is not None:
            delta = [*(raw[:3, 3] - ref[:3, 3]), *matrix_to_rotvec(raw[:3, :3] @ ref[:3, :3].T)]
        else:
            delta = [None] * 6
        row = [f"{now:.4f}", now - self.t_start, self.step_id, counts[0], counts[1], clutch,
               *pq(pose),
               *(bool(btn.get(k, False)) for k in ("A", "B", "RJ", "RG", "RTr")),
               analog("rightTrig"), analog("rightGrip"), analog("rightJS", 0), analog("rightJS", 1),
               closed,
               *delta,
               *pq(tgt),
               *pq(np.asarray(st["ee_pose"], dtype=float)),
               st.get("gripper_width"), counts[2], counts[3],
               bool(st.get("has_errors", False)), st.get("errors", "")]
        self.logger.write(row)

    def _status(self, t_loop: float, hz_in: float, hz_servo: float) -> str:
        s = self.s
        st = self.robot.get_state()
        act = np.round(st["ee_pos"], 3).tolist()
        if s.target is not None:
            tgt = np.round(s.target[:3, 3], 3).tolist()
            trv = np.round(np.degrees(matrix_to_rotvec(s.target[:3, :3] @ st["ee_pose"][:3, :3].T)), 1).tolist()
        else:
            tgt, trv = None, None
        gw = st.get("gripper_width", float("nan"))
        return (f"t={t_loop:5.1f}s clutch={'ON ' if s.clutch else 'off'}{'(blocked)' if s.grip_blocked else ''} "
                f"target={tgt} actual={act} "
                f"rot_err_deg={trv} gripper={'CLOSE' if s.gripper_closed else 'open '} w={gw:.3f} "
                f"in={hz_in:.0f}Hz servo={hz_servo:.0f}Hz rezero={s.rezero_count}")

    # ---- lifecycle ------------------------------------------------------------------------
    def start(self) -> None:
        """Start the input (60 Hz) and servo (30 Hz) threads."""
        if self._running:
            return
        self._running = True
        self.t_start = time.time()
        self._threads = [threading.Thread(target=self._input_loop, daemon=True, name="teleop-input"),
                         threading.Thread(target=self._servo_loop, daemon=True, name="teleop-servo")]
        for th in self._threads:
            th.start()

    def shutdown(self) -> None:
        self._running = False
        for th in self._threads:
            th.join(timeout=1.0)
        self._threads = []
        try:
            self.robot.stop()
        finally:
            self.ctrl.close()
            if self.logger is not None:
                self.logger.close()
                print(f"[teleop] log written: {self.logger.path} ({self.logger.rows} rows)")

    def run(self, duration: Optional[float] = None) -> None:
        """Normal teleop: run until A/B, Ctrl-C or ``duration``; print a status line each second."""
        self.start()
        t_start = time.time()
        last_print = t_start
        in0 = servo0 = 0
        try:
            while True:
                now = time.time()
                if self.s.stop_requested:
                    print("[teleop] A/B pressed -> stopping")
                    break
                if duration is not None and now - t_start >= duration:
                    print(f"[teleop] duration {duration}s reached -> stopping")
                    break
                if now - last_print >= 1.0:
                    el = now - last_print
                    hz_in = (self.s.input_count - in0) / el
                    hz_sv = (self.s.servo_count - servo0) / el
                    in0, servo0 = self.s.input_count, self.s.servo_count
                    print(self._status(now - t_start, hz_in, hz_sv))
                    last_print = now
                time.sleep(0.02)
        except KeyboardInterrupt:
            print("[teleop] Ctrl-C -> stopping")
        finally:
            self.shutdown()


# --------------------------------------------------------------------------------------
# Guided check mode
# --------------------------------------------------------------------------------------
@dataclass
class StepResult:
    name: str
    passed: Optional[bool]       # None = timeout / not evaluated
    measured: str
    axis_obs: Optional[Tuple[int, float]] = None   # (dominant base axis idx, sign) for axis steps


def dominant_axis(d: np.ndarray) -> Tuple[int, float]:
    i = int(np.argmax(np.abs(d)))
    return i, (math.copysign(1.0, d[i]) if abs(d[i]) > 0 else 1.0)


def fmt_delta(d: np.ndarray) -> str:
    return "dx={:+.3f} dy={:+.3f} dz={:+.3f} m".format(*d)


def suggest_axis_map(current: str, observations: Dict[int, Tuple[int, float]]) -> Optional[str]:
    """Given {desired_base_axis: (observed_base_axis, sign)} from the three axis steps, return the
    axis map that would have made all three pass, or None if the observations are inconsistent."""
    if len(observations) != 3:
        return None
    obs_axes = [observations[k][0] for k in range(3)]
    if sorted(obs_axes) != [0, 1, 2]:
        return None  # two directions moved the same base axis: can't be fixed by a permutation
    P = np.zeros((3, 3))
    for desired, (observed, sign) in observations.items():
        P[desired, observed] = sign
    R_new = P @ axis_map_to_matrix(current)
    return matrix_to_axis_map(R_new)


class CheckMode:
    AXIS_THRESH = 0.03   # m of *target* motion (hand ~10 cm * pos_scale 0.5 = 5 cm)
    STEP_TIMEOUT = 30.0

    def __init__(self, tp: Teleop, timeout: float = STEP_TIMEOUT, progress_every: float = 5.0) -> None:
        self.tp, self.s, self.timeout, self.progress_every = tp, tp.s, timeout, progress_every
        self.results: List[StepResult] = []

    # -- helpers ----------------------------------------------------------------------------
    def _phase(self, name: str) -> None:
        if hasattr(self.tp.ctrl, "set_phase"):
            self.tp.ctrl.set_phase(name)

    def _wait(self, cond: Callable[[], Optional[bool]], progress: Callable[[], str] = lambda: "",
              timeout: Optional[float] = None) -> Optional[bool]:
        """Poll until cond() returns True/False (pass/fail); None keeps waiting. Returns None on timeout."""
        t0 = time.time()
        timeout = self.timeout if timeout is None else timeout
        last = t0
        while time.time() - t0 < timeout:
            if self.s.stop_requested:
                return None
            r = cond()
            if r is not None:
                return r
            if time.time() - last >= self.progress_every:
                last = time.time()
                print(f"   ... {progress()} (t={time.time() - t0:.0f}s/{timeout:.0f}s)")
            time.sleep(0.02)
        return None

    def _delta(self) -> Optional[np.ndarray]:
        with self.tp._lock:
            if self.s.raw_target is None or self.s.ref_ee is None:
                return None
            return self.s.raw_target[:3, 3] - self.s.ref_ee[:3, 3]

    def _record(self, name: str, passed: Optional[bool], measured: str, axis_obs=None) -> None:
        tag = {True: "PASS", False: "FAIL", None: "TIMEOUT"}[passed]
        print(f"   {tag}: {measured}")
        self.results.append(StepResult(name, passed, measured, axis_obs))

    def _prompt(self, n: int, name: str, text: str) -> None:
        self.tp.step_id = f"{n}_{name}"
        print(f"\n[{n}] {text}")

    # -- steps ------------------------------------------------------------------------------
    def step_grip(self, n: int, name: str, phase: str, text: str) -> None:
        self._prompt(n, name, text)
        self._phase(phase)
        n_latch0 = self.s.latch_count
        before = None if self.s.target is None else self.s.target.copy()
        r = self._wait(lambda: True if (self.s.clutch and self.s.latch_count > n_latch0) else None,
                       lambda: "waiting for RG=True")
        if r is None:
            self._record(name, None, "side grip never detected (RG stayed False)")
            return
        tgt = self.s.ref_ee[:3, 3]
        actual = self.tp.robot.get_state()["ee_pos"]
        jump = float(np.linalg.norm(tgt - actual))
        msg = f"clutch engaged, latched target pos={np.round(tgt, 4).tolist()}"
        if before is not None:
            msg += f", jump from previous target={self.s.last_latch_jump_m * 1000:.1f} mm"
        if name == "regrip":
            ok = jump < 1e-3 and self.s.last_latch_jump_m < 0.02
            self._record(name, ok, msg + f", |latched - actual EE|={jump * 1000:.2f} mm")
        else:
            self._record(name, True, msg)

    COUNTDOWN_S = 2.0

    def step_axis(self, n: int, name: str, phase: str, text: str, desired: int) -> None:
        self._prompt(n, name, text)
        if not self.s.clutch:
            r = self._wait(lambda: True if self.s.clutch else None, lambda: "waiting for RG=True (hold the side grip)")
            if r is None:
                self._record(name, None, "side grip not held (RG stayed False)")
                return
        # 2 s "get ready", then re-latch the reference to wherever the hand is right now
        for k in range(int(round(self.COUNTDOWN_S)), 0, -1):
            print(f"   get ready... {k}")
            time.sleep(1.0)
            if self.s.stop_requested:
                self._record(name, None, "A/B pressed during the countdown")
                return
        with self.tp._lock:
            ok = self.s.clutch and self.s.last_pose is not None
            if ok:
                self.tp._latch(self.s.last_pose[:3, 3], self.s.last_pose[:3, :3])
                hand0 = self.s.last_pose[:3, 3].copy()
                ee0 = self.s.ref_ee[:3, 3].copy()
        if not ok:
            self._record(name, False, "clutch released during the countdown (keep holding the side grip)")
            return
        print(f"   GO - move now.  (re-latched: hand {np.round(hand0, 3).tolist()} -> EE {np.round(ee0, 3).tolist()})")
        self._phase(phase)
        extreme = {"d": np.zeros(3)}

        def cond():
            if not self.s.clutch:
                return False
            d = self._delta()
            if d is None:
                return None
            if np.linalg.norm(d) > np.linalg.norm(extreme["d"]):
                extreme["d"] = d.copy()
            if np.max(np.abs(d)) >= self.AXIS_THRESH:
                i, sgn = dominant_axis(d)
                return bool(i == desired and sgn > 0)
            return None

        r = self._wait(cond, lambda: fmt_delta(self._delta()) if self._delta() is not None else "no target")
        d = extreme["d"] if r is None else self._delta()
        with self.tp._lock:
            hand = 0.0 if self.s.last_pose is None else float(np.linalg.norm(self.s.last_pose[:3, 3] - hand0))
        i, sgn = dominant_axis(d)
        obs = (i, sgn)
        most = f"moved most along {'+' if sgn > 0 else '-'}{AXIS_NAMES[i]}"
        tail = f", hand moved {hand * 100:.1f} cm"
        if r is None:
            self._record(name, None, f"threshold {self.AXIS_THRESH:.2f} m not reached; " + fmt_delta(d) + ", " + most + tail, obs)
        elif r:
            self._record(name, True, fmt_delta(d) + f", expected +{AXIS_NAMES[desired]}, " + most + tail, obs)
        elif not self.s.clutch:
            self._record(name, False, "clutch released during the move; " + fmt_delta(d) + ", " + most + tail, obs)
        else:
            self._record(name, False, fmt_delta(d) + f", expected +{AXIS_NAMES[desired]}, " + most + tail, obs)

    def step_release(self, n: int) -> None:
        self._prompt(n, "release", "Release the side grip and move your hand around.")
        self._phase("release")
        r = self._wait(lambda: True if not self.s.clutch else None, lambda: "waiting for RG=False")
        if r is None:
            self._record("release", None, "grip never released")
            return
        t0 = time.time()
        with self.tp._lock:
            tgt0 = self.s.target.copy()
            pose0 = self.s.last_pose[:3, 3].copy() if self.s.last_pose is not None else None
        max_dev = hand = 0.0
        while time.time() - t0 < 2.0:
            with self.tp._lock:
                dev = float(np.linalg.norm(self.s.target[:3, 3] - tgt0[:3, 3]))
                if pose0 is not None and self.s.last_pose is not None:
                    hand = max(hand, float(np.linalg.norm(self.s.last_pose[:3, 3] - pose0)))
            max_dev = max(max_dev, dev)
            if self.s.clutch:
                self._record("release", False, "grip pressed again during the 2 s hold")
                return
            time.sleep(0.02)
        self._record("release", max_dev < 1e-6,
                     f"target drift over 2 s={max_dev * 1000:.2f} mm while hand moved {hand * 100:.1f} cm")

    def step_trigger(self, n: int) -> None:
        self._prompt(n, "trigger", "Pull the index trigger (gripper should CLOSE).")
        self._phase("trigger_press")
        r = self._wait(lambda: True if self.s.gripper_closed else None, lambda: "waiting for trigger")
        if r is None:
            self._record("trigger", None, "trigger press not detected")
            return
        t_close = time.time()
        print(f"   gripper CLOSE sent (width now {self.tp.robot.gripper_width:.3f} m). Now release the trigger.")
        self._phase("trigger_release")
        r = self._wait(lambda: True if not self.s.gripper_closed else None, lambda: "waiting for trigger release")
        if r is None:
            self._record("trigger", False, "close OK, but release not detected")
            return
        self._record("trigger", True, f"close + open commands sent, open after {time.time() - t_close:.1f} s, "
                                      f"gripper width={self.tp.robot.gripper_width:.3f} m")

    def step_rezero(self, n: int) -> None:
        self._prompt(n, "rezero", "Click the joystick (press it down).")
        self._phase("rezero")
        c0 = self.s.rezero_count
        r = self._wait(lambda: True if self.s.rezero_count > c0 else None, lambda: "waiting for RJ")
        if r is None:
            self._record("rezero", None, "joystick click not detected")
        else:
            self._record("rezero", True, f"rezero count {c0} -> {self.s.rezero_count}, "
                                         f"yaw now {math.degrees(yaw_from_matrix(self.s.R_yaw)):+.1f} deg")

    def step_exit(self, n: int) -> None:
        self._prompt(n, "exit", "Press A or B to finish.")
        self._phase("exit")
        t0 = time.time()
        while time.time() - t0 < self.timeout and not self.s.stop_requested:
            time.sleep(0.02)
        if self.s.stop_requested:
            self._record("exit", True, "A/B detected -> robot.stop() and clean exit")
        else:
            self._record("exit", None, "A/B not pressed within timeout; stopping anyway")

    # -- driver -----------------------------------------------------------------------------
    def run(self) -> Tuple[bool, Optional[str]]:
        tp = self.tp
        print("=" * 78)
        print("TELEOP CHECK  axis_map=%s  yaw=%+.1f deg  pos_scale=%.2f  (robot: %s)" % (
            tp.cfg.axis_map, math.degrees(yaw_from_matrix(self.s.R_yaw)), tp.cfg.pos_scale, type(tp.robot).__name__))
        print("Each step times out after %.0f s. Hold the side grip for steps 1-4; each axis step counts down\n"
              "2 s, re-latches from wherever your hand is, then measures (no need to return to a start point)." % self.timeout)
        print("=" * 78)
        tp.start()
        try:
            self.step_grip(1, "grip", "grip", "Hold the side grip (RG).")
            self.step_axis(2, "forward", "forward", "Keep holding. After the countdown, move your hand FORWARD ~10 cm.", 0)
            self.step_axis(3, "left", "left", "Keep holding. After the countdown, move LEFT ~10 cm (from wherever you are).", 1)
            self.step_axis(4, "up", "up", "Keep holding. After the countdown, LIFT ~10 cm (from wherever you are).", 2)
            self.step_release(5)
            self.step_grip(6, "regrip", "regrip", "Grip again (RG) - the target must re-latch to the current EE pose.")
            self.step_trigger(7)
            self.step_rezero(8)
            self.step_exit(9)
        except KeyboardInterrupt:
            print("[check] Ctrl-C")
        finally:
            tp.shutdown()
        return self.summary()

    def summary(self) -> Tuple[bool, Optional[str]]:
        print("\n" + "=" * 78)
        print(f"{'#':<3}{'step':<10}{'result':<9}measured")
        print("-" * 78)
        for i, r in enumerate(self.results, 1):
            tag = {True: "PASS", False: "FAIL", None: "TIMEOUT"}[r.passed]
            print(f"{i:<3}{r.name:<10}{tag:<9}{r.measured}")
        print("=" * 78)
        axis_steps = {"forward": 0, "left": 1, "up": 2}
        obs: Dict[int, Tuple[int, float]] = {}
        axis_fail = False
        for r in self.results:
            if r.name in axis_steps:
                if r.passed is not True:
                    axis_fail = True
                if r.axis_obs is not None:
                    obs[axis_steps[r.name]] = r.axis_obs
        all_pass = bool(self.results) and all(r.passed for r in self.results)
        suggestion = None
        if axis_fail:
            suggestion = suggest_axis_map(self.tp.cfg.axis_map, obs)
            if suggestion:
                print(f"Axis check failed. Suggested axis map: {suggestion}")
                print(f'  re-run with:  --check --axis-map "{suggestion}"')
            else:
                print("Axis check failed but the observations are inconsistent (same base axis for two "
                      "directions, or a step without data). Repeat the check with clearer, single-axis moves.")
        elif all_pass:
            print("All steps passed.")
        else:
            print("Axis mapping OK; some non-axis steps failed or timed out (see table).")
        return all_pass, suggestion

    def axis_steps_passed(self) -> bool:
        got = [r for r in self.results if r.name in ("forward", "left", "up")]
        return len(got) == 3 and all(r.passed for r in got)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="FakeRobot (no network to the arm)")
    ap.add_argument("--robot-run", action="store_true", help="REQUIRED to connect to the real arm")
    ap.add_argument("--sim", action="store_true", help="MuJoCo SimRobot (sim/sim_robot.py): no network, no robot")
    ap.add_argument("--fake-controller", action="store_true", help="synthetic controller; never touches adb")
    ap.add_argument("--check", action="store_true", help="guided calibration/verification (uses FakeRobot)")
    ap.add_argument("--quest-ip", default=None, help="headset IP for adb-over-wifi (default: USB)")
    ap.add_argument("--ip", default=ROBOT_IP)
    ap.add_argument("--robot-dyn", type=float, default=0.1,
                    help="global relative dynamics factor (JointMotions; pose-mode servo is capped at an effective "
                         f"{POSE_SERVO_MAX_EFFECTIVE_DYN}; impedance-mode servo does not use it)")
    ap.add_argument("--servo-dyn", type=float, default=1.0, help="pose mode only: per-servo-motion dynamics factor")
    ap.add_argument("--servo-mode", choices=SERVO_MODES, default="impedance",
                    help="impedance: franky CartesianImpedanceTrackingMotion + set_reference per tick (default); "
                         "pose: preempt a CartesianMotion per tick (legacy, clamped)")
    ap.add_argument("--k-trans", "--stiffness-t", dest="k_trans", type=float, default=DEFAULT_K_TRANS,
                    help=f"impedance mode: translational stiffness [N/m] (default {DEFAULT_K_TRANS:g}; --stiffness-t is an alias)")
    ap.add_argument("--k-rot", "--stiffness-r", dest="k_rot", type=float, default=DEFAULT_K_ROT,
                    help=f"impedance mode: rotational stiffness [Nm/rad] (default {DEFAULT_K_ROT:g}; --stiffness-r is an alias)")
    ap.add_argument("--error-clip-m", type=float, default=0.03, help="impedance mode: clip pose error fed to the spring [m]")
    ap.add_argument("--error-clip-deg", type=float, default=10.0, help="impedance mode: rotational error clip [deg]")
    ap.add_argument("--posture-stiffness", type=float, default=5.0,
                    help="impedance mode: nullspace posture task stiffness toward the start posture (0 = off)")
    ap.add_argument("--tau-frac", type=float, default=DEFAULT_TAU_FRAC,
                    help="impedance mode: bound the Cartesian wrench (franky force_constraints) so that no joint is "
                         "commanded more than this fraction of its FR3 torque limit (87/87/87/87/12/12/12 Nm) in any "
                         f"configuration (default {DEFAULT_TAU_FRAC:g}; 0 disables)")
    ap.add_argument("--tau-monitor", action="store_true",
                    help="impedance mode: record peak |tau_J| per joint via a 1 kHz read-only franky callback "
                         "(adds Python work to the control thread; debugging only)")
    ap.add_argument("--trigger-on", type=float, default=0.3, help="analog trigger value that closes the gripper")
    ap.add_argument("--trigger-off", type=float, default=0.2, help="analog trigger value that re-opens it")
    ap.add_argument("--collision-nm", type=float, default=DEFAULT_COLLISION_TORQUE_NM,
                    help="joint collision torque threshold [Nm] (Franka factory 20, franky default 20)")
    ap.add_argument("--collision-n", type=float, default=DEFAULT_COLLISION_FORCE_N,
                    help="Cartesian collision force threshold [N] (Franka factory 20, franky default 30)")
    ap.add_argument("--pos-scale", type=float, default=0.5)
    ap.add_argument("--rot-scale", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.3, help="smoothing weight on new target (1 = none)")
    ap.add_argument("--max-step-m", type=float, default=0.02)
    ap.add_argument("--max-step-deg", type=float, default=5.0)
    ap.add_argument("--axis-map", default=None,
                    help=f'headset->base axes, e.g. "{DEFAULT_AXIS_MAP}" (base:signed headset axis). '
                         "Overrides the calib file. Default: calib file, else operator behind robot")
    ap.add_argument("--calib-file", default=DEFAULT_CALIB_FILE)
    ap.add_argument("--no-calib", action="store_true", help="ignore (and do not write) the calib file")
    ap.add_argument("--reset-yaw", action="store_true", help="write yaw=0 to the calib file (keeping its axis map) and exit")
    ap.add_argument("--step-timeout", type=float, default=30.0, help="--check: seconds per step")
    ap.add_argument("--log", default=None, metavar="PATH",
                    help="CSV log, one row per servo tick (default: logs/teleop_YYYYmmdd_HHMMSS.csv)")
    ap.add_argument("--input-hz", type=float, default=60.0)
    ap.add_argument("--servo-hz", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=None, help="stop after N seconds (fake controller presses B)")
    args = ap.parse_args(argv)

    # -- calibration: CLI flag > calib file > default
    calib = None if args.no_calib else load_calib(args.calib_file)
    yaw_rad = 0.0
    if args.axis_map is not None:
        axis_map, src = args.axis_map, "CLI"
    elif calib is not None:
        axis_map, yaw_rad, src = calib["axis_map"], float(calib.get("yaw_rad", 0.0)), f"calib file {args.calib_file}"
    else:
        axis_map, src = DEFAULT_AXIS_MAP, "default"
    axis_map = matrix_to_axis_map(axis_map_to_matrix(axis_map))  # validate + normalise legacy syntax
    calib_yaw = float(calib.get("yaw_rad", 0.0)) if calib is not None else 0.0  # what the file holds now

    if args.reset_yaw:
        if args.no_calib:
            print("--reset-yaw needs the calib file; drop --no-calib.")
            return 2
        save_calib(args.calib_file, axis_map, 0.0, note="yaw reset via --reset-yaw")
        print(f"[teleop] yaw reset to 0 deg (was {math.degrees(calib_yaw):+.1f} deg); axis_map={axis_map} kept")
        return 0

    # -- robot
    if args.check and (args.robot_run or args.sim):
        print("--check always uses FakeRobot; ignoring --robot-run/--sim.")
        args.robot_run = args.sim = False
    if args.sim:
        from sim.sim_robot import SimRobot  # MuJoCo; imported here so the real/fake paths never load it
        print("[teleop] MuJoCo simulation (SimRobot); the physics thread runs at wall-clock pace.")
        robot = SimRobot(realtime=True, verbose=False)
    elif args.robot_run and not args.dry_run:
        print(f"*** REAL ROBOT at {args.ip}: brakes released, FCI active, hand on the E-stop. ***")
        robot = FrankaArm()
    else:
        if not args.dry_run:
            print("No --robot-run given; using FakeRobot (--dry-run).")
        robot = FakeRobot(verbose=False)
    robot.connect(args.ip, relative_dynamics_factor=args.robot_dyn,
                  collision_torque_nm=args.collision_nm, collision_force_n=args.collision_n)
    robot.set_servo_dynamics(args.servo_dyn)
    robot.configure_servo(args.servo_mode, translational_stiffness=args.k_trans, rotational_stiffness=args.k_rot,
                          translational_error_clip=args.error_clip_m, rotational_error_clip=math.radians(args.error_clip_deg),
                          posture_stiffness=args.posture_stiffness,
                          tau_frac=args.tau_frac or None, tau_monitor=args.tau_monitor)
    print(f"[teleop] collision thresholds: {args.collision_nm:g} Nm / {args.collision_n:g} N; servo mode: {args.servo_mode}"
          + (f" (K={args.k_trans:g} N/m, {args.k_rot:g} Nm/rad, clip {args.error_clip_m:g} m / {args.error_clip_deg:g} deg, "
             f"tau_frac={args.tau_frac:g})"
             if args.servo_mode == "impedance" else
             f" (effective dyn capped at {POSE_SERVO_MAX_EFFECTIVE_DYN}, target clamped to the measured pose)"))

    # -- controller
    if args.fake_controller:
        ctrl = ScriptedCheckController() if args.check else FakeController(duration=args.duration)
    else:
        print("Opening OculusReader via adb (headset must be in developer mode, USB debugging accepted).")
        ctrl = QuestController(ip_address=args.quest_ip)

    cfg = TeleopConfig(pos_scale=args.pos_scale, rot_scale=args.rot_scale, alpha=args.alpha,
                       max_step_m=args.max_step_m, max_step_deg=args.max_step_deg, axis_map=axis_map,
                       yaw_rad=yaw_rad, input_hz=args.input_hz, servo_hz=args.servo_hz,
                       trigger_on=args.trigger_on, trigger_off=args.trigger_off)
    print(f"[teleop] axis_map={axis_map} (from {src}) yaw={math.degrees(yaw_rad):+.1f} deg; R_hb (headset->base) =\n"
          f"{axis_map_to_matrix(axis_map)}")
    logger = TeleopLogger(args.log or default_log_path())
    print(f"[teleop] logging servo ticks -> {logger.path}")
    def on_rezero(psi: float) -> None:
        deg = f"{math.degrees(psi):+.1f}"
        if args.check:
            print(f"[teleop] yaw re-zeroed to {deg} deg (not saved: --check keeps the calib file's yaw)")
        elif args.no_calib:
            print(f"[teleop] yaw re-zeroed to {deg} deg (not saved: --no-calib)")
        else:
            save_calib(args.calib_file, axis_map, psi, note="yaw from joystick re-zero during teleop", verbose=False)
            print(f"[teleop] yaw re-zeroed to {deg} deg (saved)")

    tp = Teleop(robot, ctrl, cfg, logger=logger, on_rezero=on_rezero)

    if args.check:
        checker = CheckMode(tp, timeout=args.step_timeout)
        all_pass, suggestion = checker.run()
        if checker.axis_steps_passed() and not args.no_calib:
            # persist the axis map only; the step-8 test click must not change the stored yaw
            save_calib(args.calib_file, axis_map, calib_yaw, note="teleop --check: axis steps passed (yaw unchanged)")
        elif suggestion:
            print(f'[teleop] calib file not updated; verify the suggestion with: --check --axis-map "{suggestion}"')
        robot.close()
        return 0 if all_pass else 1

    print("[teleop] hold side grip to move, trigger = gripper, joystick click = re-zero forward, A/B = stop")
    tp.run(duration=None if args.fake_controller else args.duration)  # yaw is saved per click (on_rezero)
    if args.tau_monitor and hasattr(robot, "tau_peak"):
        print(f"[teleop] tau_monitor: peak |tau_J| per joint {np.round(robot.tau_peak, 2).tolist()} Nm = "
              f"{np.round(robot.tau_peak_frac, 2).tolist()} of the FR3 limits; "
              f"cycles over the tau_frac budget: {robot.tau_over_budget_cycles}")
    robot.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
