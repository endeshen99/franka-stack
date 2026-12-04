"""The FR3 cell as Inspect Robots embodiments, backed by scripts/robot_server.py.

Two policy interfaces on one arm (the framework requires distinct control modes per morphology):

* ``franka_eef`` (control mode ``eef_abs_pose``): 7 dims ``x y z rx ry rz grip`` in the robot base frame. ``rx ry rz``
  are a rotation vector [rad] applied relative to the orientation at the start of the trial (all zero = the start
  orientation, gripper pointing straight down after homing). ``grip`` is the normalized opening, 1 = open (80 mm),
  0 = closed. This is the surface the LLM agents drive: the agent's ``move_to`` tool interpolates targets in
  Cartesian space. Rotation representation is declared ``none`` so the framework clamps the three rotation dims
  per dimension (the only representation it allows for absolute poses besides rot6d).
* ``franka_joint`` (control mode ``joint_pos``): 8 dims, the seven joints [rad] and the normalized gripper, the
  DROID convention that pi0.5 / GR00T / MolmoAct2 checkpoints emit.

Both run at 15 Hz and declare ``self_paced``: the server paces every command to the control period. Every
command is clamped again by the server (workspace box, per-call step, joint limits), whatever this plugin or the
framework's own guards let through. ``backend="sim"`` talks to the server's MuJoCo backend (the bench scene with
the cube and the target marker), places the scene's objects itself and reports privileged success for
``cube_on_target`` targets; ``backend="real"`` is the arm, where the operator places the objects and judges;
``backend="fake"`` is the real code path (operator gates, no placement) on the server's FakeRobot, for rehearsing
the station flow without hardware.
"""
from __future__ import annotations

import math
import sys
import time
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from inspect_robots.embodiment import (PRIVILEGED_SUCCESS, RESETTABLE, SEEDABLE, SELF_PACED, EmbodimentBase,
                                       EmbodimentInfo, HealthCheck, HealthReport, Readiness)
from inspect_robots.scene import Scene
from inspect_robots.spaces import (ActionSemantics, Box, CameraSpec, ObservationSpace, StateField, StateSpec)
from inspect_robots.tools import Tool, ToolLibrary, ToolResult
from inspect_robots.types import Action, Observation, StepResult

from franka_bench.link import RobotLink, RobotLinkError

# FR3 joint position limits [rad] minus the server's 0.05 rad margin (robot.py FR3_Q_MIN/MAX)
_Q_MIN = np.array([-2.7501, -1.7918, -2.9065, -3.0481, -2.8101, -0.54092, -3.0196]) + 0.05
_Q_MAX = np.array([2.7501, 1.7918, 2.9065, -0.1458, 2.8101, 4.5205, 3.0196]) - 0.05
GRIPPER_MAX_WIDTH = 0.08
MORPHOLOGY = "fr3-franka-hand-nt"
#: after a takeover hands control back, the policy's buffered chunk was planned from a state the human has since
#: moved away from: joint targets further than this from the arm are dropped (the replan that follows plans from
#: the fresh state; a fresh chunk's first target is within a step of the arm), at most _RESUME_MAX_DROPS of them
_RESUME_TOL_RAD = 0.10
_RESUME_TOL_M = 0.03
_RESUME_MAX_DROPS = 40
_GRIP_DEADBAND = 0.1          # normalized; a smaller change in the commanded grip sends no new finger command

_EEF_DOCS = """Franka FR3 arm with the two-finger Franka Hand on a table. Coordinates are metres and radians in the \
robot BASE frame: +x points forward, away from the base (the direction the arm reaches), +y to the arm's left, \
+z up. The reported z is the height of the point between the fingertips; the table surface reads about \
z = 0.02 under that point in the work area (it is slightly tilted: lower near the base, higher far out) and the \
lowest allowed z follows it, keeping the finger pads (8 mm below that point) just above the table. A 3.8 cm \
cube standing on the table is grasped at about z = 0.04, i.e. 2 cm above the surface. At the start of every trial \
the gripper points straight down and rx = ry = rz = 0 mean that start orientation; rz turns the fingers about \
the vertical (positive = counter-clockwise seen from above), rx and ry tilt the gripper. grip is the finger \
opening: 1 = fully open (80 mm), 0 = closed; closing clamps with force and holds, so grasp by setting grip to \
0 while the object is between the fingers. The fingers open along the gripper's own y axis, which at the \
start orientation runs along the table's x direction. A move is reached when the readback matches the setpoint \
within about a centimetre; the controller is compliant, so a target below a surface is not reached."""

_POINTING_DOCS = """ A pointing tool is available: locate(camera, x, y) turns a pixel of the last image you received \
from that camera into a base-frame point (with its height above the table and the offset from the fingertip \
point); use it to measure where objects and marks are instead of estimating from the image."""

_JOINT_DOCS = """Franka FR3 arm with the Franka Hand: j1..j7 are the joint angles in radians (j1 the base yaw, j4 the \
elbow, j7 the wrist roll; home is [0, -0.785, 0, -2.356, 0, 1.571, 0.785]), grip the normalized finger opening \
(1 = open 80 mm, 0 = closed, closing clamps with force)."""


# ----- rotation helpers (numpy only; the harness env has no robot.py) --------------------------------------------
def rotvec_to_matrix(rv: Sequence[float]) -> np.ndarray:
    r = np.asarray(rv, dtype=float).reshape(3)
    a = float(np.linalg.norm(r))
    if a < 1e-12:
        return np.eye(3)
    k = r / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    cos = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    a = math.acos(cos)
    if a < 1e-9:
        return np.zeros(3)
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(ax)
    if n < 1e-12:
        w, v = np.linalg.eigh(R)
        return v[:, int(np.argmin(np.abs(w - 1.0)))] * a
    return ax / n * a


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    if q[3] < 0:
        q = -q
    return q / np.linalg.norm(q)


# ----- the embodiment ---------------------------------------------------------------------------------------------
class FrankaEmbodiment(EmbodimentBase):
    """One class, two policy interfaces (``mode``) and two backends (``backend``); see the module docstring.

    The constructor touches no hardware (the framework's conformance checks and ``doctor`` construct it); the
    connection to the robot server opens in ``reset()`` / ``health()``.
    """

    def __init__(self, *, mode: str = "eef", backend: str = "sim", host: str = "127.0.0.1", port: int = 7447,
                 hz: float = 15.0, x_min: float = 0.20, x_max: float = 0.75, y_min: float = -0.45, y_max: float = 0.45,
                 z_min: float = 0.012, z_max: float = 0.70, rot_max: float = 1.6, step_m: float = 0.01,
                 step_rad: float = 0.05, joint_step_rad: float = 0.05, shoulder_size: str = "640x360",
                 wrist_size: str = "640x480", images_every: int = 1, attended: bool = True,
                 pointing: bool = False, camera_names: str = "shoulder,wrist", wall_seconds: float = 0.0,
                 rotate: str = "", record: str = "", link: Optional[RobotLink] = None) -> None:
        if mode not in ("eef", "joint"):
            raise ValueError(f"mode must be 'eef' or 'joint', got {mode!r}")
        if backend not in ("sim", "real", "fake"):
            raise ValueError(f"backend must be 'sim', 'real' or 'fake', got {backend!r}")
        self.mode, self.backend = mode, backend
        self.hz = float(hz)
        self.sim_scene = backend == "sim"            # the server places objects and knows where they are
        self.image_sizes = {"shoulder": _parse_wh(shoulder_size), "wrist": _parse_wh(wrist_size)}
        # policy-facing camera names: VLA adapters read images by fixed names (the openpi policy of
        # inspect-robots-franka wants "exterior_cam,wrist_cam"); the server keeps shoulder/wrist
        names = [n.strip() for n in str(camera_names).split(",")]
        if len(names) != 2 or not all(names) or names[0] == names[1]:
            raise ValueError(f"camera_names must be two distinct names 'shoulder_name,wrist_name', got {camera_names!r}")
        self.alias = {"shoulder": names[0], "wrist": names[1]}           # server name -> policy name
        self._server_cam = {v: k for k, v in self.alias.items()}
        #: per-camera image rotation for the policy, "wrist=180[,shoulder=90]" (server names; multiples of 90 deg,
        #: counter-clockwise). 2026-12-01: our D405 is rolled 180 deg relative to DROID's wrist convention (the
        #: reach direction goes DOWN in our image, UP in DROID's), so VLA runs pass -E rotate=wrist=180. The LLM
        #: policies' wrist-axis docs describe the raw frame, so this stays off for them; the pointing tool keeps
        #: working on raw pixels (it maps pixels back before calling the server).
        self.rotate: Dict[str, int] = {}
        for item in (p for p in str(rotate or "").split(",") if p.strip()):
            cam, _, deg = item.partition("=")
            cam = cam.strip()
            if cam not in self.alias:
                raise ValueError(f"rotate: unknown camera {cam!r} (server names: {sorted(self.alias)})")
            if int(deg) % 90:
                raise ValueError(f"rotate: {cam} needs a multiple of 90 degrees, got {deg}")
            self.rotate[cam] = int(deg) % 360
        self.images_every = max(1, int(images_every))
        self.attended = bool(attended)
        self.pointing = bool(pointing) if not isinstance(pointing, str) else pointing.lower() in ("1", "true", "yes", "on")
        self._link = link or RobotLink(host, int(port))
        self._session = None
        self._scene: Optional[Scene] = None
        self._R0 = np.eye(3)
        self._grip_sent: Optional[float] = None
        self._steps = 0
        self._last_images: Dict[str, np.ndarray] = {}
        self._last_image_times: Dict[str, float] = {}
        #: wall-clock budget per trial (s): the harness counts control steps (max_seconds x hz), and a VLA on the arm
        #: manages ~5 steps/s of wall time while it waits for inference, so "300 s" ran 14 min. 0 = off.
        self.wall_seconds = float(wall_seconds or 0.0)
        self._trial_t0 = time.monotonic()
        #: ``-E record=<label>``: every trial is recorded as an episode by the robot server (started with --record):
        #: record_start at reset (task = the scene instruction, source "harness:<label>"), record_stop when the trial
        #: ends. Privileged sim success is written; on the arm the operator's score lives in the harness log.
        self.record = str(record or "").strip()
        self._recording = False
        #: robot_server.py --takeover: the human holds the grip (client commands refused) / the chunk gate after it
        self._takeover = False
        self._takeovers = 0
        self._resume_pending = False
        self._resume_dropped = 0
        sim = backend != "real"
        cameras = tuple(CameraSpec(self.alias[name], *((wh[0], wh[1]) if self.rotate.get(name, 0) in (90, 270) else (wh[1], wh[0])), 3)
                        for name, wh in self.image_sizes.items())
        if mode == "eef":
            low = np.array([x_min, y_min, z_min, -rot_max, -rot_max, -rot_max, 0.0])
            high = np.array([x_max, y_max, z_max, rot_max, rot_max, rot_max, 1.0])
            space = Box(shape=(7,), low=low, high=high, semantics=ActionSemantics(
                control_mode="eef_abs_pose", rotation_repr="none", gripper="continuous", frame="base",
                dim_labels=("x", "y", "z", "rx", "ry", "rz", "grip"),
                max_step=(step_m, step_m, step_m, step_rad, step_rad, step_rad, 1.0)))
            state = StateSpec((StateField("eef_state", (7,), "m+rotvec+normalized"),
                               StateField("joint_pos", (7,), "rad"),
                               StateField("gripper_width", (1,), "m"),
                               StateField("f_ext", (3,), "N")))
            docs = _EEF_DOCS
        else:
            low = np.concatenate([_Q_MIN, [0.0]])
            high = np.concatenate([_Q_MAX, [1.0]])
            space = Box(shape=(8,), low=low, high=high, semantics=ActionSemantics(
                control_mode="joint_pos", gripper="continuous", frame="base",
                dim_labels=("j1", "j2", "j3", "j4", "j5", "j6", "j7", "grip"),
                max_step=(joint_step_rad,) * 7 + (1.0,)))
            state = StateSpec((StateField("joint_pos", (8,), "rad+normalized"),
                               StateField("eef_pos", (3,), "m"),
                               StateField("eef_quat", (4,), "unit_quat"),
                               StateField("gripper_width", (1,), "m"),
                               StateField("f_ext", (3,), "N")))
            docs = _JOINT_DOCS
        if self.pointing:
            docs = docs + _POINTING_DOCS
        caps = {SELF_PACED, RESETTABLE}
        if self.sim_scene:
            caps |= {SEEDABLE, PRIVILEGED_SUCCESS}
        self.info = EmbodimentInfo(
            name=f"franka_{mode}_{backend}", action_space=space,
            observation_space=ObservationSpace(cameras=cameras, state=state),
            control_hz=self.hz, is_simulated=sim, capabilities=frozenset(caps),
            supported_target_kinds=frozenset({"cube_on_target"}) if self.sim_scene else frozenset(),
            docs=docs, environment_id=f"nt-box/{backend}", morphology=MORPHOLOGY)

    # ----- optional framework hooks -------------------------------------------------------
    def connect_operator_session(self, session) -> None:
        self._session = session

    def contribute_tools(self, action_space) -> ToolLibrary:
        """The pointing tool (``pointing=True``): pixel in the last image -> base-frame point, from the server."""
        if not self.pointing:
            return ToolLibrary()
        cams = [self.alias[c] for c in self.image_sizes]
        sizes = ", ".join(f"{self.alias[c]} {w}x{h}" for c, (w, h) in self.image_sizes.items())
        schema = {"type": "function", "function": {
            "name": "locate",
            "description": (
                "Pointing: convert a pixel of the most recent image you received from a camera into a point in the "
                f"robot base frame (metres). Pixels are integers with the origin at the top-left of the image exactly "
                f"as you received it ({sizes}); the answer refers to that last frame, so take a picture first. "
                "Point at the visible top centre of an object or at a mark on the table. The result gives the point, "
                "its height above the table top, the distance from the camera, the method, and the offset from the "
                "current fingertip point so you can move there. Method 'depth' measures the surface at that pixel "
                "(normally both cameras; the wrist depth is accurate to a few mm within about 30 cm of the surface and "
                "drifts by up to 1 cm at half a metre, so point from close by for a grasp). Method 'table_plane' (when "
                "depth is missing at that pixel) "
                "intersects the line of sight with the table top: exact for marks on the table, but for a pixel on an "
                "object's top it lands on the table beyond the object, further from the camera by about the object's "
                "height; prefer the wrist camera or a table mark in that case. To grasp a 3.8 cm cube, centre the "
                "fingertip point on the cube's top-centre xy at about 2 cm above the table (table + 0.02), fingers "
                "open along the cube's sides."),
            "parameters": {"type": "object", "properties": {
                "camera": {"type": "string", "enum": cams, "description": "which camera's last image the pixel is in"},
                "x": {"type": "integer", "description": "pixel column, 0 at the left edge"},
                "y": {"type": "integer", "description": "pixel row, 0 at the top edge"},
                "note": {"type": "string", "description": "what you are pointing at and why (the user reads this)"}},
                "required": ["camera", "x", "y", "note"]}}}
        return ToolLibrary([Tool(name="locate", schema=schema, run=self._locate_tool, kind="control", order=50)])

    def _locate_tool(self, arguments: Mapping[str, Any], observation: Observation) -> ToolResult:
        note = arguments.get("note")
        if not isinstance(note, str) or not note.strip():
            return ToolResult(error="note is required: say what you are pointing at and why")
        cam = self._server_cam.get(arguments.get("camera"))
        if cam is None:
            return ToolResult(error=f"camera must be one of {list(self._server_cam)}, got {arguments.get('camera')!r}")
        try:
            x, y = int(arguments["x"]), int(arguments["y"])
        except (KeyError, TypeError, ValueError):
            return ToolResult(error="x and y must be integer pixel coordinates")
        w, h = self.image_sizes[cam]
        if self.rotate.get(cam, 0) in (90, 270):
            w, h = h, w                                         # the policy sees the rotated image
        if not (0 <= x < w and 0 <= y < h):
            return ToolResult(error=f"pixel ({x}, {y}) is outside the {w}x{h} {cam} image")
        x, y, w, h = self._unrotate_pixel(cam, x, y, w, h)      # the server's locate works on the raw frame
        try:
            r = self._link.call("locate", camera=cam, u=x, v=y, width=w, height=h)
        except RobotLinkError as exc:
            return ToolResult(error=f"locate failed: {exc}")
        cam = self.alias[cam]                                   # report under the name the policy knows
        p = np.asarray(r["point"], dtype=float)
        st = observation.state or {}
        tip = st.get("eef_state", st.get("eef_pos"))
        parts = [f"pixel ({x}, {y}) of the last {cam} image is the point x={p[0]:.3f}, y={p[1]:.3f}, z={p[2]:.3f} "
                 f"(base frame, m), {r['camera_distance_m']:.2f} m from the camera, method {r['method']}"]
        if r.get("above_table_m") is not None:
            parts.append(f"{r['above_table_m'] * 100:+.1f} cm above the table top there")
        if r["method"] == "table_plane":
            parts.append("(table_plane: this is where the line of sight meets the table; if you pointed at the top "
                         "of an object, the object itself is nearer the camera by about its height)")
        if tip is not None:
            t = np.asarray(tip, dtype=float)[:3]
            d = p - t
            parts.append(f"offset from the fingertip point ({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}): "
                         f"dx={d[0]:+.3f}, dy={d[1]:+.3f}, dz={d[2]:+.3f}")
        if r.get("frame_age_s", 0) > 2.0:
            parts.append(f"(that frame is {r['frame_age_s']:.0f} s old)")
        return ToolResult(note="; ".join(parts) + ".")

    def _say(self, text: str) -> None:
        if self._session is not None:
            self._session.write_line(text)
        else:
            print(text, file=sys.stderr, flush=True)

    def _gate(self, prompt: str, *, can_stop: bool = False) -> str:
        """Block on the operator (real backend, attended) before anything moves or a trial starts.

        Returns what the operator typed, lower-cased ("" for a bare Enter). With ``can_stop`` the prompt offers
        ``q``, which ``prepare_trial`` turns into a not-ready answer: the run ends there and the framework still
        writes the log with the completed trials (Ctrl-C at a gate writes no log at all)."""
        if self.sim_scene or not self.attended:
            return ""
        tail = "  [Enter to continue" + (", q to end the run here] " if can_stop else "] ")
        if self._session is not None:
            # the operator console owns stdin between trials; its gate() discards the answer, so read through its
            # own hooks (stale keypresses flushed first, like gate() does)
            self._session.status(None)
            flush = getattr(self._session, "_flush_fn", None)
            if callable(flush):
                flush()
            read = getattr(self._session, "_input", None)
            try:
                answer = read(prompt + tail) if callable(read) else input(prompt + tail)
            except (EOFError, OSError):
                self._session.gate(prompt, hint="hand on the E-stop")   # raises the framework's fault with its message
                return ""
            return (answer or "").strip().lower()
        if sys.stdin is not None and sys.stdin.isatty():
            return input(prompt + tail).strip().lower()
        return ""

    def health(self) -> HealthReport:
        try:
            info = self._link.call("info")
            st = self._link.call("state")
        except RobotLinkError as exc:
            return HealthReport((HealthCheck("robot_server", False, str(exc)),))
        checks = [HealthCheck("robot_server", True, f"{info['backend']} backend at {info['hz']:g} Hz")]
        if info.get("backend") != self.backend:
            checks.append(HealthCheck("backend", False,
                                      f"plugin backend {self.backend!r} but the server runs {info['backend']!r}"))
        if abs(float(info["hz"]) - self.hz) > 1e-6:
            checks.append(HealthCheck("control_hz", False, f"server hz {info['hz']} != declared {self.hz}"))
        if st.get("has_errors"):
            # a reflex (collision threshold, motion discontinuity) left over from the previous trial: libfranka's
            # automatic recovery clears it without moving the arm; only an error that survives that fails the check
            try:
                r = self._link.call("recover")
                st = self._link.call("state")
                self._say(f"robot reported {r.get('errors') or 'errors'}; recovered -> has_errors={st.get('has_errors')}")
            except RobotLinkError as exc:
                self._say(f"robot reports errors and recover failed: {exc}")
            if st.get("has_errors"):
                checks.append(HealthCheck("robot_errors", False, st.get("errors") or "robot reports errors"))
        missing = [c for c in ("shoulder", "wrist") if c not in info.get("cameras", [])]
        if missing:
            checks.append(HealthCheck("cameras", False, f"server has no camera(s) {missing}"))
        return HealthReport(tuple(checks))

    def prepare_trial(self, scene: Scene) -> Readiness:
        answer = self._gate(f"Trial {scene.id!r}: the arm will HOME next. Stand clear of the arm.", can_stop=True)
        if answer in ("q", "quit", "stop"):
            return Readiness(False, "operator ended the run at the gate (q); the trials before it are in this log")
        return Readiness(True)

    def home(self) -> None:
        self._link.call("home")

    def park(self) -> None:
        """Hold where the trial ended; the next trial's home() moves the arm, after the operator's gate."""
        self._record_stop(None)
        return None

    def _record_start(self, scene: Scene) -> None:
        if not self.record:
            return
        try:
            self._link.call("record_start", task=scene.instruction, source=f"harness:{self.record}", start_state="reset",
                            extra={"scene": scene.id, "embodiment": self.info.name})
            self._recording = True
        except RobotLinkError as exc:
            self._say(f"episode recording not started: {exc}")

    def _record_stop(self, success: Optional[bool], note: Optional[str] = None) -> None:
        if not self._recording:
            return
        self._recording = False
        try:
            self._link.call("record_stop", success=success, note=note)
        except RobotLinkError as exc:
            self._say(f"episode recording not stopped cleanly: {exc}")

    # ----- the policy interface -----------------------------------------------------------
    def reset(self, scene: Scene, *, seed: Optional[int] = None) -> Observation:
        self._scene = scene
        self._link.call("home")
        if self.sim_scene:
            layout = dict(scene.metadata.get("layout", {}))
            jitter = float(scene.metadata.get("jitter_m", 0.0) or 0.0)
            rng = np.random.default_rng(seed if seed is not None else 0)
            for name, pos in layout.items():
                x, y, z = pos
                if jitter > 0:
                    dx, dy = rng.uniform(-jitter, jitter, size=2)
                    x, y = float(x) + dx, float(y) + dy
                self._link.call("place", name=name, pos=[float(x), float(y), None if z is None else float(z)])
            if layout:
                self._link.call("settle", seconds=0.5)
        else:
            self._gate(f"Trial {scene.id!r}: place the objects for this scene ({scene.instruction}).")
        st = self._link.call("state")
        self._R0 = quat_to_matrix(st["ee_quat"])
        self._grip_sent = None
        self._steps = 0
        self._takeover, self._takeovers, self._resume_pending, self._resume_dropped = False, 0, False, 0
        self._trial_t0 = time.monotonic()            # after the gates: the budget starts when the policy does
        self._last_images, self._last_image_times = {}, {}
        self._record_stop(None)                      # a trial that never ended through step()/park()
        self._record_start(scene)
        return self._observe(st, scene.instruction, force_images=True)

    def step(self, action: Action) -> StepResult:
        a = np.asarray(action.data, dtype=float).reshape(-1)
        space = self.info.action_space
        if a.shape != space.shape:
            raise ValueError(f"action has shape {a.shape}, expected {space.shape}")
        a = np.clip(a, space.low, space.high)
        info: Dict[str, Any] = {}
        send = True
        if self._takeover or self._resume_pending:
            # the human had the arm at the last step: look before sending anything. Still held: this action is
            # swallowed (the server would refuse it anyway) and the loop stays paced. Just released: the buffered
            # actions were planned before the human moved the arm; drop those far from where it is now
            st = self._link.call("state")
            self._takeover = bool(st.get("takeover"))
            if self._takeover:
                send = False
                time.sleep(1.0 / self.hz)
            else:
                self._resume_pending = True
                if self._far_from_arm(a, st):
                    self._resume_dropped += 1
                    send = False
                    time.sleep(1.0 / self.hz)
                    if self._resume_dropped > _RESUME_MAX_DROPS:
                        self._say(f"no action within reach of the arm {_RESUME_MAX_DROPS} steps after the hand-back; ending the trial")
                        self._link.call("stop")
                        self._record_stop(None, note="resume_failed")
                        return StepResult(observation=self._observe(st, None), truncated=True, termination_reason="resume_failed",
                                          info={"takeovers": self._takeovers, "resume_dropped": self._resume_dropped})
                else:
                    self._resume_pending = False
                    info["resume_dropped"] = self._resume_dropped
                    self._grip_sent = None                  # the human may have moved the fingers: send the policy's width again
        if send:
            try:
                if self.mode == "eef":
                    R = rotvec_to_matrix(a[3:6]) @ self._R0
                    r = self._link.call("servo_pose", pos=a[:3].tolist(), quat_xyzw=matrix_to_quat(R).tolist())
                    grip = float(a[6])
                else:
                    r = self._link.call("servo_joints", q=a[:7].tolist())
                    grip = float(a[7])
            except RobotLinkError as exc:
                if "reflex" not in str(exc).lower():
                    raise
                return self._end_on_reflex(exc)
            if isinstance(r, dict) and r.get("takeover"):
                if not self._takeover:
                    self._takeovers += 1
                    self._resume_dropped = 0
                    self._say(f"takeover {self._takeovers}: the operator drives; the policy's actions are not sent")
                self._takeover = True
            elif self._grip_sent is None or abs(grip - self._grip_sent) >= _GRIP_DEADBAND:
                self._link.call("gripper", width=grip * GRIPPER_MAX_WIDTH)
                self._grip_sent = grip
        self._steps += 1
        st = self._link.call("state")
        if bool(st.get("takeover")) and not self._takeover:
            self._takeovers += 1
            self._resume_dropped = 0
            self._say(f"takeover {self._takeovers}: the operator drives; the policy's actions are not sent")
        self._takeover = bool(st.get("takeover"))
        obs = self._observe(st, None)
        info.update({"clamp_count": st.get("clamp_count", 0)})
        if self._takeovers:
            info.update({"takeover": self._takeover, "takeovers": self._takeovers})
        terminated, reason = False, None
        if st.get("operator_stop"):
            self._say("operator ended the trial from the controller (joystick click)")
            self._link.call("stop")
            self._record_stop(None, note="operator_stop")
            info["wall_s"] = round(time.monotonic() - self._trial_t0, 1)
            return StepResult(observation=obs, truncated=True, termination_reason="operator_stop", info=info)
        if self.sim_scene and self._scene is not None and self._scene.target is not None:
            ok, detail = self._privileged_success(self._scene.target, st)
            info.update(detail)
            if ok:
                terminated, reason = True, "success"
        if st.get("has_errors"):
            terminated, reason = True, "fault"
            info["errors"] = st.get("errors")
        elapsed = time.monotonic() - self._trial_t0
        info["wall_s"] = round(elapsed, 1)
        if self.wall_seconds and not terminated and elapsed >= self.wall_seconds:
            self._say(f"wall-clock budget of {self.wall_seconds:g} s reached after {self._steps} steps; ending the trial")
            self._link.call("stop")
            self._record_stop(None, note="max_wall_seconds")
            return StepResult(observation=obs, truncated=True, termination_reason="max_wall_seconds", info=info)
        if terminated:
            self._record_stop(True if reason == "success" else (False if reason == "fault" else None), note=reason)
        return StepResult(observation=obs, terminated=terminated, termination_reason=reason, info=info)

    def _end_on_reflex(self, exc: Exception) -> StepResult:
        """A libfranka reflex (collision threshold, Cartesian reflex) during a command ends THIS trial as a failure
        with termination "collision"; the robot is recovered so the next trial can home after the operator's gate.
        (2026-12-01: a finger came down on the cube; the fault aborted the whole run and cost the next trial.)"""
        detail = str(exc)
        self._say(f"robot reflex during the trial: {detail[:160]} -> trial ends (collision); recovering")
        self._record_stop(False, note="collision: " + detail[:120])
        try:
            self._link.call("recover")
        except RobotLinkError as rexc:
            self._say(f"recover failed: {rexc}")
        try:
            st = self._link.call("state")
            obs = self._observe(st, None)
        except RobotLinkError:
            obs = Observation(images=dict(self._last_images), state={}, image_times=dict(self._last_image_times))
        return StepResult(observation=obs, terminated=True, termination_reason="collision",
                          info={"fault": detail, "clamp_count": 0})

    def _far_from_arm(self, a: np.ndarray, st: Mapping[str, Any]) -> bool:
        """Is this action's target further from the measured arm than a fresh chunk's first step could be?"""
        if self.mode == "eef":
            return float(np.max(np.abs(a[:3] - np.asarray(st["ee_pos"], dtype=float)))) > _RESUME_TOL_M
        return float(np.max(np.abs(a[:7] - np.asarray(st["q"], dtype=float)[:7]))) > _RESUME_TOL_RAD

    def close(self) -> None:
        self._link.close()

    # ----- helpers ------------------------------------------------------------------------
    def _observe(self, st: Mapping[str, Any], instruction: Optional[str], force_images: bool = False) -> Observation:
        q = np.asarray(st["q"], dtype=float)
        pos = np.asarray(st["ee_pos"], dtype=float)
        R = quat_to_matrix(st["ee_quat"])
        width = float(st["gripper_width"])
        grip = min(max(width / GRIPPER_MAX_WIDTH, 0.0), 1.0)
        f = st.get("f_ext")
        f_ext = np.zeros(3) if f is None else np.asarray(f, dtype=float)
        if self.mode == "eef":
            rv = matrix_to_rotvec(R @ self._R0.T)
            state = {"eef_state": np.concatenate([pos, rv, [grip]]), "joint_pos": q,
                     "gripper_width": np.array([width]), "f_ext": f_ext}
        else:
            state = {"joint_pos": np.concatenate([q, [grip]]), "eef_pos": pos,
                     "eef_quat": np.asarray(st["ee_quat"], dtype=float), "gripper_width": np.array([width]),
                     "f_ext": f_ext}
        if force_images or self._steps % self.images_every == 0 or not self._last_images:
            frames = self._link.frames(("shoulder", "wrist"), sizes=self.image_sizes, with_depth=self.pointing)
            self._last_images = {self.alias[k]: self._rotated(k, v[0]) for k, v in frames.items()}
            self._last_image_times = {self.alias[k]: v[1] for k, v in frames.items()}
        return Observation(images=dict(self._last_images), state=state, instruction=instruction,
                           image_times=dict(self._last_image_times), state_time=float(st.get("time", time.time())))

    def _rotated(self, cam: str, img: np.ndarray) -> np.ndarray:
        deg = self.rotate.get(cam, 0)
        return img if not deg else np.ascontiguousarray(np.rot90(img, deg // 90))

    def _unrotate_pixel(self, cam: str, u: float, v: float, width: int, height: int) -> tuple:
        """Map a pixel the policy picked in the rotated image back to the raw frame (for the pointing tool)."""
        deg = self.rotate.get(cam, 0)
        if deg == 0:
            return u, v, width, height
        if deg == 180:
            return width - 1 - u, height - 1 - v, width, height
        if deg == 90:    # rot90 once: raw (x, y) -> rotated (y, W_raw - 1 - x); rotated image is H x W swapped
            return height - 1 - v, u, height, width
        return v, width - 1 - u, height, width   # 270

    def _privileged_success(self, target, st: Mapping[str, Any]) -> tuple[bool, Dict[str, Any]]:
        if target.kind != "cube_on_target":
            return False, {}
        spec = dict(target.spec)
        cube = spec.get("cube", "red_cube/red_cube")
        marker = spec.get("target", "target_marker/target")
        try:
            b = self._link.call("bodies", names=[cube, marker])
        except RobotLinkError:
            return False, {}
        c, t = np.asarray(b[cube]), np.asarray(b[marker])
        # the rubric's "inside the square": the cube's footprint lies within the marker's extents, resting on it
        half = float(spec.get("marker_half_m", 0.039)) - float(spec.get("cube_half_m", 0.019))
        d = np.abs(c[:2] - t[:2])
        dz = float(c[2] - t[2])
        released = float(st["gripper_width"]) >= float(spec.get("release_width", 0.05))
        ok = bool(np.all(d <= half)) and -0.005 <= dz <= float(spec.get("z_tol", 0.02)) and released
        return ok, {"cube_dx": float(d[0]), "cube_dy": float(d[1]), "cube_dz": dz, "inside_tol": half,
                    "released": released, "success": ok}


def _parse_wh(spec: str) -> tuple:
    w, h = str(spec).lower().split("x")
    return int(w), int(h)


def franka_eef(**kwargs: Any) -> FrankaEmbodiment:
    """Registry factory: the Cartesian (agent) interface. ``-E backend=sim|real`` and the box/step kwargs."""
    kwargs.pop("mode", None)
    return FrankaEmbodiment(mode="eef", **kwargs)


def franka_joint(**kwargs: Any) -> FrankaEmbodiment:
    """Registry factory: the joint-position (VLA) interface."""
    kwargs.pop("mode", None)
    return FrankaEmbodiment(mode="joint", **kwargs)
