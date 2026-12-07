"""MuJoCo simulation backend with the ``FrankaArm`` / ``FakeRobot`` interface (robot.py).

``SimRobot`` wraps ``mujoco.MjModel`` / ``mujoco.MjData`` built from ``sim/scenes/table_cup.xml``
(MuJoCo Menagerie FR3 + Panda hand, see :func:`build_model`) and exposes the same public
methods and state dict as ``FrankaArm``, so everything that runs against ``FakeRobot`` runs
against it.  Nothing in this module imports franky or opens a network connection.

Control model
-------------
* Physics timestep ``PHYSICS_DT`` = 2 ms.  :meth:`step` advances the simulation by ``dt``
  in 2 ms substeps; every substep runs the controllers below and then ``mj_step``.
* The arm is driven through Menagerie's joint position actuators (``ctrl[:7]`` = commanded
  joint target ``q_cmd``) plus gravity/Coriolis compensation on the arm joints, as the real
  controller does.
* ``move_joints``: synchronised trapezoidal profile in joint space, limited by the FR3 joint
  velocity / acceleration limits scaled by *global x per-motion* dynamics factor, exactly the
  way ``FrankaArm`` passes the factors to franky (jerk limits are not modelled).
* ``move_ee``: straight-line Cartesian interpolation (translation + slerp-like rotation) under
  the Cartesian limits x factor, tracked each substep by damped-least-squares IK on ``mj_jac``
  for the EE site.  Unreachable targets raise ``ValueError`` before anything moves.
* ``servo``: non-blocking reference streaming.  ``impedance`` mode (default) pulls ``q_cmd``
  toward the reference through the IK with a first-order time constant ``servo_tau`` and the
  configured translational/rotational error clips (the spring on the real arm pulls with a
  bounded force).  ``pose`` mode applies the same clamps as ``FrankaArm`` (target pulled to
  within POSE_SERVO_MAX_STEP of the measured pose, effective dynamics capped).
* Gripper: the Panda hand's tendon actuator.  ``gripper_move``/``gripper_grasp`` ramp the
  commanded width at ``speed`` and return a :class:`SimFuture`; a grasp limits the actuator
  force to ``force`` per finger and succeeds when the fingers stall inside
  ``[width - epsilon_inner, width + epsilon_outer]`` (libfranka semantics).

Time
----
``realtime=False`` (default, tests/demo): the sim only advances inside blocking calls,
``servo()`` (by ``servo_dt`` per call), ``SimFuture.wait()`` and explicit :meth:`step`.
``realtime=True`` (teleop): a background thread steps the physics at wall-clock pace, and
the API behaves like the real arm (blocking calls wait, futures resolve on their own).
"""
from __future__ import annotations

import json
import math
import os
import struct
import sys
import queue
import threading

_RENDER_INIT_LOCK = threading.Lock()
import time
import zlib
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

# Headless Linux (no X/Wayland display): MuJoCo's default GLFW backend aborts the process at the first offscreen
# render ("__cxa_guard_acquire detected recursive initialization"); EGL renders on the GPU without a display.
# Chosen here, before mujoco is imported, unless the user picked a backend. tests/conftest.py and
# real2sim/calibrate.py do the same.
if (sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ
        and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from robot import (  # noqa: E402
    DEFAULT_COLLISION_FORCE_N, DEFAULT_COLLISION_TORQUE_NM, DEFAULT_K_ROT, DEFAULT_K_TRANS, DEFAULT_POSTURE_STIFFNESS,
    DEFAULT_TAU_FRAC, FR3_TAU_MAX, POSTURE_TORQUE_SHARE,
    GRIPPER_SPEED, HOME_Q, POSE_SERVO_MAX_EFFECTIVE_DYN,
    POSE_SERVO_MAX_STEP_M, POSE_SERVO_MAX_STEP_RAD, ROBOT_IP, SERVO_MODES, PoseLike, as_pose_matrix,
    clamp_pose_toward, pose_to_pos_quat, rotvec_to_matrix,
)

PHYSICS_DT = 0.002
SCENE_PATH = os.path.join(_HERE, "scenes", "table_cup.xml")
MENAGERIE_DIR = os.path.join(REPO_ROOT, "third_party", "mujoco_menagerie")
HAND_XML = os.path.join(MENAGERIE_DIR, "franka_emika_panda", "hand.xml")
#: The Franka Hand is mounted rotated -45 deg about the flange z axis (Menagerie panda.xml does the
#: same); the EE frame (O_T_EE) is the flange frame rotated the same way and shifted 0.1034 m along z.
HAND_MOUNT_QUAT = (0.9238795, 0.0, 0.0, -0.3826834)
FLANGE_OFFSET = 0.107        # fr3 attachment_site along link7 z
EE_OFFSET = 0.1034           # F_T_EE translation for the Franka Hand (Desk default)
GRIPPER_MAX_WIDTH = 0.08
GRIPPER_KP = 2000.0          # finger position stiffness [N/m] (Menagerie's 100 N/m cannot hold 250 g)
GRIPPER_KV = 40.0
GRIPPER_MAX_FORCE = 70.0     # Franka Hand continuous force [N]

# Wrist camera: Intel RealSense D405 on the hand. UNCALIBRATED-NOMINAL: 5 cm behind the flange along the
# hand's -z, 6 cm to the camera side (+x of the hand), looking along the gripper approach axis (+z of the
# hand). Intrinsics: the D405's colour intrinsics were NOT recorded on the real camera (real2sim/cameras.md says to
# read them from pyrealsense2 at run time), so the DATASHEET field of view is used: 87 x 58 deg (H x V) at 1280x720,
# i.e. fovy 58 deg at the real stream size; valid depth 0.07-0.50 m (enforced by sim/depth_noise.py).
WRIST_CAM_POS = (0.06, 0.0, -0.05)
WRIST_CAM_QUAT = (0.0, 1.0, 0.0, 0.0)     # wxyz: 180 deg about x -> camera -z (its view axis) = hand +z
#: real2sim/calibrate.py --apply-to-sim stores the calibrated wrist camera pose (hand frame) under "sim" here;
#: build_model() uses it when present (FRANKA_CALIBRATION_JSON overrides the path, "" disables).
CALIBRATION_JSON = os.path.join(REPO_ROOT, "real2sim", "calibration.json")


def wrist_camera_pose(calib_path: Optional[str] = None) -> tuple:
    """(pos, quat_wxyz, source) of the wrist camera in the hand body frame: the calibrated pose from
    real2sim/calibration.json's ``sim`` block when it exists, else the nominal constants."""
    path = os.environ.get("FRANKA_CALIBRATION_JSON", CALIBRATION_JSON) if calib_path is None else calib_path
    if path and os.path.exists(path):
        try:
            with open(path) as f:
                sim = json.load(f).get("sim", {})
            pos, quat = sim.get("wrist_cam_pos_hand"), sim.get("wrist_cam_quat_hand")
            if pos is not None and quat is not None and len(pos) == 3 and len(quat) == 4:
                return tuple(float(v) for v in pos), tuple(float(v) for v in quat), path
        except (OSError, ValueError) as exc:  # a broken file must not break the sim
            print(f"[SimRobot] ignoring unreadable calibration {path}: {exc}")
    return tuple(WRIST_CAM_POS), tuple(WRIST_CAM_QUAT), "nominal"
WRIST_CAM_FOVY = 58.0          # D405 datasheet vertical FOV: the fallback when calibration.json has no measured value


def wrist_camera_fovy(calib_path: Optional[str] = None) -> float:
    """Vertical FOV [deg] of the wrist camera: ``sim.wrist_cam_fovy_deg`` from real2sim/calibration.json (written by
    calibrate.py --apply-to-sim from the camera's own intrinsics; 45.5 for the ZED Mini) else WRIST_CAM_FOVY."""
    path = os.environ.get("FRANKA_CALIBRATION_JSON", CALIBRATION_JSON) if calib_path is None else calib_path
    if path and os.path.exists(path):
        try:
            with open(path) as f:
                v = json.load(f).get("sim", {}).get("wrist_cam_fovy_deg")
            if v is not None and 10.0 < float(v) < 150.0:
                return float(v)
        except (OSError, ValueError) as exc:
            print(f"[SimRobot] ignoring unreadable calibration {path}: {exc}")
    return WRIST_CAM_FOVY
WRIST_CAM_RES = (1280, 720)
WRIST_DEPTH_RANGE = (0.07, 0.50)
CAMERAS = {"shoulder": "ZED 2i, tabletop, nominal pose", "wrist": "RealSense D405 on the hand, nominal pose"}

# FR3 joint limits (libfranka rate_limiting.h / Franka datasheet).  Jerk is not modelled.
Q_DOT_MAX = np.array([2.0, 1.0, 1.5, 1.25, 3.0, 1.5, 3.0])
Q_DDOT_MAX = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
CART_V_MAX, CART_A_MAX = 3.0, 9.0          # m/s, m/s^2
CART_W_MAX, CART_WD_MAX = 2.5, 17.0        # rad/s, rad/s^2
JOINT_LIMIT_MARGIN = 0.01                  # rad kept away from the hard joint limits

SETTLE_Q_TOL = 1e-3      # rad: |q - q_cmd| for a blocking motion to count as finished
SETTLE_DQ_TOL = 1e-2     # rad/s
SETTLE_TIMEOUT = 1.0     # s of sim time after the profile ends before giving up (-> error string)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
def build_model(scene_path: str = SCENE_PATH, with_hand: bool = True, extra_assets: Optional[Sequence[str]] = None,
                extra_bodies: Optional[Sequence[tuple]] = None) -> mujoco.MjModel:
    """Load the scene XML, attach the Panda hand at the FR3 flange and add the EE site.

    ``extra_assets``: MJCF fragments (real2sim/scan_to_mjcf.py output) attached at the world frame with the
    prefix ``<model>/``; their mesh/texture paths resolve relative to the fragment, unlike ``<include>``.
    ``extra_bodies``: ("sphere", radius, mass) probes for validation, named ``probe_sphere``.

    Menagerie's ``franka_fr3`` has no gripper, and ``<include>`` cannot add children to a body
    of the included file, so the hand (``franka_emika_panda/hand.xml``) is attached here with
    the MjSpec API at ``attachment_site`` (link7, z = 0.107).  ``ee_site`` reproduces O_T_EE.
    """
    if not os.path.exists(os.path.join(MENAGERIE_DIR, "franka_fr3", "fr3.xml")):
        raise FileNotFoundError(
            "MuJoCo Menagerie not found; run: git submodule update --init --depth 1 third_party/mujoco_menagerie")
    spec = mujoco.MjSpec.from_file(scene_path)
    link7 = spec.body("fr3_link7")
    if with_hand:
        hand = mujoco.MjSpec.from_file(HAND_XML)
        hand_body = hand.body("hand")
        hand_body.quat = HAND_MOUNT_QUAT          # hand.xml's own quat is a 180 deg flip; use the Franka mount
        act = hand.actuator("actuator8")
        # ctrl 0..255 -> tendon length 0..0.04 (= half width). Stiffer than Menagerie's 100 N/m.
        act.gainprm[0] = GRIPPER_KP * 0.04 / 255.0
        act.biasprm[1] = -GRIPPER_KP
        act.biasprm[2] = -GRIPPER_KV
        act.forcerange = (-2 * GRIPPER_MAX_FORCE, 2 * GRIPPER_MAX_FORCE)   # tendon force = 2 x finger force
        # Menagerie models the fingertip with a flat pad plus four 6 mm "nub" boxes that protrude 1.5 mm
        # past the pad.  On a curved object the nubs dig in and return sideways contact normals with
        # large forces, whose friction then locks the fingers shut.  The real pad is flat rubber: keep
        # the pad (class fingertip_pad_collision_1) and the finger mesh, drop the nubs.
        for g in hand.geoms:
            cls = g.classname.name if g.classname is not None else ""
            if cls.startswith("fingertip_pad_collision_") and cls != "fingertip_pad_collision_1":
                g.contype = 0
                g.conaffinity = 0
        spec.site("attachment_site").attach_body(hand_body, "hand/", "")
    link7.add_site(name="ee_site", pos=[0.0, 0.0, FLANGE_OFFSET + EE_OFFSET], quat=HAND_MOUNT_QUAT,
                   size=[0.005, 0.005, 0.005], rgba=[0, 1, 0, 0.5], group=4)
    if with_hand:
        cam_pos, cam_quat, _ = wrist_camera_pose()
        cam = spec.body("hand/hand").add_camera(name="wrist", pos=list(cam_pos), quat=list(cam_quat), fovy=wrist_camera_fovy())
        cam.resolution = list(WRIST_CAM_RES)
    for key in list(spec.keys):   # Menagerie's 7-dof keyframe no longer matches nq
        spec.delete(key)
    for path in extra_assets or []:
        asset = mujoco.MjSpec.from_file(os.path.abspath(path))
        frame = spec.worldbody.add_frame()
        spec.attach(asset, prefix=f"{asset.modelname}/", frame=frame)
    for i, (kind, radius, mass) in enumerate(extra_bodies or []):
        if kind != "sphere":
            raise ValueError(f"unsupported probe body {kind!r}")
        b = spec.worldbody.add_body(name="probe_sphere" if i == 0 else f"probe_sphere{i}", pos=[0.8, -0.4, 0.3])
        b.add_freejoint(name=("probe_sphere" if i == 0 else f"probe_sphere{i}") + "_free")
        g = b.add_geom(name=f"probe_sphere_geom{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0],
                       rgba=[0.2, 0.9, 0.2, 1], friction=[0.8, 0.005, 0.0001])
        g.mass = float(mass)
    spec.option.timestep = PHYSICS_DT
    return spec.compile()


def _trapezoid(v_max: float, a_max: float):
    """Duration and s(t) of a rest-to-rest profile over a unit distance with limits v_max, a_max."""
    if not np.isfinite(v_max) or not np.isfinite(a_max) or v_max <= 0 or a_max <= 0:
        return 0.0, (lambda t: 1.0)
    t_acc = v_max / a_max
    if a_max * t_acc * t_acc >= 1.0:          # triangle: never reaches v_max
        t_acc = math.sqrt(1.0 / a_max)
        v_peak, t_cruise = a_max * t_acc, 0.0
    else:
        v_peak, t_cruise = v_max, (1.0 - a_max * t_acc * t_acc) / v_max
    T = 2 * t_acc + t_cruise

    def s(t: float) -> float:
        if t <= 0:
            return 0.0
        if t >= T:
            return 1.0
        if t < t_acc:
            return 0.5 * a_max * t * t
        if t < t_acc + t_cruise:
            return 0.5 * a_max * t_acc * t_acc + v_peak * (t - t_acc)
        tr = T - t
        return 1.0 - 0.5 * a_max * tr * tr

    return T, s


def _rot_error(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotation vector that takes R to R_target (base frame): R_target = R(rv) @ R."""
    R_rel = R_target @ R.T
    cos = max(-1.0, min(1.0, (np.trace(R_rel) - 1.0) / 2.0))
    angle = math.acos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([R_rel[2, 1] - R_rel[1, 2], R_rel[0, 2] - R_rel[2, 0], R_rel[1, 0] - R_rel[0, 1]])
    n = np.linalg.norm(axis)
    if n < 1e-12:    # angle ~ pi: axis from the symmetric part
        w, i = np.linalg.eigh(R_rel)
        axis = i[:, np.argmax(w)]
        return axis * angle
    return axis / n * angle


class SimFuture:
    """Stand-in for franky.BoolFuture.  In non-realtime mode ``wait()`` advances the simulation."""

    def __init__(self, robot: "SimRobot") -> None:
        self._robot = robot
        self._ev = threading.Event()
        self._val = False

    def _set(self, val: bool) -> None:
        self._val = bool(val)
        self._ev.set()

    def done(self) -> bool:
        return self._ev.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        if self._ev.is_set():
            return True
        if self._robot._realtime or timeout == 0.0:
            return self._ev.wait(timeout)
        deadline = None if timeout is None else self._robot.sim_time + timeout
        while not self._ev.is_set():
            if deadline is not None and self._robot.sim_time >= deadline:
                return False
            self._robot.step(self._robot.control_dt)
        return True

    def get(self) -> bool:
        self.wait()
        return self._val


class _GripperCmd:
    def __init__(self, width: float, speed: float, force: float, grasp: bool, eps_in: float, eps_out: float,
                 fut: SimFuture, w_cmd: float) -> None:
        self.width, self.speed, self.force, self.grasp = width, speed, force, grasp
        self.eps_in, self.eps_out, self.fut = eps_in, eps_out, fut
        self.w_cmd = w_cmd          # ramped commanded width
        self.direction = 1.0 if width >= w_cmd else -1.0
        self.stall_t: Optional[float] = None
        self.t_ramp_done: Optional[float] = None


# --------------------------------------------------------------------------------------
# SimRobot
# --------------------------------------------------------------------------------------
_INSTABILITY_WARNINGS = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                         mujoco.mjtWarning.mjWARN_BADQACC)


class SimRobot:
    """Drop-in stand-in for FrankaArm backed by MuJoCo (see module docstring)."""

    def __init__(self, scene_path: str = SCENE_PATH, realtime: bool = False, verbose: bool = True,
                 servo_dt: float = 1.0 / 30.0, step_callback: Optional[Callable[["SimRobot"], None]] = None,
                 control_dt: float = 1.0 / 60.0, extra_assets: Optional[Sequence[str]] = None,
                 extra_bodies: Optional[Sequence[tuple]] = None) -> None:
        self.verbose = verbose
        self.model = build_model(scene_path, extra_assets=extra_assets, extra_bodies=extra_bodies)
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        self._lock = threading.RLock()
        self._realtime = realtime
        self._rt_thread: Optional[threading.Thread] = None
        self._rt_running = False
        self.servo_dt = float(servo_dt)       # sim time advanced per servo() call (non-realtime mode)
        self.control_dt = float(control_dt)   # chunk size of blocking loops (step_callback cadence)
        self.step_callback = step_callback    # called after every step() (viewer sync, pacing)
        self.servo_tau = 0.05                 # impedance-mode first-order time constant [s]
        self.log: list[str] = []

        m = self.model
        self.arm_joints = [m.joint(f"fr3_joint{i}").id for i in range(1, 8)]
        self.arm_qadr = np.array([m.jnt_qposadr[j] for j in self.arm_joints])
        self.arm_dadr = np.array([m.jnt_dofadr[j] for j in self.arm_joints])
        self.arm_act = np.array([m.actuator(f"fr3_joint{i}").id for i in range(1, 8)])
        self.q_min = m.jnt_range[self.arm_joints, 0] + JOINT_LIMIT_MARGIN
        self.q_max = m.jnt_range[self.arm_joints, 1] - JOINT_LIMIT_MARGIN
        self.ee_site = m.site("ee_site").id
        self.finger_qadr = np.array([m.jnt_qposadr[m.joint("hand/finger_joint1").id],
                                     m.jnt_qposadr[m.joint("hand/finger_joint2").id]])
        self.grip_act = m.actuator("hand/actuator8").id
        self._grip_forcerange0 = m.actuator_forcerange[self.grip_act].copy()

        self._ip: Optional[str] = None
        self._robot_dynamics = 1.0
        self._servo_dynamics = 1.0
        self.servo_mode = "impedance"
        self.servo_params: Dict[str, Any] = dict(
            translational_stiffness=DEFAULT_K_TRANS, rotational_stiffness=DEFAULT_K_ROT,
            translational_error_clip=0.03, rotational_error_clip=math.radians(10.0),
            max_delta_tau=1.0, posture_stiffness=DEFAULT_POSTURE_STIFFNESS,
            tau_frac=DEFAULT_TAU_FRAC, tau_monitor=False,   # accepted for interface parity; not modelled
        )
        self._q_cmd = HOME_Q.copy()
        self._traj: Optional[Dict[str, Any]] = None
        self._servo_ref: Optional[np.ndarray] = None
        self.posture_pull: Optional[Tuple[Tuple[int, ...], float]] = None   # set_posture_pull(): None = legacy all-joint pull
        self.posture_pull_calls: list = []
        self._servo_ref_t = 0.0
        self._gripper: Optional[_GripperCmd] = None
        self._gripper_future: Optional[SimFuture] = None   # last command's future (gripper_wait)
        self._w_cmd = GRIPPER_MAX_WIDTH
        self._errors: list[str] = []
        self._pose_dyn_warned = False
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))
        # nominal camera poses (what get_rgbd reports); set_camera_jitter() moves the TRUE cameras away from them
        self._cam_nominal = {m.camera(i).name: (m.cam_pos[i].copy(), m.cam_quat[i].copy()) for i in range(m.ncam)}
        self.camera_jitter: Dict[str, Dict[str, float]] = {}
        self.extra_assets = [os.path.abspath(a) for a in (extra_assets or [])]
        self.asset_names = [mujoco.MjSpec.from_file(a).modelname for a in self.extra_assets]
        self.asset_positions: Dict[str, np.ndarray] = {}    # name -> base-frame pos applied in reset()
        self.reset()

    # ----- helpers --------------------------------------------------------------------
    def _say(self, msg: str) -> None:
        self.log.append(msg)
        if self.verbose:
            print(f"[SimRobot] {msg}")

    def reset(self, q: Sequence[float] = HOME_Q, gripper_width: float = GRIPPER_MAX_WIDTH) -> None:
        """Put the arm at ``q`` (default: ready pose), fingers at ``gripper_width``, objects at their XML poses."""
        with self._lock:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self.arm_qadr] = np.asarray(q, dtype=float).reshape(7)
            self.data.qpos[self.finger_qadr] = gripper_width / 2.0
            self._q_cmd = np.asarray(q, dtype=float).reshape(7).copy()
            self._w_cmd = float(gripper_width)
            self._traj = self._servo_ref = self._gripper = None
            self._apply_ctrl()
            for name, pos in getattr(self, "asset_positions", {}).items():
                self._place_body(f"{name}/{name}_free", pos)
            mujoco.mj_forward(self.model, self.data)

    def _place_body(self, joint_name: str, pos: Sequence[float], quat_wxyz: Sequence[float] = (1, 0, 0, 0)) -> None:
        j = self.model.joint(joint_name)
        a, da = self.model.jnt_qposadr[j.id], self.model.jnt_dofadr[j.id]
        self.data.qpos[a:a + 3] = np.asarray(pos, dtype=float).reshape(3)
        self.data.qpos[a + 3:a + 7] = quat_wxyz
        self.data.qvel[da:da + 6] = 0.0

    def place_asset(self, name: str, pos: Sequence[float], quat_wxyz: Sequence[float] = (1, 0, 0, 0)) -> None:
        """Put an attached asset (its origin = base) at ``pos`` now; remembered and re-applied on reset()."""
        with self._lock:
            self.asset_positions[name] = np.asarray(pos, dtype=float).reshape(3)
            self._place_body(f"{name}/{name}_free", pos, quat_wxyz)
            mujoco.mj_forward(self.model, self.data)

    def place_fixed_body(self, body_id: int, pos: Sequence[float]) -> None:
        """Move a fixed (jointless) body such as a marker to ``pos`` now, under the physics lock: a bare
        ``model.body_pos`` write plus ``mj_forward`` from a request thread races the stepping thread's
        ``mj_step`` and has crashed inside libmujoco."""
        with self._lock:
            self.model.body_pos[body_id] = np.asarray(pos, dtype=float).reshape(3)
            mujoco.mj_forward(self.model, self.data)

    @property
    def sim_time(self) -> float:
        return float(self.data.time)

    def ee_pose(self) -> np.ndarray:
        """Current EE pose (O_T_EE) from the EE site."""
        with self._lock:
            T = np.eye(4)
            T[:3, :3] = self.data.site_xmat[self.ee_site].reshape(3, 3)
            T[:3, 3] = self.data.site_xpos[self.ee_site]
            return T

    def ext_force(self) -> np.ndarray:
        """External contact force on the hand (hand + fingers) [N], world frame, from MuJoCo's cfrc_ext.

        Includes forces transmitted through a held object (its weight, and the reaction when it is pressed
        onto something), like the real arm's O_F_ext_hat_K."""
        with self._lock:
            return self._ext_force_locked()

    def _ext_force_locked(self) -> np.ndarray:
        m, d = self.model, self.data
        mujoco.mj_rnePostConstraint(m, d)
        f = np.zeros(3)
        for name in ("hand/hand", "hand/left_finger", "hand/right_finger"):
            f += d.cfrc_ext[m.body(name).id][3:6]
        return f

    def body_pos(self, name: str) -> np.ndarray:
        with self._lock:
            return self.data.xpos[self.model.body(name).id].copy()

    def _fk(self, q: np.ndarray):
        """Pose and 6x7 EE-site Jacobian at arm configuration ``q`` (scratch MjData)."""
        d = self._ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.arm_qadr] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        mujoco.mj_jacSite(self.model, d, self._jacp, self._jacr, self.ee_site)
        J = np.vstack([self._jacp[:, self.arm_dadr], self._jacr[:, self.arm_dadr]])
        return d.site_xpos[self.ee_site].copy(), d.site_xmat[self.ee_site].reshape(3, 3).copy(), J

    def _ik_step(self, q: np.ndarray, T_target: np.ndarray, pos_clip: float = np.inf, rot_clip: float = np.inf,
                 max_dq: Optional[np.ndarray] = None, gain: float = 1.0, damping: float = 0.02,
                 posture_gain=0.0):
        """One damped-least-squares step toward ``T_target``. Returns (q_new, pos_err, rot_err)."""
        p, R, J = self._fk(q)
        e_p = T_target[:3, 3] - p
        e_r = _rot_error(T_target[:3, :3], R)
        pos_err, rot_err = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
        if pos_err > pos_clip:
            e_p *= pos_clip / pos_err
        if rot_err > rot_clip:
            e_r *= rot_clip / rot_err
        e = np.concatenate([e_p, e_r]) * gain
        W = np.diag([1, 1, 1, 0.3, 0.3, 0.3])     # rotation errors weighted lower (rad vs m)
        Jw = W @ J
        dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + damping ** 2 * np.eye(6), W @ e)
        if np.any(np.asarray(posture_gain) > 0):          # scalar, or a per-joint vector (set_posture_pull)
            N = np.eye(7) - np.linalg.pinv(J) @ J
            dq += N @ (np.asarray(posture_gain) * (HOME_Q - q))
        if max_dq is not None:
            scale = np.max(np.abs(dq) / max_dq)
            if scale > 1.0:
                dq /= scale
        q_new = np.clip(q + dq, self.q_min, self.q_max)
        return q_new, pos_err, rot_err

    def solve_ik(self, T_target: np.ndarray, q0: Optional[np.ndarray] = None, iters: int = 200,
                 pos_tol: float = 1e-4, rot_tol: float = 1e-3) -> np.ndarray:
        """Iterate the IK to convergence; raise ValueError if the target is unreachable."""
        T_target = as_pose_matrix(T_target)
        q = (self._q_cmd if q0 is None else np.asarray(q0, dtype=float)).copy()
        for _ in range(iters):
            q, pe, re_ = self._ik_step(q, T_target, posture_gain=0.02)
            if pe < pos_tol and re_ < rot_tol:
                return q
        _, pe, re_ = self._ik_step(q, T_target)
        raise ValueError(f"IK did not converge: pos err {pe * 1e3:.2f} mm, rot err {math.degrees(re_):.2f} deg "
                         f"(target unreachable or at a joint limit)")

    # ----- lifecycle ------------------------------------------------------------------
    def connect(self, ip: str = ROBOT_IP, relative_dynamics_factor: float = 0.1,
                collision_torque_nm: float = DEFAULT_COLLISION_TORQUE_NM,
                collision_force_n: float = DEFAULT_COLLISION_FORCE_N, with_gripper: bool = True) -> "SimRobot":
        self._ip = ip
        self._robot_dynamics = float(relative_dynamics_factor)
        self._say(f"connect(ip={ip}) [SIM, NO NETWORK] dyn={relative_dynamics_factor} "
                  f"collision={collision_torque_nm} Nm / {collision_force_n} N (collision limits not modelled)")
        if self._realtime and self._rt_thread is None:
            self._rt_running = True
            self._rt_thread = threading.Thread(target=self._rt_loop, daemon=True, name="sim-physics")
            self._rt_thread.start()
        return self

    @property
    def connected(self) -> bool:
        return self._ip is not None

    def set_dynamics(self, factor: float) -> None:
        self._robot_dynamics = float(factor)

    def posture_pull_torque(self, n_joints: int) -> float:
        frac = float(self.servo_params.get("tau_frac") or 1.0)
        return POSTURE_TORQUE_SHARE * frac * float(FR3_TAU_MAX.min()) / math.sqrt(max(int(n_joints), 1))

    def set_posture_pull(self, joints, stiffness: float) -> None:
        """Mirror of FrankaArm.set_posture_pull: the nullspace step of the servo IK then pulls only ``joints``
        toward HOME_Q (0.002 x stiffness per physics step, like the legacy all-joint pull), nothing when 0."""
        self.posture_pull = (tuple(int(j) for j in joints), float(stiffness))
        self.posture_pull_calls.append(self.posture_pull)

    def set_servo_dynamics(self, factor: float) -> None:
        self._servo_dynamics = float(factor)

    def close(self) -> None:
        self._rt_running = False
        if self._rt_thread is not None:
            self._rt_thread.join(timeout=1.0)
            self._rt_thread = None
        with self._lock:
            self._traj = self._servo_ref = None
        self._ip = None

    # ----- state ----------------------------------------------------------------------
    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            T = self.ee_pose()
            pos, quat = pose_to_pos_quat(T)
            return {
                "ee_pose": T,
                "ee_pos": pos,
                "ee_quat": quat,   # xyzw
                "q": self.data.qpos[self.arm_qadr].copy(),
                "dq": self.data.qvel[self.arm_dadr].copy(),
                "f_ext": self._ext_force_locked(),
                "gripper_width": self.gripper_width,
                "robot_time": self.sim_time,
                "timestamp": time.time(),
                "has_errors": bool(self._errors),
                "errors": self.error_string(),
            }

    def error_string(self) -> str:
        return " ".join(self._errors)

    @property
    def gripper_width(self) -> float:
        with self._lock:
            return float(self.data.qpos[self.finger_qadr].sum())

    # ----- stepping -------------------------------------------------------------------
    def step(self, dt: float) -> None:
        """Advance the physics by ``dt`` seconds (rounded to whole 2 ms substeps).

        ``step_callback`` is invoked after every ``control_dt`` of simulated time (and at the end), so
        observers run at the control rate even when a caller asks for a long step (sleep, settle).
        """
        n = max(1, int(round(dt / PHYSICS_DT)))
        chunk = max(1, int(round(self.control_dt / PHYSICS_DT)))
        done = 0
        while done < n:
            k = min(chunk, n - done)
            with self._lock:
                for _ in range(k):
                    self._substep()
            done += k
            if self.step_callback is not None:
                self.step_callback(self)

    def _apply_ctrl(self) -> None:
        self.data.ctrl[self.arm_act] = self._q_cmd
        self.data.ctrl[self.grip_act] = 255.0 * min(max(self._w_cmd, 0.0), GRIPPER_MAX_WIDTH) / GRIPPER_MAX_WIDTH

    def _substep(self) -> None:
        d, t = self.data, self.sim_time
        self._advance_trajectory(t)
        self._advance_servo()
        self._advance_gripper(t)
        # gravity + Coriolis compensation on the arm (the real controller does this internally)
        d.qfrc_applied[self.arm_dadr] = d.qfrc_bias[self.arm_dadr]
        self._apply_ctrl()
        try:
            mujoco.mj_step(self.model, d)
            # MuJoCo answers a bad qpos/qvel/qacc with its own mj_resetData (arm at qpos0, i.e. NOT the commanded
            # pose, objects at their XML poses) and leaves the warning counter set; finish the job from there
            bad = [w.name[7:] for w in _INSTABILITY_WARNINGS if d.warning[w].number]
            if not bad and not np.isfinite(d.qacc).all():
                bad = ["non-finite qacc"]
        except mujoco.FatalError as exc:   # e.g. collisionTask on NaN poses: the data is already poisoned
            bad = [str(exc).splitlines()[0][:120]]
        if bad:
            self._recover_instability(", ".join(bad), t + PHYSICS_DT)

    def _recover_instability(self, detail: str, t: float) -> None:
        """The physics blew up (MuJoCo's BADQACC warning or a FatalError inside mj_step): rebuild the state in place.

        The arm goes back to the last finite commanded pose, the fingers to their commanded width, the objects to
        their reset positions, and every pending trajectory, servo reference and gripper command is dropped. The
        trial that was running is lost (the caller sees the arm standing at its last target); the server and the
        rest of the run survive. Without this one unstable step poisoned MjData with NaNs and the next collision
        query raised a FatalError that ended the whole bench run (2026-12-04, sim_corr_r1 trial 6).
        """
        d = self.data
        q = self._q_cmd if np.isfinite(self._q_cmd).all() else np.asarray(HOME_Q, dtype=float)
        w = self._w_cmd if np.isfinite(self._w_cmd) else GRIPPER_MAX_WIDTH
        mujoco.mj_resetData(self.model, d)
        for w in _INSTABILITY_WARNINGS:
            d.warning[w].number = 0
        d.time = t
        d.qpos[self.arm_qadr] = q
        d.qpos[self.finger_qadr] = w / 2.0
        self._q_cmd = np.asarray(q, dtype=float).copy()
        self._w_cmd = float(w)
        self._traj = self._servo_ref = self._gripper = None
        self._apply_ctrl()
        for name, pos in getattr(self, "asset_positions", {}).items():
            self._place_body(f"{name}/{name}_free", pos)
        mujoco.mj_forward(self.model, d)
        self.instability_resets = getattr(self, "instability_resets", 0) + 1
        msg = f"[sim] PHYSICS UNSTABLE ({detail}) at t={t:.2f}: state rebuilt at the last commanded pose, objects reset (#{self.instability_resets})"
        self.log.append(msg); print(msg, flush=True)

    def _advance_trajectory(self, t: float) -> None:
        tr = self._traj
        if tr is None:
            return
        tau = t - tr["t0"]
        if tr["kind"] == "joint":
            self._q_cmd = tr["q0"] + tr["s"](tau) * (tr["q1"] - tr["q0"])
        else:
            s = tr["s"](tau)
            T = np.eye(4)
            T[:3, 3] = tr["p0"] + s * (tr["p1"] - tr["p0"])
            T[:3, :3] = rotvec_to_matrix(tr["rv"] * s) @ tr["R0"]
            q = self._q_cmd
            for _ in range(3 if s < 1.0 else 5):
                q, _, _ = self._ik_step(q, T, posture_gain=0.02)
            self._q_cmd = q
        if tau >= tr["T"]:
            q_err = np.max(np.abs(self.data.qpos[self.arm_qadr] - self._q_cmd))
            dq = np.max(np.abs(self.data.qvel[self.arm_dadr]))
            if q_err < SETTLE_Q_TOL and dq < SETTLE_DQ_TOL:
                self._traj = None
            elif tau > tr["T"] + SETTLE_TIMEOUT:
                self._errors.append(f"motion_not_settled(q_err={q_err:.4f},dq={dq:.3f})")
                self._say(f"motion did not settle (q_err {q_err:.4f} rad, dq {dq:.3f} rad/s): blocked?")
                self._traj = None

    def _advance_servo(self) -> None:
        if self._servo_ref is None or self._traj is not None:
            return
        p = self.servo_params
        if self.servo_mode == "impedance":
            max_dq = Q_DOT_MAX * PHYSICS_DT
            if self.posture_pull is None:                 # legacy: a weak pull of every joint toward home
                pg = 0.002 * float(p.get("posture_stiffness", 0.0))
            else:                                         # teleop's clutched posture recovery: the listed joints only
                joints, k = self.posture_pull
                pg = np.zeros(7)
                pg[list(joints)] = 0.002 * k
            q, _, _ = self._ik_step(self._q_cmd, self._servo_ref, pos_clip=float(p["translational_error_clip"]),
                                    rot_clip=float(p["rotational_error_clip"]), max_dq=max_dq,
                                    gain=PHYSICS_DT / self.servo_tau, posture_gain=pg)
        else:
            eff = min(self._servo_dynamics * self._robot_dynamics, POSE_SERVO_MAX_EFFECTIVE_DYN)
            q, _, _ = self._ik_step(self._q_cmd, self._servo_ref, max_dq=Q_DOT_MAX * eff * PHYSICS_DT,
                                    gain=PHYSICS_DT / self.servo_tau)
        self._q_cmd = q

    def _advance_gripper(self, t: float) -> None:
        g = self._gripper
        if g is None:
            return
        step = g.speed * PHYSICS_DT
        if abs(g.width - g.w_cmd) <= step:
            g.w_cmd = g.width
            if g.t_ramp_done is None:
                g.t_ramp_done = t
        else:
            g.w_cmd += math.copysign(step, g.width - g.w_cmd)
        self._w_cmd = g.w_cmd
        width = float(self.data.qpos[self.finger_qadr].sum())
        vel = float(np.abs(self.data.qvel[[self.model.jnt_dofadr[self.model.joint("hand/finger_joint1").id],
                                           self.model.jnt_dofadr[self.model.joint("hand/finger_joint2").id]]]).sum())
        # stalled = the command is ahead of the fingers (pushing on something) and they do not move
        ahead = (g.w_cmd - width) * g.direction > 0.005
        stalled = vel < 2e-3 and (g.t_ramp_done is not None or ahead)
        if stalled:
            if g.stall_t is None:
                g.stall_t = t
        else:
            g.stall_t = None
        timeout = g.t_ramp_done is not None and t - g.t_ramp_done > 1.0
        if (g.stall_t is not None and t - g.stall_t > 0.05) or timeout:
            if g.grasp:
                ok = (g.width - g.eps_in) <= width <= (g.width + g.eps_out)
            else:
                ok = abs(width - g.width) < 2e-3
            self._say(f"{'gripper_grasp' if g.grasp else 'gripper_move'} done -> width={width:.4f} ok={ok}")
            self._gripper = None
            self._w_cmd = g.width if g.grasp else g.w_cmd   # a grasp keeps squeezing at the force limit
            g.fut._set(ok)

    def _rt_loop(self) -> None:
        wall0, sim0 = time.perf_counter(), self.sim_time
        while self._rt_running:
            behind = (sim0 + time.perf_counter() - wall0) - self.sim_time
            if behind >= PHYSICS_DT:
                self.step(min(behind, 0.05))
            else:
                time.sleep(0.001)

    def _run_until(self, done: Callable[[], bool], timeout: Optional[float]) -> bool:
        """Block until ``done()`` (sim time in non-realtime mode, wall clock in realtime mode)."""
        if self._realtime:
            t0 = time.time()
            while not done():
                if timeout is not None and time.time() - t0 > timeout:
                    return False
                time.sleep(0.005)
            return True
        t0 = self.sim_time
        while not done():
            if timeout is not None and self.sim_time - t0 > timeout:
                return False
            self.step(self.control_dt)
        return True

    # ----- blocking motions -----------------------------------------------------------
    def move_joints(self, q: Sequence[float], blocking: bool = True, dynamics: float = 1.0) -> None:
        q1 = np.clip(np.asarray(q, dtype=float).reshape(7), self.q_min, self.q_max)
        with self._lock:
            self._servo_ref = None
            q0 = self._q_cmd.copy()
            f = self._robot_dynamics * float(dynamics)
            delta = np.abs(q1 - q0)
            nz = delta > 1e-9
            v = np.min(Q_DOT_MAX[nz] * f / delta[nz]) if nz.any() else np.inf
            a = np.min(Q_DDOT_MAX[nz] * f / delta[nz]) if nz.any() else np.inf
            T, s = _trapezoid(v, a)
            self._traj = dict(kind="joint", t0=self.sim_time, T=T, s=s, q0=q0, q1=q1)
        self._say(f"move_joints(blocking={blocking}, dyn={f:.3f}) -> {np.round(q1, 4).tolist()} ({T:.2f} s)")
        if blocking:
            self.wait()

    def move_ee(self, pose: PoseLike, blocking: bool = True, dynamics: float = 1.0) -> None:
        T1 = as_pose_matrix(pose)
        with self._lock:
            self._servo_ref = None
            self.solve_ik(T1)   # raises if unreachable, before anything moves
            p0, R0, _ = self._fk(self._q_cmd)
            rv = _rot_error(T1[:3, :3], R0)
            dp, dth = float(np.linalg.norm(T1[:3, 3] - p0)), float(np.linalg.norm(rv))
            f = self._robot_dynamics * float(dynamics)
            v = min(CART_V_MAX * f / dp if dp > 1e-9 else np.inf, CART_W_MAX * f / dth if dth > 1e-9 else np.inf)
            a = min(CART_A_MAX * f / dp if dp > 1e-9 else np.inf, CART_WD_MAX * f / dth if dth > 1e-9 else np.inf)
            T, s = _trapezoid(v, a)
            self._traj = dict(kind="cart", t0=self.sim_time, T=T, s=s, p0=p0, p1=T1[:3, 3].copy(), R0=R0, rv=rv)
        pos, quat = pose_to_pos_quat(T1)
        self._say(f"move_ee(blocking={blocking}, dyn={f:.3f}) -> pos={np.round(pos, 4).tolist()} "
                  f"quat={np.round(quat, 4).tolist()} ({T:.2f} s)")
        if blocking:
            self.wait()

    def home(self, blocking: bool = True, dynamics: float = 1.0) -> None:
        self._say(f"home(dynamics={dynamics})")
        self.move_joints(HOME_Q, blocking=blocking, dynamics=dynamics)

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._run_until(lambda: self._traj is None, timeout)

    def is_moving(self) -> bool:
        return self._traj is not None or self._servo_ref is not None

    # ----- streaming ------------------------------------------------------------------
    def configure_servo(self, mode: str = "impedance", **params: Any) -> None:
        if mode not in SERVO_MODES:
            raise ValueError(f"servo mode must be one of {SERVO_MODES}, got {mode!r}")
        if self._servo_ref is not None:
            raise RuntimeError("configure_servo() while a tracking controller is running: call stop() first")
        self.servo_mode = mode
        unknown = set(params) - set(self.servo_params)
        if unknown:
            raise ValueError(f"unknown servo params {sorted(unknown)}")
        self.servo_params.update(params)

    def servo(self, pose: PoseLike, dynamics: Optional[float] = None) -> None:
        """Non-blocking Cartesian reference (see module docstring).  Non-realtime: advances ``servo_dt``."""
        T = as_pose_matrix(pose)
        with self._lock:
            if self._traj is not None:
                self._traj = None   # a streamed reference preempts a running motion, as on the real arm
            if self.servo_mode == "pose":
                T = clamp_pose_toward(T, self.ee_pose(), POSE_SERVO_MAX_STEP_M, POSE_SERVO_MAX_STEP_RAD)
                dyn = self._servo_dynamics if dynamics is None else float(dynamics)
                cap = POSE_SERVO_MAX_EFFECTIVE_DYN / max(self._robot_dynamics, 1e-6)
                if dyn > cap and not self._pose_dyn_warned:
                    self._say(f"pose-mode servo: dyn {dyn:.3f} exceeds the effective cap; clamping to {cap:.3f}")
                    self._pose_dyn_warned = True
            self._servo_ref = T
        if not self._realtime:
            self.step(self.servo_dt)

    # ----- gripper --------------------------------------------------------------------
    def _gripper_cmd(self, width: float, speed: float, force: float, grasp: bool, eps_in: float, eps_out: float):
        fut = SimFuture(self)
        with self._lock:
            if self._gripper is not None:
                self._gripper.fut._set(False)   # a new command preempts the running one
            width = min(max(float(width), 0.0), GRIPPER_MAX_WIDTH)
            fr = 2.0 * min(float(force), GRIPPER_MAX_FORCE) if grasp else 2.0 * GRIPPER_MAX_FORCE
            self.model.actuator_forcerange[self.grip_act] = (-fr, fr)
            self._gripper = _GripperCmd(width, max(float(speed), 1e-4), float(force), grasp, eps_in, eps_out,
                                        fut, self._w_cmd)
            self._gripper_future = fut
        return fut

    def gripper_move(self, width: float, speed: float = GRIPPER_SPEED) -> SimFuture:
        self._say(f"gripper_move(width={width}, speed={speed}) [background]")
        return self._gripper_cmd(width, speed, GRIPPER_MAX_FORCE, False, 0.0, 0.0)

    def gripper_grasp(self, width: float, force: float = 20.0, speed: float = GRIPPER_SPEED,
                      epsilon_inner: float = 0.005, epsilon_outer: float = 0.08) -> SimFuture:
        self._say(f"gripper_grasp(width={width}, force={force} N, speed={speed}) [background]")
        return self._gripper_cmd(width, speed, force, True, epsilon_inner, epsilon_outer)

    def gripper_open(self, speed: float = GRIPPER_SPEED) -> SimFuture:
        return self.gripper_move(GRIPPER_MAX_WIDTH, speed)

    def gripper_wait(self, timeout: Optional[float] = None) -> Optional[bool]:
        fut = self._gripper_future
        if fut is None or not fut.wait(timeout):
            return None
        return bool(fut.get())

    # ----- safety ---------------------------------------------------------------------
    def stop(self) -> None:
        """Stop motions and reference streaming; hold the current joint positions; stop the gripper."""
        with self._lock:
            self._say("stop()")
            self._traj = self._servo_ref = None
            self._q_cmd = np.clip(self.data.qpos[self.arm_qadr].copy(), self.q_min, self.q_max)
            if self._gripper is not None:
                self._w_cmd = self._gripper.w_cmd
                self._gripper.fut._set(False)
                self._gripper = None
            self._apply_ctrl()

    def recover(self) -> bool:
        self._say("recover() -> clearing errors")
        with self._lock:
            self._errors.clear()
        return True

    # ----- rendering ------------------------------------------------------------------
    def _renderer(self, width: int, height: int) -> "mujoco.Renderer":
        key = (width, height)
        if not hasattr(self, "_renderers"):
            self._renderers: Dict[tuple, mujoco.Renderer] = {}
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=height, width=width)
        return self._renderers[key]

    def render(self, camera: str = "scene_cam", width: int = 1280, height: int = 720) -> np.ndarray:
        """Offscreen RGB render (H x W x 3 uint8) from a named scene camera via mujoco.Renderer.

        All renders run on one worker thread: an EGL context can be current in a single thread only, so a server
        whose request handlers and episode recorder both render would otherwise hit EGL_BAD_ACCESS on every call
        from the second thread."""
        if threading.current_thread() is getattr(self, "_render_thread", None):
            return self._render_here(camera, width, height)
        with _RENDER_INIT_LOCK:                      # two first-time callers must not each start a worker
            if not hasattr(self, "_render_q"):
                self._render_q: "queue.Queue" = queue.Queue()
                self._render_thread = threading.Thread(target=self._render_worker, name="sim-render", daemon=True)
                self._render_thread.start()
        done = threading.Event()
        box: Dict[str, Any] = {}
        self._render_q.put((camera, width, height, box, done))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box["rgb"]

    def _render_worker(self) -> None:
        while True:
            camera, width, height, box, done = self._render_q.get()
            try:
                box["rgb"] = self._render_here(camera, width, height)
            except Exception as exc:  # noqa: BLE001 - handed back to the caller
                box["error"] = exc
            done.set()

    def _render_here(self, camera: str, width: int, height: int) -> np.ndarray:
        with self._lock:
            r = self._renderer(width, height)
            r.disable_depth_rendering()
            r.update_scene(self.data, camera=camera)
            return r.render().copy()

    def camera_resolution(self, camera: str) -> tuple:
        cid = self.model.camera(camera).id
        w, h = (int(v) for v in self.model.cam_resolution[cid])
        return (w, h) if w > 0 and h > 0 else (640, 480)

    def camera_intrinsics(self, camera: str) -> np.ndarray:
        """3x3 pinhole K for the camera's resolution (square pixels, principal point at the centre)."""
        w, h = self.camera_resolution(camera)
        fovy = math.radians(float(self.model.cam_fovy[self.model.camera(camera).id]))
        f = (h / 2.0) / math.tan(fovy / 2.0)
        return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])

    def camera_extrinsics(self, camera: str, nominal: bool = True, data: Optional["mujoco.MjData"] = None) -> np.ndarray:
        """4x4 T_cam_base (OpenCV convention: camera +z forward, +y down) mapping camera -> base frame.

        ``nominal=True`` (what get_rgbd reports) uses the camera's nominal pose relative to its parent body, as
        a calibrated real system believes it; after set_camera_jitter() the true pose differs. ``data`` evaluates
        the pose on a snapshot (``mj_copyData``) instead of the live state."""
        with self._lock:
            m, d = self.model, (self.data if data is None else data)
            cid = m.camera(camera).id
            if nominal:
                pos0, quat0 = self._cam_nominal[m.camera(cid).name]
                bid = m.cam_bodyid[cid]
                Rb, pb = d.xmat[bid].reshape(3, 3), d.xpos[bid]
                Rc = np.zeros(9)
                mujoco.mju_quat2Mat(Rc, quat0)
                R_mj = Rb @ Rc.reshape(3, 3)
                p = pb + Rb @ pos0
            else:
                R_mj = d.cam_xmat[cid].reshape(3, 3)          # MuJoCo camera: +x right, +y up, -z forward
                p = d.cam_xpos[cid].copy()
            T = np.eye(4)
            T[:3, :3] = R_mj @ np.diag([1.0, -1.0, -1.0])
            T[:3, 3] = p
            return T

    def set_camera_jitter(self, dpos_m: float, ddeg: float, rng: np.random.Generator,
                          cameras: Sequence[str] = ("shoulder", "wrist")) -> Dict[str, Dict[str, float]]:
        """Move the TRUE camera poses by a random offset (direction uniform on the sphere, magnitude uniform in
        [0, dpos_m]) and a random rotation (uniform axis, angle uniform in [0, ddeg]) from their nominal
        poses. get_rgbd keeps reporting the nominal T_cam_base, so the skill's calibration is wrong by that
        much. dpos_m = ddeg = 0 restores the nominal poses."""
        m = self.model
        out = {}
        with self._lock:
            for cam in cameras:
                cid = m.camera(cam).id
                pos0, quat0 = self._cam_nominal[cam]
                v = rng.normal(size=3)
                v = v / max(np.linalg.norm(v), 1e-9) * rng.uniform(0.0, dpos_m)
                axis = rng.normal(size=3)
                axis /= max(np.linalg.norm(axis), 1e-9)
                ang = math.radians(rng.uniform(0.0, ddeg))
                dq = np.array([math.cos(ang / 2), *(math.sin(ang / 2) * axis)])
                q = np.zeros(4)
                mujoco.mju_mulQuat(q, dq, quat0)
                m.cam_pos[cid] = pos0 + v
                m.cam_quat[cid] = q
                out[cam] = {"dpos_m": float(np.linalg.norm(v)), "ddeg": float(math.degrees(ang))}
            mujoco.mj_forward(m, self.data)
        self.camera_jitter = out
        return out

    def get_rgbd(self, camera: str = "shoulder", noise: bool = False, data: Optional["mujoco.MjData"] = None) -> Dict[str, Any]:
        """RGB-D frame: rgb HxWx3 uint8, depth HxW float32 metres (NaN = invalid), K 3x3, T_cam_base 4x4.

        Depth is the z-distance along the optical axis from the depth buffer.  With ``noise=True`` the
        sensor model in sim/depth_noise.py is applied (seeded by ``self.noise_rng``). ``data`` renders a
        snapshot of the state (see ``snapshot()``) instead of the live one.
        """
        w, h = self.camera_resolution(camera)
        with self._lock:
            d = self.data if data is None else data
            r = self._renderer(w, h)
            r.disable_depth_rendering()
            r.update_scene(d, camera=camera)
            rgb = r.render().copy()
            r.enable_depth_rendering()
            r.update_scene(d, camera=camera)
            depth = r.render().astype(np.float32).copy()
            r.disable_depth_rendering()
        zfar = float(self.model.vis.map.zfar * self.model.stat.extent)
        depth[~np.isfinite(depth) | (depth >= 0.99 * zfar) | (depth <= 0.0)] = np.nan
        if noise:
            from sim.depth_noise import add_depth_noise
            rng = getattr(self, "noise_rng", None)
            if rng is None:
                self.noise_rng = rng = np.random.default_rng(0)
            depth = add_depth_noise(depth, camera, rng)
        return {"rgb": rgb, "depth": depth, "K": self.camera_intrinsics(camera),
                "T_cam_base": self.camera_extrinsics(camera, data=data), "camera": camera}

    def snapshot(self, into: Optional["mujoco.MjData"] = None) -> "mujoco.MjData":
        """A copy of the current MjData (``mj_copyData``), for rendering the scene as it was at a frame time."""
        with self._lock:
            out = into if into is not None else mujoco.MjData(self.model)
            mujoco.mj_copyData(out, self.model, self.data)
            return out


def unproject(K: np.ndarray, T_cam_base: np.ndarray, u: float, v: float, depth: float) -> np.ndarray:
    """Pixel (u right, v down) + z-depth [m] -> xyz in the base frame."""
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError(f"invalid depth {depth!r} at pixel ({u}, {v})")
    x = (float(u) - K[0, 2]) / K[0, 0] * depth
    y = (float(v) - K[1, 2]) / K[1, 1] * depth
    p_cam = np.array([x, y, float(depth)])
    return T_cam_base[:3, :3] @ p_cam + T_cam_base[:3, 3]


def write_png(path: str, rgb: np.ndarray) -> None:
    """Minimal PNG writer (no PIL/OpenCV dependency)."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
