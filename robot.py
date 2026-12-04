"""Robot adapter for the Franka FR3 built on franky 2.0.0 (bundles libfranka 0.21.2).

Two implementations share one interface:

* ``FrankaArm`` wraps ``franky.Robot`` + ``franky.Gripper``.  Nothing touches the
  network until ``connect()`` is called, and ``franky`` is only imported there.
* ``FakeRobot`` integrates commanded targets in software and prints them, so every
  caller can be exercised without the arm (``--dry-run``).

Conventions
-----------
* Poses are 4x4 homogeneous matrices in the robot base frame (``O_T_EE``).
* Quaternions are ``[x, y, z, w]`` (franky / Eigen convention).
* Joint vectors are length-7 numpy arrays in radians.
* Rotation deltas (``drot``) are rotation vectors (axis * angle, rad) in the base frame.

franky API used (verified against the installed 2.0.0 stubs):
  Robot(ip, relative_dynamics_factor, default_torque_threshold, default_force_threshold)
  Robot.set_collision_behavior(torque_thresholds, force_thresholds)
  Robot.state -> RobotState (O_T_EE: Affine, q, dq, time: Duration)
  Robot.move(motion, asynchronous=False)   # a new move() preempts the running motion
  Robot.join_motion(timeout) / poll_motion() / stop() / recover_from_errors()
  JointMotion(target, reference_type, relative_dynamics_factor, return_when_finished)
  CartesianMotion(target: Affine, reference_type, relative_dynamics_factor, return_when_finished)
  CartesianImpedanceTrackingMotion(translational_stiffness, rotational_stiffness,
      translational_error_clip[3], rotational_error_clip[3], max_delta_tau, posture_task)
      -> set_reference(CartesianReference); torques are computed inside franky (C++), the Python side
      only gets a read-only copy via BaseTorqueMotion.register_callback(cb(state, dt, t_rel, t_abs, Torques))
  PostureTask(q, stiffness, max_torque)   # max_torque clamps the nullspace torque per joint
  !! force_constraints is NOT a clamp: franky REPLACES the computed wrench on a constrained axis with the
  !! given value (src/motion/cartesian_impedance_base.cpp: wrench_cartesian[i] = *force_constraints[i]),
  !! i.e. it commands a constant force. Never pass it for a safety bound (that mistake lunged the arm on
  !! 2026-10-28 21:51, commit 00acfa8).
  Gripper(ip).move_async(width, speed) / grasp_async(width, speed, force) -> BoolFuture
  Gripper.width
"""
from __future__ import annotations

import ipaddress
import math
import os
import queue
import threading
import time
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

ROBOT_IP = "172.16.0.2"

# Sessions coming in over the remote-access network are by definition not standing at the E-stop.
# FrankaArm.connect() refuses from such a session unless FRANKA_AT_STATION=1 says a person is there.
# FRANKA_REMOTE_NET overrides the network (CIDR) for another cell.
REMOTE_NET = ipaddress.ip_network(os.environ.get("FRANKA_REMOTE_NET", "10.168.0.0/16"))
AT_STATION_ENV = "FRANKA_AT_STATION"

#: Standard Franka "ready" configuration.
# --------------------------------------------------------------------------------------
# Cell layout (the real table, measured 2026-10-30; the sim scene is built to the same numbers)
# --------------------------------------------------------------------------------------
#: Usable tabletop in the robot base frame [m]: a rectangle beside / in front of the base, NOT the deep strip
#: ahead of it that the first sim scene assumed. z = TABLE_Z (0 until measured).
TABLE_X = (-0.20, 0.38)
TABLE_Y = (-0.10, 0.60)
TABLE_Z = 0.0
#: ChArUco calibration board on the table, base frame; its top surface is 25 mm above the table.
BOARD_XY = (0.15, 0.38)
BOARD_TOP_Z = TABLE_Z + 0.025
#: The workspace frame: the base frame yawed by WORKSPACE_YAW about z. Tasks lay out their nominal object and
#: target positions and randomisation boxes in this frame ("forward" = along the yaw, "lateral" = to its left),
#: and HOME_Q turns joint 1 by the same angle, so the arm at home faces the box centre. Chosen by
#: scripts/workspace_layout.py (max margin of the cube+target box inside TABLE_X x TABLE_Y, >= 3 cm each side):
#: yaw 77.5 deg at reach 0.405 m gives 8.2 cm on the tightest side for both tasks' boxes, with the board 8.9 cm
#: from the box centre. 0 deg / 0.45 m was the old "deep strip ahead" layout.
WORKSPACE_YAW = math.radians(0.0)      # 2026-11-29: factory home again; the table was extended ahead of and beside
WORKSPACE_REACH = 0.45                 # the base (TABLE_X/Y above are the OLD table and are re-measured next)


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def workspace_to_base(forward: float, lateral: float, z: float = 0.0, yaw: float = WORKSPACE_YAW) -> np.ndarray:
    """Workspace-frame point (forward along the yaw, lateral to its left, z up) -> base frame [m]."""
    return rot_z(yaw) @ np.array([forward, lateral, z], dtype=float)


def base_to_workspace(p: Sequence[float], yaw: float = WORKSPACE_YAW) -> np.ndarray:
    return rot_z(-yaw) @ np.asarray(p, dtype=float).reshape(3)


#: Home configuration: Franka's ready pose with joint 1 turned by WORKSPACE_YAW so the arm faces the workspace.
HOME_Q = np.array([WORKSPACE_YAW, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4])

#: EE pose at HOME_Q for an FR3 with the standard hand (base frame): the yaw-0 ready pose (EE 0.307 m ahead,
#: 0.487 m up, fingers down, EE x along base x) rotated about the base z axis by WORKSPACE_YAW, which is exact
#: because joint 1's axis is the base z axis. Only used by FakeRobot to seed its state and by the sim as a
#: reference; the real arm reports its own pose.
_HOME_POSE_YAW0 = np.array(
    [
        [1.0, 0.0, 0.0, 0.307],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.487],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
HOME_POSE = np.eye(4)
HOME_POSE[:3, :3] = rot_z(WORKSPACE_YAW) @ _HOME_POSE_YAW0[:3, :3]
HOME_POSE[:3, 3] = rot_z(WORKSPACE_YAW) @ _HOME_POSE_YAW0[:3, 3]

DEFAULT_COLLISION_TORQUE_NM = 20.0   # Franka factory default (franky's own default is 20 Nm / 30 N)
DEFAULT_COLLISION_FORCE_N = 20.0
GRIPPER_POLL_S = 0.5                 # period of FrankaArm's gripper thread: width poll at 2 Hz (never on a caller's thread)
TAU_FRAC_MAX = 2.0                   # tau_frac > 1 lets the worst-case lever-arm bound exceed the rated joint limit
GRIPPER_SPEED = 0.1                  # m/s, libfranka example value; the Hand clamps to its own maximum
GRIPPER_MAX_WIDTH = 0.08             # m, the Franka Hand fully open (its homed max_width reads a hair above)

# libfranka error classes for teleop's auto-recovery (robot.py keeps the list; teleop.py applies the policy).
# SOFT: the arm stopped itself because a contact/collision threshold tripped (franka::Errors *_reflex); the cause
# is the operator's command, recover_from_errors() clears it and the tracking motion can simply restart.
SOFT_REFLEXES = ("cartesian_reflex", "joint_reflex")
SOFT_REFLEX_SUFFIX = "_reflex"       # rule: any current error whose name ends in _reflex is soft
# HARD: everything else is a limit, a fault or a bug (joint/Cartesian position limits, velocity limits, torque
# range, communication, power, motion-generator discontinuities, instability, ...). Not auto-recovered: look at
# Desk and at the log first. The explicit list is for documentation / tests; the rule is "not *_reflex".
HARD_FAULTS = (
    "joint_position_limits_violation", "cartesian_position_limits_violation", "self_collision_avoidance_violation",
    "joint_velocity_violation", "cartesian_velocity_violation", "force_control_safety_violation",
    "tau_j_range_violation", "tau_J_range_violation", "communication_constraints_violation", "power_limit_violation",
    "instability_detected", "controller_torque_discontinuity", "start_elbow_sign_inconsistent",
    "joint_p2p_insufficient_torque_for_planning", "joint_move_in_wrong_direction",
    "max_goal_pose_deviation_violation", "max_path_pose_deviation_violation", "cartesian_velocity_profile_safety_violation",
    "joint_position_motion_generator_start_pose_invalid", "joint_motion_generator_position_limits_violation",
    "joint_motion_generator_velocity_limits_violation", "joint_motion_generator_velocity_discontinuity",
    "joint_motion_generator_acceleration_discontinuity", "cartesian_position_motion_generator_start_pose_invalid",
    "cartesian_motion_generator_elbow_limit_violation", "cartesian_motion_generator_velocity_limits_violation",
    "cartesian_motion_generator_velocity_discontinuity", "cartesian_motion_generator_acceleration_discontinuity",
    "cartesian_motion_generator_elbow_sign_inconsistent", "cartesian_motion_generator_start_elbow_invalid",
    "cartesian_motion_generator_joint_position_limits_violation", "cartesian_motion_generator_joint_velocity_limits_violation",
    "cartesian_motion_generator_joint_velocity_discontinuity", "cartesian_motion_generator_joint_acceleration_discontinuity",
    "cartesian_position_motion_generator_invalid_frame", "force_controller_desired_force_tolerance_violation",
    "cartesian_spline_motion_generator_violation", "joint_via_motion_generator_planning_joint_limit_violation",
    "base_acceleration_initialization_timeout", "base_acceleration_invalid_reading",
)
_ERROR_STRING_NOISE = {"current", "last_motion", "has_errors", "true", "false", "no", "detail", "unreadable", "fake"}


def classify_robot_errors(errors: str) -> Tuple[List[str], List[str]]:
    """Split a state ``errors`` string into (soft reflexes, hard faults) by libfranka error name.

    Uses the ``current=[...]`` part of :meth:`FrankaArm.error_string` when present (``last_motion`` is history);
    otherwise every error-looking token. Names ending in ``_reflex`` are soft, everything else (including
    unknown names, so a new libfranka error is never auto-recovered by accident) is hard. An error state
    without a recognisable name yields ``([], ["unknown"])``.
    """
    import re
    text = errors or ""
    m = re.search(r"current=\[([^\]]*)\]", text)
    scope = m.group(1) if m else text
    tokens = [tok for tok in re.findall(r"[A-Za-z][A-Za-z0-9_]+", scope)
              if tok.lower() not in _ERROR_STRING_NOISE and ("_" in tok or tok.lower().endswith("reflex"))]
    soft = [tok for tok in tokens if tok.lower().endswith(SOFT_REFLEX_SUFFIX)]
    hard = [tok for tok in tokens if not tok.lower().endswith(SOFT_REFLEX_SUFFIX)]
    if not soft and not hard and text.strip():
        hard = ["unknown"]
    return soft, hard

# FR3 Cartesian limits (libfranka rate_limiting.h / franky guide "Robot": the values franky's
# limits default to). libfranka flags a Cartesian pose command as discontinuous when the
# commanded acceleration changes by more than jerk_max * dt between two 1 ms samples.
FR3_DT = 1e-3
FR3_TRANSLATION_ACC = 9.0        # m/s^2
FR3_TRANSLATION_JERK = 4500.0    # m/s^3
FR3_ROTATION_ACC = 17.0          # rad/s^2
FR3_ROTATION_JERK = 8500.0       # rad/s^3
# Preempting a CartesianMotion restarts Ruckig from franky's *estimated* state; the mismatch with the
# previously commanded state grows with speed. The acceleration-discontinuity budget per sample is
# jerk*dt = 4.5 m/s^2 / 8.5 rad/s^2, i.e. a velocity mismatch of only 4.5 mm/s / 8.5 mrad/s at the
# switch. That mismatch is set by the robot's tracking lag, which cannot be bounded from the limits
# alone; empirically a global factor of 0.05 is clean and 0.15 trips the check, so pose-mode servo
# streaming is capped at this effective factor.
POSE_SERVO_MAX_EFFECTIVE_DYN = 0.05
# Joint-space servo (VLA joint targets at 15 Hz) runs on franky's JointImpedanceTrackingMotion: torque control with
# online references, like the Cartesian tracker the LLM policies use. Streaming JointMotions (one preempting the
# previous per tick) raised joint_motion_generator_acceleration_discontinuity on 2026-12-01 at effective dynamics
# 0.1 (pi05, step 51) and 0.05 (GR00T, step 96); torque control has no motion-generator continuity checks.
# Targets are pulled to within JOINT_SERVO_MAX_STEP_RAD of the MEASURED joints, which also bounds the spring torque
# (stiffness x 0.1 rad: 15 Nm on the big joints, 2.5-6 Nm on the wrist; FR3 ratings 87 / 12 Nm).
JOINT_SERVO_STIFFNESS = np.array([150.0, 150.0, 150.0, 150.0, 60.0, 40.0, 25.0])   # Nm/rad
JOINT_SERVO_MAX_STEP_RAD = 0.10
POSE_SERVO_MAX_STEP_M = 0.02      # pose mode: target may not be further than this from the MEASURED pose
POSE_SERVO_MAX_STEP_RAD = math.radians(5.0)

SERVO_MODES = ("impedance", "pose")

# ---- impedance servo gains and the commanded-torque budget ------------------------------------
# 4-DOF teleop defaults proven on the arm 2026-10-29 (logs/teleop_dof4_tau10_k600_1554.csv): 400 N/m / 0.5 felt
# sluggish (the clipped spring force saturated at ~4 N), 600 N/m with the full budget tracks without lunging.
DEFAULT_K_TRANS = 600.0   # N/m    (franky's own default is 500; this stack used 800 until 2026-10-28, 400 on 10-28)
DEFAULT_K_ROT = 30.0      # Nm/rad (franky's own default is 50; this stack used 50)
DEFAULT_TAU_FRAC = 1.5    # the impedance wrench may demand at most this fraction of FR3_TAU_MAX from any joint, with
                          # worst-case lever arms; > 1 because those arms are rarely all worst-case at once and
                          # libfranka's own tau_J_range_violation reflex still guards the real limit (raised 2026-10-29)
DEFAULT_POSTURE_STIFFNESS = 2.0  # nullspace posture task gain toward the start posture (0 = off); was 5
POSTURE_TORQUE_SHARE = 0.2  # part of the budget reserved for the nullspace posture task (PostureTask.max_torque)
NULLSPACE_DAMPING = 2.0     # set_posture_pull(): joint damping [Nms/rad] on the joints that are not pulled (and on all when off)

#: FR3 joint torque limits [Nm] (Franka datasheet: 87 Nm on joints 1-4, 12 Nm on joints 5-7). The robot
#: enforces them itself with a reflex stop (tau_j_range_violation); they are not a clamp.
FR3_TAU_MAX = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
#: FR3 joint velocity limits [rad/s] (Franka datasheet: 150 deg/s on joints 1-4, 301 / 240 / 301 deg/s on 5-7). The
#: robot enforces them with the joint_velocity_violation reflex (a HARD fault: teleop refuses to continue until it
#: is acknowledged in Desk); near a joint position limit the firmware's limit is lower still. Teleop's
#: joint-velocity leash (teleop.py, --dq-leash-start/--dq-leash-full) pulls the impedance reference back onto the
#: arm before a joint gets there.
FR3_DQ_MAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
#: FR3 joint position limits [rad] (libfranka rate_limiting.h constants; the reflex limits are a few mrad inside).
FR3_Q_MIN = np.array([-2.7501, -1.7918, -2.9065, -3.0481, -2.8101, -0.54092, -3.0196])
FR3_Q_MAX = np.array([2.7501, 1.7918, 2.9065, -0.1458, 2.8101, 4.5205, 3.0196])
# position-dependent velocity envelope: the limit shrinks as a joint nears its position limit, to ZERO at the limit
# (libfranka computeUpper/LowerLimitsJointVelocity, FR3 only). Per joint: offset a, gain k.
_FR3_DQ_ENV_A = np.array([0.30, 0.20, 0.20, 0.30, 0.35, 0.35, 0.35])
_FR3_DQ_ENV_K = np.array([12.0, 5.17, 7.00, 8.00, 34.0, 11.0, 34.0])


# FR3 kinematics (Craig's modified DH as published by Franka; flange 0.107 m beyond joint 7; the standard Hand's EE
# frame 0.1034 m further along z, turned -45 deg about it). Validated against 142 logged (q, O_T_EE) pairs from the
# arm on 2026-11-29: 0.06 mm / 0.12 deg worst case. Used for the teleop joint-limit guard (a Jacobian column tells
# which Cartesian push drives a given joint), never to command the arm: the robot reports its own pose.
FR3_DH = ((0.0, 0.333, 0.0), (0.0, 0.0, -math.pi / 2), (0.0, 0.316, math.pi / 2), (0.0825, 0.0, math.pi / 2),
          (-0.0825, 0.384, -math.pi / 2), (0.0, 0.0, math.pi / 2), (0.088, 0.0, math.pi / 2))   # (a, d, alpha)
FR3_FLANGE_D = 0.107
HAND_F_T_EE = np.array([[math.cos(-math.pi / 4), -math.sin(-math.pi / 4), 0.0, 0.0],
                        [math.sin(-math.pi / 4), math.cos(-math.pi / 4), 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.1034],
                        [0.0, 0.0, 0.0, 1.0]])


def _dh(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
    return np.array([[ct, -st, 0.0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0.0, 0.0, 0.0, 1.0]])


def fr3_fk(q, F_T_EE: Optional[np.ndarray] = None, _frames: bool = False):
    """EE pose (4x4, base frame) at joint positions ``q``; ``F_T_EE`` defaults to the standard Hand's EE frame."""
    q = np.asarray(q, dtype=float).reshape(7)
    T = np.eye(4)
    frames = [T]
    for (a, d, alpha), th in zip(FR3_DH, q):
        T = T @ _dh(a, d, alpha, th)
        frames.append(T)
    T = T @ _dh(0.0, FR3_FLANGE_D, 0.0, 0.0) @ (HAND_F_T_EE if F_T_EE is None else F_T_EE)
    return (T, frames) if _frames else T


def fr3_jacobian(q, F_T_EE: Optional[np.ndarray] = None) -> np.ndarray:
    """Geometric (zero) Jacobian 6x7 at the EE point in the base frame: rows 0-2 linear, 3-5 angular, so that
    ``J @ dq`` is the EE twist and ``J.T @ wrench`` the joint torques of a Cartesian wrench at the EE."""
    T_ee, frames = fr3_fk(q, F_T_EE, _frames=True)
    p = T_ee[:3, 3]
    J = np.zeros((6, 7))
    for i in range(7):
        z = frames[i + 1][:3, 2]           # joint i rotates about the z axis of frame i (modified DH: after its own transform)
        o = frames[i + 1][:3, 3]
        J[:3, i] = np.cross(z, p - o)
        J[3:, i] = z
    return J


def fr3_joint_velocity_limits(q) -> Tuple[np.ndarray, np.ndarray]:
    """(lower, upper) joint velocity limits [rad/s] at joint positions ``q`` (lower <= 0 <= upper), libfranka's
    FR3 position-dependent envelope: ``upper = min(DQ_MAX, max(0, -a + sqrt(k * (q_max - q))))`` and the mirror
    image for lower. Far from the position limits they equal +-FR3_DQ_MAX; within ~0.3 rad of a limit they
    collapse, and the joint_velocity_violation reflex (a hard fault) fires on any speed toward the limit beyond
    them. Used by teleop's joint-velocity leash."""
    q = np.asarray(q, dtype=float).reshape(7)
    upper = np.minimum(FR3_DQ_MAX, np.maximum(0.0, -_FR3_DQ_ENV_A + np.sqrt(np.maximum(0.0, _FR3_DQ_ENV_K * (FR3_Q_MAX - q)))))
    lower = np.maximum(-FR3_DQ_MAX, np.minimum(0.0, _FR3_DQ_ENV_A - np.sqrt(np.maximum(0.0, _FR3_DQ_ENV_K * (q - FR3_Q_MIN)))))
    return lower, upper
#: Worst-case row sums of |J^T| for the EE (O_T_EE) Jacobian over the whole FR3 joint range. With a per-axis
#: box bound |F_k| <= F_axis [N], |M_k| <= M_axis [Nm] on the Cartesian wrench, joint i can be asked for
#: at most  |tau_i| <= F_axis * FR3_LEVER_TRANS[i] + M_axis * FR3_LEVER_ROT[i]  in any configuration.
#: Sampled from the MuJoCo Menagerie FR3 + hand model in sim/ (200k uniform configurations, 2026-10-28)
#: and rounded up; tests/test_torque_bounds.py re-samples the model and checks these are never exceeded.
FR3_LEVER_TRANS = np.array([1.35, 1.65, 1.23, 1.09, 0.40, 0.40, 0.01])   # [m]
FR3_LEVER_ROT = np.array([1.00, 1.42, 1.74, 1.74, 1.74, 1.74, 1.74])     # [-]


def wrench_bounds_for_torque_fraction(tau_frac: float, k_trans: float, k_rot: float,
                                      trans_clip: float, rot_clip: float, posture_share: float = 0.0):
    """Per-axis Cartesian force/moment bounds [N, Nm] such that the impedance *spring* wrench cannot
    demand more than ``(1 - posture_share) * tau_frac * FR3_TAU_MAX`` from any joint, in any configuration.

    franky's Cartesian impedance controller has no per-joint torque clamp and its ``force_constraints``
    parameter is a force *setpoint*, not a bound (see ``_start_tracking``). The spring wrench is bounded
    exactly by stiffness x error clip per axis, so ``FrankaArm`` enforces these bounds by shrinking the
    error clips to ``F_axis / k_trans`` and ``M_axis / k_rot``. The force/moment split follows the
    configured spring proportions, rho = (k_rot * rot_clip) / (k_trans * trans_clip), so both shrink the
    same way. Returns ``(F_axis, M_axis, binding_joint_index)``.
    """
    if not 0.0 < tau_frac <= TAU_FRAC_MAX:
        raise ValueError(f"tau_frac must be in (0, {TAU_FRAC_MAX:g}], got {tau_frac}")
    if not 0.0 <= posture_share < 1.0:
        raise ValueError(f"posture_share must be in [0, 1), got {posture_share}")
    spring_f, spring_m = float(k_trans) * float(trans_clip), float(k_rot) * float(rot_clip)
    rho = spring_m / spring_f if spring_f > 0 else 1.0
    budget = (1.0 - posture_share) * float(tau_frac) * FR3_TAU_MAX
    per_joint = budget / (FR3_LEVER_TRANS + rho * FR3_LEVER_ROT)
    j = int(np.argmin(per_joint))
    f_axis = float(per_joint[j])
    return f_axis, rho * f_axis, j


def pose_discontinuity_budget() -> Dict[str, float]:
    """libfranka's per-sample tolerance on commanded Cartesian acceleration jumps (FR3)."""
    return {
        "acc_jump_m_s2": FR3_TRANSLATION_JERK * FR3_DT,
        "acc_jump_rad_s2": FR3_ROTATION_JERK * FR3_DT,
        "vel_mismatch_m_s": FR3_TRANSLATION_JERK * FR3_DT * FR3_DT,
        "vel_mismatch_rad_s": FR3_ROTATION_JERK * FR3_DT * FR3_DT,
    }


def clamp_pose_toward(target: np.ndarray, measured: np.ndarray, max_m: float, max_rad: float) -> np.ndarray:
    """Return ``target`` pulled to within ``max_m`` / ``max_rad`` of ``measured`` (continuity clamp)."""
    out = np.array(target, dtype=float, copy=True)
    dp = target[:3, 3] - measured[:3, 3]
    n = float(np.linalg.norm(dp))
    if n > max_m:
        out[:3, 3] = measured[:3, 3] + dp * (max_m / n)
    R_rel = target[:3, :3] @ measured[:3, :3].T
    cos = max(-1.0, min(1.0, (np.trace(R_rel) - 1.0) / 2.0))
    ang = math.acos(cos)
    if ang > max_rad and ang > 1e-9:
        axis = np.array([R_rel[2, 1] - R_rel[1, 2], R_rel[0, 2] - R_rel[2, 0], R_rel[1, 0] - R_rel[0, 1]])
        na = float(np.linalg.norm(axis))
        if na > 1e-12:
            out[:3, :3] = rotvec_to_matrix(axis / na * max_rad) @ measured[:3, :3]
    return out

PoseLike = Union[np.ndarray, Sequence[float], tuple]


# --------------------------------------------------------------------------------------
# Math helpers (no scipy dependency)
# --------------------------------------------------------------------------------------
def rotvec_to_matrix(rotvec: Sequence[float]) -> np.ndarray:
    """Rodrigues: rotation vector (axis * angle) -> 3x3 rotation matrix."""
    r = np.asarray(rotvec, dtype=float).reshape(3)
    angle = float(np.linalg.norm(r))
    if angle < 1e-12:
        return np.eye(3)
    k = r / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> quaternion [x, y, z, w] (unit, w >= 0)."""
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


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    """Quaternion [x, y, z, w] -> 3x3 rotation matrix."""
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose_to_pos_quat(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T, dtype=float)
    return T[:3, 3].copy(), matrix_to_quat(T[:3, :3])


def pos_quat_to_pose(pos: Sequence[float], quat: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(quat)
    T[:3, 3] = np.asarray(pos, dtype=float).reshape(3)
    return T


def as_pose_matrix(pose: Any) -> np.ndarray:
    """Accept a 4x4 matrix, a (pos, quat_xyzw) tuple, or a 7-vector [pos, quat_xyzw]."""
    if isinstance(pose, (tuple, list)) and len(pose) == 2:
        return pos_quat_to_pose(pose[0], pose[1])
    arr = np.asarray(pose, dtype=float)
    if arr.shape == (4, 4):
        return arr.copy()
    if arr.shape == (7,):
        return pos_quat_to_pose(arr[:3], arr[3:])
    if arr.shape == (3,):  # position only: keep caller responsible for orientation
        raise ValueError("pose needs orientation: pass 4x4, (pos, quat) or 7-vector")
    raise ValueError(f"unrecognised pose shape {arr.shape}")


def ee_delta_to_pose(current_pose: np.ndarray, dpos: Sequence[float], drot: Sequence[float]) -> np.ndarray:
    """Apply a base-frame delta to an EE pose.

    ``dpos`` [m] is added to the translation in the base frame.  ``drot`` is a rotation
    vector [rad] in the base frame, applied as ``R_new = R(drot) @ R_cur`` (i.e. the EE
    is rotated about base-frame axes, not its own axes).  This matches the usual
    "delta end-effector in world frame" action space used by teleop/policy stacks.
    """
    T = as_pose_matrix(current_pose)
    out = np.eye(4)
    out[:3, :3] = rotvec_to_matrix(drot) @ T[:3, :3]
    out[:3, 3] = T[:3, 3] + np.asarray(dpos, dtype=float).reshape(3)
    return out


# --------------------------------------------------------------------------------------
# Real robot
# --------------------------------------------------------------------------------------
class RemoteSessionError(RuntimeError):
    """connect() called from a session whose source address is on the remote network, without FRANKA_AT_STATION=1."""


def ssh_source_address(environ: Optional[Dict[str, str]] = None) -> Optional["ipaddress.IPv4Address | ipaddress.IPv6Address"]:
    """The client address of this SSH session (first field of SSH_CONNECTION), or None when not over SSH or
    the variable is not parseable."""
    env = os.environ if environ is None else environ
    raw = env.get("SSH_CONNECTION", "")
    parts = raw.split()
    if not parts:
        return None
    try:
        return ipaddress.ip_address(parts[0])
    except ValueError:
        return None


def check_at_station(environ: Optional[Dict[str, str]] = None) -> None:
    """Raise RemoteSessionError if this looks like a remote session (SSH from REMOTE_NET) and FRANKA_AT_STATION
    is not "1". Pure: reads the environment only, no network."""
    env = os.environ if environ is None else environ
    src = ssh_source_address(env)
    if src is None or src not in REMOTE_NET:
        return
    if env.get(AT_STATION_ENV, "").strip() == "1":
        return
    raise RemoteSessionError(
        f"refusing to connect to the Franka: this SSH session comes from {src} in {REMOTE_NET} (the remote network), "
        f"so nobody is known to be at the E-stop. If someone is standing at the station, run with "
        f"{AT_STATION_ENV}=1. Nothing was sent to the robot.")


class FrankaArm:
    """Thin, safety-first wrapper around franky.Robot + franky.Gripper.

    Construct it freely; nothing connects until :meth:`connect`.
    """

    def __init__(self) -> None:
        self._robot = None
        self._gripper = None
        self._franky = None
        self._ip: Optional[str] = None
        # Gripper access runs on ONE dedicated daemon thread (see _gripper_loop): it polls the width at
        # 1/gripper_poll_s, dispatches move/grasp/open commands and watches their completion. Callers only
        # ever read the cache below, so the 30 Hz servo loop can never block on the Hand's network link
        # (that poll stalled teleop for 70-130 ms about once a second until 2026-10-29).
        self._gripper_io_lock = threading.Lock()      # serialises network calls on the franky.Gripper object
        self._gripper_cache_lock = threading.Lock()   # protects the cached fields below
        self._gripper_width_cache: float = float("nan")
        self._gripper_width_t: float = 0.0            # time.time() of the last successful width read
        self._gripper_last_result: Optional[bool] = None   # outcome of the last completed command (grasp: holding?)
        self._gripper_last_error: str = ""
        self._gripper_busy: bool = False               # a command is in flight on the Hand (the width is not polled)
        self._gripper_cmds: "queue.Queue" = queue.Queue()
        self._gripper_future: Optional["GripperFuture"] = None  # latest command, for gripper_wait()
        self._gripper_thread: Optional[threading.Thread] = None
        self._gripper_stop = threading.Event()
        self.gripper_poll_s: float = GRIPPER_POLL_S
        #: a gripper command still "in flight" after this long is treated as finished: the width poll resumes and the
        #: caller's future resolves with an error. A full 80 mm travel at 0.1 m/s takes 0.8 s; 2026-12-01 a stuck
        #: future froze the width readout at 59.7 mm while the fingers were open, and the agent gave up on the Hand.
        #: 2026-12-04: a grasp that finds nothing (fingers closing on air) ran past 2.5 s, the poll resumed while
        #: libfranka was still inside the command, and the Hand answered the overlapping reads with 2.1 m "widths"
        #: (libfranka's Gripper is not safe for concurrent calls). Hence the longer timeout and the plausibility
        #: check in _read_gripper_width.
        self.gripper_cmd_timeout_s: float = 6.0
        self.gripper_read_count: int = 0          # network reads of the Hand width so far (teleop logs their timing)
        self.gripper_read_ms_last: float = 0.0    # duration of the most recent one [ms]
        self._servo_dynamics: float = 1.0
        self._robot_dynamics: float = 1.0
        # servo streaming (see servo()): "impedance" = franky CartesianImpedanceTrackingMotion with
        # set_reference() every tick (documented online-reference API, no re-planning);
        # "pose" = legacy preempt-a-CartesianMotion-per-tick with continuity clamps.
        self.servo_mode: str = "impedance"
        self.servo_params: Dict[str, Any] = dict(
            translational_stiffness=DEFAULT_K_TRANS, rotational_stiffness=DEFAULT_K_ROT,
            translational_error_clip=0.03, rotational_error_clip=math.radians(10.0),
            max_delta_tau=1.0, posture_stiffness=DEFAULT_POSTURE_STIFFNESS,
            tau_frac=DEFAULT_TAU_FRAC,   # None / 0 disables the wrench bound (franky then only has the error clips)
            tau_monitor=False,           # 1 kHz read-only callback recording peak |tau_J| per joint (debug aid)
        )
        self._tracking = None            # the live CartesianImpedanceTrackingMotion, if any
        self._posture_pull: Optional[Tuple[Tuple[int, ...], float]] = None   # set_posture_pull(): (joints, stiffness) wanted
        self._tau_bounds = None          # (F_axis, M_axis, binding_joint) of the running tracker, if bounded
        self.tau_peak = np.zeros(7)      # filled by the tau_monitor callback: max |tau_J| per joint [Nm]
        self.tau_over_budget_cycles = 0  # tau_monitor: control cycles where any |tau_J| exceeded tau_frac * FR3_TAU_MAX
        self._pose_dyn_warned = False
        self._joint_tracking = None       # the live JointImpedanceTrackingMotion of servo_joints(), if any
        self.joint_servo_stiffness = JOINT_SERVO_STIFFNESS.copy()

    # ----- lifecycle ------------------------------------------------------------------
    def connect(
        self,
        ip: str = ROBOT_IP,
        relative_dynamics_factor: float = 0.1,
        collision_torque_nm: float = DEFAULT_COLLISION_TORQUE_NM,
        collision_force_n: float = DEFAULT_COLLISION_FORCE_N,
        with_gripper: bool = True,
    ) -> "FrankaArm":
        """Open the FCI connection, set global dynamics and conservative collision limits.

        Refuses first (RemoteSessionError, before importing franky or touching the network) when the session
        is an SSH login from the remote network and FRANKA_AT_STATION=1 is not set: see check_at_station()."""
        check_at_station()
        import franky  # imported lazily so dry-run paths never load libfranka networking

        self._franky = franky
        self._ip = ip
        self._robot_dynamics = float(relative_dynamics_factor)
        self._robot = franky.Robot(
            ip,
            relative_dynamics_factor=relative_dynamics_factor,
            default_torque_threshold=collision_torque_nm,
            default_force_threshold=collision_force_n,
        )
        # Explicit, in case firmware/libfranka ignores the constructor defaults.
        self._robot.set_collision_behavior(collision_torque_nm, collision_force_n)
        if with_gripper:
            try:
                self._gripper = franky.Gripper(ip)
                self._read_gripper_width()          # one synchronous read here, off any control path
                self._start_gripper_thread()
            except Exception as exc:  # gripper is optional (e.g. no hand mounted)
                print(f"[FrankaArm] gripper unavailable: {exc}")
                self._gripper = None
        return self

    @property
    def connected(self) -> bool:
        return self._robot is not None

    def _require(self):
        if self._robot is None:
            raise RuntimeError("FrankaArm.connect() has not been called")
        return self._robot

    def set_dynamics(self, factor: float) -> None:
        """Set the global relative dynamics factor (velocity, acceleration, jerk)."""
        self._require().relative_dynamics_factor = float(factor)
        self._robot_dynamics = float(factor)

    def _motion_dynamics(self, dynamics: float) -> float:
        """Per-motion factor to hand franky for a requested ``dynamics`` (x the global factor).

        franky's ``RelativeDynamicsFactor`` must lie in (0, 1]. A request above 1 (teleop's trigger-home asks for 2.0
        = 0.2 of full dynamics at the default global 0.1) is served by raising the global factor to the effective
        value (capped at 1.0) for this motion and passing 1.0 per motion; :meth:`_restore_dynamics` puts the global
        factor back once the motion has finished (franky fixes a motion's limits when it starts).
        """
        dynamics = float(dynamics)
        if dynamics <= 1.0:
            return dynamics
        eff = min(dynamics * self._robot_dynamics, 1.0)
        self._restore_dynamics()
        self._dyn_restore = self._robot_dynamics
        self._require().relative_dynamics_factor = eff
        return 1.0

    def _restore_dynamics(self) -> None:
        old = getattr(self, "_dyn_restore", None)
        if old is not None:
            self._dyn_restore = None
            try:
                self._require().relative_dynamics_factor = old
            except Exception as exc:  # noqa: BLE001
                print(f"[FrankaArm] could not restore the global dynamics factor {old:g}: {exc}")

    # ----- state ----------------------------------------------------------------------
    def get_state(self) -> Dict[str, Any]:
        """Robot state dict. Reads ``robot.state`` (in-memory, libfranka's latest sample); the gripper width
        comes from the gripper thread's cache, so this never touches the Hand's network connection."""
        robot = self._require()
        s = robot.state
        T = np.asarray(s.O_T_EE.matrix, dtype=float)
        pos, quat = pose_to_pos_quat(T)
        return {
            "ee_pose": T,
            "ee_pos": pos,
            "ee_quat": quat,  # xyzw
            "q": np.asarray(s.q, dtype=float).reshape(7),
            "dq": np.asarray(s.dq, dtype=float).reshape(7),
            # estimated external force on the EE [N], base frame (libfranka O_F_ext_hat_K; includes a held load);
            # None when the state has no such field (test stubs)
            "f_ext": (np.asarray(s.O_F_ext_hat_K, dtype=float).reshape(6)[:3]
                      if getattr(s, "O_F_ext_hat_K", None) is not None else None),
            "gripper_width": self.gripper_width,
            "gripper_busy": self.gripper_busy,
            "gripper_width_age_s": self.gripper_width_age_s,
            "robot_time": s.time.to_sec(),
            "timestamp": time.time(),
            "has_errors": bool(robot.has_errors),
            "errors": self.error_string(),
        }

    def ext_force(self) -> np.ndarray:
        """Estimated external force on the end effector [N], base frame: franky ``O_F_ext_hat_K[:3]``.

        Includes the weight of anything held (unless the load is configured in Desk); callers zero it
        at the start of a contact search."""
        s = self._require().state
        return np.asarray(s.O_F_ext_hat_K, dtype=float).reshape(6)[:3]

    def error_string(self) -> str:
        """libfranka errors as text ('' if none).

        franky 2.0 exposes them on the state object: ``robot.state.current_errors`` and
        ``robot.state.last_motion_errors`` (franky.Errors, repr is a list of error names);
        ``Robot`` itself only has ``has_errors``.
        """
        robot = self._require()
        try:
            if not robot.has_errors:
                return ""
            st = robot.state
            cur, last = str(st.current_errors), str(st.last_motion_errors)
            parts = []
            if cur not in ("", "[]"):
                parts.append(f"current={cur}")
            if last not in ("", "[]"):
                parts.append(f"last_motion={last}")
            return " ".join(parts) or "has_errors=True (no detail)"
        except Exception as exc:  # never let diagnostics raise
            return f"<unreadable: {exc}>"

    @property
    def gripper_width(self) -> float:
        """Finger opening [m] as last read by the gripper thread (every ``gripper_poll_s``; NaN without a Hand).

        Never touches the network: the width read blocks for tens of ms, so it lives on the gripper thread.
        """
        if self._gripper is None:
            return float("nan")
        with self._gripper_cache_lock:
            return self._gripper_width_cache

    @property
    def gripper_width_age_s(self) -> float:
        """Seconds since the cached width was read (inf before the first read)."""
        with self._gripper_cache_lock:
            return time.time() - self._gripper_width_t if self._gripper_width_t else float("inf")

    @property
    def gripper_busy(self) -> bool:
        """True while a finger command is in flight on the Hand; the cached width is pre-command until it clears."""
        with self._gripper_cache_lock:
            return self._gripper_busy

    @property
    def gripper_last_error(self) -> str:
        """Error text of the last completed gripper command ('' when it succeeded)."""
        with self._gripper_cache_lock:
            return self._gripper_last_error

    @property
    def gripper_last_result(self) -> Optional[bool]:
        """Outcome of the last completed gripper command (grasp: True = object held), None if none finished."""
        with self._gripper_cache_lock:
            return self._gripper_last_result

    # ----- gripper thread -------------------------------------------------------------
    def _read_gripper_width(self) -> None:
        """One network read of the Hand width into the cache. Only the gripper thread (and connect) call this."""
        t0 = time.perf_counter()
        with self._gripper_io_lock:
            w = float(self._gripper.width)
        ms = (time.perf_counter() - t0) * 1000.0
        if not (-0.001 <= w <= GRIPPER_MAX_WIDTH + 0.01):
            # a read that overlapped a command on the Hand (2026-12-04: 2.17 m); keep the last plausible value
            raise ValueError(f"implausible gripper width {w:.3f} m (read overlapped a command?)")
        with self._gripper_cache_lock:
            self._gripper_width_cache = w
            self._gripper_width_t = time.time()
            self.gripper_read_count += 1
            self.gripper_read_ms_last = ms

    def _start_gripper_thread(self) -> None:
        if self._gripper_thread is not None and self._gripper_thread.is_alive():
            return
        self._gripper_stop.clear()
        self._gripper_thread = threading.Thread(target=self._gripper_loop, daemon=True, name="franka-gripper")
        self._gripper_thread.start()

    def _stop_gripper_thread(self, timeout: float = 1.0) -> None:
        self._gripper_stop.set()
        th = self._gripper_thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout)
        self._gripper_thread = None

    def _gripper_loop(self) -> None:
        """Gripper thread body: dispatch queued commands, watch the in-flight one, poll the width.

        The width is not polled while a command is in flight (the Hand is busy and libfranka serialises
        the connection); it is refreshed right after the command completes.
        """
        pending = None                       # (franky BoolFuture, GripperFuture) of the in-flight command
        pending_since = 0.0
        superseded: list = []                # franky futures of superseded commands, kept alive until they finish: a
        #                                      std::async future blocks in its destructor until its task ends, so
        #                                      dropping the running move's future here would stall this thread (and
        #                                      the stop it is about to send) until the Hand finished the move
        next_poll = time.monotonic()
        failures = 0
        while not self._gripper_stop.is_set():
            if superseded:
                still = []
                for f in superseded:
                    try:
                        if not f.wait(0.0):
                            still.append(f)
                    except Exception:  # noqa: BLE001
                        pass
                superseded = still
            # 1. commands: run on this thread, never on the caller's
            try:
                timeout = 0.02 if pending is not None else max(0.0, next_poll - time.monotonic())
                job = self._gripper_cmds.get(timeout=timeout)
            except queue.Empty:
                job = None
            if job is not None:
                fn, gfut = job
                if pending is not None:
                    pending[1].set(False, "superseded by a newer gripper command")
                    superseded.append(pending[0])
                    pending = None
                try:
                    with self._gripper_cache_lock:
                        self._gripper_busy = True
                    with self._gripper_io_lock:
                        new_fut = fn(self._gripper)
                    pending = (new_fut, gfut)
                    pending_since = time.monotonic()
                except Exception as exc:
                    with self._gripper_cache_lock:
                        self._gripper_busy = False
                    with self._gripper_cache_lock:
                        self._gripper_last_result, self._gripper_last_error = False, str(exc)
                    print(f"[FrankaArm] gripper command failed: {exc}")
                    gfut.set(False, str(exc))
            # 2. completion of the in-flight command -> cache + resolve the caller's future
            if pending is not None:
                ffut, gfut = pending
                try:
                    done = bool(ffut.wait(0.0))
                    result, err = (bool(ffut.get()), "") if done else (None, "")
                except Exception as exc:   # franky re-raises a failed command from get()
                    done, result, err = True, False, str(exc)
                if not done and time.monotonic() - pending_since > self.gripper_cmd_timeout_s:
                    # the Hand finishes any move or grasp within a second; a future that never resolves must not
                    # freeze the width readout (the agent reads a stale width and concludes the gripper is dead)
                    done, result = True, False
                    err = f"gripper command unfinished after {self.gripper_cmd_timeout_s:g} s; width polling resumed"
                    print(f"[FrankaArm] {err}")
                    superseded.append(ffut)
                if done:
                    with self._gripper_cache_lock:
                        self._gripper_last_result, self._gripper_last_error = result, err
                        self._gripper_busy = False
                    gfut.set(result, err or None)
                    pending = None
                    next_poll = time.monotonic()          # refresh the width right away
            # 3. periodic width poll
            if pending is None and time.monotonic() >= next_poll:
                try:
                    self._read_gripper_width()
                    failures = 0
                except Exception as exc:
                    failures += 1
                    if failures in (1, 10, 100):
                        print(f"[FrankaArm] gripper width read failed ({failures}x): {exc}")
                next_poll = time.monotonic() + self.gripper_poll_s

    def _submit_gripper(self, fn: Callable[[Any], Any]) -> "GripperFuture":
        if self._gripper is None:
            raise RuntimeError("no gripper connected")
        self._start_gripper_thread()
        gfut = GripperFuture()
        self._gripper_future = gfut
        self._gripper_cmds.put((fn, gfut))
        return gfut

    # ----- blocking motions -----------------------------------------------------------
    def move_joints(self, q: Sequence[float], blocking: bool = True, dynamics: float = 1.0) -> None:
        """Absolute joint-space move via JointMotion (Ruckig time-optimal, jerk-limited)."""
        fk = self._franky
        q = np.asarray(q, dtype=float).reshape(7)
        self._end_tracking()  # control-signal type (torque -> joint position) must not change mid-motion
        self._end_joint_tracking()
        motion = fk.JointMotion(q, fk.ReferenceType.Absolute, relative_dynamics_factor=self._motion_dynamics(dynamics))
        try:
            self._require().move(motion, asynchronous=not blocking)
        finally:
            if blocking:
                self._restore_dynamics()

    def servo_joints(self, q: Sequence[float], dynamics: Optional[float] = None) -> np.ndarray:
        """Stream a joint target (one call per control tick) to a joint impedance tracking controller.

        The first call starts a ``JointImpedanceTrackingMotion`` (torque control, stiffness
        ``joint_servo_stiffness``, franky's soft joint-limit repulsion at the FR3 limits) seeded with the measured
        joints; every call then sets its reference. No JointMotion is preempted, so libfranka's motion-generator
        discontinuity checks do not apply. The target is pulled to within JOINT_SERVO_MAX_STEP_RAD of the *measured*
        joints (bounds the spring torque). A Cartesian tracker, if running, is ended first. Returns the reference.
        ``dynamics`` is accepted for signature compatibility and ignored."""
        fk, robot = self._franky, self._require()
        q = np.asarray(q, dtype=float).reshape(7)
        if self._tracking is not None:
            self._end_tracking()
        if self._joint_tracking is not None and not robot.is_in_control:
            # the controller died (reflex, error): surface the stored exception, forget the motion
            self._joint_tracking = None
            robot.join_motion()  # raises the ControlException stored by the control thread
            raise RuntimeError("joint impedance tracking controller stopped (robot not in control)")
        measured = np.asarray(robot.state.q, dtype=float).reshape(7)
        q = measured + np.clip(q - measured, -JOINT_SERVO_MAX_STEP_RAD, JOINT_SERVO_MAX_STEP_RAD)
        if self._joint_tracking is None:
            motion = fk.JointImpedanceTrackingMotion(stiffness=np.asarray(self.joint_servo_stiffness, dtype=float),
                                                     lower_joint_limits=FR3_Q_MIN, upper_joint_limits=FR3_Q_MAX)
            motion.set_reference(fk.JointReference(q=measured))   # zero spring force at start
            robot.move(motion, asynchronous=True)
            self._joint_tracking = motion
        self._joint_tracking.set_reference(fk.JointReference(q=q))
        return q

    def _end_joint_tracking(self) -> None:
        """Ramp a running joint impedance controller down with TorqueStopMotion (as :meth:`_end_tracking`)."""
        if self._joint_tracking is None:
            return
        fk, robot = self._franky, self._require()
        self._joint_tracking = None
        try:
            if robot.is_in_control:
                robot.move(fk.TorqueStopMotion(), asynchronous=True)
            robot.join_motion()
        except Exception as exc:
            msg = str(exc).lower()
            if "preempted" in msg:
                return
            if "reflex" in msg or "aborted" in msg:
                print(f"[FrankaArm] joint tracking controller had already ended: {exc}")
                return
            raise

    def move_ee(self, pose: PoseLike, blocking: bool = True, dynamics: float = 1.0) -> None:
        """Absolute Cartesian move (base frame) via CartesianMotion."""
        fk = self._franky
        T = as_pose_matrix(pose)
        self._end_tracking()
        self._end_joint_tracking()
        motion = fk.CartesianMotion(fk.Affine(T), fk.ReferenceType.Absolute, relative_dynamics_factor=self._motion_dynamics(dynamics))
        try:
            self._require().move(motion, asynchronous=not blocking)
        finally:
            if blocking:
                self._restore_dynamics()

    def home(self, blocking: bool = True, dynamics: float = 1.0) -> None:
        """JointMotion to HOME_Q. ``dynamics`` is the per-motion factor (multiplied by the global one)."""
        self.move_joints(HOME_Q, blocking=blocking, dynamics=dynamics)

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Join the running motion. Re-raises errors from async motions (per franky docs)."""
        try:
            done = self._require().join_motion(timeout)
        except Exception:
            self._restore_dynamics()
            raise
        if done:
            self._restore_dynamics()
        return done

    def is_moving(self) -> bool:
        moving = bool(self._require().poll_motion())
        if not moving:
            self._restore_dynamics()
        return moving

    # ----- streaming ------------------------------------------------------------------
    def configure_servo(self, mode: str = "impedance", **params: Any) -> None:
        """Choose the streaming backend used by :meth:`servo` and its parameters.

        mode="impedance" (default): franky ``CartesianImpedanceTrackingMotion``. Params:
            translational_stiffness [N/m], rotational_stiffness [Nm/rad], translational_error_clip [m],
            rotational_error_clip [rad], max_delta_tau [Nm/cycle], posture_stiffness (0 disables the
            nullspace posture task), tau_frac (bound the Cartesian wrench so that no joint is asked for
            more than this fraction of FR3_TAU_MAX in any configuration; None/0 disables), tau_monitor
            (register a 1 kHz read-only callback that records tau_peak / tau_over_budget_cycles).
        mode="pose": preempt a ``CartesianMotion`` per tick (legacy). No params.
        Must be called before the first servo() (or after stop()).
        """
        if mode not in SERVO_MODES:
            raise ValueError(f"servo mode must be one of {SERVO_MODES}, got {mode!r}")
        if self._tracking is not None:
            raise RuntimeError("configure_servo() while a tracking controller is running: call stop() first")
        self.servo_mode = mode
        unknown = set(params) - set(self.servo_params)
        if unknown:
            raise ValueError(f"unknown servo params {sorted(unknown)}")
        self.servo_params.update(params)

    def servo(self, pose: PoseLike, dynamics: Optional[float] = None) -> None:
        """Non-blocking Cartesian target for 30-60 Hz streaming (see :meth:`configure_servo`).

        impedance mode (default, franky's documented online-reference API): the first call starts
        one ``CartesianImpedanceTrackingMotion`` seeded with the current pose; every later call
        only does ``motion.set_reference(CartesianReference(target))``, which the 1 kHz control
        loop picks up next cycle. No motion is re-planned, so there is no motion-generator
        discontinuity check to trip; the spring/damper (critically damped) with the error clip
        bounds the force a far target can produce. The arm is compliant while servoing.

        pose mode (legacy): each call preempts the running ``CartesianMotion`` and Ruckig restarts
        from franky's estimated state. To stay inside libfranka's discontinuity budget the target
        is clamped to within POSE_SERVO_MAX_STEP_M / _RAD of the *measured* pose and the effective
        dynamics factor is capped at POSE_SERVO_MAX_EFFECTIVE_DYN.

        Control-signal type must not change while in motion: :meth:`move_joints`/:meth:`move_ee`
        end a running tracking controller first; :meth:`stop` always does.
        """
        fk = self._franky
        robot = self._require()
        T = as_pose_matrix(pose)
        if self.servo_mode == "impedance":
            if self._tracking is not None and not robot.is_in_control:
                # the controller died (reflex, error): surface the stored exception, forget the motion
                self._tracking = None
                robot.join_motion()  # raises the ControlException stored by the control thread
                raise RuntimeError("impedance tracking controller stopped (robot not in control)")
            if self._tracking is None:
                self._end_joint_tracking()
                self._start_tracking()
            self._tracking.set_reference(fk.CartesianReference(target=fk.Affine(T)))
            return
        # ---- pose mode
        measured = np.asarray(robot.state.O_T_EE.matrix, dtype=float)
        T = clamp_pose_toward(T, measured, POSE_SERVO_MAX_STEP_M, POSE_SERVO_MAX_STEP_RAD)
        dyn = self._servo_dynamics if dynamics is None else float(dynamics)
        cap = POSE_SERVO_MAX_EFFECTIVE_DYN / max(self._robot_dynamics, 1e-6)
        if dyn > cap:
            if not self._pose_dyn_warned:
                b = pose_discontinuity_budget()
                print(f"[FrankaArm] pose-mode servo: per-motion dyn {dyn:.3f} x global {self._robot_dynamics:.3f} "
                      f"exceeds the effective cap {POSE_SERVO_MAX_EFFECTIVE_DYN}; clamping to {cap:.3f}. "
                      f"(libfranka budget per 1 ms sample: {b['acc_jump_m_s2']:.1f} m/s^2, "
                      f"{b['acc_jump_rad_s2']:.1f} rad/s^2 acceleration jump)")
                self._pose_dyn_warned = True
            dyn = cap
        motion = fk.CartesianMotion(fk.Affine(T), fk.ReferenceType.Absolute,
                                    relative_dynamics_factor=dyn, return_when_finished=False)
        robot.move(motion, asynchronous=True)

    def _start_tracking(self) -> None:
        fk, robot, p = self._franky, self._require(), self.servo_params
        kwargs = dict(
            translational_stiffness=float(p["translational_stiffness"]),
            rotational_stiffness=float(p["rotational_stiffness"]),
            translational_error_clip=np.full(3, float(p["translational_error_clip"])),
            rotational_error_clip=np.full(3, float(p["rotational_error_clip"])),
            max_delta_tau=float(p["max_delta_tau"]),
        )
        # Commanded-torque budget. franky computes tau = J^T * wrench (+ nullspace tasks) inside its C++
        # control loop and has no per-joint clamp on the task torque (TorqueSafetyParams holds only the
        # torque *rate* limit max_delta_tau and the soft joint-limit repulsion; Torques.tau_J in
        # register_callback is read-only; reactions have no torque Measure). DO NOT use force_constraints
        # for this: franky overwrites the wrench on a constrained axis with that value, i.e. it commands a
        # constant force (that lunged the arm on 2026-10-28 21:51). The spring wrench IS bounded exactly by
        # stiffness x error clip per axis, so the budget is enforced by shrinking the error clips, and the
        # nullspace posture torque by PostureTask.max_torque. Not bounded: the damping term D * velocity
        # (dissipative) and libfranka's own gravity/Coriolis compensation.
        self._tau_bounds = None
        frac = p.get("tau_frac") or None
        k_t, k_r = kwargs["translational_stiffness"], kwargs["rotational_stiffness"]
        clip_t, clip_r = float(p["translational_error_clip"]), float(p["rotational_error_clip"])
        posture_on = p.get("posture_stiffness", 0.0) > 0
        posture_max_torque = None
        if frac:
            share = POSTURE_TORQUE_SHARE if posture_on else 0.0
            f_axis, m_axis, j = wrench_bounds_for_torque_fraction(float(frac), k_t, k_r, clip_t, clip_r, share)
            clip_t_eff, clip_r_eff = min(clip_t, f_axis / k_t), min(clip_r, m_axis / k_r)
            kwargs["translational_error_clip"] = np.full(3, clip_t_eff)
            kwargs["rotational_error_clip"] = np.full(3, clip_r_eff)
            if posture_on:
                # pre-projection per-joint cap; the nullspace projector can mix joints by at most sqrt(7)
                posture_max_torque = share * float(frac) * float(FR3_TAU_MAX.min()) / math.sqrt(7.0)
            self._tau_bounds = (f_axis, m_axis, j)
            budget_j = (1.0 - share) * float(frac) * float(FR3_TAU_MAX[j])
            print(f"[FrankaArm] tau_frac={float(frac):g}: spring wrench bounded through the error clips to "
                  f"|F_axis| <= {k_t * clip_t_eff:.1f} N (clip {clip_t_eff * 1000:.1f} mm, configured {clip_t * 1000:.0f} mm), "
                  f"|M_axis| <= {k_r * clip_r_eff:.2f} Nm (clip {math.degrees(clip_r_eff):.1f} deg, configured "
                  f"{math.degrees(clip_r):.0f} deg); binding joint {j + 1}: worst-case {budget_j:.1f} of its "
                  f"{FR3_TAU_MAX[j]:.0f} Nm rating"
                  + (f"; posture max_torque {posture_max_torque:.2f} Nm" if posture_on else "")
                  + (" -- tau_frac > 1: the bound exceeds the rated limit only if every lever arm is at its "
                     "worst case at once; libfranka's tau_J_range_violation reflex remains the hard limit"
                     if float(frac) > 1.0 else ""))
        if posture_on:
            q_now = np.asarray(robot.state.q, dtype=float).reshape(7)
            kwargs["posture_task"] = fk.PostureTask(q_now, stiffness=float(p["posture_stiffness"]),
                                                    max_torque=posture_max_torque)
        assert "force_constraints" not in kwargs  # see the note above: it is a force setpoint, never a bound
        motion = fk.CartesianImpedanceTrackingMotion(**kwargs)
        if p.get("tau_monitor"):
            budget = (float(frac) if frac else 1.0) * FR3_TAU_MAX
            self.tau_peak = np.zeros(7)
            self.tau_over_budget_cycles = 0
            print("[FrankaArm] tau_monitor on: a Python callback runs in franky's 1 kHz control thread (debug aid)")

            def _monitor(state, dt, t_rel, t_abs, torques):  # read-only: Torques.tau_J has no setter
                tau = np.abs(np.asarray(torques.tau_J, dtype=float))
                np.maximum(self.tau_peak, tau, out=self.tau_peak)
                if np.any(tau > budget):
                    self.tau_over_budget_cycles += 1

            motion.register_callback(_monitor)
        # seed with the current pose so the controller starts with zero spring force (as franky's
        # CartesianImpedanceTracker helper does)
        motion.set_reference(fk.CartesianReference(target=robot.current_pose.end_effector_pose))
        robot.move(motion, asynchronous=True)
        self._tracking = motion
        if self._posture_pull is not None:        # a pull chosen before the tracker existed applies now
            self.set_posture_pull(*self._posture_pull)

    def _end_tracking(self) -> None:
        """Ramp a running impedance controller down with TorqueStopMotion (franky's documented way)."""
        if self._tracking is None:
            return
        fk, robot = self._franky, self._require()
        self._tracking = None
        try:
            if robot.is_in_control:
                robot.move(fk.TorqueStopMotion(), asynchronous=True)
            robot.join_motion()
        except Exception as exc:
            msg = str(exc).lower()
            if "preempted" in msg:
                return  # control ended abruptly before the stop was queued; nothing to ramp
            if "reflex" in msg or "aborted" in msg:
                # the controller already died with a reflex (joint_velocity_violation, ...): there is nothing
                # left to ramp down, and the fault is reported through error_string(); shutdown must complete
                print(f"[FrankaArm] tracking controller had already ended: {exc}")
                return
            raise

    def set_servo_dynamics(self, factor: float) -> None:
        """Per-motion dynamics factor for pose-mode servo() targets (multiplies the global one)."""
        self._servo_dynamics = float(factor)

    @property
    def tau_bounds(self):
        """(F_axis [N], M_axis [Nm], binding joint index) applied to the running impedance tracker, or None."""
        return self._tau_bounds

    @property
    def tau_peak_frac(self) -> np.ndarray:
        """tau_monitor result: peak |tau_J| per joint as a fraction of FR3_TAU_MAX."""
        return self.tau_peak / FR3_TAU_MAX

    # ----- gripper commands (async: queued to the gripper thread, which calls franky's *_async) ------
    def gripper_move(self, width: float, speed: float = GRIPPER_SPEED) -> "GripperFuture":
        """Move fingers to ``width`` [m] at ``speed`` [m/s]. Returns a GripperFuture (wait/get like BoolFuture)."""
        return self._submit_gripper(lambda g: g.move_async(float(width), float(speed)))

    def gripper_grasp(self, width: float, force: float = 20.0, speed: float = GRIPPER_SPEED,
                      epsilon_inner: float = 0.005, epsilon_outer: float = 0.08):
        """Grasp at ``width`` [m] with ``force`` [N]. Returns a BoolFuture (True if grasped).

        epsilon_outer=0.08 accepts any object width when grasping at width 0 (libfranka reports a
        failed grasp, and releases, if the object is outside [width-eps_inner, width+eps_outer]).
        """
        return self._submit_gripper(lambda g: g.grasp_async(float(width), float(speed), float(force),
                                                            epsilon_inner, epsilon_outer))

    def gripper_open(self, speed: float = GRIPPER_SPEED) -> "GripperFuture":
        return self._submit_gripper(lambda g: g.open_async(float(speed)))

    def gripper_stop(self) -> "GripperFuture":
        """Stop a running move/grasp where it is (libfranka Gripper::stop); the fingers hold that width."""
        return self._submit_gripper(lambda g: g.stop_async())

    def gripper_wait(self, timeout: Optional[float] = None) -> Optional[bool]:
        fut = self._gripper_future
        if fut is None:
            return None
        if not fut.wait(timeout):
            return None
        return bool(fut.get())

    # ----- safety ---------------------------------------------------------------------
    def posture_pull_torque(self, n_joints: int) -> float:
        """Per-joint torque cap [Nm] for a nullspace posture pull on ``n_joints`` joints: the posture share of the
        tau_frac budget (POSTURE_TORQUE_SHARE x tau_frac x the smallest FR3 rating), divided by the sqrt(n) by
        which the nullspace projector can mix n non-zero joint torques onto one joint."""
        frac = float(self.servo_params.get("tau_frac") or 1.0)
        return POSTURE_TORQUE_SHARE * frac * float(FR3_TAU_MAX.min()) / math.sqrt(max(int(n_joints), 1))

    def set_posture_pull(self, joints: Sequence[int], stiffness: float) -> None:
        """Retune the impedance controller's nullspace posture task while it runs (franky set_nullspace_gains,
        smoothed in the 1 kHz loop): pull the given joints (0-based) toward the start posture with ``stiffness``
        [Nm/rad] (per-joint torque capped by :meth:`posture_pull_torque`), every other joint damped only.
        ``stiffness`` 0 or no joints = damping only (NULLSPACE_DAMPING on every joint): the redundant elbow /
        wrist swivel then never moves on its own. Teleop switches this with the clutch (posture recovery while
        the grip is held, nothing otherwise). Takes effect when the tracker exists, else at its start. Needs
        configure_servo(posture_stiffness > 0): without a posture task there is nothing to retune."""
        joints = tuple(int(j) for j in joints)
        stiffness = float(stiffness)
        if any(j < 0 or j > 6 for j in joints):
            raise ValueError(f"joint indices must be 0..6, got {joints}")
        if stiffness < 0:
            raise ValueError("stiffness must be >= 0")
        self._posture_pull = (joints, stiffness)
        if self._tracking is None:
            return
        if not self.servo_params.get("posture_stiffness", 0.0) > 0:
            return                                        # no posture task in this tracker
        k = np.zeros(7)
        d = np.full(7, NULLSPACE_DAMPING)
        if stiffness > 0 and joints:
            for j in joints:
                k[j] = stiffness
                d[j] = 2.0 * math.sqrt(stiffness)        # critical for the pulled joints
        g = self._tracking.get_nullspace_gains()
        g.posture_stiffness = k
        g.posture_damping = d
        g.posture_max_torque = self.posture_pull_torque(len(joints)) if stiffness > 0 and joints else 0.0
        self._tracking.set_nullspace_gains(g)

    def stop(self) -> None:
        """Stop all running motions (and any gripper command).

        A running impedance tracking controller is ramped down with ``TorqueStopMotion`` (franky:
        ``Robot.stop()`` would end a torque controller with a ControlException instead).
        """
        robot = self._require()
        try:
            if self._tracking is not None:
                self._end_tracking()
            elif self._joint_tracking is not None:
                self._end_joint_tracking()
            else:
                robot.stop()
                self._restore_dynamics()
                try:
                    getattr(robot, "join_motion", lambda: None)()
                except Exception as exc:  # noqa: BLE001
                    if not any(w in str(exc).lower() for w in ("preempted", "stopped")):
                        raise
        finally:
            if self._gripper is not None:
                try:
                    with self._gripper_io_lock:     # may wait for an in-progress width read (tens of ms)
                        self._gripper.stop()
                except Exception as exc:
                    print(f"[FrankaArm] gripper stop failed: {exc}")

    def recover(self) -> bool:
        """Automatic error recovery (e.g. after a collision-threshold reflex).

        Also forgets the impedance tracking motion: a reflex ends the controller, so the next :meth:`servo`
        starts a fresh ``CartesianImpedanceTrackingMotion`` seeded with the current pose. Returns True when
        libfranka reports the errors cleared (the caller should re-check ``get_state()['has_errors']``).
        """
        self._tracking = None
        self._joint_tracking = None
        return bool(self._require().recover_from_errors())

    def close(self) -> None:
        try:
            if self._robot is not None and self._robot.is_in_control:
                self.stop()
        except Exception:
            pass
        self._tracking = None
        self._joint_tracking = None
        self._robot = None
        self._stop_gripper_thread()
        self._gripper = None


class GripperFuture:
    """Result of a gripper command queued to FrankaArm's gripper thread (same wait/get shape as franky.BoolFuture)."""

    def __init__(self) -> None:
        self._ev = threading.Event()
        self._val = False
        self.error: Optional[str] = None

    def set(self, val: Optional[bool], error: Optional[str] = None) -> None:
        self._val, self.error = bool(val), error
        self._ev.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._ev.wait(timeout)

    def get(self) -> bool:
        self._ev.wait()
        return self._val

    def done(self) -> bool:
        return self._ev.is_set()


# --------------------------------------------------------------------------------------
# Fake robot
# --------------------------------------------------------------------------------------
class FakeRobot:
    """Drop-in stand-in for FrankaArm. Integrates targets with a first-order lag and prints."""

    def __init__(self, verbose: bool = True, servo_alpha: float = 0.5) -> None:
        self.verbose = verbose
        self.servo_alpha = servo_alpha  # fraction of remaining error closed per servo() call
        self._ip = None
        self._q = HOME_Q.copy()
        self._dq = np.zeros(7)
        self._f_ext = np.zeros(3)        # tests set this to fake a contact
        self._pose = HOME_POSE.copy()
        self._target_pose = HOME_POSE.copy()
        self._gripper_width = 0.08
        self._gripper_cancel = threading.Event()      # gripper_stop(): interrupts the background finger motion
        self._gripper_thread: Optional[threading.Thread] = None
        self._gripper_lock = threading.Lock()
        self._t0 = time.time()
        self._errors = False
        self._moving = False
        self._servo_dynamics = 1.0
        self.servo_mode = "impedance"
        self.servo_params: Dict[str, Any] = {}
        self.posture_pull: Optional[Tuple[Tuple[int, ...], float]] = None   # last set_posture_pull() (joints, stiffness)
        self.posture_pull_calls: list = []
        self.log: list[str] = []

    def _say(self, msg: str) -> None:
        self.log.append(msg)
        if self.verbose:
            print(f"[FakeRobot] {msg}")

    # lifecycle
    def connect(self, ip: str = ROBOT_IP, relative_dynamics_factor: float = 0.1,
                collision_torque_nm: float = DEFAULT_COLLISION_TORQUE_NM,
                collision_force_n: float = DEFAULT_COLLISION_FORCE_N, with_gripper: bool = True) -> "FakeRobot":
        self._ip = ip
        self._say(f"connect(ip={ip}) [NO NETWORK] dyn={relative_dynamics_factor} "
                  f"collision={collision_torque_nm} Nm / {collision_force_n} N")
        return self

    @property
    def connected(self) -> bool:
        return self._ip is not None

    def set_dynamics(self, factor: float) -> None:
        self._say(f"set_dynamics({factor})")

    # state
    def get_state(self) -> Dict[str, Any]:
        pos, quat = pose_to_pos_quat(self._pose)
        return {
            "ee_pose": self._pose.copy(),
            "ee_pos": pos,
            "ee_quat": quat,
            "q": self._q.copy(),
            "dq": self._dq.copy(),
            "f_ext": np.asarray(self._f_ext, dtype=float).reshape(3).copy(),
            "gripper_width": self.gripper_width,
            "robot_time": time.time() - self._t0,
            "timestamp": time.time(),
            "has_errors": bool(self._errors),
            # tests set _errors to a libfranka-style string, e.g. 'current=["cartesian_reflex"]', or to True
            "errors": self._errors if isinstance(self._errors, str) else ("fake_error" if self._errors else ""),
        }

    @property
    def gripper_width(self) -> float:
        with self._gripper_lock:
            return self._gripper_width

    def ext_force(self) -> np.ndarray:
        """FakeRobot never touches anything: zero external force."""
        return np.zeros(3)

    # motions
    FAKE_MOTION_S = 0.3          # a non-blocking move_joints/move_ee reports is_moving() for this long

    def move_joints(self, q: Sequence[float], blocking: bool = True, dynamics: float = 1.0) -> None:
        q = np.asarray(q, dtype=float).reshape(7)
        self._say(f"move_joints(blocking={blocking}) -> {np.round(q, 4).tolist()}")
        self._dq = q - self._q
        self._q = q
        self._moving = not blocking
        self._motion_end = time.time() + self.FAKE_MOTION_S if not blocking else None

    def servo_joints(self, q: Sequence[float], dynamics: Optional[float] = None) -> np.ndarray:
        """FrankaArm.servo_joints stand-in: continuity clamp toward the current joints, then a non-blocking move."""
        q = np.asarray(q, dtype=float).reshape(7)
        q = self._q + np.clip(q - self._q, -JOINT_SERVO_MAX_STEP_RAD, JOINT_SERVO_MAX_STEP_RAD)
        self.move_joints(q, blocking=False)
        return q

    def move_ee(self, pose: PoseLike, blocking: bool = True, dynamics: float = 1.0) -> None:
        T = as_pose_matrix(pose)
        pos, quat = pose_to_pos_quat(T)
        self._say(f"move_ee(blocking={blocking}) -> pos={np.round(pos, 4).tolist()} quat={np.round(quat, 4).tolist()}")
        self._pose = T
        self._target_pose = T.copy()
        self._moving = not blocking
        self._motion_end = time.time() + self.FAKE_MOTION_S if not blocking else None

    def home(self, blocking: bool = True, dynamics: float = 1.0) -> None:
        self._say(f"home(blocking={blocking}, dynamics={dynamics})")
        self.move_joints(HOME_Q, blocking=blocking, dynamics=dynamics)
        self._pose = HOME_POSE.copy()
        self._target_pose = HOME_POSE.copy()

    def wait(self, timeout: Optional[float] = None) -> bool:
        self._moving = False
        return True

    def is_moving(self) -> bool:
        end = getattr(self, "_motion_end", None)
        if self._moving and end is not None and time.time() >= end:
            self._moving, self._motion_end = False, None       # the fake JointMotion has arrived
        return self._moving

    def servo(self, pose: PoseLike, dynamics: Optional[float] = None) -> None:
        """Move a fraction of the way to the target each call (stands in for Ruckig)."""
        T = as_pose_matrix(pose)
        self._target_pose = T.copy()
        a = self.servo_alpha
        new = self._pose.copy()
        new[:3, 3] = (1 - a) * self._pose[:3, 3] + a * T[:3, 3]
        # orientation: blend via rotvec of the relative rotation
        R_rel = T[:3, :3] @ self._pose[:3, :3].T
        angle = math.acos(max(-1.0, min(1.0, (np.trace(R_rel) - 1) / 2)))
        axis = np.array([R_rel[2, 1] - R_rel[1, 2], R_rel[0, 2] - R_rel[2, 0], R_rel[1, 0] - R_rel[0, 1]])
        n = np.linalg.norm(axis)
        if angle > 1e-9 and n > 1e-12:  # n == 0 with a tiny angle is trace round-off: no rotation
            axis = axis / n
            new[:3, :3] = rotvec_to_matrix(axis * angle * a) @ self._pose[:3, :3]
        self._pose = new
        self._moving = True
        pos, quat = pose_to_pos_quat(new)
        self._say(f"servo target pos={np.round(T[:3, 3], 4).tolist()} | now pos={np.round(pos, 4).tolist()} "
                  f"quat={np.round(quat, 3).tolist()}")

    def set_servo_dynamics(self, factor: float) -> None:
        self._servo_dynamics = float(factor)

    def posture_pull_torque(self, n_joints: int) -> float:
        return FrankaArm.posture_pull_torque(self, n_joints)   # same budget arithmetic (uses self.servo_params)

    def set_posture_pull(self, joints: Sequence[int], stiffness: float) -> None:
        self.posture_pull = (tuple(int(j) for j in joints), float(stiffness))
        self.posture_pull_calls.append(self.posture_pull)
        self._say(f"posture pull {'off' if not stiffness else f'on joints {[j + 1 for j in self.posture_pull[0]]} k={stiffness:g}'}")

    def configure_servo(self, mode: str = "impedance", **params: Any) -> None:
        if mode not in SERVO_MODES:
            raise ValueError(f"servo mode must be one of {SERVO_MODES}, got {mode!r}")
        self.servo_mode = mode
        self.servo_params = dict(getattr(self, "servo_params", {}), **params)
        self._say(f"configure_servo(mode={mode}, {params})")

    # gripper: emulate franky's async behaviour with a background thread
    def _gripper_bg(self, width: float, speed: float, label: str) -> "FakeFuture":
        fut = FakeFuture()

        cancel = self._gripper_cancel = threading.Event()

        def run():
            with self._gripper_lock:
                start = self._gripper_width
            dist = abs(width - start)
            dur = min(dist / max(speed, 1e-6), 10.0)
            steps = max(int(dur / 0.02), 1)
            for i in range(1, steps + 1):
                if cancel.wait(dur / steps):
                    self._say(f"{label} stopped at width={self._gripper_width:.4f}")
                    fut.set(False)
                    return
                with self._gripper_lock:
                    self._gripper_width = start + (width - start) * i / steps
            self._say(f"{label} done -> width={width:.4f}")
            fut.set(True)

        t = threading.Thread(target=run, daemon=True, name="fake-gripper")
        self._gripper_thread = t
        t.start()
        return fut

    def gripper_move(self, width: float, speed: float = 0.05) -> "FakeFuture":
        self._say(f"gripper_move(width={width}, speed={speed}) [background]")
        return self._gripper_bg(float(width), float(speed), "gripper_move")

    def gripper_grasp(self, width: float, force: float = 20.0, speed: float = 0.05,
                      epsilon_inner: float = 0.005, epsilon_outer: float = 0.05) -> "FakeFuture":
        self._say(f"gripper_grasp(width={width}, force={force} N, speed={speed}) [background]")
        return self._gripper_bg(float(width), float(speed), "gripper_grasp")

    def gripper_open(self, speed: float = 0.05) -> "FakeFuture":
        return self.gripper_move(0.08, speed)

    def gripper_stop(self) -> "FakeFuture":
        """Stop the background finger motion where it is (the real Hand holds that width)."""
        self._gripper_cancel.set()
        t = self._gripper_thread
        if t is not None:
            t.join(1.0)
        self._say(f"gripper_stop -> width={self._gripper_width:.4f}")
        fut = FakeFuture()
        fut.set(True)
        return fut

    def gripper_wait(self, timeout: Optional[float] = None) -> Optional[bool]:
        t = self._gripper_thread
        if t is None:
            return None
        t.join(timeout)
        return None if t.is_alive() else True

    # safety
    def stop(self) -> None:
        self._say("stop()")
        self._moving = False
        self._dq[:] = 0

    def recover(self) -> bool:
        self._say("recover() -> recover_from_errors()")
        self._errors = False
        return True

    def close(self) -> None:
        self._say("close()")
        self._ip = None


class FakeFuture:
    """Minimal stand-in for franky.BoolFuture."""

    def __init__(self) -> None:
        self._ev = threading.Event()
        self._val = False

    def set(self, val: bool) -> None:
        self._val = val
        self._ev.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._ev.wait(timeout)

    def get(self) -> bool:
        self._ev.wait()
        return self._val


def make_robot(dry_run: bool) -> Union[FrankaArm, FakeRobot]:
    """Factory: FakeRobot when dry_run, else an unconnected FrankaArm."""
    return FakeRobot() if dry_run else FrankaArm()


# --------------------------------------------------------------------------------------
# Self-test / demo
# --------------------------------------------------------------------------------------
def _demo(robot, hz: float = 30.0) -> None:
    robot.connect(ROBOT_IP, relative_dynamics_factor=0.1)
    st = robot.get_state()
    print("q      :", np.round(st["q"], 4).tolist())
    print("ee_pos :", np.round(st["ee_pos"], 4).tolist(), "ee_quat(xyzw):", np.round(st["ee_quat"], 4).tolist())
    print("gripper:", st["gripper_width"])

    robot.home()
    pose = robot.get_state()["ee_pose"]

    # Stream a 5 cm move in +z over 1 s at `hz`, applying base-frame deltas.
    n = int(hz)
    target = ee_delta_to_pose(pose, dpos=[0, 0, 0.05], drot=[0, 0, 0])
    dt = 1.0 / hz
    for i in range(n):
        cur = robot.get_state()["ee_pose"]
        step = ee_delta_to_pose(cur, dpos=(target[:3, 3] - cur[:3, 3]) * 0.3, drot=[0, 0, 0.002])
        robot.servo(step)
        time.sleep(dt)
    robot.stop()

    fut = robot.gripper_grasp(width=0.03, force=15.0)
    print("gripper width right after call (non-blocking):", round(robot.gripper_width, 4))
    fut.wait(5.0)
    print("gripper width after grasp:", round(robot.gripper_width, 4))
    robot.gripper_move(0.08, speed=0.1).wait(5.0)
    print("gripper width after open:", round(robot.gripper_width, 4))
    robot.recover()
    robot.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="FrankaArm adapter demo")
    ap.add_argument("--dry-run", action="store_true", help="use FakeRobot; never touches the network")
    ap.add_argument("--robot-run", action="store_true", help="connect to the real arm at %s" % ROBOT_IP)
    ap.add_argument("--ip", default=ROBOT_IP)
    args = ap.parse_args()

    if args.robot_run and not args.dry_run:
        print(f"*** REAL ROBOT at {args.ip}: brakes released, FCI active, hand on the E-stop. ***")
        ROBOT_IP = args.ip
        _demo(FrankaArm())
    else:
        if not args.dry_run:
            print("No flag given; defaulting to --dry-run. Pass --robot-run to use the arm.")
        _demo(FakeRobot())
