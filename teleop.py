"""Meta Quest controller teleop for the Franka FR3 via FrankaArm/FakeRobot/SimRobot (robot.py).

Input is the right Touch controller read through ``oculus_reader`` (``third_party/oculus_reader``): a
4x4 controller pose in the headset tracking frame plus buttons. OpenXR/Quest frame convention: x right,
y up, z backward (so forward is -z).

Operator stance (fixed, no per-session re-zero)
-----------------------------------------------
The operator stands BESIDE the robot, parallel to it, facing the direction the arm reaches at home: the
WORKSPACE frame (robot.py WORKSPACE_YAW about base z; +x of that frame is where the arm points at HOME_Q).
Hand forward = workspace +x, hand left = workspace +y, hand up = +z. The headset->base rotation is a
fixed axis map: ``BESIDE_AXIS_MAP = "x:-z,y:-x,z:y"`` for a headset recentred facing the reach direction
(base x = -headset z, base y = -headset x, base z = +headset y), and ``DEFAULT_AXIS_MAP = "x:z,y:x,z:y"``,
its 180 deg rotation, which is what the station headset's tracking frame needed on 2026-11-29. There is no
yaw re-zero any more: the joystick click is ignored and ``teleop_calib.json`` is not read (a loud warning
is printed if one exists). The Quest tracking frame's yaw is whatever the headset established at boot /
"reset view"; the alignment check (below) proves the map in force before anything is commanded and names
the map that fits if it has changed (``--axis-map``).

Controls (right controller)
---------------------------
* Side grip (RG)      clutch. Motion is applied only while held. On press the controller pose and the
                      robot EE pose are latched as the paired reference (relative-on-engage).
* A                   tap: grasp and HOLD (0 m, ``--gripper-force`` N) at full speed. Hold (> ``--gripper-tap-s``):
                      the fingers close slowly (``--gripper-jog-speed``) while A is down and STAY where they are
                      when you let go (within one jog segment); a tap then clamps from there. Ignored while
                      holding. Nothing but B opens the fingers again (not a clutch drop, not a guard trip, not
                      the stop).
* B                   tap: open to ``--open-width`` (0.08 m, the Hand's full stroke) at full speed. Hold: the
                      fingers open slowly while B is down and STAY where they are when you let go (the width is
                      then anywhere between closed and open).
                      A jog is a chain of ``--gripper-jog-segment-mm`` moves at the jog speed, each issued when
                      the previous one has completed; letting go lets the current segment finish (nothing is
                      sent). Measured on the Hand (scripts/gripper_probe1-7.py, 2026-11-29): with the arm
                      connected over FCI NOTHING interrupts a running move (stop(), a superseding move or grasp
                      all queue behind it and run after it; without the arm connection stop() lands in 0.3-2 s),
                      every move starts 0.24 s after the previous one ends (also when queued; queuing deeper
                      makes it worse), and a move reaches its target exactly. So the only controllable jog is
                      short segments with a 0.24 s pause between them; the segment length is the release
                      overshoot and the pause share is 0.24 / (segment / speed + 0.24). The tap is the primary
                      way to use the gripper; the hold is a coarse pre-shape.
* Joystick click (RJ) stop: robot.stop() and leave the loop (the software stop; the E-stop is the safety stop).
                      Until 2026-11-29 A/B were the stop and the index trigger the gripper (hold-to-close):
                      the trigger now does nothing.

Mapping
-------
Translation: d_base = R_fixed @ (ctrl_pos - ctrl_pos_at_latch) * pos_scale, applied to the EE pose
latched at engage. Never an absolute frame: the first tick after a latch has zero delta by construction.
Orientation, ``--dof 4`` (default): HELD at the EE orientation of the session's first latch (the arm is at home
then with --home-first: hand pointing down); later latches re-take only the position. Re-latching the orientation
too let the hand's sag under the impedance spring (a degree or two per grip press) accumulate across presses:
12 deg over one episode, 20 over two on 2026-12-03. The controller orientation is never read or applied.
Orientation, ``--dof 6``: relative-on-engage. R_rel_h = ctrl_rot @ ctrl_rot_at_latch^T (the change since
the latch), expressed in the base frame as R_fixed R_rel_h R_fixed^T, scaled by ``--rot-scale``. No
absolute yaw/orientation frame is applied anywhere.
The target is exponentially smoothed (``--alpha``) and its speed capped: ``--max-speed-mps`` (0.6) and
``--max-rot-speed-dps`` (150) are converted to a per-servo-tick step (speed / ``--servo-hz``: 20 mm and 5 deg
per tick at 30 Hz) and applied in the SERVO loop (``_servo_step``, after smoothing, before the leash); the
input loop never caps. ``--max-step-m`` / ``--max-step-deg`` set the per-tick step directly (legacy aliases;
not together with the speed flags). ``robot.servo()`` is called at ``--servo-hz``.
Leash (``--leash-m``, 0.03): the commanded target position may never be more than this far ahead of the
*measured* EE. Excess is held back, not dropped: the raw (hand) target keeps the full displacement and the
commanded target advances as the arm catches up, so a stalled loop or a fast hand cannot park the spring
reference far from the arm (the spring is then at its clip anyway, pulling with its maximum force).
Rotation leash (``--leash-deg``, 10): the same for orientation: the commanded orientation may never lead the
measured one by more than this (held back, not dropped). Without it a 6-DOF wrist turn wound the reference up to
33 deg ahead of the arm (station 2026-11-29 15:14) and the whole of it was released into the arm on letting go.
Both leashes and the joint-velocity leash below also run AFTER the grip is released: the frozen target keeps
pulling the arm the last few mm / deg, and that settling is leashed too (the 15:14 fault was joint 6 creeping
into its range end 20 s after the release, with nothing watching).
Joint-velocity leash (``--dq-leash-start`` 0.5, ``--dq-leash-full`` 0.8; 0 disables): every servo tick reads
the joint positions and velocities and computes each joint's velocity limit IN THE DIRECTION IT IS MOVING from
libfranka's FR3 envelope (``robot.fr3_joint_velocity_limits``: the nominal 2.62-5.26 rad/s far from a position
limit, shrinking to zero at the limit). When the fastest joint passes the start fraction of that limit the
commanded lead over the measured pose (translation and rotation, after the position leash) is scaled down
linearly, reaching zero at the full fraction, i.e. the impedance reference is placed ON the arm and the spring
stops pulling. The raw hand target is kept, so the arm resumes when the joint slows, and moving away from a
limit is never throttled (the envelope only shrinks toward it). This is what stops the
``joint_velocity_violation`` reflex (a hard fault; station 2026-11-29 14:58 and 15:07, both close in and low,
the second with the fastest joint at only 8 % of its NOMINAL limit: the position-dependent limit was the one
violated). ``dq_frac`` (fastest joint / its current limit) and ``q1..q7`` are logged per tick, ``dq_leash_count``
counts held ticks.
Joint-limit guard (``--qlim-soft-deg`` 15, ``--qlim-hard-deg`` 5, ``--qlim-push`` 0.1; 0 disables): the leashes
above can only stop pulling; they cannot say which way is out. With the arm's Jacobian (``robot.fr3_jacobian``,
DH kinematics validated against the logs) the torque the impedance spring puts on each joint is
``tau_j = J[:, j] . K lead``. For a joint within the soft margin of a position limit the component of the lead
that drives it toward the limit is scaled down (to zero at the hard margin); within the hard margin, or past
the limit, the lead is adjusted so the spring pushes the joint OUT with ``qlim_push x FR3_TAU_MAX[j]``. Station
2026-11-29 15:24: the hand was tilted from vertical to 79 deg over the session (6-DOF), which puts joint 6 at
its range end at table height; the velocity leash held it 121 ticks but the joint still drifted 6 deg past the
limit and a 0.07 rad/s twitch tripped the reflex. The status shows ``tilt`` (hand from vertical) and ``qlim``.
The same guard keeps joint 6 away from 0 and 180 deg (``--sing-soft-deg`` 12, ``--sing-hard-deg`` 6), the wrist
singularity where joints 5 and 7 line up: station 2026-11-30 10:13, at q6 = 158 deg with the orientation error
pinned at the clip, joints 5 and 7 swung against each other at 7 Hz with growing amplitude (3.3 rad/s on joint 7,
the hand hardly moving) until the E-stop; modes ``sing-hold`` / ``sing-push`` in the status and log. Inside the
soft margin the rotation leash also shrinks (to ``SING_ROT_MIN`` x ``--leash-deg`` at the hard margin), which caps
the moment that fed the swing. The margins are narrow on purpose: a vertical gripper low and close to the base
needs q6 around 160 deg on this table (10:27 run: with 30/20 the guard held the wrist for 795 ticks and the
operator could not tilt the hand).
Clutched posture recovery (``--posture-k`` 10; 0 disables): while the grip is held the controller's nullspace
posture task pulls joint 6 toward its home angle, 90 deg (runtime ``set_nullspace_gains``, capped at the posture
share of the torque budget); grip released = damping only. Station 2026-11-30 11:46: a hand roll at q6 = 171 deg
wound joint 5 to 10 deg from its stop in 20 s and nothing brought it back for 3.5 min; 12:58, with the first version
pulling joints 5/7 toward home: the arm took the branch with the base swung 80 deg and q6 at 170 (sim: the joint-6
pull takes that run's 15 s posture to q6 = 90). Status ``posture=j6``, log column ``posture_on``.
Contact leash (``--contact-n`` 8, ``--contact-full-n`` 16; 0 disables) and wrist-ring detector (``--ring-dq`` 1.0,
``--ring-reversals`` 3): both swings followed a ~15 N press of the tilted gripper on the kettle's switch (target held
15-30 mm below a hand that did not descend) and a slip. The external force estimate (``f_ext`` in the state,
``fext_n`` in the log and status) now scales the part of the position lead that pushes into the contact down to
nothing at 16 N (off while the gripper holds a load), and joint 5 or 7 reversing direction 3 times within 0.5 s at
more than 1 rad/s stops the controller through the guard path (``ring_count``; release and re-grip restarts it).

Guards
------
* Engage guard: on the first servo tick after a latch the mapped target is compared with the measured
  EE pose; if the translation error exceeds ``--engage-max-m`` (0.05) or the orientation error
  ``--engage-max-deg`` (30), the clutch is refused, the errors are printed and nothing is commanded.
* Controller-jump guard: if the raw controller pose moves more than ``--ctrl-jump-m`` (0.05) or
  ``--ctrl-jump-deg`` (20) between consecutive input ticks (60 Hz: 5 cm per tick is 3 m/s, unphysical for a
  hand), Quest tracking is treated as lost: the target is frozen where it is, the clutch dropped, the jump
  printed, and the grip must be released and re-pressed (which latches fresh at the new pose). The
  thresholds scale with the elapsed ticks when the input thread itself was late (a stalled loop must not
  look like a glitch). Jumps are counted in the log (``ctrl_jump_count``) and the tracking report. The tracking
  check (``TrackingCheck``, before the alignment check: hold still 2 s, slow 20 cm sweep and back, no jumps)
  refuses to start when the headset is not tracking the controller steadily (2026-11-29: a headset lying on
  its back teleported the controller 50-70 cm at every move with the stream running at 30 Hz). Seen on
  2026-10-29 16:40: a 135 mm step between two input ticks mid-clutch (``logs/teleop_dof6_s05_1640.csv``).
* Workspace floor (``--z-min``, 0.01 m): the commanded target's z (O_T_EE origin, base frame; with the Hand's
  default EE frame that is the fingertip centre) is clamped to z_min. Like the leash, the raw hand target keeps
  its value, so lifting the hand works immediately. A rate-limited one-liner prints while the clamp is active
  and ``zmin_clamp_count`` counts clamped ticks. Picking from the table means descending to the floor and
  closing the gripper, not pressing through it; the 20 N collision reflex stays the backstop.
* Reflex auto-recovery: after a servo error, if the robot's current errors are only soft reflexes
  (``cartesian_reflex`` / ``joint_reflex``, rule: any ``*_reflex``; ``robot.SOFT_REFLEXES``) the next grip press
  calls ``robot.recover()`` once, which also restarts the impedance tracking motion on the next command, and
  prints what was cleared. Hard faults (``robot.HARD_FAULTS``: joint/Cartesian limits, tau_J range,
  communication, power, motion-generator errors, anything unknown) are never auto-recovered: the grip is
  refused with a pointer to Desk. ``recover_count`` is logged and reported. (2026-10-29 16:49: fingertips
  driven to z=0.02 at the table -> cartesian_reflex -> three re-grips each failed with "command not possible
  in mode Reflex".)
* Tracking guard: on every servo tick, if the measured EE pose deviates from the last commanded target
  by more than ``--track-max-m`` (0.10) / ``--track-max-deg`` (45), the controller is stopped
  (``robot.stop()``), the clutch dropped and the grip blocked until released. This catches a controller
  that runs away on its own (as the arm did on 2026-10-28 21:51).
* ``--require-home`` (default on): refuse to start unless every joint is within ``--home-tol-deg`` of
  HOME_Q; prints current vs expected. ``--no-require-home`` overrides.
* ``--home-first``: after connecting and before the home check / alignment check, print current vs HOME_Q;
  if the arm is already within tolerance nothing moves, otherwise a 3 s countdown (Ctrl-C aborts, exit code 4;
  ``--home-countdown-s``)
  and ``robot.home()`` (blocking JointMotion at ``--home-dyn`` x ``--robot-dyn``). ``--home-confirm`` asks
  ("Enter to continue, q to quit") instead of counting down. The home check that follows is then satisfied.
  MOVES THE ARM: hand on the E-stop.
* Alignment check (default on with a real controller, ``--no-align`` skips): before the clutch is ever
  allowed, the operator moves the hand forward / left / up ~10 cm with the grip NOT engaged; the mapped
  directions must come out as robot +x / +y / +z (how the operator experiences them from the beside
  stance). A failure prints the measured directions and the fix (recenter the headset facing +x for a
  yaw-type error, ``--axis-map`` for a mirrored/vertical error) and exits; no command is ever sent.

``--check`` (FakeRobot only) is the longer guided self-test: grip, forward/left/up, release, re-grip,
A (grasp), B (release), joystick click; it prints PASS/FAIL per step and suggests an axis map if the axis steps fail.

``--log PATH`` (default ``logs/teleop_YYYYmmdd_HHMMSS.csv``) writes one CSV row per servo tick in both
modes: timestamp, raw controller pos/quat, buttons, clutch, mapped delta, target pose, actual EE pose,
gripper width, (in check mode) the current step id, and per-tick timing: ``dt_ms`` (this tick's start minus
the previous one's), ``tick_ms`` (work before the CSV write), ``ctrl_read_ms`` (slowest controller read in
the input thread since the previous row), ``state_read_ms`` (robot.get_state calls in this tick),
``servo_ms`` (robot.servo = set_reference), ``log_ms`` (the PREVIOUS row's CSV write), ``grip_read_ms``
(a Franka Hand width read that completed during this tick on FrankaArm's gripper thread; it never runs on
the servo thread, so a stall attributed to it is reported as a REGRESSION), ``leash_held_mm``.

``--tracking-report`` re-reads that log at exit and prints: mean / 95th-percentile / max target-vs-actual
distance while clutched; the lag after the target stops moving (time until the EE is within 5 mm of it,
mean over all stop events, including releases while moving); the settled error 2 s after each release;
and, when the timing columns exist, loop stalls (``dt_ms`` > 60) attributed to the call that took the
time (``TrackingReport`` below; also usable offline on any ``logs/teleop_*.csv``).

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

from robot import (DEFAULT_COLLISION_FORCE_N, DEFAULT_COLLISION_TORQUE_NM, DEFAULT_K_ROT, DEFAULT_K_TRANS,
                   DEFAULT_POSTURE_STIFFNESS, DEFAULT_TAU_FRAC, FR3_DQ_MAX, FR3_Q_MAX, FR3_Q_MIN, FR3_TAU_MAX, fr3_jacobian,
                   fr3_joint_velocity_limits, HOME_Q, SOFT_REFLEXES, classify_robot_errors, POSE_SERVO_MAX_EFFECTIVE_DYN, ROBOT_IP,
                   SERVO_MODES, WORKSPACE_YAW, FakeRobot, FrankaArm, ee_delta_to_pose, matrix_to_quat, rot_z, rotvec_to_matrix)

RIGHT = "r"
#: Operator beside the robot, parallel to it, facing the arm's reach direction (+x): hand forward = +x,
#: hand left = +y, hand up = +z. With a headset recentred facing +x that is BESIDE_AXIS_MAP (base x = -headset z,
#: base y = -headset x, base z = +headset y). At the station the Quest's tracking frame turned out to be yawed
#: 180 deg from that (measured by the alignment check on 2026-11-29: left came out as -y, forward as -x), so the
#: DEFAULT is the 180 deg rotated map, which passed all three alignment moves and was used for the session.
#: Both are proper rotations; the alignment check proves whichever is in force before anything is commanded,
#: and prints the map that fits if the headset's frame has changed (e.g. after a recenter or a reboot).
STANCE = "beside the robot, facing the direction the arm reaches at home (WORKSPACE_YAW)"
BESIDE_AXIS_MAP = "x:-z,y:-x,z:y"     # headset recentred facing the reach direction
DEFAULT_AXIS_MAP = "x:z,y:x,z:y"      # the station headset as found on 2026-11-29 (tracking frame yawed 180 deg)
DEFAULT_CALIB_FILE = os.path.expanduser("~/franka-stack/teleop_calib.json")   # retired: only checked to warn
DEFAULT_DOF = 4
ENGAGE_MAX_M = 0.05          # engage guard: first-tick translation error [m]
ENGAGE_MAX_DEG = 30.0        # engage guard: first-tick orientation error [deg]
TRACK_MAX_M = 0.10           # tracking guard: measured EE vs last commanded target [m]
TRACK_MAX_DEG = 45.0         # tracking guard [deg]
HOME_TOL_DEG = 5.0           # --require-home: per-joint tolerance around HOME_Q
LEASH_M = 0.03               # --leash-m: the commanded target may lead the measured EE by at most this [m]
LEASH_DEG = 10.0             # --leash-deg: ... and the commanded orientation by at most this [deg]
DQ_LEASH_START = 0.5         # --dq-leash-start: fraction of a joint's velocity limit at which the lead starts shrinking
QLIM_SOFT_DEG = 15.0         # --qlim-soft-deg: a joint this close to a position limit stops being pushed toward it ...
QLIM_HARD_DEG = 5.0          # --qlim-hard-deg: ... fully here, and from here on it is pushed back out
QLIM_PUSH = 0.1              # --qlim-push: the push-out torque as a fraction of the joint's rated torque (FR3_TAU_MAX)
SING_SOFT_DEG = 12.0         # --sing-soft-deg: joint 6 this close to 0 or 180 deg (joints 5 and 7 aligned: the wrist
SING_HARD_DEG = 6.0          # singularity) is no longer pushed closer ... and from --sing-hard-deg on it is pushed away.
                             # A vertical gripper low on this table needs q6 ~ 160 deg close to the base and ~ 168 deg
                             # far out (10:27 run: 30/20 held the wrist 795 ticks; 10:39 run: 20/10 held it 484 ticks
                             # at 166-168 deg, the operator could not tilt the hand either time). The two swings were
                             # at 156-158 deg after a push on an object, which no q6 band that still allows work would
                             # catch, so the band is a thin one around the true singularity and the energy source is
                             # handled separately: see SING_ROT_MIN and the contact handling.
SING_ROT_MIN = 0.3           # inside the soft margin the rotation leash shrinks linearly to this fraction of --leash-deg
                             # at the hard margin (10 -> 3 deg), capping the spring moment that pumped the 10:13 swing
CONTACT_N = 8.0              # --contact-n: external force [N] above which the reference's push INTO the contact is scaled
CONTACT_FULL_N = 16.0        # --contact-full-n: ... down to nothing here (the hand can touch things, not lean on them).
                             # Off while the gripper holds something (the load masks the estimate). Both 2026-11-30 swings
                             # followed a 15 N press of the tilted gripper on the kettle's switch and a slip.
POSTURE_K = 10.0             # --posture-k: clutched posture recovery: nullspace pull of joint 6 toward its home angle
                             # (90 deg) [Nm/rad] while the grip is held (0 = off); torque-capped by the robot's posture budget
POSTURE_JOINTS = (5,)        # joint 6 (0-based 5), the wrist hinge: pulling it toward 90 deg keeps the arm on the branch where
                             # the wrist stays clear of 180 deg. Pulling joints 5/7 toward home (the first version, 12:58 run)
                             # favoured the opposite branch: base swung 80 deg, wrist unrolled, joint 6 at 170 deg.
RING_DQ = 1.0                # --ring-dq: wrist-ring detector: joint 5 or 7 reversing direction at more than this [rad/s]
RING_REVERSALS = 3           # --ring-reversals: ... this many times within RING_WINDOW_S -> controller stopped at once
RING_WINDOW_S = 0.5
DQ_LEASH_FULL = 0.8          # --dq-leash-full: fraction at which the reference is placed on the arm (zero lead)
MAX_SPEED_MPS = 0.6          # --max-speed-mps: commanded target speed cap, applied per servo tick (20 mm at 30 Hz)
POS_SCALE = 0.75             # --pos-scale: hand displacement -> EE displacement (0.5 until 2026-10-29)
Z_MIN = 0.01                 # --z-min: workspace floor for the commanded EE z [m, base frame = table top at 0]
MAX_ROT_SPEED_DPS = 150.0    # --max-rot-speed-dps: same for orientation (5 deg per tick at 30 Hz)
CTRL_JUMP_M = 0.05           # --ctrl-jump-m: raw controller displacement between input ticks that means lost tracking
CTRL_JUMP_DEG = 20.0         # --ctrl-jump-deg: same for the controller rotation
CTRL_JUMP_MAX_TICKS = 10.0   # the jump thresholds scale with the elapsed input ticks when the input thread was late, up to this
STALL_MS = 60.0              # tracking report: a servo tick spaced more than this from the previous one is a stall
HOME_TRIGGER_TOL_RAD = math.radians(5.0)   # trigger-home: "at HOME_Q" after a recovered motion-generator reflex (per joint)
HOME_DYN = 2.0               # --home-first / trigger-home: per-motion dynamics factor of the homing JointMotion (x --robot-dyn;
                             # 0.2 of full dynamics at the default --robot-dyn 0.1: HOME from the table in 5-6 s, was 22 s at 0.5)
HOME_FIRST_COUNTDOWN_S = 3.0 # --home-first: seconds of countdown before the homing move (Ctrl-C aborts); --home-confirm asks instead
HOME_HOLD_S = 1.0            # --home-hold-s: hold the index trigger this long (grip released) to ask for HOME (0 = off)
HOME_COUNTDOWN_S = 2.0       # ... then a countdown, trigger still held (release = cancel), before anything moves
HOME_MOTION_TIMEOUT_S = 30.0 # the JointMotion to HOME is stopped if it has not finished by then
HOME_LIFT_M = 0.15           # ... then the hand is lifted this much straight up through the impedance servo (leashes on)
HOME_LIFT_S = 4.0            # (at most this long) before the tracker is stopped and the slow JointMotion to HOME runs
HOME_HELD_MIN_W = 0.005      # refused while the gripper holds something wider than this [m] (put it down first)
REPORT_SETTLE_M = 0.005      # --tracking-report: "within 5 mm" for the lag measurement
REPORT_SETTLE_AFTER_S = 2.0  # --tracking-report: settled error is read this long after each release
REPORT_MOVE_MPS = 0.01       # --tracking-report: target speed below this counts as "stopped"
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
    yawing; A (grasp) and B (release) are pressed alternately every ``trigger_period`` s; the joystick is
    clicked at ``duration`` s to end the loop (``rezero_at`` is kept for the old call sites and does nothing).
    """

    def __init__(self, radius: float = 0.08, period: float = 8.0, trigger_period: float = 2.5,
                 rezero_at: Optional[float] = None, duration: Optional[float] = None) -> None:
        self.t0 = time.time()
        self.radius, self.period, self.trigger_period = radius, period, trigger_period
        self.rezero_at, self.duration = rezero_at, duration

    def get(self) -> Tuple[np.ndarray, Dict]:
        t = time.time() - self.t0
        w = 2 * math.pi / self.period
        pose = np.eye(4)
        pose[:3, 3] = [0.1 + self.radius * math.cos(w * t), 1.2 + 0.02 * math.sin(2 * w * t),
                       -0.4 - self.radius * math.sin(w * t)]
        pose[:3, :3] = yaw_about_y(0.25 * math.sin(w * t))
        grip = t > 1.0
        # a 0.15 s tap of A at the start of every odd period, of B at the start of every even one
        k, frac = divmod(t / self.trigger_period, 1.0)
        press = grip and frac * self.trigger_period < 0.15
        a = press and int(k) % 2 == 1
        b = press and int(k) % 2 == 0 and k > 0
        rj = self.duration is not None and t >= self.duration
        return pose, _buttons(grip=grip, rj=rj, a=a, b=b)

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

    def __init__(self, reaction_s: float = 0.4, jitter_m: float = 2e-4, axis_map: str = BESIDE_AXIS_MAP,
                 frame_yaw_deg: float = 0.0) -> None:
        self.phase, self.t_phase = "idle", time.time()
        self.reaction = reaction_s
        # hand moves in the headset frame of the operator this map describes (default: a headset recentred facing
        # the reach direction, forward = -z); --check passes them to the configured map so the self-test is map-agnostic.
        # frame_yaw_deg: the headset's tracking frame is yawed by this about the vertical (a true forward move is
        # reported rotated by it), which the alignment check must detect and correct.
        R = axis_map_to_matrix(axis_map)                     # headset -> workspace
        Ry = rot_z(math.radians(frame_yaw_deg))
        self.axes = {"forward": R.T @ Ry @ np.array([1.0, 0, 0]), "left": R.T @ Ry @ np.array([0, 1.0, 0]), "up": R.T @ np.array([0, 0, 1.0])}
        self.home = np.array([0.1, 1.2, -0.4])
        self.pos = self.home.copy()      # current (un-jittered) hand position
        self.anchor = self.home.copy()   # hand position when the current phase started
        self.grip = False
        self.lost = False                # True: the hand teleports 60 cm mid-sweep (headset tracking lost)
        self.asleep_s = 0.0              # the controller is untracked for this long after construction: a frozen pose
        self.t_born = time.time()        # (0.1 mm jitter, like the Quest's parked pose) whatever the phase
        self.wrong_first = 0             # N: the first N attempts of every forward/left/up step go along the wrong axis
        self._phase_counts: Dict[str, int] = {}
        # real tracking jitters at the sub-mm level; without it the stale-pose watchdog
        # (controller_timeout_s) would drop the clutch while the fake hand is still
        self.jitter = jitter_m
        self.rng = np.random.default_rng(0)

    def set_phase(self, name: str) -> None:
        self.phase, self.t_phase = name, time.time()
        self.anchor = self.pos.copy()
        self._phase_counts[name] = self._phase_counts.get(name, 0) + 1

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
            axis = self.axes[p]
            if self._phase_counts.get(p, 1) <= self.wrong_first:      # a flubbed attempt: mostly the wrong axis
                axis = 0.4 * axis + self.axes["up" if p != "up" else "forward"]
            pos += axis * self.HAND * self._ramp(t, self.reaction, 1.5)
            self.grip = True
        elif p == "wake":
            # wave slowly in front of the headset: a 6 cm circle, ramped in
            wave = np.array([0.06 * math.sin(2.5 * t), 0.06 * (1 - math.cos(2.5 * t)), 0.0])
            pos += wave * self._ramp(t, self.reaction, 0.5)
        elif p == "still":
            pass                         # hold where the hand is (jitter only)
        elif p == "sweep":
            # slowly 20 cm forward (headset -z) over 1.5 s, pause, and back over 1.5 s
            out = self._ramp(t, self.reaction, 1.5) - self._ramp(t, self.reaction + 1.8, 1.5)
            pos += self.axes["forward"] * 0.20 * out
            if self.lost and t > self.reaction + 0.5:
                pos += np.array([0.5, -0.3, 0.2])     # one re-localisation: a persistent 60 cm offset
        elif p == "release":
            self.grip = t < self.reaction
            # wave the hand around while released (ramped in so the motion stays continuous)
            wave = np.array([0.05 * math.sin(3 * t), 0.0, 0.05 * math.cos(3 * t) - 0.05])
            pos += wave * self._ramp(t, self.reaction + 0.5, 0.5)
        elif p == "regrip":
            self.grip = t > self.reaction
        elif p == "gripper_grasp":
            a = self.reaction < t < self.reaction + 0.15          # a tap of A
        elif p == "gripper_release":
            b = self.reaction + 0.6 < t < self.reaction + 0.75    # let go of A, wait, then a tap of B
        elif p == "gripper_jog":
            b = self.reaction < t < self.reaction + 1.2           # hold B 1.2 s: the fingers open slowly, then stop
        elif p == "exit":
            rj = t > self.reaction
        self.pos = pos
        pose = np.eye(4)
        if time.time() - self.t_born < self.asleep_s:          # untracked: frozen at the parked pose, 0.1 mm jitter
            pose[:3, 3] = np.array([0.024, 0.0, -0.638]) + self.rng.normal(scale=5e-5, size=3)
            return pose, _buttons(grip=self.grip, rj=rj, a=a, b=b)
        pose[:3, 3] = pos + self.rng.normal(scale=self.jitter, size=3)
        return pose, _buttons(grip=self.grip, rj=rj, a=a, b=b)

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
        # per-tick timing (see the module docstring); log_ms is the previous row's write
        "dt_ms", "tick_ms", "ctrl_read_ms", "state_read_ms", "servo_ms", "log_ms", "grip_read_ms", "leash_held_mm",
        "ctrl_jump_count", "recover_count", "zmin_clamp_count",
        # joint-velocity leash: fastest joint as a fraction of its limit (while clutched), held ticks (cumulative)
        "dq_frac", "dq_leash_count",
        "q1", "q2", "q3", "q4", "q5", "q6", "q7",
        "leash_held_deg", "hold",      # rotation leash hold-back; hold = the released target was still being served
        "qlim_count", "tilt_deg",      # joint-limit guard ticks (cumulative); hand tilt from vertical
        "fext_n", "contact_count", "ring_count",   # |external force| [N]; contact-leash ticks; wrist-ring trips (cumulative)
        "posture_on",                              # clutched posture recovery pulling joint 6 toward 90 deg this tick
        "home_count",                              # trigger-homes completed so far
    ]
    COUNTER_COLUMNS = ("ctrl_jump_count", "recover_count", "zmin_clamp_count", "dq_leash_count", "qlim_count",
                       "contact_count", "ring_count", "home_count")
    TIMING_COLUMNS = ("dt_ms", "tick_ms", "ctrl_read_ms", "state_read_ms", "servo_ms", "log_ms", "grip_read_ms")

    def __init__(self, path: str) -> None:
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        # never overwrite a log that has data (a re-run with the same --log path, e.g. pasted from the scrollback,
        # emptied logs/teleop_coffee_1027.csv on 2026-11-30): take the next free _2, _3, ... name instead
        if os.path.exists(self.path) and os.path.getsize(self.path) > 0:
            root, ext = os.path.splitext(self.path)
            n = 2
            while os.path.exists(f"{root}_{n}{ext}") and os.path.getsize(f"{root}_{n}{ext}") > 0:
                n += 1
            print(f"[teleop] {self.path} already has data; logging to {root}_{n}{ext} instead")
            self.path = f"{root}_{n}{ext}"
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
    pos_scale: float = POS_SCALE
    rot_scale: float = 1.0
    alpha: float = 0.3                 # smoothing weight on the newest raw target (1 = none)
    max_step_m: float = 0.02           # per servo tick
    max_step_deg: float = 5.0          # per servo tick
    axis_map: str = DEFAULT_AXIS_MAP   # headset -> workspace: fixed, stance-based (no per-session yaw)
    workspace_yaw: float = WORKSPACE_YAW   # workspace -> base yaw [rad] (robot.py): the direction the arm faces at home
    dof: int = DEFAULT_DOF             # 4: translation + gripper, orientation locked; 6: + relative orientation
    engage_max_m: float = ENGAGE_MAX_M
    engage_max_deg: float = ENGAGE_MAX_DEG
    track_max_m: float = TRACK_MAX_M
    track_max_deg: float = TRACK_MAX_DEG
    leash_m: float = LEASH_M           # commanded target may lead the measured EE by at most this (0 = off)
    leash_deg: float = LEASH_DEG       # ... and the commanded orientation by at most this [deg] (0 = off)
    dq_leash_start: float = DQ_LEASH_START   # joint-velocity leash: lead shrinks from this fraction of FR3_DQ_MAX (0 = off)
    dq_leash_full: float = DQ_LEASH_FULL     # ... to zero at this fraction (reference placed on the arm)
    qlim_soft_deg: float = QLIM_SOFT_DEG     # joint-limit guard margins [deg] (0 = off) and push-out torque fraction
    qlim_hard_deg: float = QLIM_HARD_DEG
    qlim_push: float = QLIM_PUSH
    sing_soft_deg: float = SING_SOFT_DEG   # wrist-singularity guard margins [deg] for joint 6 about 0 / 180 deg (0 = off)
    sing_hard_deg: float = SING_HARD_DEG
    contact_n: float = CONTACT_N           # contact leash [N]: start / full (0 = off)
    contact_full_n: float = CONTACT_FULL_N
    ring_dq: float = RING_DQ               # wrist-ring detector [rad/s] (0 = off) / reversals within RING_WINDOW_S
    ring_reversals: int = RING_REVERSALS
    posture_k: float = POSTURE_K           # clutched posture recovery [Nm/rad] on POSTURE_JOINTS (0 = off)
    home_hold_s: float = HOME_HOLD_S       # trigger-home: hold the index trigger this long with the grip released (0 = off)
    home_countdown_s: float = HOME_COUNTDOWN_S
    home_lift_m: float = HOME_LIFT_M
    home_dyn: float = HOME_DYN             # dynamics factor of the homing JointMotion (x the robot's global factor)
    k_trans: float = DEFAULT_K_TRANS         # impedance gains, as configured on the robot (the guard's torque model)
    k_rot: float = DEFAULT_K_ROT
    headset_yaw: float = 0.0                 # per-session yaw correction of the headset tracking frame [rad] (--headset-yaw;
                                             # the alignment check measures and applies it when the horizontal axes come out rotated)
    ctrl_jump_m: float = CTRL_JUMP_M   # controller-jump guard thresholds between consecutive input ticks (0 = off)
    ctrl_jump_deg: float = CTRL_JUMP_DEG
    z_min: Optional[float] = Z_MIN     # workspace floor for the commanded EE z [m]; None disables
    auto_recover: bool = True          # recover() once on grip after a soft reflex
    input_hz: float = 60.0
    servo_hz: float = 30.0
    gripper_force: float = 30.0        # A: grasp force [N] (Franka Hand: 30-70 N adjustable; it applies >= 30 N whatever is asked)
    gripper_open_width: float = 0.08   # B: release width [m] (0.08 = the Hand's full stroke)
    gripper_speed: float = 0.1         # finger speed of a tap's full move / clamp [m/s] (the Hand tops out ~0.065)
    gripper_jog_speed: float = 0.010   # finger speed while A/B is HELD down (jog) [m/s]
    gripper_jog_segment_m: float = 0.015  # a jog is a chain of moves this long; letting go leaves the fingers within one
                                          # segment; the Hand pauses 0.24 s between moves (14 % of the time at the defaults)
    gripper_tap_s: float = 0.15        # a press shorter than this is a tap (full action on release); longer = jog
    gripper_debounce_s: float = 0.3    # a second tap within this of the previous command is ignored
    controller_timeout_s: float = 0.5  # stale pose => clutch released
    release_mode: str = "hold"         # grip released: "hold" serves the frozen target through the leashes until the next
                                       # latch (standalone teleop); "free" commands nothing (takeover mode: the policy resumes)
    gripper_needs_clutch: bool = False # A/B act only while the grip is held (takeover mode: the policy owns the fingers otherwise)
    orientation_hold: str = "session"  # dof 4: the held orientation is the session's first latch ("session": the home pose,
                                       # the impedance sag is corrected on every re-grip) or the arm's orientation at EVERY
                                       # latch ("latch": takeover mode, where a policy has moved the wrist since home and a
                                       # snap back to vertical on the grip is a motion the hand never commanded)


@dataclass
class TeleopState:
    clutch: bool = False
    ref_ctrl_pos: Optional[np.ndarray] = None
    ref_ctrl_rot: Optional[np.ndarray] = None
    ref_ee: Optional[np.ndarray] = None
    hold_R: Optional[np.ndarray] = None           # dof 4: orientation held across latches (first latch of the session)
    raw_target: Optional[np.ndarray] = None       # unsmoothed (4x4)
    target: Optional[np.ndarray] = None           # smoothed + clamped, last commanded (4x4)
    engage_pending: bool = False                  # first servo tick after a latch: run the engage guard
    align_mode: bool = False                      # alignment check running: the grip never engages
    guard_trips: int = 0                          # engage/tracking guard refusals
    last_guard: str = ""                          # text of the last guard refusal (for tests/log)
    gripper_closed: bool = False                  # HELD: clamped with force by A; only B clears it
    gripper_last_cmd_t: float = 0.0
    gripper_cmd_count: int = 0
    gripper_jog: str = ""                         # "closing" / "opening" while a jog (held button) is running
    gripper_jog_w: float = 0.0                    # width the current jog segment was commanded to
    a_was_down: bool = False                      # edge detection + press timing on the face buttons
    b_was_down: bool = False
    a_down_t: float = 0.0
    b_down_t: float = 0.0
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
    ctrl_read_ms_max: float = 0.0                 # slowest controller read since the last log row
    ctrl_jump_count: int = 0                      # controller-jump guard: raw pose jumps seen (clutched or not)
    recover_count: int = 0                        # robot.recover() calls made on grip after a soft reflex
    last_recovered: str = ""                      # errors cleared by the last recovery
    hard_fault_refusals: int = 0                  # grips refused because of a hard fault
    zmin_clamp_count: int = 0                     # servo ticks whose commanded z was lifted to z_min
    zmin_active: bool = False                     # the last commanded tick was clamped
    last_ctrl_jump: Tuple[float, float] = (0.0, 0.0)   # (m, deg) of the last one
    ctrl_read_ms_last: float = 0.0
    leash_held_m: float = 0.0                     # how much of the target the leash held back on the last tick
    leash_held_deg: float = 0.0                   # the same for the rotation leash
    hold: bool = False                            # grip released: the frozen target is still served through the leashes
    dq_frac: float = 0.0                          # fastest joint / its velocity limit on the last servo tick
    dq_leash_joint: int = -1                      # that joint (0-based)
    dq_leash_scale: float = 1.0                   # lead multiplier applied on the last tick (1 = untouched, 0 = on the arm)
    dq_leash_active: bool = False                 # the last tick was scaled
    dq_leash_count: int = 0                       # servo ticks scaled by the joint-velocity leash
    posture_on: bool = False                      # clutched posture recovery currently pulling (grip held)
    rtr_held: bool = False                        # index trigger currently pressed (input thread)
    rtr_held_since: Optional[float] = None        # ... since when, with the grip released (trigger-home timer)
    home_requested: bool = False                  # trigger held long enough: the servo thread runs the home sequence
    homing: bool = False                          # the home sequence is running (countdown / lift / JointMotion)
    home_count: int = 0                           # completed trigger-homes
    qlim_joint: int = -1                          # joint-limit guard: the joint acted on last tick (0-based), -1 = none
    qlim_mode: str = ""                           # "" / "hold" (toward-limit component removed) / "push" (pushed out)
    qlim_count: int = 0                           # servo ticks the guard changed the command
    f_ext_n: float = 0.0                          # |estimated external force| [N] at the last servo tick
    contact_scale: float = 1.0                    # contact leash: fraction of the push into the contact kept (1 = idle)
    contact_count: int = 0                        # servo ticks the contact leash scaled the reference
    ring_count: int = 0                           # wrist-ring detector trips (controller stopped)
    tilt_deg: float = 0.0                         # hand z axis from straight down [deg]


class Teleop:
    def __init__(self, robot, controller, cfg: TeleopConfig, verbose: bool = True,
                 logger: Optional[TeleopLogger] = None, recorder=None) -> None:
        self.robot, self.ctrl, self.cfg = robot, controller, cfg
        self.logger = logger
        #: recorder.EpisodeRecorder (optional): every served Cartesian target and every gripper command is reported to
        #: it; episodes are started / ended from the terminal (see ``run``) and the trigger-home marks a reset
        self.recorder = recorder
        #: takeover mode (scripts/robot_server.py --takeover): ``on_tick(teleop)`` runs at the end of every servo tick
        #: (the server watches the clutch there); ``robot_lock`` is held around every servo command so the server's
        #: client ops and the controller never command the arm at the same instant
        self.on_tick: Optional[Callable[["Teleop"], None]] = None
        self.robot_lock = threading.RLock()
        self.task: str = ""                  # language instruction for the next recorded episode
        self.subtask: Optional[str] = None
        if cfg.dof not in (4, 6):
            raise ValueError(f"dof must be 4 or 6, got {cfg.dof!r}")
        self._had_errors = False         # for the once-per-transition ROBOT ERROR print
        self.servo_error_count = 0
        self.step_id = ""              # set by CheckMode; written to the log
        self.t_start = time.time()
        self.R_ws = rot_z(cfg.workspace_yaw)                           # workspace -> base (robot.py WORKSPACE_YAW)
        self.set_headset_yaw(cfg.headset_yaw)                          # sets R_map (headset -> workspace) and R_fixed
        self.s = TeleopState()
        self._lock = threading.Lock()
        self._running = False
        self._threads: List[threading.Thread] = []
        self.verbose = verbose
        # per-tick timing scratch (servo thread): filled by _servo_tick/_servo_step, written by _log_row
        self._tm: Dict[str, Optional[float]] = dict(state_ms=0.0, servo_ms=None)
        self._tick_t0: Optional[float] = None     # perf_counter at the start of the current tick
        self._prev_tick_t0: Optional[float] = None
        self._log_ms_prev: Optional[float] = None  # duration of the previous CSV write
        self._grip_reads_seen = 0
        self._ctrl_jump_last_print_t = 0.0
        self._zmin_last_print_t = 0.0
        self._dq_last_print_t = 0.0
        self._qlim_last_print_t = 0.0
        if self.cfg.posture_k > 0:          # from the start: nullspace damping only until the first grip (see _set_posture)
            setter = getattr(self.robot, "set_posture_pull", None)
            if setter is not None:
                setter(POSTURE_JOINTS, 0.0)
        self._contact_last_print_t = 0.0
        self._ring_hist: List[Tuple[float, float, float]] = []   # (t, dq5, dq7) over the last RING_WINDOW_S

    # ---- frame handling -----------------------------------------------------------------
    def set_headset_yaw(self, yaw_rad: float) -> None:
        """Apply a yaw correction of the headset tracking frame (about the vertical): the Quest's frame is whatever
        it last recentred to, so when the alignment check finds forward/left rotated by a consistent angle this
        turns the stance map by the opposite angle for the session. Only valid between grips."""
        self.cfg.headset_yaw = float(yaw_rad)
        self.R_map = rot_z(self.cfg.headset_yaw) @ axis_map_to_matrix(self.cfg.axis_map)   # headset -> workspace
        self.R_fixed = self.R_ws @ self.R_map                                              # headset -> base

    @property
    def R_hb(self) -> np.ndarray:
        """Headset -> base rotation: the stance axis map (headset -> workspace) followed by the workspace yaw
        (workspace -> base, robot.py WORKSPACE_YAW). No per-session yaw term exists."""
        return self.R_fixed

    def to_workspace(self, d_base: np.ndarray) -> np.ndarray:
        """Base-frame vector -> workspace frame (forward = the arm's facing direction at home)."""
        return self.R_ws.T @ np.asarray(d_base, dtype=float)

    def _latch(self, ctrl_pos: np.ndarray, ctrl_rot: np.ndarray) -> None:
        self.s.ref_ctrl_pos = ctrl_pos.copy()
        self.s.ref_ctrl_rot = ctrl_rot.copy()
        # latch the current *actual* EE pose so the clutch never jumps
        state = self.robot.get_state()
        actual = np.asarray(state["ee_pose"], dtype=float).copy()
        w = state.get("gripper_width")
        if w is not None and np.isfinite(float(w)):
            # A/B act on the gripper as it IS: in a takeover the policy may have opened or closed it since the last
            # grip (2026-12-04: four A presses did nothing because teleop still believed its own last close)
            was = self.s.gripper_closed
            self.s.gripper_closed = float(w) < 0.06
            if self.s.gripper_closed != was:
                self.s.gripper_jog = ""
        if self.s.target is not None:
            self.s.last_latch_jump_m = float(np.linalg.norm(self.s.target[:3, 3] - actual[:3, 3]))
        if self.cfg.dof == 4:
            if self.s.hold_R is None or self.cfg.orientation_hold == "latch":
                self.s.hold_R = actual[:3, :3].copy()           # first latch (or every latch): hold this orientation
            actual_held = actual.copy()
            actual_held[:3, :3] = self.s.hold_R                 # re-take the position only; the sag is corrected
            self.s.ref_ee = actual_held
        else:
            self.s.ref_ee = actual
        # restart smoothing from where the arm actually is (the per-step clamp bounds any jump)
        self.s.target = actual.copy()
        self.s.raw_target = actual.copy()
        self.s.latch_count += 1
        self.s.hold = False
        self.s.engage_pending = True   # the next servo tick runs the engage guard before commanding

    def _compute_raw_target(self, ctrl_pos: np.ndarray, ctrl_rot: np.ndarray) -> np.ndarray:
        """Relative-on-engage target: latched EE pose + mapped controller change since the latch."""
        R_hb = self.R_hb
        dpos_b = R_hb @ (ctrl_pos - self.s.ref_ctrl_pos) * self.cfg.pos_scale
        if self.cfg.dof == 4:
            drot_b = np.zeros(3)                               # orientation held at ref_ee's (the first latch's)
        else:
            R_rel_h = ctrl_rot @ self.s.ref_ctrl_rot.T        # controller rotation since latch (headset frame)
            R_rel_b = R_hb @ R_rel_h @ R_hb.T                  # same rotation expressed in base frame
            drot_b = matrix_to_rotvec(R_rel_b) * self.cfg.rot_scale
        return ee_delta_to_pose(self.s.ref_ee, dpos_b, drot_b)

    # ---- input thread (~60 Hz) ------------------------------------------------------------
    def _input_step(self, now: float) -> None:
        t0 = time.perf_counter()
        pose, buttons = self.ctrl.get()
        s = self.s
        s.ctrl_read_ms_last = (time.perf_counter() - t0) * 1000.0
        s.ctrl_read_ms_max = max(s.ctrl_read_ms_max, s.ctrl_read_ms_last)
        if pose is None or not buttons:
            if s.clutch and now - s.last_pose_change_t > self.cfg.controller_timeout_s:
                self._release()
            return
        s.input_count += 1
        s.last_buttons = buttons
        s.rtr_held = bool(buttons.get("RTr", False))   # read before the jump check: a release must stop a running home
        jumped = self._controller_jumped(pose, now)
        if s.last_pose is None or not np.array_equal(pose, s.last_pose):
            s.last_pose, s.last_pose_change_t = pose.copy(), now
        self._last_input_t = now
        stale = now - s.last_pose_change_t > self.cfg.controller_timeout_s
        if jumped:
            return                                  # lost tracking: nothing else from this tick is applied

        if buttons.get("RJ"):                      # joystick click = the software stop (A/B until 2026-11-29)
            s.rezero_count += 1                      # the CSV column keeps its name; it now counts stop clicks
            s.stop_requested, s.clutch, s.hold = True, False, False  # clutch off: no further servo targets before robot.stop()
            return

        ctrl_pos, ctrl_rot = pose[:3, 3], pose[:3, :3]

        rg = bool(buttons.get("RG", False)) and not s.align_mode   # alignment check: the grip never engages
        # trigger-home: the index trigger held for home_hold_s with the grip released asks the servo thread to run the
        # home sequence (countdown, trigger still held; lift; slow JointMotion to HOME). Resets the arm's configuration
        # when the wrist has wound itself up (the 12:58 run ended on a branch nothing could unwind).
        rtr = s.rtr_held
        if self.cfg.home_hold_s > 0 and rtr and not rg and not s.clutch and not s.homing and not s.align_mode:
            if s.rtr_held_since is None:
                s.rtr_held_since = now
            elif now - s.rtr_held_since >= self.cfg.home_hold_s and not s.home_requested:
                s.home_requested = True
        else:
            s.rtr_held_since = None
        if s.grip_blocked:
            if not rg:
                s.grip_blocked = False          # released: the next press may latch again
                print("[teleop] grip released; next press re-latches")
            rg = False                          # a held grip after a servo error never re-latches
        grip = rg and not stale
        if grip and not s.clutch:
            if not self._clear_robot_errors_for_grip(now):
                return                          # refused: grip_blocked is set, release and re-press after Desk
            self._latch(ctrl_pos, ctrl_rot)
            s.clutch = True
        elif not grip and s.clutch:
            self._release()                      # hold mode: the frozen target is served through the leashes until the next latch
        if s.clutch:
            s.raw_target = self._compute_raw_target(ctrl_pos, ctrl_rot)

        # gripper: A = grasp, B = release. A tap (press shorter than gripper_tap_s) does the full action on
        # release: A clamps with force, B opens to gripper_open_width. Holding the button jogs the fingers slowly
        # as a chain of gripper_jog_segment_m moves at gripper_jog_speed, each issued when the previous one has
        # completed; letting go sends nothing and the current segment finishes (with the arm connected the Hand
        # cannot be interrupted at all, see the module docstring). A while holding does nothing. The trigger is
        # not read. Nothing else opens the fingers (not a clutch drop, a guard trip or the stop).
        a_down, b_down = bool(buttons.get("A", False)), bool(buttons.get("B", False))
        if self.cfg.gripper_needs_clutch and not s.clutch:
            s.a_was_down, s.b_was_down = a_down, b_down     # tracked, not acted on: a release later fires no edge
            return
        a_edge, b_edge = a_down and not s.a_was_down, b_down and not s.b_was_down
        a_up, b_up = (not a_down) and s.a_was_down, (not b_down) and s.b_was_down
        s.a_was_down, s.b_was_down = a_down, b_down
        if a_edge:
            s.a_down_t = now
        if b_edge:
            s.b_down_t = now
        def segment_done() -> bool:          # the previous jog segment has completed (never block the input loop)
            try:
                return self.robot.gripper_wait(0.0) is not None
            except Exception:  # noqa: BLE001
                return True
        cmd = None       # ("grasp" | "open" | "jog_close" | "jog_open" | "stay")
        if a_down and not s.gripper_closed and now - s.a_down_t >= self.cfg.gripper_tap_s:
            if s.gripper_jog != "closing" or (s.gripper_jog_w > 0.0 and segment_done()):
                cmd = "jog_close"
        elif a_up:
            cmd = "stay" if s.gripper_jog == "closing" else ("grasp" if not s.gripper_closed else None)
        elif b_down and now - s.b_down_t >= self.cfg.gripper_tap_s:
            if s.gripper_jog != "opening" or (s.gripper_jog_w < self.cfg.gripper_open_width and segment_done()):
                cmd = "jog_open"
        elif b_up:
            cmd = "stay" if s.gripper_jog == "opening" else "open"
        debounced = (cmd in ("grasp", "open") and s.gripper_jog == "" and s.gripper_cmd_count > 0
                     and now - s.gripper_last_cmd_t < self.cfg.gripper_debounce_s)
        if cmd == "stay":
            s.gripper_jog = ""                              # the current segment finishes; a stop would only queue behind it
        elif cmd is not None and not debounced:
            s.gripper_cmd_count += 1
            s.gripper_last_cmd_t = now
            try:
                if cmd == "grasp":
                    s.gripper_closed, s.gripper_jog = True, ""
                    self.robot.gripper_grasp(0.0, force=self.cfg.gripper_force, speed=self.cfg.gripper_speed)
                    if self.recorder is not None:
                        self.recorder.set_command(gripper=0.0, grasp=True)
                elif cmd == "open":
                    s.gripper_closed, s.gripper_jog = False, ""
                    self.robot.gripper_move(self.cfg.gripper_open_width, speed=self.cfg.gripper_speed)
                    if self.recorder is not None:
                        self.recorder.set_command(gripper=self.cfg.gripper_open_width, grasp=False)
                else:
                    jog = "closing" if cmd == "jog_close" else "opening"
                    if s.gripper_jog != jog:                # first segment: start from the measured width
                        w = self.robot.get_state().get("gripper_width")
                        s.gripper_jog_w = float(w) if w is not None and math.isfinite(float(w)) else self.cfg.gripper_open_width
                        s.gripper_jog = jog
                        s.gripper_closed = False            # a move releases a clamp
                    d = self.cfg.gripper_jog_segment_m * (-1.0 if jog == "closing" else 1.0)
                    s.gripper_jog_w = float(min(max(s.gripper_jog_w + d, 0.0), self.cfg.gripper_open_width))
                    self.robot.gripper_move(s.gripper_jog_w, speed=self.cfg.gripper_jog_speed)
                    if self.recorder is not None:
                        self.recorder.set_command(gripper=s.gripper_jog_w, grasp=False)
            except Exception as exc:  # gripper errors must not kill teleop
                print(f"[teleop] gripper command failed: {exc}")

    def _release(self) -> None:
        """Grip released (or the controller went stale). Hold mode keeps serving the frozen target through the
        leashes; free mode (takeover) drops it so nothing is commanded until the next latch."""
        s = self.s
        s.clutch = False
        if self.cfg.release_mode == "free":
            s.hold, s.raw_target, s.target = False, None, None
        else:
            s.hold = True

    def _clear_robot_errors_for_grip(self, now: float) -> bool:
        """Called on a grip press before the latch. True = go ahead. If the robot is in an error state:
        soft reflexes only -> ``robot.recover()`` once (the tracking motion restarts on the next command),
        print what was cleared, go ahead; any hard fault (or recover failing) -> block this grip, print the
        fault and point to Desk."""
        s = self.s
        try:
            st = self.robot.get_state()
        except Exception as exc:  # noqa: BLE001
            print(f"[teleop] get_state before latch failed: {exc}")
            return True                              # let the servo path report whatever is wrong
        if not st.get("has_errors", False):
            return True
        soft, hard = classify_robot_errors(str(st.get("errors", "")))
        if hard or not soft or not self.cfg.auto_recover:
            s.grip_blocked = True
            s.hard_fault_refusals += 1
            why = ("auto-recovery disabled" if not self.cfg.auto_recover else
                   f"hard fault {hard}" if hard else "error state without a recognised reflex")
            print(f"[teleop] GRIP REFUSED: {why} (robot errors: {st.get('errors')}). Not auto-recovered: clear it in "
                  "Desk (or call robot.recover() deliberately), then release and re-press the grip.")
            return False
        try:
            ok = bool(self.robot.recover())
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"[teleop] robot.recover() raised: {exc}")
        s.recover_count += 1
        try:
            still = bool(self.robot.get_state().get("has_errors", False))
        except Exception:  # noqa: BLE001
            still = True
        if not ok or still:
            s.grip_blocked = True
            print(f"[teleop] RECOVERY FAILED after {soft}: errors still present -> clear it in Desk, then release and "
                  "re-press the grip")
            return False
        s.last_recovered = ",".join(soft)
        self._had_errors = False                    # the ROBOT ERROR banner may fire again on the next fault
        print(f"[teleop] RECOVERED: robot.recover() cleared {soft} (soft reflex, recovery #{s.recover_count}); the "
              "impedance tracking motion restarts on the next command, latching at the current pose")
        return True

    def _controller_jumped(self, pose: np.ndarray, now: float) -> bool:
        """Controller-jump guard. Compares the raw pose with the previous input tick's; a step beyond
        ``ctrl_jump_m`` / ``ctrl_jump_deg`` (scaled by the elapsed input ticks, up to CTRL_JUMP_MAX_TICKS, so a
        late input thread is not mistaken for a glitch) is lost tracking: count it, print it and, if
        clutched, freeze the target and refuse the clutch until the grip is released and re-pressed."""
        s, cfg = self.s, self.cfg
        if cfg.ctrl_jump_m <= 0 and cfg.ctrl_jump_deg <= 0:
            return False
        prev = s.last_pose
        if prev is None:
            return False
        dp, da = self._pose_error(pose, prev)
        last_t = getattr(self, "_last_input_t", None)
        ticks = 1.0 if last_t is None else min(max((now - last_t) * cfg.input_hz, 1.0), CTRL_JUMP_MAX_TICKS)
        lim_m, lim_deg = cfg.ctrl_jump_m * ticks, cfg.ctrl_jump_deg * ticks
        over_m = cfg.ctrl_jump_m > 0 and dp > lim_m
        over_r = cfg.ctrl_jump_deg > 0 and da > math.radians(lim_deg)
        if not (over_m or over_r):
            return False
        s.ctrl_jump_count += 1
        s.last_ctrl_jump = (dp, math.degrees(da))
        msg = (f"raw controller pose jumped {dp * 1000:.0f} mm / {math.degrees(da):.0f} deg in one input tick "
               f"({ticks:.1f} ticks elapsed; limits {lim_m * 1000:.0f} mm / {lim_deg:.0f} deg): Quest tracking lost; "
               f"{np.round(prev[:3, 3], 3).tolist()} -> {np.round(pose[:3, 3], 3).tolist()}")
        if s.clutch:
            # target frozen: raw_target is cleared and the clutch dropped, so the servo loop sends nothing and
            # the arm holds the last commanded reference; the held grip never re-latches onto the glitch
            self._refuse("ctrl_jump", msg, stop_robot=False)
        elif now - self._ctrl_jump_last_print_t > 0.5:
            print(f"[teleop] controller jump (unclutched, counted only): {msg}")
            self._ctrl_jump_last_print_t = now
        return True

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
    def _refuse(self, kind: str, msg: str, stop_robot: bool) -> None:
        """Drop the clutch, block the grip until released, optionally stop the controller; print loudly."""
        s = self.s
        s.clutch, s.grip_blocked, s.raw_target, s.hold = False, True, None, False
        s.guard_trips += 1
        s.last_guard = f"{kind}: {msg}"
        self._set_posture(False)
        print(f"[teleop] {kind.upper()} GUARD: {msg} -> clutch refused, nothing commanded; "
              "release and re-press the grip to try again")
        if stop_robot:
            try:
                self.robot.stop()
            except Exception as exc:  # the refusal itself must never raise
                print(f"[teleop] robot.stop() after guard trip failed: {exc}")

    @staticmethod
    def _pose_error(T_a: np.ndarray, T_b: np.ndarray) -> Tuple[float, float]:
        """(translation [m], rotation [rad]) between two poses."""
        dp = float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))
        da = float(np.linalg.norm(matrix_to_rotvec(T_a[:3, :3] @ T_b[:3, :3].T)))
        return dp, da

    def _set_posture(self, on: bool) -> None:
        """Clutched posture recovery: while the grip is held the robot's nullspace posture task pulls joint 6 toward
        its home angle, 90 deg (the hand pose is unchanged to first order: the pull lives in the redundant elbow /
        wrist swivel); the moment the grip is released it is damping only, so nothing moves on its own. Station
        2026-11-30: the wrist wound joint 5 onto its stop (11:46), then with a joint-5/7 pull the arm chose the other
        branch, base swung 80 deg, joint 6 at 170 deg (12:58); in sim a joint-6 pull from that run's 15 s posture
        settles at q6 = 90 deg with 28 deg of margin, where the 5/7 pull left it at 142 deg with 20."""
        s, cfg = self.s, self.cfg
        on = bool(on) and cfg.posture_k > 0
        if on == s.posture_on:
            return
        setter = getattr(self.robot, "set_posture_pull", None)
        if setter is not None:
            setter(POSTURE_JOINTS, cfg.posture_k if on else 0.0)
        s.posture_on = on

    def _home_sequence(self) -> None:
        """Trigger-home (servo thread, blocking). Hold-to-run: the arm moves only while the index trigger stays
        pressed; releasing it stops the sequence at any stage (countdown: nothing has moved; lift: the hand stays
        where it is; JointMotion: ``robot.stop()`` ramps it down and the arm stays where it stopped). Countdown
        first, nothing moves; then the hand is lifted ``home_lift_m`` straight up through the normal impedance path
        (leashes, guards and the velocity caps all apply) so the JointMotion does not start with the fingers in the
        mat; then the tracker is stopped and ``robot.home()`` runs as an asynchronous JointMotion at ``home_dyn``
        (x the robot's global factor), polled until it finishes. The next grip re-latches wherever the arm is
        (HOME when it completed). Refused while the gripper holds something. The joystick click / E-stop stop it too."""
        s, cfg = self.s, self.cfg
        s.home_requested, s.homing = False, True
        try:
            st = self.robot.get_state()
            w = st.get("gripper_width")
            if s.gripper_closed and w is not None and float(w) > HOME_HELD_MIN_W:
                print(f"[teleop] HOME refused: the gripper is holding something ({float(w) * 1000:.0f} mm). Put it down "
                      "(B), then hold the trigger again.")
                return
            t0, shown = time.time(), None
            while time.time() - t0 < cfg.home_countdown_s:
                if not s.rtr_held or s.stop_requested:
                    print("[teleop] HOME cancelled (trigger released)")
                    return
                left = int(math.ceil(cfg.home_countdown_s - (time.time() - t0)))
                if left != shown:
                    shown = left
                    print(f"[teleop] HOME in {left}... keep the trigger held (release = cancel). Hand on the E-stop.")
                time.sleep(0.05)
            if not s.rtr_held or s.stop_requested:
                print("[teleop] HOME cancelled (trigger released)")
                return
            with self._lock:
                s.clutch, s.hold, s.raw_target = False, False, None
            self._set_posture(False)
            actual = np.asarray(st["ee_pose"], dtype=float).copy()
            goal = actual.copy()
            goal[2, 3] = actual[2, 3] + cfg.home_lift_m
            print(f"[teleop] HOME: lifting {cfg.home_lift_m * 100:.0f} cm first (z {actual[2, 3]:.2f} -> {goal[2, 3]:.2f} m)")
            prev = actual.copy()
            t0 = time.time()
            while time.time() - t0 < HOME_LIFT_S and not s.stop_requested:
                if not s.rtr_held:
                    with self._lock:
                        s.target, s.hold = prev.copy(), True          # the hand stays where the lift got to
                    print("[teleop] HOME stopped during the lift (trigger released); the hand holds where it is")
                    return
                st = self.robot.get_state()
                actual = np.asarray(st["ee_pose"], dtype=float)
                if actual[2, 3] >= goal[2, 3] - 0.02:
                    break
                prev = self._serve(goal, prev, actual, st, raw_is_goal=True)
                time.sleep(1.0 / cfg.servo_hz)
            if s.stop_requested:
                return
            print(f"[teleop] HOME: JointMotion to HOME_Q at dynamics {cfg.home_dyn:g} x the robot's factor; keep the "
                  "trigger held, release = stop where it is")
            self.robot.stop()                     # ends the impedance tracker; servo() starts a new one afterwards
            wait_still(self.robot)                # the JointMotion assumes a standing arm (see _joint_motion_to_home)
            if not s.rtr_held or s.stop_requested:
                print("[teleop] HOME cancelled (trigger released after the lift); the arm stays where it is")
                return
            t0 = time.time()
            stopped = self._joint_motion_to_home()
            if stopped is None:                   # a motion-generator reflex that recover() cleared: one more try
                stopped = self._joint_motion_to_home(retry=True)
            with self._lock:
                s.target, s.raw_target, s.hold = None, None, False
            if stopped:
                why = "trigger released" if not s.rtr_held else ("stop requested" if s.stop_requested else "timeout")
                print(f"[teleop] HOME stopped ({why}); the arm stays where it is, the next grip re-latches there")
                return
            s.home_count += 1
            print(f"[teleop] HOME: done in {time.time() - t0:.1f} s (trigger-home #{s.home_count})")
            if self.recorder is not None:
                self.recorder.mark_reset()      # the next recorded episode starts from a clean reset
        except Exception as exc:
            s.grip_blocked = True
            print(f"[teleop] HOME failed: {exc} -> release and re-press the grip (it re-latches where the arm is)")
        finally:
            s.homing = False
            s.rtr_held_since = None

    def _joint_motion_to_home(self, retry: bool = False) -> Optional[bool]:
        """The trigger-home's JointMotion to HOME_Q, hold-to-run, polled until it finishes. Returns False when it
        completed, True when it was stopped (trigger released / stop / timeout), and None when libfranka aborted it
        with a motion-generator discontinuity reflex that ``robot.recover()`` cleared and the arm is NOT at HOME_Q
        yet (the caller issues the move once more; a second abort is raised like any other error). When the reflex
        fired with the arm already at HOME_Q the move counts as completed.

        2026-12-08 (three times in 30 min of recording): ``joint_motion_generator_acceleration_discontinuity`` /
        ``..._velocity_discontinuity``, twice at the very end of the move with control_command_success_rate 0.94
        ("Motion finished commanded, but the robot is still moving"), once at its start with success rate 1.0 while
        joint 4 was still moving from the lift. Each cost a Desk visit to clear. Start-up homing (home_with_recovery)
        waits for standstill and recovers from exactly this, and never faulted; this is the same treatment."""
        s, cfg = self.s, self.cfg
        self.robot.home(blocking=False, dynamics=cfg.home_dyn)
        t0, stopped = time.time(), False
        while self.robot.is_moving():
            if not s.rtr_held or s.stop_requested or time.time() - t0 > HOME_MOTION_TIMEOUT_S:
                self.robot.stop()
                stopped = True
                break
            time.sleep(0.02)
        try:
            self.robot.wait(5.0)                  # join: re-raises a motion error, returns at once after stop()
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            generator_reflex = "motion_generator" in msg and "discontinuity" in msg
            if stopped or retry or not generator_reflex or not hasattr(self.robot, "recover"):
                raise
            print(f"[teleop] HOME: the JointMotion ended in a motion-generator reflex ({msg[:140]}); recovering")
            if not self.robot.recover():
                raise
            wait_still(self.robot)
            q = np.asarray(self.robot.get_state()["q"], dtype=float).reshape(7)
            if bool(np.all(np.abs(q - HOME_Q) <= HOME_TRIGGER_TOL_RAD)):
                print("[teleop] HOME: recovered; the arm is at HOME_Q, counting the move as done")
                return False
            if not s.rtr_held or s.stop_requested:
                print("[teleop] HOME: recovered, arm not at HOME_Q, trigger released; the arm stays where it is")
                return True
            print("[teleop] HOME: recovered, arm not at HOME_Q: one more JointMotion (keep the trigger held)")
            return None
        return stopped

    def _servo_step(self, st: Optional[Dict] = None) -> Optional[np.ndarray]:
        s, cfg = self.s, self.cfg
        if s.home_requested and not s.stop_requested:
            self._home_sequence()
            return None
        with self._lock:
            holding = s.hold and not s.clutch and s.target is not None and not s.stop_requested
            clutched = s.clutch and not s.stop_requested and s.raw_target is not None and s.target is not None
            if not holding and not clutched:
                self._set_posture(False)
                return None
            raw, prev = (s.target.copy() if holding else s.raw_target.copy()), s.target.copy()
            engaging = s.engage_pending and not holding
        self._set_posture(clutched and not engaging)
        if st is None:
            t0 = time.perf_counter()
            st = self.robot.get_state()
            self._tm["state_ms"] = (self._tm.get("state_ms") or 0.0) + (time.perf_counter() - t0) * 1000.0
        actual = np.asarray(st["ee_pose"], dtype=float)
        if holding:
            # grip released: the frozen target keeps pulling the arm the last few mm / deg. Serve it through the
            # leashes (position, rotation, joint velocity) exactly like a live target, but never move it.
            return self._serve(prev, prev, actual, st, raw_is_goal=True)
        if engaging:
            # engage guard: the very first command after a latch must start where the arm is
            dp, da = self._pose_error(raw, actual)
            if dp > cfg.engage_max_m or da > math.radians(cfg.engage_max_deg):
                with self._lock:
                    self._refuse("engage", f"first-tick error {dp * 1000:.0f} mm / {math.degrees(da):.0f} deg exceeds "
                                           f"{cfg.engage_max_m * 1000:.0f} mm / {cfg.engage_max_deg:.0f} deg",
                                 stop_robot=False)
                return None
            with self._lock:
                s.engage_pending = False
        else:
            # tracking guard: the arm must stay near what we last commanded (catches a runaway controller)
            dp, da = self._pose_error(prev, actual)
            if dp > cfg.track_max_m or da > math.radians(cfg.track_max_deg):
                with self._lock:
                    self._refuse("tracking", f"measured EE is {dp * 1000:.0f} mm / {math.degrees(da):.0f} deg from the last "
                                             f"commanded target (limits {cfg.track_max_m * 1000:.0f} mm / "
                                             f"{cfg.track_max_deg:.0f} deg); controller stopped",
                                 stop_robot=True)
                return None
        return self._serve(raw, prev, actual, st)

    def _serve(self, raw: np.ndarray, prev: np.ndarray, actual: np.ndarray, st: Dict,
               raw_is_goal: bool = False) -> np.ndarray:
        """Advance the commanded target from ``prev`` toward ``raw`` (smoothing, per-tick caps), apply the
        leashes relative to the measured pose ``actual`` and the z floor, command it. With ``raw_is_goal``
        (grip released) nothing advances: ``raw`` is the frozen target and only the leashes act on it."""
        s, cfg = self.s, self.cfg
        # exponential smoothing toward the raw target
        a = 1.0 if raw_is_goal else cfg.alpha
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
        # leash: never command a position more than leash_m ahead of the measured EE. The excess is held
        # back, not dropped: raw_target keeps the full hand displacement, so the commanded target keeps
        # advancing as the arm catches up.
        held = 0.0
        if cfg.leash_m > 0:
            ahead = new[:3, 3] - actual[:3, 3]
            dist = float(np.linalg.norm(ahead))
            if dist > cfg.leash_m:
                held = dist - cfg.leash_m
                new[:3, 3] = actual[:3, 3] + ahead * (cfg.leash_m / dist)
        # rotation leash: the commanded orientation may never lead the measured one by more than leash_deg. Near the
        # wrist singularity (joint 6 within sing_soft_deg of 0 / 180 deg) the allowance shrinks to SING_ROT_MIN of
        # that at the hard margin: a saturated spring moment is what fed the joint-5/7 swing there (2026-11-30 10:13)
        held_deg = 0.0
        q_now = st.get("q")
        sing_scale = 1.0
        if cfg.sing_soft_deg > 0 and q_now is not None:
            q6 = float(np.asarray(q_now, dtype=float).reshape(7)[5])
            s_soft, s_hard = math.radians(cfg.sing_soft_deg), math.radians(min(cfg.sing_hard_deg, cfg.sing_soft_deg))
            s_margin = min(abs(q6), abs(q6 - math.pi))
            if s_margin < s_soft:
                sing_scale = max(SING_ROT_MIN, (s_margin - s_hard) / max(s_soft - s_hard, 1e-9))
        if cfg.leash_deg > 0:
            rv_lead = matrix_to_rotvec(new[:3, :3] @ actual[:3, :3].T)
            lead = float(np.linalg.norm(rv_lead))
            max_lead = math.radians(cfg.leash_deg * sing_scale)
            if lead > max_lead:
                held_deg = math.degrees(lead - max_lead)
                new[:3, :3] = rotvec_to_matrix(rv_lead * (max_lead / lead)) @ actual[:3, :3]
        # joint-velocity leash: when a joint nears its velocity limit, shrink the lead of the reference over the
        # measured pose (translation AND rotation) down to nothing, so the spring stops pulling before libfranka's
        # joint_velocity_violation reflex (a hard fault) fires. The raw hand target is kept, like the leash above.
        dq_frac, dq_joint, dq_scale = 0.0, -1, 1.0
        dq, q = st.get("dq"), st.get("q")
        if cfg.dq_leash_start > 0 and dq is not None:
            dq = np.asarray(dq, dtype=float).reshape(7)
            if q is not None:      # the limit in the direction each joint moves, from the FR3 position-dependent envelope
                lo, up = fr3_joint_velocity_limits(q)
                allowed = np.where(dq >= 0, up, -lo)
            else:
                allowed = FR3_DQ_MAX
            ratios = np.abs(dq) / np.maximum(allowed, 0.05)
            dq_joint = int(np.argmax(ratios))
            dq_frac = float(ratios[dq_joint])
            if dq_frac > cfg.dq_leash_start:
                span = max(cfg.dq_leash_full - cfg.dq_leash_start, 1e-6)
                dq_scale = float(min(max((cfg.dq_leash_full - dq_frac) / span, 0.0), 1.0))
                new[:3, 3] = actual[:3, 3] + dq_scale * (new[:3, 3] - actual[:3, 3])
                rv_lead = matrix_to_rotvec(new[:3, :3] @ actual[:3, :3].T)
                new[:3, :3] = rotvec_to_matrix(rv_lead * dq_scale) @ actual[:3, :3]
                now = time.time()
                if now - self._dq_last_print_t >= 1.0:
                    self._dq_last_print_t = now
                    near = ""
                    if q is not None:
                        qj = float(np.asarray(q, dtype=float).reshape(7)[dq_joint])
                        near = (f", q={qj:+.2f} rad in [{FR3_Q_MIN[dq_joint]:+.2f}, {FR3_Q_MAX[dq_joint]:+.2f}]"
                                + (" NEAR ITS POSITION LIMIT: that side of the workspace is out of reach, come back"
                                   if allowed[dq_joint] < 0.5 * FR3_DQ_MAX[dq_joint] else ""))
                    print(f"[teleop] JOINT-VELOCITY LEASH: joint {dq_joint + 1} at {dq_frac * 100:.0f} % of its limit "
                          f"({abs(float(dq[dq_joint])):.2f} of {float(allowed[dq_joint]):.2f} rad/s allowed{near}); reference "
                          f"lead scaled to {dq_scale * 100:.0f} % (held ticks so far: {s.dq_leash_count + 1}).")
        # joint-limit guard: with the Jacobian, stop the spring pushing a near-limit joint further in, and push it
        # back out from the hard margin on (the leashes above cannot tell which way is out)
        qlim_joint, qlim_mode = -1, ""
        if (cfg.qlim_soft_deg > 0 or cfg.sing_soft_deg > 0) and q is not None:
            lead6 = np.concatenate([new[:3, 3] - actual[:3, 3], matrix_to_rotvec(new[:3, :3] @ actual[:3, :3].T)])
            lead6, qlim_joint, qlim_mode = self._joint_limit_guard(lead6, np.asarray(q, dtype=float).reshape(7))
            if qlim_mode:
                new[:3, 3] = actual[:3, 3] + lead6[:3]
                new[:3, :3] = rotvec_to_matrix(lead6[3:]) @ actual[:3, :3]
                now = time.time()
                if now - self._qlim_last_print_t >= 1.0:
                    self._qlim_last_print_t = now
                    qj = float(np.asarray(q, dtype=float).reshape(7)[qlim_joint])
                    if qlim_mode.startswith("sing-"):
                        near = 0.0 if abs(qj) < abs(qj - math.pi) else 180.0
                        print(f"[teleop] WRIST-SINGULARITY GUARD: joint 6 is {math.degrees(abs(qj - math.radians(near))):.0f} deg "
                              f"from {near:.0f} deg (q6={math.degrees(qj):+.0f} deg), where joints 5 and 7 line up and the "
                              "wrist can swing between them; "
                              + ("pushing it away" if qlim_mode.endswith("push") else "no longer pushing it closer")
                              + f" (ticks so far: {s.qlim_count + 1}). Hand tilt {s.tilt_deg:.0f} deg from vertical: "
                              "untwist the wrist back toward how it sits at home.")
                    else:
                        margin = math.degrees(min(qj - FR3_Q_MIN[qlim_joint], FR3_Q_MAX[qlim_joint] - qj))
                        print(f"[teleop] JOINT-LIMIT GUARD: joint {qlim_joint + 1} is {margin:.0f} deg from its position limit "
                              f"(q={qj:+.2f} in [{FR3_Q_MIN[qlim_joint]:+.2f}, {FR3_Q_MAX[qlim_joint]:+.2f}]); "
                              + ("pushing it back out" if qlim_mode == "push" else "no longer pushing it toward the limit")
                              + f" (ticks so far: {s.qlim_count + 1}). Hand tilt {s.tilt_deg:.0f} deg from vertical: "
                              "bring the gripper back toward pointing down / come back toward the middle of the table.")
        # contact leash: the estimated external force says the hand is pressing on something. Scale the part of the
        # position lead that pushes INTO the contact (along -F_ext) from 1 at contact_n to 0 at contact_full_n, so
        # the spring can touch but not lean with its full 16 N. Off while the gripper holds a load (its weight is in
        # the estimate). 2026-11-30: both wrist swings followed a 15 N press on the kettle's switch and a slip.
        f_ext = st.get("f_ext")
        f_n, contact_scale = 0.0, 1.0
        if f_ext is not None:
            f_ext = np.asarray(f_ext, dtype=float).reshape(3)
            f_n = float(np.linalg.norm(f_ext))
            if cfg.contact_n > 0 and f_n > cfg.contact_n and not s.gripper_closed:
                into_dir = -f_ext / f_n
                lead_p = new[:3, 3] - actual[:3, 3]
                into = float(lead_p @ into_dir)
                if into > 0:
                    span = max(cfg.contact_full_n - cfg.contact_n, 1e-6)
                    contact_scale = float(min(max((cfg.contact_full_n - f_n) / span, 0.0), 1.0))
                    new[:3, 3] = actual[:3, 3] + lead_p - (1.0 - contact_scale) * into * into_dir
                    now = time.time()
                    if now - self._contact_last_print_t >= 1.0:
                        self._contact_last_print_t = now
                        print(f"[teleop] CONTACT LEASH: {f_n:.0f} N on the hand; the push into it is scaled to "
                              f"{contact_scale * 100:.0f} % (ticks so far: {s.contact_count + 1}). Pressing harder does "
                              "nothing: the hand can touch, not lean. Lift off before changing direction.")
        # wrist-ring detector: joints 5 and 7 swinging against each other (7 Hz, growing) is the failure that ended
        # the 10:13 and 10:35 runs; nothing in the leashes stops it once it is going, so stop the controller at once
        if cfg.ring_dq > 0 and dq is not None:
            now = time.time()
            dq_arr = np.asarray(dq, dtype=float).reshape(7)
            self._ring_hist.append((now, float(dq_arr[4]), float(dq_arr[6])))
            self._ring_hist = [h for h in self._ring_hist if now - h[0] <= RING_WINDOW_S]
            worst_j, worst_rev = -1, 0
            for col, j in ((1, 4), (2, 6)):
                signs = [math.copysign(1.0, h[col]) for h in self._ring_hist if abs(h[col]) >= cfg.ring_dq]
                rev = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
                if rev > worst_rev:
                    worst_j, worst_rev = j, rev
            if worst_rev >= cfg.ring_reversals:
                col = 1 if worst_j == 4 else 2
                peak = max(abs(h[col]) for h in self._ring_hist)
                q6_deg = math.degrees(float(np.asarray(q, dtype=float).reshape(7)[5])) if q is not None else float("nan")
                self._ring_hist = []
                with self._lock:
                    s.ring_count += 1
                    s.f_ext_n = f_n
                    self._refuse("wrist-ring", f"joint {worst_j + 1} reversed direction {worst_rev} times within "
                                               f"{RING_WINDOW_S:.1f} s at more than {cfg.ring_dq:.1f} rad/s (peak {peak:.1f} rad/s): "
                                               f"the wrist is ringing (q6={q6_deg:.0f} deg, {f_n:.0f} N on the hand); controller "
                                               "stopped. Lift the hand off whatever it touched and untwist the wrist",
                                 stop_robot=True)
                return actual.copy()
        # workspace floor: never command the EE below z_min; the raw hand target keeps its value (like the leash)
        zclamp = cfg.z_min is not None and new[2, 3] < cfg.z_min
        if zclamp:
            hand_z = new[2, 3]
            new[2, 3] = cfg.z_min
            now = time.time()
            if now - self._zmin_last_print_t >= 1.0:
                self._zmin_last_print_t = now
                print(f"[teleop] Z-MIN: commanded z clamped to {cfg.z_min:.3f} m (hand asks {hand_z:.3f} m, raw target "
                      f"{raw[2, 3]:.3f} m). Lowering further does nothing; pick by closing the gripper. "
                      f"(clamped ticks so far: {s.zmin_clamp_count + 1})")
        with self._lock:
            if not raw_is_goal:
                s.target = new               # while holding, the frozen goal stays; only the command is leashed
            s.servo_count += 1
            s.leash_held_m = held
            s.leash_held_deg = held_deg
            s.dq_frac, s.dq_leash_joint, s.dq_leash_scale = dq_frac, dq_joint, dq_scale
            s.dq_leash_active = dq_scale < 1.0
            if s.dq_leash_active:
                s.dq_leash_count += 1
            s.qlim_joint, s.qlim_mode = qlim_joint, qlim_mode
            if qlim_mode:
                s.qlim_count += 1
            s.f_ext_n, s.contact_scale = f_n, contact_scale
            if contact_scale < 1.0:
                s.contact_count += 1
            s.tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-actual[2, 2])))))
            s.zmin_active = zclamp
            if zclamp:
                s.zmin_clamp_count += 1
        t0 = time.perf_counter()
        with self.robot_lock:
            self.robot.servo(new)
        self._tm["servo_ms"] = (time.perf_counter() - t0) * 1000.0
        if self.recorder is not None:
            self.recorder.set_command(ee_pose=new)
        return new

    def _joint_limit_guard(self, lead6: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, int, str]:
        """Adjust a 6-D lead (dp [m], drot [rad] of the reference over the measured pose) so that the impedance
        spring does not drive a joint within ``qlim_soft_deg`` of a position limit further toward it, and pushes
        a joint within ``qlim_hard_deg`` (or past the limit) back out with ``qlim_push`` x its rated torque.
        Torque model: tau_j = J[:, j] . (K lead) with K = diag(k_trans x3, k_rot x3) (the spring wrench mapped
        through the Jacobian; the clip and the other joints are ignored, the sign is what matters). Returns
        (lead, joint acted on or -1, "" / "hold" / "push" / "sing-hold" / "sing-push"). The same rule keeps joint 6
        ``sing_soft_deg`` / ``sing_hard_deg`` away from 0 and 180 deg, the wrist singularity."""
        cfg = self.cfg
        # barriers: the position limits of every joint, and for joint 6 the wrist singularity at 0 and 180 deg
        # (joints 5 and 7 line up there; the spring's moment then pumps a 5-vs-7 swing that moves the hand hardly
        # at all - station 2026-11-30 10:13, q6 = 158 deg, 7 Hz, 3.3 rad/s on joint 7). Deepest barrier wins.
        cands = []                                   # (depth 0..1, margin, joint, sign, soft, hard, kind)
        if cfg.qlim_soft_deg > 0:
            soft, hard = math.radians(cfg.qlim_soft_deg), math.radians(min(cfg.qlim_hard_deg, cfg.qlim_soft_deg))
            margins_hi, margins_lo = FR3_Q_MAX - q, q - FR3_Q_MIN
            worst = int(np.argmin(np.minimum(margins_hi, margins_lo)))
            margin = float(min(margins_hi[worst], margins_lo[worst]))
            if margin < soft:
                sign = 1.0 if margins_hi[worst] <= margins_lo[worst] else -1.0    # +1: the upper limit is the near one
                cands.append(((soft - margin) / soft, margin, worst, sign, soft, hard, ""))
        if cfg.sing_soft_deg > 0:
            soft, hard = math.radians(cfg.sing_soft_deg), math.radians(min(cfg.sing_hard_deg, cfg.sing_soft_deg))
            for s in (0.0, math.pi):
                margin = abs(float(q[5]) - s)
                if margin < soft:
                    sign = 1.0 if float(q[5]) < s else -1.0                         # +1: the singular value is above q6
                    cands.append(((soft - margin) / soft, margin, 5, sign, soft, hard, "sing-"))
        if not cands:
            return lead6, -1, ""
        _, margin, worst, sign, soft, hard, kind = max(cands)
        K = np.array([cfg.k_trans] * 3 + [cfg.k_rot] * 3)
        u = fr3_jacobian(q)[:, worst]
        denom = float(u @ (K * u))
        if denom < 1e-9:
            return lead6, -1, ""
        tau = float(u @ (K * lead6))                 # spring torque on the joint, + increases q
        toward = sign * tau                          # torque toward the near limit
        if margin <= hard:
            want = -cfg.qlim_push * float(FR3_TAU_MAX[worst])          # push out, whatever the hand asks
            mode = "push"
        else:
            w = (soft - margin) / max(soft - hard, 1e-9)                # 0 at soft -> 1 at hard
            want = min(toward, (1.0 - w) * max(toward, 0.0)) if toward > 0 else toward
            mode = "hold" if want < toward - 1e-12 else ""
        if not mode:
            return lead6, -1, ""
        lead6 = lead6 + ((sign * want - tau) / denom) * u
        return lead6, worst, kind + mode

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
        """One servo-loop iteration: command, read state once, report errors, log (with per-call timing)."""
        self._prev_tick_t0, self._tick_t0 = self._tick_t0, time.perf_counter()
        self._tm = dict(state_ms=0.0, servo_ms=None)
        try:
            self._servo_step()
        except Exception as exc:
            # a franky exception (reflex, communication error...) must be visible and must not
            # keep streaming targets: drop the clutch so the next grip re-latches from the real pose
            self.servo_error_count += 1
            with self._lock:
                was_clutched, self.s.clutch = self.s.clutch, False
                self.s.hold = False              # the controller is gone; stop serving the frozen target
                self.s.grip_blocked = True       # a still-held grip must not re-latch into the error
            print(f"[teleop] servo error: {exc}" + (" -> clutch released; release and re-press the grip to continue"
                                                     if was_clutched else ""))
        try:
            t0 = time.perf_counter()
            st = self.robot.get_state()
            self._tm["state_ms"] = (self._tm.get("state_ms") or 0.0) + (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            print(f"[teleop] get_state failed: {exc}")
            return
        self._check_robot_errors(st)
        if self.recorder is not None:
            self.recorder.set_clutch(self.s.clutch)     # the steps.npz clutch column (converter --trim-clutch)
        if self.logger is not None:
            self._log_row(time.time(), st)
        if self.on_tick is not None:
            try:
                self.on_tick(self)
            except Exception as exc:  # noqa: BLE001 - the server's bookkeeping must not stop the servo loop
                print(f"[teleop] on_tick hook failed: {exc}")

    def _check_robot_errors(self, st: Dict) -> None:
        has = bool(st.get("has_errors", False))
        if has and not self._had_errors:
            soft, hard = classify_robot_errors(str(st.get("errors", "")))
            hint = ("soft reflex: release the grip, then re-press it -> robot.recover() runs once and tracking restarts"
                    if soft and not hard and self.cfg.auto_recover else
                    "hard fault: NOT auto-recovered; clear it in Desk (or robot.recover() deliberately), then release and re-grip")
            print(f"[teleop] ROBOT ERROR: {st.get('errors') or '(no detail)'}  -- {hint}")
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
            ctrl_ms = s.ctrl_read_ms_max if s.input_count else None
            s.ctrl_read_ms_max = 0.0
            serving = clutch or s.hold
            leash_mm = s.leash_held_m * 1000.0 if serving else None
            leash_deg = s.leash_held_deg if serving else None
            hold = s.hold
            dq_frac = s.dq_frac if serving else None
            jumps, recovers, zclamps, dql = s.ctrl_jump_count, s.recover_count, s.zmin_clamp_count, s.dq_leash_count
            fext_n, ccount, rcount, posture_on, hcount = s.f_ext_n, s.contact_count, s.ring_count, s.posture_on, s.home_count
        tnow = time.perf_counter()
        dt_ms = None if self._tick_t0 is None or self._prev_tick_t0 is None else (self._tick_t0 - self._prev_tick_t0) * 1000.0
        tick_ms = None if self._tick_t0 is None else (tnow - self._tick_t0) * 1000.0
        grip_ms = None
        n_reads = getattr(self.robot, "gripper_read_count", None)
        if n_reads is not None and n_reads != self._grip_reads_seen:
            grip_ms = float(getattr(self.robot, "gripper_read_ms_last", 0.0))
            self._grip_reads_seen = n_reads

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
               bool(st.get("has_errors", False)), st.get("errors", ""),
               dt_ms, tick_ms, ctrl_ms, self._tm.get("state_ms"), self._tm.get("servo_ms"), self._log_ms_prev,
               grip_ms, leash_mm, jumps, recovers, zclamps, dq_frac, dql,
               *(np.round(np.asarray(st["q"], dtype=float).reshape(7), 4).tolist() if st.get("q") is not None else [None] * 7),
               leash_deg, hold, s.qlim_count, round(s.tilt_deg, 1), round(fext_n, 2), ccount, rcount, posture_on, hcount]
        t0 = time.perf_counter()
        self.logger.write(row)
        self._log_ms_prev = (time.perf_counter() - t0) * 1000.0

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
        qm = ""
        if st.get("q") is not None:      # the joint nearest a position limit, as degrees of margin (shows a wound-up wrist)
            q = np.asarray(st["q"], dtype=float).reshape(7)
            margin = np.minimum(q - FR3_Q_MIN, FR3_Q_MAX - q)
            j = int(np.argmin(margin))
            qm = f" qmargin=j{j + 1}:{math.degrees(margin[j]):.0f}deg"
        ql = f" qlim=j{s.qlim_joint + 1}({s.qlim_mode})" if s.qlim_mode else ""
        ql += " posture=j6" if s.posture_on else ""
        return (f"t={t_loop:5.1f}s clutch={'HOMING' if s.homing else ('ON ' if s.clutch else ('hold' if s.hold else 'off'))}{'(blocked)' if s.grip_blocked else ''} "
                f"target={tgt} actual={act} "
                f"rot_err_deg={trv} gripper={s.gripper_jog or ('HELD' if s.gripper_closed else 'open')} w={gw:.3f} "
                f"in={hz_in:.0f}Hz servo={hz_servo:.0f}Hz dof={self.cfg.dof} guard_trips={s.guard_trips} "
                f"leash_held={s.leash_held_m * 1000:.0f}mm/{s.leash_held_deg:.0f}deg dq={s.dq_frac * 100:.0f}%"
                f"{f'(j{s.dq_leash_joint + 1})' if s.dq_leash_joint >= 0 else ''}{'(LEASH)' if s.dq_leash_active else ''}{qm}{ql} "
                f"tilt={s.tilt_deg:.0f}deg fext={s.f_ext_n:.0f}N{'(CONTACT)' if s.contact_scale < 1.0 else ''}"
                f"{f' rings={s.ring_count}' if s.ring_count else ''} "
                f"ctrl_jumps={s.ctrl_jump_count} recoveries={s.recover_count} "
                f"zmin={'CLAMP' if s.zmin_active else 'ok'}")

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
            if self.recorder is not None and self.recorder.recording:
                self.recorder.stop(success=None, reason="shutdown")
            if self.logger is not None:
                self.logger.close()
                print(f"[teleop] log written: {self.logger.path} ({self.logger.rows} rows)")

    # ---- episode recording from the terminal ---------------------------------------------
    RECORD_HELP = ("[record] commands (type + Enter): r = start an episode (task: --task / 't <text>'), "
                   "d = end it as a SUCCESS, f = end it as a FAILURE, x = discard it (false start), "
                   "t <text> = set the task, u <name> = set the subtask ('u -' clears it), n <text> = note on the running "
                   "episode, c = the next episode CONTINUES from this state (no reset), ? = this help")

    def record_command(self, line: str) -> Optional[str]:
        """One terminal command for the recorder (see RECORD_HELP); returns a message to print, None for an empty line."""
        rec = self.recorder
        line = line.strip()
        if not line or rec is None:
            return None
        cmd, _, arg = line.partition(" ")
        cmd, arg = cmd.lower(), arg.strip()
        try:
            if cmd in ("r", "rec", "start"):
                if not self.task:
                    return "[record] no task set: 't <text>' first (or --task on the command line)"
                d = rec.start(self.task, subtask=self.subtask, start_state="continued" if getattr(self, "_continue_next", False) else None)
                self._continue_next = False
                n = len(rec.episodes) + 1
                return f"\n[record] ======== REC #{n} this session ========\n[record] recording -> {d}"
            if cmd in ("d", "done", "s", "success"):
                return _saved_block(rec, rec.stop(success=True))
            if cmd in ("f", "fail", "failure"):
                return _saved_block(rec, rec.stop(success=False))
            if cmd in ("x", "discard"):
                eid = rec.discard()
                return f"[record] discarded {eid}" if eid else "[record] not recording"
            if cmd in ("t", "task"):
                if not arg:
                    return f"[record] task: {self.task!r}"
                self.task = arg
                return f"[record] task set: {self.task!r}"
            if cmd in ("u", "subtask"):
                self.subtask = None if arg in ("", "-") else arg
                return f"[record] subtask: {self.subtask!r}"
            if cmd in ("n", "note"):
                if not rec.recording:
                    return "[record] not recording"
                rec.event("note", text=arg)
                return f"[record] noted: {arg!r}"
            if cmd in ("c", "continue"):
                self._continue_next = True
                return "[record] the next episode starts as 'continued' (no reset between the subtasks)"
            if cmd in ("?", "h", "help"):
                return self.RECORD_HELP
            return f"[record] unknown command {line!r}; ? for help"
        except Exception as exc:  # noqa: BLE001 - a recorder problem must never stop teleop
            return f"[record] {type(exc).__name__}: {exc}"

    def _stdin_loop(self) -> None:
        """Terminal commands for the recorder while teleop runs (a thread blocked on stdin; ends with the process)."""
        while self._running:
            try:
                line = sys.stdin.readline()
            except (ValueError, OSError):
                return
            if not line:          # EOF: no terminal
                return
            msg = self.record_command(line)
            if msg:
                print(msg)

    def run(self, duration: Optional[float] = None) -> None:
        """Normal teleop: run until A/B, Ctrl-C or ``duration``; print a status line each second."""
        self.start()
        t_start = time.time()
        last_print = t_start
        in0 = servo0 = 0
        if self.recorder is not None:
            print(self.RECORD_HELP)
            print(f"[record] task: {self.task!r}" + (f", subtask {self.subtask!r}" if self.subtask else "") +
                  f"; episodes -> {self.recorder.root}")
            threading.Thread(target=self._stdin_loop, daemon=True, name="teleop-stdin").start()
        try:
            while True:
                now = time.time()
                if self.s.stop_requested:
                    print("[teleop] joystick click -> stopping")
                    if self.recorder is not None and self.recorder.recording:
                        print("[record] " + _summary_line(self.recorder.stop(success=None, reason="stop")))
                    break
                if duration is not None and now - t_start >= duration:
                    print(f"[teleop] duration {duration}s reached -> stopping")
                    break
                if now - last_print >= 1.0:
                    el = now - last_print
                    hz_in = (self.s.input_count - in0) / el
                    hz_sv = (self.s.servo_count - servo0) / el
                    in0, servo0 = self.s.input_count, self.s.servo_count
                    line = self._status(now - t_start, hz_in, hz_sv)
                    if self.recorder is not None and self.recorder.recording:
                        r = self.recorder.status()
                        line += f" REC {r['seconds']:.0f}s n={r['steps']}" + (f" late={r['late_ticks']}" if r["late_ticks"] else "")
                    print(line)
                    last_print = now
                time.sleep(0.02)
        except KeyboardInterrupt:
            print("[teleop] Ctrl-C -> stopping")
        finally:
            # one last row so a stop/release that ended the loop (A/B, clutch drop) is in the log deterministically
            if self.logger is not None:
                try:
                    self._log_row(time.time())
                except Exception as exc:  # noqa: BLE001
                    print(f"[teleop] final log row failed: {exc}")
            self.shutdown()


def _summary_line(s: Dict) -> str:
    return (f"saved {s['episode_id']}: {s['n_steps']} steps / {s['seconds']:.1f} s, success={s['success']}, "
            f"{s['start_state']}" + (f", {s['late_ticks']} late ticks" if s.get("late_ticks") else ""))


STALE_CAMERA_RATIO = 0.8   # a camera that delivered a new frame on fewer than this share of steps froze or stalled


def count_usable_episodes(root: str) -> int:
    """Successful teleop episodes under ``root`` that are not flagged ``exclude`` in their meta.json (what the dataset
    build keeps)."""
    n = 0
    for name in os.listdir(root) if os.path.isdir(root) else []:
        mp = os.path.join(root, name, "meta.json")
        if not os.path.isfile(mp):
            continue
        try:
            with open(mp) as f:
                m = json.load(f)
        except (OSError, ValueError):
            continue
        if m.get("source") == "teleop" and m.get("success") and not m.get("exclude"):
            n += 1
    return n


def _saved_block(rec, s: Dict) -> str:
    """The lines printed after d / f: the summary, the session and on-disk counts, and a loud warning when a camera
    stopped delivering frames during the episode (2026-12-08: the wrist ZED Mini's USB 3 link dropped mid-episode and
    the last 17 s of wrist.avi were one stale frame; nothing else in the console said so)."""
    n_session = len(rec.episodes)
    lines = ["[record] " + _summary_line(s),
             f"[record] ======== #{n_session} this session; {count_usable_episodes(rec.root)} usable successes on disk ========"]
    from recorder import stream_garbled
    garbled = {c: k for c, k in (s.get("abrupt_frames") or {}).items() if stream_garbled(k, int(s.get("n_steps") or 0))}
    if garbled:
        lines.append("[record] !!!!!!!! CAMERA GARBLED: " + ", ".join(f"{c} jumped abruptly on {k} frames" for c, k in garbled.items())
                     + " -- the stream delivered shifted / row-streaked frames (a failing USB link delivers garbage before it drops);"
                       " the converter skips such an episode; re-seat the camera cable and consider 'x'-ing / excluding it !!!!!!!!")
    stale = {c: r for c, r in (s.get("fresh_frame_ratio") or {}).items() if r < STALE_CAMERA_RATIO}
    if stale:
        lines.append("[record] !!!!!!!! CAMERA STALE: " + ", ".join(f"{c} delivered new frames on only {r:.0%} of steps" for c, r in stale.items())
                     + " -- the video is frozen for part of this episode; check the camera (lsusb -d 2b03:f682 for the "
                       "ZED Mini) and consider 'x'-ing / excluding it !!!!!!!!")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Guided check mode
# --------------------------------------------------------------------------------------
@dataclass
class StepResult:
    name: str
    passed: Optional[bool]       # None = timeout / not evaluated
    measured: str
    axis_obs: Optional[Tuple[int, float]] = None   # (dominant base axis idx, sign) for axis steps
    delta: Optional[np.ndarray] = None             # measured hand displacement in the workspace frame [m]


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
        """Commanded EE displacement since the latch, in the WORKSPACE frame (forward/left/up = +x/+y/+z)."""
        with self.tp._lock:
            if self.s.raw_target is None or self.s.ref_ee is None:
                return None
            return self.tp.to_workspace(self.s.raw_target[:3, 3] - self.s.ref_ee[:3, 3])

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
                self._record(name, None, "stop (joystick click) during the countdown")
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
        self._prompt(n, "gripper", "Press A (gripper should CLOSE and stay closed).")
        self._phase("gripper_grasp")
        r = self._wait(lambda: True if self.s.gripper_closed else None, lambda: "waiting for A")
        if r is None:
            self._record("gripper", None, "A press not detected")
            return
        t_close = time.time()
        print(f"   grasp sent (width now {self.tp.robot.gripper_width:.3f} m). Let go of A: it must STAY closed. Then press B.")
        self._phase("gripper_release")
        time.sleep(0.5)
        if not self.s.gripper_closed:
            self._record("gripper", False, "the gripper opened without B")
            return
        r = self._wait(lambda: True if not self.s.gripper_closed else None, lambda: "waiting for B")
        if r is None:
            self._record("gripper", False, "grasp OK and held, but B (release) not detected")
            return
        self._record("gripper", True, f"grasp held until B, open after {time.time() - t_close:.1f} s, "
                                      f"gripper width={self.tp.robot.gripper_width:.3f} m")

    def step_jog(self, n: int) -> None:
        self._prompt(n, "jog", "Tap A (close), then HOLD B about a second: the fingers open slowly in steps and finish the current step when you let go.")
        self._phase("gripper_grasp")
        if self._wait(lambda: True if self.s.gripper_closed else None, lambda: "waiting for A") is None:
            self._record("jog", None, "A tap not detected")
            return
        self.tp.robot.gripper_wait(3.0)
        w_closed = float(self.tp.robot.gripper_width)
        self._phase("gripper_jog")
        if self._wait(lambda: True if self.s.gripper_jog == "opening" else None, lambda: "waiting for B to be held") is None:
            self._record("jog", False, "B held, but no slow open started")
            return
        if self._wait(lambda: True if self.s.gripper_jog == "" else None, lambda: "waiting for B to be let go") is None:
            self._record("jog", False, "slow open started, but letting go of B was not seen")
            return
        time.sleep(0.5)
        w_stop = float(self.tp.robot.gripper_width)
        ok = w_closed + 0.005 < w_stop < self.tp.cfg.gripper_open_width - 0.005
        self._record("jog", ok, f"fingers {w_closed:.3f} -> stopped at {w_stop:.3f} m (open = {self.tp.cfg.gripper_open_width:.3f})")

    def step_exit(self, n: int) -> None:
        self._prompt(n, "exit", "Click the joystick to finish.")
        self._phase("exit")
        t0 = time.time()
        while time.time() - t0 < self.timeout and not self.s.stop_requested:
            time.sleep(0.02)
        if self.s.stop_requested:
            self._record("exit", True, "joystick click detected -> robot.stop() and clean exit")
        else:
            self._record("exit", None, "joystick not clicked within timeout; stopping anyway")

    # -- driver -----------------------------------------------------------------------------
    def run(self) -> Tuple[bool, Optional[str]]:
        tp = self.tp
        print("=" * 78)
        print("TELEOP CHECK  axis_map=%s (operator %s)  dof=%d  pos_scale=%.2f  (robot: %s)" % (
            tp.cfg.axis_map, STANCE, tp.cfg.dof, tp.cfg.pos_scale, type(tp.robot).__name__))
        print("Each step times out after %.0f s. Hold the side grip for steps 1-4; each axis step counts down\n"
              "2 s, re-latches from wherever your hand is, then measures (no need to return to a start point)." % self.timeout)
        print("=" * 78)
        tp.start()
        try:
            self.step_grip(1, "grip", "grip", "Hold the side grip (RG).")
            self.step_axis(2, "forward", "forward", "Keep holding. After the countdown, move your hand FORWARD ~10 cm "
                                                    "(the direction the arm reaches at home).", 0)
            self.step_axis(3, "left", "left", "Keep holding. After the countdown, move LEFT ~10 cm (your left = robot +y).", 1)
            self.step_axis(4, "up", "up", "Keep holding. After the countdown, LIFT ~10 cm (robot +z).", 2)
            self.step_release(5)
            self.step_grip(6, "regrip", "regrip", "Grip again (RG) - the target must re-latch to the current EE pose.")
            self.step_trigger(7)
            self.step_jog(8)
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
                print(f"Axis check failed. The map that fits what you did: {suggestion}")
                print(f"  If only the horizontal axes are rotated (up passed), the headset tracking frame is yawed: "
                      f"recenter the headset while facing the arm's +x and re-run. If up failed or the result is "
                      f"mirrored, the stance map is wrong: re-run with --axis-map \"{suggestion}\".")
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
# Start-of-session checks: home pose, alignment from the operator's actual stance
# --------------------------------------------------------------------------------------
def check_home(robot, tol_rad: float) -> Tuple[bool, np.ndarray]:
    """True if every joint is within ``tol_rad`` of HOME_Q; prints current vs expected either way."""
    q = np.asarray(robot.get_state()["q"], dtype=float).reshape(7)
    dq = q - HOME_Q
    ok = bool(np.all(np.abs(dq) <= tol_rad))
    print("[teleop] start pose check (tolerance %.1f deg per joint): %s" % (math.degrees(tol_rad), "OK" if ok else "FAILED"))
    print("         joint      current     expected(HOME_Q)   delta [deg]")
    for i in range(7):
        flag = "" if abs(dq[i]) <= tol_rad else "   <-- out of tolerance"
        print(f"         q{i + 1}      {q[i]:+8.4f}     {HOME_Q[i]:+8.4f}      {math.degrees(dq[i]):+7.2f}{flag}")
    return ok, q


class AlignmentCheck:
    """Prove the stance map from where the operator actually stands, before any command is possible.

    The operator moves the hand forward / left / up ~10 cm with the grip NOT engaged (the grip is ignored
    while this runs). Each displacement, mapped through the fixed axis map, must be dominated by robot
    +x / +y / +z respectively. Nothing is sent to the robot. On failure the measured directions, the map
    that would fit them and the likely cause are printed, and the caller refuses to start.
    """

    HAND_MIN_M = 0.06
    COUNTDOWN_S = 2.0
    REST_WINDOW_S = 0.4      # GO is printed, and the start point taken, only once the hand has stayed within
    REST_MOVE_M = 0.01       # REST_MOVE_M for REST_WINDOW_S: an operator who moved during the countdown is otherwise
    REST_WAIT_S = 5.0        # measured from mid-move (or from the end of it, and then nothing registers after GO)
    ATTEMPTS = 3             # a failed or timed-out move is simply redone; only the last attempt counts
    YAW_MIN_DEG = 10.0       # a smaller rotation of the horizontal axes is operator wobble, not a yawed headset frame
    YAW_CORRECT_DEG = 25.0   # a rotation this large is corrected even when every move still passed the dominant-axis
                             # test (2026-12-04: a 43 deg yawed frame passed with forward = equal parts +x and +y)
    YAW_AGREE_DEG = 25.0     # forward and left must imply the same yaw within this

    def __init__(self, tp: Teleop, timeout: float = 30.0, attempts: Optional[int] = None, auto_yaw: bool = True) -> None:
        self.tp, self.timeout = tp, timeout
        self.attempts = int(attempts or self.ATTEMPTS)
        self.auto_yaw = auto_yaw            # measure a consistent horizontal rotation, apply it, re-check once
        self.yaw_applied_deg: Optional[float] = None
        self.results: List[StepResult] = []

    def estimate_frame_yaw(self) -> Optional[float]:
        """Yaw [rad] by which the measured forward/left moves are rotated about the vertical (None when the two
        disagree, are too small, too vertical, or the rotation is below YAW_MIN_DEG)."""
        by_name = {r.name: r for r in self.results if r.delta is not None}
        ests = []
        for name, expected in (("forward", 0.0), ("left", math.pi / 2)):
            r = by_name.get(name)
            if r is None:
                return None
            d = r.delta
            horiz = math.hypot(d[0], d[1])
            if horiz < 0.04 or abs(d[2]) > horiz:
                return None
            ests.append((math.atan2(d[1], d[0]) - expected + math.pi) % (2 * math.pi) - math.pi)
        diff = (ests[0] - ests[1] + math.pi) % (2 * math.pi) - math.pi
        if abs(diff) > math.radians(self.YAW_AGREE_DEG):
            return None
        yaw = math.atan2(sum(math.sin(e) for e in ests), sum(math.cos(e) for e in ests))
        return yaw if abs(yaw) >= math.radians(self.YAW_MIN_DEG) else None

    def _phase(self, name: str) -> None:
        if hasattr(self.tp.ctrl, "set_phase"):
            self.tp.ctrl.set_phase(name)

    def _hand(self) -> Optional[np.ndarray]:
        with self.tp._lock:
            return None if self.tp.s.last_pose is None else self.tp.s.last_pose[:3, 3].copy()

    def step(self, n: int, name: str, text: str, desired: int) -> None:
        for attempt in range(1, self.attempts + 1):
            self._step_once(n, name, text, desired, attempt)
            if self.results[-1].passed or self.tp.s.stop_requested:
                return
            if attempt < self.attempts:
                self.results.pop()
                print(f"   retry {attempt + 1}/{self.attempts}: bring the hand back, hold it still, and after GO make one flat, "
                      f"single-axis move of 10-15 cm")

    def _step_once(self, n: int, name: str, text: str, desired: int, attempt: int = 1) -> None:
        self.tp.step_id = f"align_{name}"
        print(f"\n[align {n}/3] {text}" if attempt == 1 else f"[align {n}/3, attempt {attempt}] {text}")
        for k in range(int(round(self.COUNTDOWN_S)), 0, -1):
            print(f"   get ready... {k}")
            time.sleep(1.0)
        t0 = time.time()
        while self._hand() is None and time.time() - t0 < self.timeout:
            time.sleep(0.02)
        hand0 = self._hand()
        if hand0 is None:
            self.results.append(StepResult(name, None, "no controller pose"))
            print("   TIMEOUT: no controller pose received")
            return
        hand0 = self._wait_rest(hand0)
        print("   GO - move now (grip NOT needed; nothing is commanded).")
        self._phase(name)
        extreme = np.zeros(3)
        t0 = time.time()
        obs = None
        while time.time() - t0 < self.timeout and not self.tp.s.stop_requested:
            h = self._hand()
            if h is not None:
                d_h = h - hand0
                if np.linalg.norm(d_h) > np.linalg.norm(extreme):
                    extreme = d_h
                if np.linalg.norm(d_h) >= self.HAND_MIN_M:
                    d_b = self.tp.R_map @ d_h               # workspace frame
                    i, sgn = dominant_axis(d_b)
                    obs = (i, sgn)
                    ok = i == desired and sgn > 0
                    msg = (f"hand moved {np.linalg.norm(d_h) * 100:.1f} cm -> base {fmt_delta(d_b)}, "
                           f"expected +{AXIS_NAMES[desired]}, moved most along {'+' if sgn > 0 else '-'}{AXIS_NAMES[i]}")
                    self.results.append(StepResult(name, ok, msg, obs, d_b.copy()))
                    print(f"   {'PASS' if ok else 'FAIL'}: {msg}")
                    return
            time.sleep(0.02)
        d_b = self.tp.R_map @ extreme                # workspace frame
        moved = np.linalg.norm(extreme) > 0
        i, sgn = dominant_axis(d_b) if moved else (desired, 1.0)
        # the largest excursion is kept so a consistent frame yaw can still be estimated from a too-small move
        self.results.append(StepResult(name, None, f"hand moved only {np.linalg.norm(extreme) * 100:.1f} cm "
                                                   f"(need {self.HAND_MIN_M * 100:.0f})", (i, sgn),
                                       d_b.copy() if moved else None))
        print(f"   TIMEOUT: {self.results[-1].measured}")

    def _wait_rest(self, hand0: np.ndarray) -> np.ndarray:
        """Return the hand position once it has stayed within REST_MOVE_M for REST_WINDOW_S; after REST_WAIT_S
        of continuous motion, the current position. Measuring from rest means a hand that is still travelling
        when the countdown ends is not measured from mid-move (a short, mixed-direction result after GO)."""
        t0 = time.time()
        hist: List[Tuple[float, np.ndarray]] = [(t0, hand0)]
        warned = False
        while time.time() - t0 < self.REST_WAIT_S and not self.tp.s.stop_requested:
            time.sleep(0.02)
            h = self._hand()
            if h is None:
                continue
            now = time.time()
            hist.append((now, h))
            hist = [(ts, p) for ts, p in hist if now - ts <= self.REST_WINDOW_S]
            if now - hist[0][0] >= self.REST_WINDOW_S - 0.03 and \
                    max(float(np.linalg.norm(p - h)) for _, p in hist) < self.REST_MOVE_M:
                return h
            if not warned and now - t0 > 1.0:
                print("   hold still a moment... (the move is measured from rest)")
                warned = True
        h = self._hand()
        return hand0 if h is None else h

    def run(self) -> bool:
        ok = self._run_once()
        if not self.auto_yaw or self.yaw_applied_deg is not None:
            return ok
        yaw = self.estimate_frame_yaw()
        if yaw is None or (ok and abs(yaw) < math.radians(self.YAW_CORRECT_DEG)):
            return ok
        tp = self.tp
        up_ok = len(self.results) == 3 and self.results[2].passed is True
        print(f"[teleop] forward and left both came out rotated by {math.degrees(yaw):+.0f} deg about the vertical"
              + (" (up is right)" if up_ok else "") + ": the headset's tracking frame is yawed relative to the robot. "
              f"Applying a {-math.degrees(yaw):+.0f} deg headset-yaw correction for this session and re-checking "
              f"(pass --headset-yaw {math.degrees(tp.cfg.headset_yaw - yaw):.0f} next time to start with it).")
        tp.set_headset_yaw(tp.cfg.headset_yaw - yaw)
        self.yaw_applied_deg = -math.degrees(yaw)
        self.results = []
        return self._run_once()

    def _run_once(self) -> bool:
        tp = self.tp
        with tp._lock:
            tp.s.align_mode = True
        print("=" * 78)
        print(f"ALIGNMENT CHECK  axis_map={tp.cfg.axis_map}  (operator {STANCE})"
              + (f"  headset yaw {math.degrees(tp.cfg.headset_yaw):+.0f} deg" if tp.cfg.headset_yaw else ""))
        print("Stand where you will teleoperate. Do NOT hold the grip. Three hand moves of ~10 cm, nothing is commanded.")
        print("=" * 78)
        try:
            self.step(1, "forward", "Move your hand FORWARD (the direction the arm reaches at home).", 0)
            self.step(2, "left", "Move your hand LEFT (your left = robot +y).", 1)
            self.step(3, "up", "LIFT your hand (robot +z).", 2)
        finally:
            with tp._lock:
                tp.s.align_mode = False
            tp.step_id = ""
        ok = len(self.results) == 3 and all(r.passed for r in self.results)
        if ok:
            print(f"[teleop] alignment OK: forward/left/up -> workspace +x/+y/+z with axis_map={tp.cfg.axis_map} "
                  f"(workspace yaw {math.degrees(tp.cfg.workspace_yaw):.1f} deg"
                  + (f", headset yaw {math.degrees(tp.cfg.headset_yaw):+.0f} deg" if tp.cfg.headset_yaw else "") + ")")
            return True
        if self.auto_yaw and self.yaw_applied_deg is None and self.estimate_frame_yaw() is not None:
            return False                        # run() prints the yaw finding and re-checks; no failure banner yet
        obs = {k: r.axis_obs for k, r in zip(range(3), self.results) if r.axis_obs is not None}
        fit = suggest_axis_map(tp.cfg.axis_map, obs) if len(obs) == 3 else None
        up_ok = len(self.results) == 3 and self.results[2].passed is True
        print("!" * 78)
        print("[teleop] ALIGNMENT FAILED - refusing to start. Measured:")
        for r in self.results:
            print(f"    {r.name:8s} {'PASS' if r.passed else ('TIMEOUT' if r.passed is None else 'FAIL'):8s} {r.measured}")
        if fit:
            print(f"    map that fits what you did: {fit}")
        if up_ok and fit:
            print("    Up is right but the horizontal axes are rotated: the headset tracking frame is yawed relative to "
                  "the robot. Recenter the headset (hold the Oculus button) while facing the arm's +x, then re-run. "
                  "Do NOT bake this into the map.")
        else:
            print(f"    Up or handedness is wrong: the stance map does not match where you stand. "
                  f"Re-run with --axis-map \"{fit}\" if the fit above matches your stance, or stand {STANCE}."
                  if fit else "    Repeat with clearer single-axis moves of at least 6 cm.")
        print("    Use --no-align to skip this check (not recommended).")
        print("!" * 78)
        return False


class TrackingCheck:
    """Prove the headset is tracking the controller before the alignment moves and before any command is possible.

    oculus_reader hands over poses only (no validity flag), so this is behavioural. Three steps with the grip NOT
    engaged: (0) wake: wave the controller in front of the headset until it is tracked (the hand has travelled
    WAKE_PATH_M with no jump for WAKE_QUIET_S); an untracked controller reports a frozen pose (the Quest's parked
    pose, 0.1 mm of jitter, station 2026-11-30 11:25 and 13:1x), which used to pass the still step with "wandered
    0 mm" and then fail the sweep the moment tracking started; (1) hold the controller still for STILL_S: the pose
    stream must keep coming (>= MIN_RATE_HZ distinct updates), the position may wander at most STILL_MAX_M and must
    wander at least STILL_MIN_M (a tracked hand jitters 1-5 mm; frozen = not tracked); (2) sweep the hand slowly
    ~20 cm away and back: it must reach SWEEP_MIN_M and return to within RETURN_MAX_M of the start. In both steps the controller-jump guard
    (``--ctrl-jump-m`` per input tick, counted in ``ctrl_jump_count``) must not trip: a headset that cannot see
    the controller, or is re-solving its own position (lying on its back looking at the ceiling, lenses covered,
    just moved), teleports the controller tens of centimetres with no stall in the stream, which is exactly what
    the alignment moves then fail on. Nothing is sent to the robot. On failure the cause is named and the
    caller refuses to start (exit code 3, like the alignment check).
    """

    COUNTDOWN_S = 2.0
    STILL_S = 2.0
    STILL_MAX_M = 0.010      # resting wander allowed over STILL_S (real tracking: ~1 mm)
    STILL_MIN_M = 0.0003     # ... and required: below this the position is frozen = the controller is not tracked
    WAKE_PATH_M = 0.10       # wake step: the hand must travel this far (tracked) ...
    WAKE_QUIET_S = 1.5       # ... and then go this long without a tracking jump
    MIN_RATE_HZ = 20.0       # distinct pose updates per second while still (the stream runs at 30-60 Hz)
    SWEEP_MIN_M = 0.15       # the slow sweep must get at least this far from the start
    RETURN_MAX_M = 0.03      # and come back this close to it
    ATTEMPTS = 3             # a failed step is simply redone; only the last attempt counts

    def __init__(self, tp: Teleop, timeout: float = 30.0, attempts: Optional[int] = None) -> None:
        self.tp, self.timeout = tp, timeout
        self.attempts = int(attempts or self.ATTEMPTS)
        self.results: List[StepResult] = []

    def _with_retries(self, fn, hint: str) -> None:
        for attempt in range(1, self.attempts + 1):
            fn()
            if self.results[-1].passed or self.tp.s.stop_requested:
                return
            if attempt < self.attempts:
                self.results.pop()
                print(f"   retry {attempt + 1}/{self.attempts}: {hint}")

    def _phase(self, name: str) -> None:
        if hasattr(self.tp.ctrl, "set_phase"):
            self.tp.ctrl.set_phase(name)

    def _hand(self) -> Optional[np.ndarray]:
        with self.tp._lock:
            return None if self.tp.s.last_pose is None else self.tp.s.last_pose[:3, 3].copy()

    def _jumps(self) -> int:
        with self.tp._lock:
            return int(self.tp.s.ctrl_jump_count)

    def _countdown(self, n: int, text: str) -> Optional[np.ndarray]:
        print(f"\n[tracking {n}/3] {text}")
        for k in range(int(round(self.COUNTDOWN_S)), 0, -1):
            print(f"   get ready... {k}")
            time.sleep(1.0)
        t0 = time.time()
        while self._hand() is None and time.time() - t0 < self.timeout:
            time.sleep(0.02)
        hand0 = self._hand()
        if hand0 is None:
            print("   TIMEOUT: no controller pose received")
        return hand0

    def step_wake(self) -> None:
        """Wait until the headset actually tracks the controller: the operator waves it in view until the hand has
        travelled WAKE_PATH_M and WAKE_QUIET_S have passed since the last tracking jump (the jump is what happens
        when tracking locks on from the parked pose). Nothing is commanded."""
        self.tp.step_id = "track_wake"
        print("\n[tracking 1/3] WAVE the controller slowly in front of the headset (grip NOT held; nothing is commanded) "
              "until tracking locks on...")
        self._phase("wake")
        t0 = time.time()
        while self._hand() is None and time.time() - t0 < self.timeout:
            time.sleep(0.02)
        last = self._hand()
        if last is None:
            self.results.append(StepResult("wake", None, "no controller pose"))
            print("   TIMEOUT: no controller pose received")
            return
        path, jumps0, t_quiet = 0.0, self._jumps(), time.time()
        shown = -1
        while time.time() - t0 < self.timeout and not self.tp.s.stop_requested:
            h = self._hand()
            j = self._jumps()
            if j != jumps0:                       # tracking (re)locked: the pose teleported; start the quiet clock again
                jumps0, t_quiet, path = j, time.time(), 0.0
            elif h is not None:
                step = float(np.linalg.norm(h - last))
                if step < 0.05:                   # (a jump is counted above, not as path)
                    path += step
            last = h if h is not None else last
            quiet = time.time() - t_quiet
            if path >= self.WAKE_PATH_M and quiet >= self.WAKE_QUIET_S:
                break
            pct = int(min(path / self.WAKE_PATH_M, 1.0) * 100)
            if shown < 0 or pct // 25 != shown // 25:
                shown = pct
                print(f"   tracked travel {path * 100:.0f} / {self.WAKE_PATH_M * 100:.0f} cm")
            time.sleep(0.02)
        ok = path >= self.WAKE_PATH_M and time.time() - t_quiet >= self.WAKE_QUIET_S
        msg = (f"tracking locked: {path * 100:.0f} cm of tracked travel, quiet for {time.time() - t_quiet:.1f} s" if ok else
               f"the controller never settled into tracking ({path * 100:.0f} cm of tracked travel, {self._jumps()} jumps)")
        self.results.append(StepResult("wake", ok, msg))
        print(f"   {'PASS' if ok else 'FAIL'}: {msg}")

    def step_still(self) -> None:
        self.tp.step_id = "track_still"
        hand0 = self._countdown(2, f"HOLD the controller still for {self.STILL_S:.0f} s (grip NOT held; nothing is commanded).")
        if hand0 is None:
            self.results.append(StepResult("still", None, "no controller pose"))
            return
        print("   GO - hold still.")
        self._phase("still")
        j0 = self._jumps()
        pts, last, updates = [hand0], hand0, 0
        t0 = time.time()
        while time.time() - t0 < self.STILL_S and not self.tp.s.stop_requested:
            h = self._hand()
            if h is not None:
                if np.any(h != last):
                    updates += 1
                    last = h
                pts.append(h)
            time.sleep(0.005)
        arr = np.asarray(pts)
        wander = float(np.max(np.linalg.norm(arr - arr.mean(axis=0), axis=1)))
        rate = updates / max(time.time() - t0, 1e-6)
        jumps = self._jumps() - j0
        frozen = wander < self.STILL_MIN_M
        ok = not frozen and wander <= self.STILL_MAX_M and rate >= self.MIN_RATE_HZ and jumps == 0
        msg = (f"position FROZEN (wandered {wander * 1000:.2f} mm): the headset is not tracking the controller"
               if frozen else f"held still: wandered {wander * 1000:.0f} mm, {rate:.0f} pose updates/s, {jumps} jumps")
        self.results.append(StepResult("still", ok, msg))
        print(f"   {'PASS' if ok else 'FAIL'}: {msg}")

    def step_sweep(self) -> None:
        self.tp.step_id = "track_sweep"
        hand0 = self._countdown(3, "Move the controller SLOWLY about 20 cm in any direction and bring it back "
                                   "(grip NOT held; nothing is commanded).")
        if hand0 is None:
            self.results.append(StepResult("sweep", None, "no controller pose"))
            return
        print("   GO - move out and back.")
        self._phase("sweep")
        j0 = self._jumps()
        extreme, reached, back_m = 0.0, False, None
        t0 = time.time()
        while time.time() - t0 < self.timeout and not self.tp.s.stop_requested:
            h = self._hand()
            if h is not None:
                d = float(np.linalg.norm(h - hand0))
                extreme = max(extreme, d)
                reached = reached or d >= self.SWEEP_MIN_M
                if reached and d <= self.RETURN_MAX_M:
                    back_m = d
                    break
            time.sleep(0.02)
        jumps = self._jumps() - j0
        if back_m is None:
            ok = False
            msg = (f"sweep reached {extreme * 100:.0f} cm" + (" but did not come back within "
                   f"{self.RETURN_MAX_M * 100:.0f} cm of the start" if reached else
                   f" (need {self.SWEEP_MIN_M * 100:.0f})") + f", {jumps} jumps")
        else:
            ok = jumps == 0
            msg = f"sweep reached {extreme * 100:.0f} cm and came back to {back_m * 100:.1f} cm of the start, {jumps} jumps"
        self.results.append(StepResult("sweep", ok, msg))
        print(f"   {'PASS' if ok else 'FAIL'}: {msg}")

    def run(self) -> bool:
        tp = self.tp
        with tp._lock:
            tp.s.align_mode = True                      # the grip is ignored while this runs
        print("=" * 78)
        print("TRACKING CHECK  (is the headset tracking the controller? nothing is commanded)")
        print("=" * 78)
        try:
            self.step_wake()
            if self.results and self.results[-1].passed:
                self._with_retries(self.step_still, "hold the controller still, arm supported if it helps")
            if self.results and self.results[-1].passed:
                self._with_retries(self.step_sweep, "one slow move of ~20 cm out and back to where it started")
        finally:
            with tp._lock:
                tp.s.align_mode = False
            tp.step_id = ""
        ok = len(self.results) == 3 and all(r.passed for r in self.results)
        if ok:
            print(f"[teleop] tracking OK: {self.results[0].measured}; {self.results[1].measured}; {self.results[2].measured}")
            return True
        print("!" * 78)
        print("[teleop] TRACKING FAILED - refusing to start. Measured:")
        for r in self.results:
            print(f"    {r.name:6s} {'PASS' if r.passed else ('TIMEOUT' if r.passed is None else 'FAIL'):8s} {r.measured}")
        jumps = sum(1 for r in self.results if r.passed is False and " 0 jumps" not in r.measured)
        if jumps:
            print("    The controller pose JUMPED (more than --ctrl-jump-m in one input tick) with no stall in the stream: "
                  "the headset is re-solving its own position or cannot see the controller.")
        elif any(r.passed is False and ("FROZEN" in r.measured or "never settled" in r.measured) for r in self.results):
            print("    The controller is not being tracked: its reported position is frozen (the Quest's parked pose). "
                  "Wear the headset, or point it at the controller, and wave the controller in its view; the ring and "
                  "the controller's LEDs must be visible to the headset cameras.")
        elif any(r.passed is False and "updates/s" in r.measured for r in self.results):
            print("    The controller wandered while held still, or the pose stream is too slow: the headset is not "
                  "tracking it steadily.")
        elif len(self.results) == 2:
            print("    The hand did not come back to where it started: the tracking frame drifted during a 20 cm move.")
        print("    Fix: WEAR the headset (passthrough), or stand it upright facing you and the robot with the lenses clear "
              "(nothing within 30 cm), lights on, and wait 10 s after moving it. Keep the controller in front of it at "
              "arm's length, your body not between them. Then re-run.")
        print("    Use --no-tracking-check to skip this check (not recommended).")
        print("!" * 78)
        return False


def speed_caps(servo_hz: float, max_speed_mps: Optional[float] = None, max_rot_speed_dps: Optional[float] = None,
               max_step_m: Optional[float] = None, max_step_deg: Optional[float] = None) -> Dict[str, float]:
    """Resolve the user-facing speed caps into the per-servo-tick steps the servo loop clamps with.

    Precedence per axis group: explicit per-tick step (legacy ``--max-step-*``) > speed flag > default speed.
    Returns ``step_m``, ``step_deg`` (per tick) and the equivalent ``speed_mps``, ``rot_dps``.
    """
    if servo_hz <= 0:
        raise ValueError(f"servo_hz must be positive, got {servo_hz}")
    if max_step_m is not None:
        step_m = float(max_step_m)
    else:
        step_m = float(MAX_SPEED_MPS if max_speed_mps is None else max_speed_mps) / servo_hz
    if max_step_deg is not None:
        step_deg = float(max_step_deg)
    else:
        step_deg = float(MAX_ROT_SPEED_DPS if max_rot_speed_dps is None else max_rot_speed_dps) / servo_hz
    if step_m <= 0 or step_deg <= 0:
        raise ValueError("speed caps must be positive")
    return dict(step_m=step_m, step_deg=step_deg, speed_mps=step_m * servo_hz, rot_dps=step_deg * servo_hz)


def home_first(robot, tol_rad: float, dynamics: float = HOME_DYN, robot_dyn: Optional[float] = None,
               ask: Optional[Callable[[str], str]] = None, confirm: bool = False,
               countdown_s: float = HOME_FIRST_COUNTDOWN_S) -> int:
    """``--home-first``: show current vs HOME_Q; if the arm is already within tolerance nothing moves; otherwise
    a ``countdown_s`` countdown (Ctrl-C aborts) and ``robot.home()`` (blocking). With ``confirm`` (``--home-confirm``)
    the countdown is replaced by the prompt "Enter to continue, q to quit". MOVES THE ARM.

    Returns 0 when homed or already home, 4 when the operator quit / aborted (nothing moved), 2 when home() raised.
    """
    ok, _ = check_home(robot, tol_rad)
    if ok:
        print("[teleop] --home-first: already within tolerance of HOME_Q; not moving")
        return 0
    eff = f"{dynamics:g}" if robot_dyn is None else f"{dynamics:g} x robot {robot_dyn:g} = {dynamics * robot_dyn:.3f}"
    if confirm:
        print(f"[teleop] Arm will move to HOME \u2014 Enter to continue, q to quit   "
              f"(blocking JointMotion, relative dynamics {eff}; hand on the E-stop)")
        try:
            ans = (ask or input)("> ")        # resolved at call time so tests can patch builtins.input
        except EOFError:
            ans = "q"
        if ans.strip().lower().startswith("q"):
            print("[teleop] quit at the home prompt; nothing moved")
            return 4
    else:
        print(f"[teleop] Arm will move to HOME in {countdown_s:g} s \u2014 Ctrl-C to abort   "
              f"(blocking JointMotion, relative dynamics {eff}; hand on the E-stop)")
        try:
            left = countdown_s
            while left > 0:
                print(f"[teleop]   homing in {left:.0f}...")
                time.sleep(min(1.0, left))
                left -= 1.0
        except KeyboardInterrupt:
            print("\n[teleop] aborted before the homing move; nothing moved")
            return 4
    print("[teleop] homing...")
    t0 = time.time()
    try:
        home_with_recovery(robot, dynamics, tol_rad)
    except Exception as exc:  # noqa: BLE001  (a reflex / error state must be reported, not raised through main)
        print(f"[teleop] home() FAILED after {time.time() - t0:.1f} s: {exc} -- recover in Desk / robot.recover() and retry")
        return 2
    print(f"[teleop] home() done in {time.time() - t0:.1f} s")
    return 0


def wait_still(robot, timeout: float = 2.0, dq_max: float = 0.01) -> None:
    """Wait until every joint is slower than ``dq_max`` rad/s (a JointMotion must start from standstill, or
    libfranka's motion generator raises a discontinuity reflex). Same rule as the robot server's homing."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        dq = np.asarray(robot.get_state().get("dq", [0.0]), dtype=float)
        if np.max(np.abs(dq)) < dq_max:
            return
        time.sleep(0.05)


def home_with_recovery(robot, dynamics: float, tol_rad: float) -> None:
    """``robot.home()`` the way scripts/robot_server.py does it: recover a robot that is already in error, start
    from standstill, and when the homing move itself ends in a reflex, recover and either accept (arm within
    ``tol_rad`` of HOME_Q) or issue the move once more. Any failure of the second move is raised.

    2026-12-02 (teleop --home-first, cold start, arm far from home): libfranka aborted the move at 0.0 s with
    ``joint_motion_generator_acceleration_discontinuity`` and control_command_success_rate 0.4, i.e. most of the
    first 100 control packets were late; the same start-of-motion signature as 2026-12-01 (0.6), where the second
    attempt ran clean. MOVES THE ARM."""
    if robot.get_state().get("has_errors") and hasattr(robot, "recover"):
        print("[teleop] home: robot reports errors; recovering before the homing move")
        robot.recover()
    wait_still(robot)
    try:
        robot.home(blocking=True, dynamics=dynamics)
    except Exception as exc:  # noqa: BLE001
        if not hasattr(robot, "recover"):
            raise
        recovered = bool(robot.recover())
        wait_still(robot)
        q = np.asarray(robot.get_state()["q"], dtype=float).reshape(7)
        if recovered and bool(np.all(np.abs(q - HOME_Q) <= tol_rad)):
            print(f"[teleop] home: the homing move ended in a reflex ({str(exc)[:120]}); recovered, arm is at HOME_Q: continuing")
            return
        if not recovered:
            raise
        print(f"[teleop] home: the homing move ended in a reflex ({str(exc)[:120]}); recovered, arm is not at HOME_Q: "
              "one more homing move (stand clear)")
        robot.home(blocking=True, dynamics=dynamics)


# --------------------------------------------------------------------------------------
# Tracking report (computed from the servo log CSV)
# --------------------------------------------------------------------------------------
def load_servo_log(path: str, with_timing: bool = False):
    """Read a teleop CSV -> (t_rel [s], clutch [bool], target xyz [m], EE xyz [m]); missing cells are NaN.

    With ``with_timing`` a fifth element is returned: {column: array} for the timing columns present in the
    file (None for logs written before they existed).
    """
    t, clutch, tgt, ee = [], [], [], []
    timing: Dict[str, list] = {}
    counters: Dict[str, list] = {}

    def f(v):
        return float(v) if v not in ("", None) else float("nan")

    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        tcols = [c for c in TeleopLogger.TIMING_COLUMNS + ("dq_frac", "fext_n") if c in (rd.fieldnames or [])]
        for row in rd:
            t.append(f(row["t_rel"]))
            clutch.append(row.get("clutch", "") in ("1", "True", "true"))
            tgt.append([f(row["tgt_x"]), f(row["tgt_y"]), f(row["tgt_z"])])
            ee.append([f(row["ee_x"]), f(row["ee_y"]), f(row["ee_z"])])
            for c in tcols:
                timing.setdefault(c, []).append(f(row[c]))
            for c in TeleopLogger.COUNTER_COLUMNS:
                if c in row:
                    counters.setdefault(c, []).append(f(row[c]))
    out = (np.asarray(t, dtype=float), np.asarray(clutch, dtype=bool),
           np.asarray(tgt, dtype=float).reshape(-1, 3), np.asarray(ee, dtype=float).reshape(-1, 3))
    if not with_timing:
        return out
    tm = {c: np.asarray(v, dtype=float) for c, v in timing.items()} if timing else None
    if counters:
        tm = dict(tm or {})
        tm.update({c: np.asarray(v, dtype=float) for c, v in counters.items()})
    return out + (tm,)


def counter_events(t: np.ndarray, timing: Optional[Dict[str, np.ndarray]], column: str) -> Optional[List[float]]:
    """t_rel of every increment of a cumulative counter column (None if the log lacks the column)."""
    if not timing or column not in timing:
        return None
    c = timing[column]
    out: List[float] = []
    prev = 0.0
    for i in range(len(c)):
        if np.isfinite(c[i]):
            if c[i] > prev:
                out.extend([float(t[i])] * int(round(c[i] - prev)))
            prev = c[i]
    return out


def controller_jumps(t: np.ndarray, clutch: np.ndarray, timing: Optional[Dict[str, np.ndarray]]) -> Optional[List[Tuple[float, bool]]]:
    """(t_rel, was_clutched) of every controller-jump guard trip, from the cumulative ``ctrl_jump_count`` column
    (None for logs written before the column existed). A jump is attributed to the row where the count rose; the
    clutch flag is that of the previous row (the guard drops the clutch on the jump itself)."""
    if not timing or "ctrl_jump_count" not in timing:
        return None
    c = timing["ctrl_jump_count"]
    out: List[Tuple[float, bool]] = []
    prev = 0.0
    for i in range(len(c)):
        if not np.isfinite(c[i]):
            continue
        if c[i] > prev:
            out.extend((float(t[i]), bool(clutch[i - 1]) if i > 0 else bool(clutch[i])) for _ in range(int(round(c[i] - prev))))
        prev = c[i]
    return out


#: tracking-report stall attribution: which timing column explains a slow tick, and on which row relative
#: to the stall row (dt_ms at row i spans the PREVIOUS tick, whose calls were logged on row i-1; log_ms on
#: row i is that previous tick's CSV write).
STALL_SOURCES = (("gripper read", "grip_read_ms", -1), ("state read", "state_read_ms", -1),
                 ("set_reference", "servo_ms", -1), ("log write", "log_ms", 0), ("controller read", "ctrl_read_ms", -1))


def summarize_timing(timing: Optional[Dict[str, np.ndarray]], stall_ms: float = STALL_MS) -> Optional[Dict]:
    """Per-call timing statistics and stall attribution from the log's timing columns (None if absent)."""
    if not timing or "dt_ms" not in timing:
        return None
    dt = timing["dt_ms"]
    ok = np.isfinite(dt)
    out: Dict = {"rows": int(ok.sum()), "stall_ms": stall_ms}
    out["dt"] = dict(median=float(np.nanmedian(dt)) if ok.any() else float("nan"),
                     p95=float(np.nanpercentile(dt, 95)) if ok.any() else float("nan"),
                     max=float(np.nanmax(dt)) if ok.any() else float("nan"))
    out["calls"] = {}
    for label, col, _ in STALL_SOURCES:
        v = timing.get(col)
        if v is None or not np.isfinite(v).any():
            continue
        out["calls"][label] = dict(n=int(np.isfinite(v).sum()), mean=float(np.nanmean(v)), max=float(np.nanmax(v)))
    stalls = np.where(ok & (dt > stall_ms))[0]
    attrib: Dict[str, int] = {}
    nominal = float(np.nanmedian(dt)) if ok.any() else 33.0
    for i in stalls:
        # first source (in STALL_SOURCES order: most specific first, the gripper read is nested inside the
        # state read) that explains at least half of the excess over the nominal tick spacing
        best = "unattributed"
        need = 0.5 * (dt[i] - nominal)
        for label, col, off in STALL_SOURCES:
            v = timing.get(col)
            j = i + off
            if v is None or j < 0 or j >= len(v) or not np.isfinite(v[j]):
                continue
            if v[j] >= need:
                best = label
                break
        attrib[best] = attrib.get(best, 0) + 1
    out["stalls"] = int(len(stalls))
    out["attribution"] = dict(sorted(attrib.items(), key=lambda kv: -kv[1]))
    # regressions: things that must never stall the servo loop again
    out["regressions"] = []
    if attrib.get("gripper read"):
        out["regressions"].append(
            f"{attrib['gripper read']} stall(s) > {stall_ms:.0f} ms attributed to the Franka Hand width read. Since "
            "2026-10-29 that read runs on FrankaArm's gripper thread and get_state()/gripper_width only read a cache, "
            "so it can only stall the servo thread by holding the GIL inside franky.Gripper.width -> treat as a "
            "regression (robot.py gripper thread / franky binding).")
    return out


@dataclass
class ReleaseResult:
    index: int                    # release number (1-based)
    t_release: float              # t_rel of the first unclutched row
    err_at_release_m: float       # |target - EE| on the last clutched row
    err_settled_m: Optional[float]  # |target - EE| settle_after_s later (None = not evaluated)
    note: str = ""


@dataclass
class TrackingReport:
    """Target-vs-actual statistics from one servo log. Build with ``from_csv`` or ``compute``."""

    path: str
    rows: int
    duration_s: float
    clutched_s: float
    segments: int
    n_err: int
    err_mean_m: float
    err_p95_m: float
    err_max_m: float
    lags_s: List[float]
    lag_interrupted: int          # target started moving again before the EE settled
    lag_unsettled: int            # log ended / new latch before the EE settled
    releases: List[ReleaseResult]
    settle_m: float = REPORT_SETTLE_M
    settle_after_s: float = REPORT_SETTLE_AFTER_S
    move_mps: float = REPORT_MOVE_MPS
    timing: Optional[Dict] = None     # summarize_timing() output, when the log has timing columns
    ctrl_jumps: Optional[List[Tuple[float, bool]]] = None   # controller-jump guard trips (t_rel, was clutched)
    recoveries: Optional[List[float]] = None      # t_rel of each robot.recover() after a soft reflex
    zmin_clamp_ticks: Optional[int] = None        # servo ticks whose commanded z was lifted to z_min
    zmin_clamp_s: float = 0.0                     # the same in seconds (ticks x median tick spacing)
    dq_leash_ticks: Optional[int] = None          # servo ticks the joint-velocity leash scaled the reference
    dq_frac_max: Optional[float] = None           # highest fastest-joint fraction of its velocity limit while clutched
    qlim_ticks: Optional[int] = None              # servo ticks the joint-limit guard changed the command
    contact_ticks: Optional[int] = None           # servo ticks the contact leash scaled the reference
    fext_max_n: Optional[float] = None            # highest |external force| while serving
    ring_events: Optional[List[float]] = None     # t_rel of each wrist-ring trip

    @property
    def lag_mean_s(self) -> float:
        return float(np.mean(self.lags_s)) if self.lags_s else float("nan")

    @classmethod
    def from_csv(cls, path: str, **kw) -> "TrackingReport":
        t, clutch, tgt, ee, timing = load_servo_log(path, with_timing=True)
        return cls.compute(t, clutch, tgt, ee, path=path, timing=timing, **kw)

    @classmethod
    def compute(cls, t, clutch, tgt, ee, path: str = "", settle_m: float = REPORT_SETTLE_M,
                settle_after_s: float = REPORT_SETTLE_AFTER_S, move_mps: float = REPORT_MOVE_MPS,
                timing: Optional[Dict[str, np.ndarray]] = None) -> "TrackingReport":
        t = np.asarray(t, dtype=float)
        clutch = np.asarray(clutch, dtype=bool)
        tgt = np.asarray(tgt, dtype=float).reshape(-1, 3)
        ee = np.asarray(ee, dtype=float).reshape(-1, 3)
        n = len(t)
        have = np.all(np.isfinite(tgt), axis=1) & np.all(np.isfinite(ee), axis=1)
        err = np.full(n, np.nan)
        err[have] = np.linalg.norm(tgt[have] - ee[have], axis=1)

        # 1. target-vs-actual distance while clutched
        sel = clutch & have
        e = err[sel]
        n_err = int(sel.sum())
        err_mean = float(e.mean()) if n_err else float("nan")
        err_p95 = float(np.percentile(e, 95)) if n_err else float("nan")
        err_max = float(e.max()) if n_err else float("nan")

        # clutched segments
        starts = [i for i in range(n) if clutch[i] and (i == 0 or not clutch[i - 1])]
        ends = [i for i in range(n) if clutch[i] and (i == n - 1 or not clutch[i + 1])]
        clutched_s = float(sum(t[b] - t[a] for a, b in zip(starts, ends)))

        # 2. lag: target "moving" = displacement between consecutive clutched rows faster than move_mps
        moving = np.zeros(n, dtype=bool)
        for i in range(1, n):
            if clutch[i] and clutch[i - 1] and np.all(np.isfinite(tgt[i])) and np.all(np.isfinite(tgt[i - 1])):
                dt = t[i] - t[i - 1]
                if dt > 0:
                    moving[i] = np.linalg.norm(tgt[i] - tgt[i - 1]) / dt > move_mps
        events = []
        for i in range(1, n):
            if not (clutch[i - 1] and moving[i - 1]):
                continue
            if (clutch[i] and not moving[i]) or not clutch[i]:   # stopped while clutched, or released while moving
                events.append(i)
        lags: List[float] = []
        interrupted = unsettled = 0
        for i in events:
            j = i
            outcome = "unsettled"
            while j < n:
                if j > i and clutch[j] and not clutch[j - 1]:
                    break                                          # new latch: the target was reset to the EE
                if j > i and moving[j]:
                    outcome = "interrupted"
                    break
                if have[j] and err[j] <= settle_m:
                    lags.append(float(t[j] - t[i]))
                    outcome = "settled"
                    break
                j += 1
            if outcome == "interrupted":
                interrupted += 1
            elif outcome == "unsettled":
                unsettled += 1

        # 3. settled error settle_after_s after each release
        releases: List[ReleaseResult] = []
        for i in range(1, n):
            if not (clutch[i - 1] and not clutch[i]):
                continue
            t_r = float(t[i])
            at_rel = float(err[i - 1]) if have[i - 1] else float("nan")
            k = next((k for k in range(i, n) if t[k] >= t_r + settle_after_s), None)
            relatch = next((k2 for k2 in range(i, (k if k is not None else n - 1) + 1) if clutch[k2]), None)
            if relatch is not None:
                res = ReleaseResult(len(releases) + 1, t_r, at_rel, None,
                                    f"not evaluated: re-latched {t[relatch] - t_r:.1f} s after release")
            elif k is None:
                res = ReleaseResult(len(releases) + 1, t_r, at_rel, None,
                                    f"not evaluated: log ended {t[-1] - t_r:.1f} s after release")
            elif not have[k]:
                res = ReleaseResult(len(releases) + 1, t_r, at_rel, None, "not evaluated: no pose data")
            else:
                res = ReleaseResult(len(releases) + 1, t_r, at_rel, float(err[k]))
            releases.append(res)

        return cls(path=path, rows=n, duration_s=float(t[-1] - t[0]) if n else 0.0, clutched_s=clutched_s,
                   segments=len(starts), n_err=n_err, err_mean_m=err_mean, err_p95_m=err_p95, err_max_m=err_max,
                   lags_s=lags, lag_interrupted=interrupted, lag_unsettled=unsettled, releases=releases,
                   settle_m=settle_m, settle_after_s=settle_after_s, move_mps=move_mps,
                   timing=summarize_timing(timing), ctrl_jumps=controller_jumps(t, clutch, timing),
                   recoveries=counter_events(t, timing, "recover_count"),
                   zmin_clamp_ticks=(len(counter_events(t, timing, "zmin_clamp_count") or [])
                                     if timing and "zmin_clamp_count" in timing else None),
                   zmin_clamp_s=(len(counter_events(t, timing, "zmin_clamp_count") or []) * float(np.median(np.diff(t)))
                                 if timing and "zmin_clamp_count" in timing and n > 1 else 0.0),
                   dq_leash_ticks=(len(counter_events(t, timing, "dq_leash_count") or [])
                                   if timing and "dq_leash_count" in timing else None),
                   dq_frac_max=(float(np.nanmax(timing["dq_frac"])) if timing and "dq_frac" in timing
                                and np.isfinite(timing["dq_frac"]).any() else None),
                   qlim_ticks=(len(counter_events(t, timing, "qlim_count") or [])
                               if timing and "qlim_count" in timing else None),
                   contact_ticks=(len(counter_events(t, timing, "contact_count") or [])
                                  if timing and "contact_count" in timing else None),
                   fext_max_n=(float(np.nanmax(timing["fext_n"])) if timing and "fext_n" in timing
                               and np.isfinite(timing["fext_n"]).any() else None),
                   ring_events=counter_events(t, timing, "ring_count"))

    def format(self) -> str:
        mm = 1000.0
        out = [f"[teleop] tracking report: {self.path or '(arrays)'} ({self.rows} rows, {self.duration_s:.1f} s, "
               f"clutched {self.clutched_s:.1f} s in {self.segments} segment(s))"]
        if self.n_err:
            out.append(f"  target-vs-actual distance while clutched: mean {self.err_mean_m * mm:.1f} mm, "
                       f"p95 {self.err_p95_m * mm:.1f} mm, max {self.err_max_m * mm:.1f} mm ({self.n_err} samples)")
        else:
            out.append("  target-vs-actual distance while clutched: no clutched samples")
        n_ev = len(self.lags_s) + self.lag_interrupted + self.lag_unsettled
        if self.lags_s:
            out.append(f"  lag after the target stops (until the EE is within {self.settle_m * mm:.0f} mm): "
                       f"mean {self.lag_mean_s:.2f} s over {len(self.lags_s)} of {n_ev} stop events "
                       f"(median {float(np.median(self.lags_s)):.2f}, max {max(self.lags_s):.2f} s); "
                       f"{self.lag_interrupted} interrupted by new motion, {self.lag_unsettled} never settled")
        else:
            out.append(f"  lag after the target stops: no settled stop events ({n_ev} events: "
                       f"{self.lag_interrupted} interrupted, {self.lag_unsettled} never settled)")
        out.append(f"  settled error {self.settle_after_s:.1f} s after release:")
        if not self.releases:
            out.append("    (no releases)")
        for r in self.releases:
            at = f"{r.err_at_release_m * mm:.1f} mm at release" if math.isfinite(r.err_at_release_m) else "n/a at release"
            if r.err_settled_m is None:
                out.append(f"    #{r.index} t={r.t_release:.1f} s: {r.note} ({at})")
            else:
                out.append(f"    #{r.index} t={r.t_release:.1f} s: {r.err_settled_m * mm:.1f} mm ({at})")
        if self.ctrl_jumps is None:
            out.append("  controller jumps (lost tracking): no ctrl_jump_count column in this log")
        elif not self.ctrl_jumps:
            out.append("  controller jumps (lost tracking): 0")
        else:
            n_cl = sum(1 for _, c in self.ctrl_jumps if c)
            out.append(f"  controller jumps (lost tracking): {len(self.ctrl_jumps)} ({n_cl} while clutched -> clutch dropped, "
                       f"target frozen) at t=" + ", ".join(f"{tj:.1f}{'*' if c else ''}" for tj, c in self.ctrl_jumps) + " s")
        if self.recoveries is None:
            out.append("  reflex recoveries: no recover_count column in this log")
        else:
            out.append(f"  reflex recoveries (robot.recover() on grip after a soft reflex): {len(self.recoveries)}"
                       + (" at t=" + ", ".join(f"{x:.1f}" for x in self.recoveries) + " s" if self.recoveries else ""))
        if self.zmin_clamp_ticks is None:
            out.append("  z-min floor: no zmin_clamp_count column in this log")
        else:
            out.append(f"  z-min floor: {self.zmin_clamp_ticks} clamped servo ticks ({self.zmin_clamp_s:.1f} s)")
        if self.dq_leash_ticks is None:
            out.append("  joint-velocity leash: no dq_leash_count column in this log")
        else:
            out.append(f"  joint-velocity leash: {self.dq_leash_ticks} held servo ticks; fastest joint peaked at "
                       + (f"{self.dq_frac_max * 100:.0f} % of its velocity limit" if self.dq_frac_max is not None else "n/a"))
        if self.qlim_ticks is not None:
            out.append(f"  joint-limit guard: {self.qlim_ticks} servo ticks held back or pushed out of a position limit")
        if self.contact_ticks is not None:
            out.append(f"  contact leash: {self.contact_ticks} servo ticks with the push into a contact scaled; external force "
                       f"peaked at {self.fext_max_n:.0f} N" if self.fext_max_n is not None else
                       f"  contact leash: {self.contact_ticks} servo ticks with the push into a contact scaled")
        if self.ring_events is not None:
            out.append(f"  wrist-ring detector: {len(self.ring_events)} trip(s)"
                       + (" at t=" + ", ".join(f"{x:.1f}" for x in self.ring_events) + " s" if self.ring_events else ""))
        tm = self.timing
        if tm is None:
            out.append("  loop timing: no timing columns in this log")
        else:
            d = tm["dt"]
            out.append(f"  loop timing: tick spacing median {d['median']:.1f} ms, p95 {d['p95']:.1f} ms, max {d['max']:.1f} ms; "
                       f"{tm['stalls']} stalls > {tm['stall_ms']:.0f} ms")
            if tm["stalls"]:
                out.append("    stalled in: " + ", ".join(f"{k} {v}" for k, v in tm["attribution"].items()))
            if tm["calls"]:
                out.append("    per-call max (mean) ms: " + ", ".join(
                    f"{k} {v['max']:.1f} ({v['mean']:.2f})" for k, v in tm["calls"].items()))
            for msg in tm.get("regressions", []):
                out.append(f"    REGRESSION: {msg}")
        return "\n".join(out)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def make_recorder(robot, args, sim: bool, real: bool):
    """recorder.EpisodeRecorder for --record: cameras on the arm (robot venv: ZED SDK / RealSense), MuJoCo renders in
    --sim, synthetic frames in --dry-run; 'none' records state only."""
    import recorder as R

    root = R.DEFAULT_ROOT if args.record == "default" else args.record
    sizes = dict(R.DEFAULT_RECORD_SIZES)
    if args.wrist_camera == "zedmini":
        sizes["wrist"] = (640, 360)
    source = None
    if args.record_cameras == "auto":
        if sim:
            source = R.frames_from_sim(robot, sizes=sizes)
        else:
            from cameras import Cameras
            cams = Cameras(dry_run=not real, wrist=args.wrist_camera)
            source = R.frames_from_cameras(cams)
    rec = R.EpisodeRecorder(root, robot=robot, frame_source=source, hz=args.record_hz, camera_sizes=sizes, source="teleop",
                            backend="sim" if sim else ("real" if real else "fake"),
                            extra_meta={"teleop": {"dof": args.dof, "pos_scale": args.pos_scale, "servo_hz": args.servo_hz,
                                                   "wrist_camera": args.wrist_camera}})
    print(f"[teleop] recording episodes -> {rec.root} at {args.record_hz:g} Hz, cameras "
          f"{'none' if source is None else ', '.join(f'{k} {v[0]}x{v[1]}' for k, v in sizes.items())}")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="FakeRobot (no network to the arm)")
    ap.add_argument("--robot-run", action="store_true", help="REQUIRED to connect to the real arm")
    ap.add_argument("--sim", action="store_true", help="MuJoCo SimRobot (sim/sim_robot.py): no network, no robot")
    ap.add_argument("--fake-controller", action="store_true", help="synthetic controller; never touches adb")
    ap.add_argument("--check", action="store_true", help="guided self-test (uses FakeRobot)")
    ap.add_argument("--quest-ip", default=None, help="headset IP for adb-over-wifi (default: USB)")
    ap.add_argument("--ip", default=ROBOT_IP)
    ap.add_argument("--dof", type=int, choices=(4, 6), default=DEFAULT_DOF,
                    help="4 (default): translation + gripper, orientation locked to the EE orientation at the latch; "
                         "6: orientation teleoperated relative to the controller orientation at the latch")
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
    ap.add_argument("--posture-stiffness", type=float, default=DEFAULT_POSTURE_STIFFNESS,
                    help="impedance mode: nullspace posture task stiffness toward the start posture (0 = off)")
    ap.add_argument("--tau-frac", type=float, default=DEFAULT_TAU_FRAC,
                    help="impedance mode: bound the spring wrench (through the error clips) so that no joint is "
                         "commanded more than this fraction of its FR3 torque limit (87/87/87/87/12/12/12 Nm) in any "
                         f"configuration (default {DEFAULT_TAU_FRAC:g}; 0 disables)")
    ap.add_argument("--tau-monitor", action="store_true",
                    help="impedance mode: record peak |tau_J| per joint via a 1 kHz read-only franky callback "
                         "(adds Python work to the control thread; debugging only)")
    ap.add_argument("--gripper-force", type=float, default=30.0, help="A: grasp force [N] (the Hand applies 30-70 N; below 30 it still applies 30; a full kettle wants 40-60)")
    ap.add_argument("--open-width", type=float, default=0.08, help="B: release width [m] (0.08 = the Hand's full stroke)")
    ap.add_argument("--gripper-speed", type=float, default=0.1, help="finger speed of a tap's full move / clamp [m/s]")
    ap.add_argument("--gripper-jog-speed", type=float, default=0.010, help="finger speed while A/B is held down [m/s]")
    ap.add_argument("--gripper-jog-segment-mm", type=float, default=15.0,
                    help="a jog is a chain of moves this long [mm]: letting go leaves the fingers within one; the Hand pauses 0.24 s between moves")
    ap.add_argument("--gripper-tap-s", type=float, default=0.15, help="a press shorter than this is a tap; longer jogs the fingers")
    ap.add_argument("--collision-nm", type=float, default=DEFAULT_COLLISION_TORQUE_NM,
                    help="joint collision torque threshold [Nm] (Franka factory 20, franky default 20)")
    ap.add_argument("--collision-n", type=float, default=DEFAULT_COLLISION_FORCE_N,
                    help="Cartesian collision force threshold [N] (Franka factory 20, franky default 30)")
    ap.add_argument("--pos-scale", type=float, default=POS_SCALE, help=f"hand -> EE displacement scale (default {POS_SCALE:g})")
    ap.add_argument("--rot-scale", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.3, help="smoothing weight on new target (1 = none)")
    ap.add_argument("--max-speed-mps", type=float, default=None,
                    help=f"cap on the commanded target speed [m/s] (default {MAX_SPEED_MPS:g}); applied in the servo loop as "
                         "a per-tick step of speed / --servo-hz, after smoothing and before the leash")
    ap.add_argument("--max-rot-speed-dps", type=float, default=None,
                    help=f"cap on the commanded orientation speed [deg/s] (default {MAX_ROT_SPEED_DPS:g})")
    ap.add_argument("--max-step-m", type=float, default=None,
                    help="legacy alias: per-servo-tick translation step [m] (= --max-speed-mps / --servo-hz)")
    ap.add_argument("--max-step-deg", type=float, default=None,
                    help="legacy alias: per-servo-tick rotation step [deg] (= --max-rot-speed-dps / --servo-hz)")
    ap.add_argument("--engage-max-m", type=float, default=ENGAGE_MAX_M,
                    help="engage guard: refuse the clutch if the first-tick translation error exceeds this [m]")
    ap.add_argument("--engage-max-deg", type=float, default=ENGAGE_MAX_DEG,
                    help="engage guard: refuse the clutch if the first-tick orientation error exceeds this [deg]")
    ap.add_argument("--track-max-m", type=float, default=TRACK_MAX_M,
                    help="tracking guard: stop the controller if the EE is further than this from the last target [m]")
    ap.add_argument("--track-max-deg", type=float, default=TRACK_MAX_DEG, help="tracking guard, orientation [deg]")
    ap.add_argument("--ctrl-jump-m", type=float, default=CTRL_JUMP_M,
                    help="controller-jump guard: a raw controller displacement above this between consecutive input "
                         "ticks is lost tracking -> target frozen, clutch dropped, release + re-grip required (0 disables)")
    ap.add_argument("--ctrl-jump-deg", type=float, default=CTRL_JUMP_DEG, help="controller-jump guard, rotation [deg]")
    ap.add_argument("--z-min", type=float, default=Z_MIN,
                    help=f"workspace floor: the commanded EE z (O_T_EE origin, base frame) is clamped to this [m] "
                         f"(default {Z_MIN:g}); the raw hand target keeps its value. --no-z-min disables")
    ap.add_argument("--no-z-min", action="store_true", help="disable the workspace floor")
    ap.add_argument("--auto-recover", action=argparse.BooleanOptionalAction, default=True,
                    help=f"after a soft reflex ({', '.join(SOFT_REFLEXES)}) the next grip press calls robot.recover() "
                         "once and restarts tracking; hard faults are never auto-recovered (default on)")
    ap.add_argument("--leash-m", type=float, default=LEASH_M,
                    help="the commanded target may never be more than this far ahead of the measured EE [m]; the "
                         "excess is held back (not dropped) and released as the arm catches up (0 disables)")
    ap.add_argument("--qlim-soft-deg", type=float, default=QLIM_SOFT_DEG,
                    help="joint-limit guard: a joint this close [deg] to a position limit is no longer pushed toward it "
                         "(linearly, fully at --qlim-hard-deg); 0 disables the guard")
    ap.add_argument("--qlim-hard-deg", type=float, default=QLIM_HARD_DEG,
                    help="from this margin on (and past the limit) the joint is pushed back out")
    ap.add_argument("--qlim-push", type=float, default=QLIM_PUSH,
                    help="the push-out torque as a fraction of the joint's rated torque (87 Nm joints 1-4, 12 Nm joints 5-7)")
    ap.add_argument("--sing-soft-deg", type=float, default=SING_SOFT_DEG,
                    help="wrist-singularity guard: joint 6 this close [deg] to 0 or 180 deg (joints 5 and 7 aligned) is no "
                         "longer pushed closer (linearly, fully at --sing-hard-deg); 0 disables it")
    ap.add_argument("--sing-hard-deg", type=float, default=SING_HARD_DEG,
                    help="from this margin on joint 6 is pushed away from the singularity with --qlim-push x 12 Nm")
    ap.add_argument("--contact-n", type=float, default=CONTACT_N,
                    help="contact leash: above this external force [N] the reference's push into the contact is scaled down "
                         "(to nothing at --contact-full-n); off while the gripper holds something; 0 disables")
    ap.add_argument("--contact-full-n", type=float, default=CONTACT_FULL_N)
    ap.add_argument("--posture-k", type=float, default=POSTURE_K,
                    help="clutched posture recovery: while the grip is held, the controller's nullspace posture task pulls "
                         "joint 6 (the wrist hinge) toward its home angle of 90 deg with this stiffness [Nm/rad] (torque-capped by the "
                         "posture share of --tau-frac); grip released = damping only, nothing moves on its own; 0 = off "
                         "(then the weak all-joint pull of --posture-stiffness stays on as before)")
    ap.add_argument("--home-hold-s", type=float, default=HOME_HOLD_S,
                    help="trigger-home: hold the index trigger this long with the grip released to send the arm HOME "
                         f"(hold-to-run: {HOME_COUNTDOWN_S:g} s countdown, 15 cm lift through the impedance servo, then the "
                         "JointMotion of --home-first; releasing the trigger stops it at any stage; refused while the "
                         "gripper holds something); 0 disables")
    ap.add_argument("--ring-dq", type=float, default=RING_DQ,
                    help="wrist-ring detector: joint 5 or 7 reversing direction --ring-reversals times within 0.5 s at more "
                         "than this [rad/s] stops the controller at once; 0 disables")
    ap.add_argument("--ring-reversals", type=int, default=RING_REVERSALS)
    ap.add_argument("--leash-deg", type=float, default=LEASH_DEG,
                    help="the commanded orientation may never lead the measured one by more than this [deg]; the excess is "
                         "held back like --leash-m (0 disables)")
    ap.add_argument("--dq-leash-start", type=float, default=DQ_LEASH_START,
                    help="joint-velocity leash: when the fastest joint passes this fraction of its velocity limit (the FR3 "
                         "position-dependent limit in its direction of motion, zero at a joint position limit) the "
                         "reference's lead over the arm shrinks linearly ... (0 disables)")
    ap.add_argument("--dq-leash-full", type=float, default=DQ_LEASH_FULL,
                    help="... to zero at this fraction (the impedance reference is put on the arm; the spring stops pulling)")
    ap.add_argument("--require-home", action=argparse.BooleanOptionalAction, default=True,
                    help="refuse to start unless every joint is within --home-tol-deg of HOME_Q (default on)")
    ap.add_argument("--home-tol-deg", type=float, default=HOME_TOL_DEG)
    ap.add_argument("--home-first", action="store_true",
                    help="after connecting and before the home / alignment checks: print current vs HOME_Q and, unless the "
                         "arm is already within --home-tol-deg of it, count down --home-countdown-s (Ctrl-C aborts, exit "
                         "code 4) and robot.home() as a blocking JointMotion at --home-dyn x --robot-dyn. MOVES THE ARM. "
                         "The home check is satisfied by it.")
    ap.add_argument("--home-confirm", action="store_true",
                    help="with --home-first: ask (Enter to continue, q to quit) instead of counting down")
    ap.add_argument("--home-countdown-s", type=float, default=HOME_FIRST_COUNTDOWN_S,
                    help="with --home-first: seconds of countdown before the homing move")
    ap.add_argument("--home-dyn", type=float, default=HOME_DYN,
                    help=f"--home-first and trigger-home: per-motion relative dynamics factor of the homing move (default "
                         f"{HOME_DYN:g}, multiplied by --robot-dyn: 0.2 of full dynamics at the default 0.1)")
    ap.add_argument("--tracking-report", action="store_true",
                    help="at exit, re-read the servo log and print mean/p95 target-vs-actual distance while clutched, "
                         f"the lag until the EE is within {REPORT_SETTLE_M * 1000:.0f} mm after the target stops, and "
                         f"the settled error {REPORT_SETTLE_AFTER_S:g} s after each release")
    ap.add_argument("--align", action=argparse.BooleanOptionalAction, default=None,
                    help="run the forward/left/up alignment check before the clutch is allowed (default: on with a "
                         "real controller, off with --fake-controller / --check)")
    ap.add_argument("--tracking-check", action=argparse.BooleanOptionalAction, default=None,
                    help="before the alignment check: hold still 2 s + a slow 20 cm sweep must show a steady, jump-free "
                         "controller pose (default: same as --align)")
    ap.add_argument("--workspace-yaw", type=float, default=math.degrees(WORKSPACE_YAW), metavar="DEG",
                    help="yaw of the workspace frame about base z (robot.py WORKSPACE_YAW): hand forward maps to this "
                         "direction, the one the arm faces at home")
    ap.add_argument("--headset-yaw", type=float, default=0.0, metavar="DEG",
                    help="yaw correction of the headset tracking frame about the vertical [deg]; the alignment check "
                         "measures and applies one itself when forward/left come out rotated (and prints the value)")
    ap.add_argument("--axis-map", default=None,
                    help=f'headset->base axes, e.g. "{DEFAULT_AXIS_MAP}" (base:signed headset axis). '
                         f"Default: the stance map for an operator {STANCE}. The calib file is NOT read.")
    ap.add_argument("--calib-file", default=DEFAULT_CALIB_FILE,
                    help="retired teleop_calib.json: only inspected to warn if it still exists")
    ap.add_argument("--step-timeout", type=float, default=30.0, help="--check / alignment: seconds per step")
    ap.add_argument("--check-attempts", type=int, default=3, help="tracking / alignment checks: attempts per step before refusing to start")
    ap.add_argument("--log", default=None, metavar="PATH",
                    help="CSV log, one row per servo tick (default: logs/teleop_YYYYmmdd_HHMMSS.csv)")
    ap.add_argument("--input-hz", type=float, default=60.0)
    ap.add_argument("--servo-hz", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=None, help="stop after N seconds (fake controller presses B)")
    ap.add_argument("--record", default=None, metavar="DIR", nargs="?", const="default",
                    help="record demonstration episodes (recorder.py) under DIR (default data/episodes): robot state, "
                         "the served targets, gripper commands and both cameras at --record-hz; episodes are started / "
                         "ended from the terminal (r / d / f, '?' for help)")
    ap.add_argument("--task", default="", help="--record: language instruction of the episodes (change with 't <text>')")
    ap.add_argument("--subtask", default=None, help="--record: subtask label (pour-over stage), optional")
    ap.add_argument("--record-hz", type=float, default=30.0, help="--record: sampling rate (record >= 30 Hz; downsample later)")
    ap.add_argument("--record-cameras", choices=("auto", "none"), default="auto",
                    help="--record: 'auto' opens the station cameras on the arm (sim: renders; dry-run: synthetic), "
                         "'none' records state only")
    ap.add_argument("--wrist-camera", choices=("realsense", "zedmini"), default="realsense",
                    help="--record on the arm: which wrist camera to open (D405 or the ZED Mini)")
    args = ap.parse_args(argv)

    # -- speed caps: user-facing m/s and deg/s, applied per servo tick (the aliases set the tick step directly)
    if args.max_step_m is not None and args.max_speed_mps is not None:
        ap.error("--max-step-m and --max-speed-mps set the same cap; pass one")
    if args.max_step_deg is not None and args.max_rot_speed_dps is not None:
        ap.error("--max-step-deg and --max-rot-speed-dps set the same cap; pass one")
    caps = speed_caps(args.servo_hz, max_speed_mps=args.max_speed_mps, max_rot_speed_dps=args.max_rot_speed_dps,
                      max_step_m=args.max_step_m, max_step_deg=args.max_step_deg)
    args.max_step_m, args.max_step_deg = caps["step_m"], caps["step_deg"]

    # -- frame: CLI flag > stance default. The calib file (axis map + yaw) is retired and never applied.
    axis_map = matrix_to_axis_map(axis_map_to_matrix(args.axis_map or DEFAULT_AXIS_MAP))
    src = "CLI" if args.axis_map else f"stance default (operator {STANCE})"
    stale = load_calib(args.calib_file)
    if stale is not None:
        yaw = float(stale.get("yaw_rad", 0.0))
        print("!" * 78)
        print(f"[teleop] WARNING: retired calib file {args.calib_file} exists and is IGNORED: "
              f"axis_map={stale.get('axis_map')} yaw={math.degrees(yaw):+.1f} deg (saved {stale.get('saved_at', '?')}).")
        if abs(yaw) > 1e-6:
            print("[teleop] WARNING: its yaw is non-zero. A saved yaw belongs to one headset tracking session and "
                  "would rotate every translation command; it is no longer applied anywhere. Delete the file.")
        if stale.get("axis_map") and matrix_to_axis_map(axis_map_to_matrix(stale["axis_map"])) != axis_map:
            print(f"[teleop] WARNING: its axis map differs from the one in use ({axis_map}); pass --axis-map "
                  "explicitly if you really want the stored one.")
        print("!" * 78)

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

    # -- optional homing move, then the known-start-pose check (which --home-first satisfies)
    if args.home_first:
        rc = home_first(robot, math.radians(args.home_tol_deg), dynamics=args.home_dyn, robot_dyn=args.robot_dyn,
                        confirm=args.home_confirm, countdown_s=args.home_countdown_s)
        if rc != 0:
            robot.close()
            return rc
    if args.require_home:
        ok, _ = check_home(robot, math.radians(args.home_tol_deg))
        if not ok:
            print("[teleop] REFUSING TO START: the arm is not at the home/ready pose. Home it first "
                  "(robot.home() / examples) or pass --no-require-home if you really mean to start here.")
            robot.close()
            return 2
    else:
        check_home(robot, math.radians(args.home_tol_deg))
        print("[teleop] --no-require-home: continuing regardless")

    # -- controller
    if args.fake_controller:
        ctrl = ScriptedCheckController(axis_map=axis_map) if args.check else FakeController(duration=args.duration)
    else:
        print("Opening OculusReader via adb (headset must be in developer mode, USB debugging accepted).")
        ctrl = QuestController(ip_address=args.quest_ip)

    cfg = TeleopConfig(pos_scale=args.pos_scale, rot_scale=args.rot_scale, alpha=args.alpha,
                       max_step_m=args.max_step_m, max_step_deg=args.max_step_deg, axis_map=axis_map, dof=args.dof,
                       engage_max_m=args.engage_max_m, engage_max_deg=args.engage_max_deg,
                       track_max_m=args.track_max_m, track_max_deg=args.track_max_deg, leash_m=args.leash_m,
                       dq_leash_start=args.dq_leash_start, dq_leash_full=args.dq_leash_full, leash_deg=args.leash_deg,
                       qlim_soft_deg=args.qlim_soft_deg, qlim_hard_deg=args.qlim_hard_deg, qlim_push=args.qlim_push,
                       sing_soft_deg=args.sing_soft_deg, sing_hard_deg=args.sing_hard_deg,
                       contact_n=args.contact_n, contact_full_n=args.contact_full_n,
                       ring_dq=args.ring_dq, ring_reversals=args.ring_reversals, posture_k=args.posture_k,
                       k_trans=args.k_trans, k_rot=args.k_rot, headset_yaw=math.radians(args.headset_yaw),
                       ctrl_jump_m=args.ctrl_jump_m, ctrl_jump_deg=args.ctrl_jump_deg,
                       z_min=None if args.no_z_min else args.z_min, auto_recover=args.auto_recover,
                       home_hold_s=args.home_hold_s, home_dyn=args.home_dyn,
                       input_hz=args.input_hz, servo_hz=args.servo_hz,
                       gripper_force=args.gripper_force, gripper_open_width=args.open_width,
                       gripper_speed=args.gripper_speed, gripper_jog_speed=args.gripper_jog_speed, gripper_tap_s=args.gripper_tap_s,
                       gripper_jog_segment_m=args.gripper_jog_segment_mm / 1000.0,
                       workspace_yaw=math.radians(args.workspace_yaw))
    print(f"[teleop] dof={args.dof} ({'translation + gripper; orientation HELD at the first latch (home) across grip presses' if args.dof == 4 else 'orientation relative to the controller orientation at the latch'})")
    print(f"[teleop] axis_map={axis_map} (from {src}); workspace yaw {args.workspace_yaw:.1f} deg; headset yaw "
          f"{args.headset_yaw:+.0f} deg; R_hb (headset->base) =\n"
          f"{np.round(rot_z(math.radians(args.workspace_yaw)) @ rot_z(math.radians(args.headset_yaw)) @ axis_map_to_matrix(axis_map), 4)}")
    print(f"[teleop] speed caps: {caps['speed_mps']:.2f} m/s, {caps['rot_dps']:.0f} deg/s = {caps['step_m'] * 1000:.1f} mm / "
          f"{caps['step_deg']:.2f} deg per servo tick at {args.servo_hz:g} Hz (applied in the servo loop; smoothing alpha {args.alpha:g})")
    print(f"[teleop] guards: engage {args.engage_max_m * 1000:.0f} mm / {args.engage_max_deg:.0f} deg, "
          f"tracking {args.track_max_m * 1000:.0f} mm / {args.track_max_deg:.0f} deg; leash {args.leash_m * 1000:.0f} mm / {args.leash_deg:.0f} deg; "
          f"joint-velocity leash {args.dq_leash_start * 100:.0f}-{args.dq_leash_full * 100:.0f} % of the joint limits; "
          f"joint-limit guard {args.qlim_soft_deg:.0f}/{args.qlim_hard_deg:.0f} deg, push {args.qlim_push:g}; "
          f"wrist-singularity guard {args.sing_soft_deg:.0f}/{args.sing_hard_deg:.0f} deg; "
          f"contact leash {args.contact_n:.0f}-{args.contact_full_n:.0f} N; wrist-ring detector {args.ring_reversals} reversals "
          f"> {args.ring_dq:.1f} rad/s; "
          f"clutched posture recovery {'off' if args.posture_k <= 0 or args.posture_stiffness <= 0 else f'joint 6 -> 90 deg, k={args.posture_k:g} Nm/rad'}; "
          f"controller jump {args.ctrl_jump_m * 1000:.0f} mm / {args.ctrl_jump_deg:.0f} deg per input tick; "
          f"z-min {'off' if args.no_z_min else f'{args.z_min:.3f} m'}; "
          f"soft-reflex auto-recover {'on' if args.auto_recover else 'off'}")
    print(f"[teleop] pos_scale={args.pos_scale:g} rot_scale={args.rot_scale:g}")
    logger = TeleopLogger(args.log or default_log_path())
    print(f"[teleop] logging servo ticks -> {logger.path}")

    recorder = None
    if args.record is not None and not args.check:
        recorder = make_recorder(robot, args, sim=args.sim, real=args.robot_run and not args.dry_run)

    tp = Teleop(robot, ctrl, cfg, logger=logger, recorder=recorder)
    tp.task, tp.subtask = args.task, args.subtask

    if args.check:
        checker = CheckMode(tp, timeout=args.step_timeout)
        all_pass, suggestion = checker.run()
        if suggestion:
            print(f"[teleop] nothing is written to a calib file any more; verify with: --check --axis-map \"{suggestion}\"")
        robot.close()
        return 0 if all_pass else 1

    align = args.align if args.align is not None else not args.fake_controller
    track = args.tracking_check if args.tracking_check is not None else align
    if align or track:
        tp.start()
    if track:
        if not TrackingCheck(tp, timeout=args.step_timeout, attempts=args.check_attempts).run():
            tp.shutdown()
            robot.close()
            return 3
    else:
        print("[teleop] tracking check skipped" + (" (synthetic controller)" if args.fake_controller else " (--no-tracking-check)"))
    if align:
        if not AlignmentCheck(tp, timeout=args.step_timeout, attempts=args.check_attempts).run():
            tp.shutdown()
            robot.close()
            return 3
    else:
        print("[teleop] alignment check skipped" + (" (synthetic controller)" if args.fake_controller else " (--no-align)"))

    print(f"[teleop] hold side grip to move; A tap = grasp and hold ({cfg.gripper_force:.0f} N), B tap = release "
          f"(to {cfg.gripper_open_width * 100:.0f} cm); HOLD A/B = close/open slowly ({cfg.gripper_jog_speed * 1000:.0f} mm/s), "
          f"in {cfg.gripper_jog_segment_m * 1000:.0f} mm steps with the Hand's 0.24 s pause between them, let go = the current "
          f"step finishes; joystick click = stop. "
          + (f"Hold the TRIGGER {args.home_hold_s:g} s with the grip released = go HOME ({HOME_COUNTDOWN_S:.0f} s countdown, "
             f"{HOME_LIFT_M * 100:.0f} cm lift, then the JointMotion at {args.home_dyn * args.robot_dyn:.2f} of full dynamics; "
             f"it moves only while the trigger is held, release = stop; refused while holding something)."
             if args.home_hold_s > 0 else "The trigger does nothing."))
    tp.run(duration=None if args.fake_controller else args.duration)
    if args.tracking_report:
        try:
            print(TrackingReport.from_csv(logger.path).format())
        except Exception as exc:  # noqa: BLE001  (a report failure must not hide a clean run)
            print(f"[teleop] tracking report failed: {exc}")
    if args.tau_monitor and hasattr(robot, "tau_peak"):
        print(f"[teleop] tau_monitor: peak |tau_J| per joint {np.round(robot.tau_peak, 2).tolist()} Nm = "
              f"{np.round(robot.tau_peak_frac, 2).tolist()} of the FR3 limits; "
              f"cycles over the tau_frac budget: {robot.tau_over_budget_cycles}")
    robot.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
