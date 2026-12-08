"""Offline tests (2026-10-29): baked impedance defaults, --leash-m, per-tick timing columns + stall attribution,
scripts/quest_awake.sh against a fake adb. FakeRobot and scripted controllers only."""
from __future__ import annotations

import contextlib
import csv
import io
import math
import os
import stat
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import robot as R  # noqa: E402
import teleop as T  # noqa: E402
from robot import FakeRobot  # noqa: E402

DT = 1.0 / 30.0


class Ctrl:
    def __init__(self):
        self.pose = np.eye(4)
        self.pose[:3, 3] = [0.1, 1.2, -0.4]
        self.buttons = T._buttons()

    def get(self):
        return self.pose.copy(), dict(self.buttons)

    def close(self):
        pass


def make(robot=None, **cfg):
    robot = robot or FakeRobot(verbose=False).connect()
    ctrl = Ctrl()
    cfg.setdefault("alpha", 1.0)
    cfg.setdefault("controller_timeout_s", 10.0)
    cfg.setdefault("ctrl_jump_m", 0.0)            # the leash tests teleport the hand 10 cm on purpose
    cfg.setdefault("ctrl_jump_deg", 0.0)
    cfg.setdefault("workspace_yaw", 0.0)          # the stance map alone: hand forward = base +x
    cfg.setdefault("axis_map", T.BESIDE_AXIS_MAP)  # scripted hand moves in the frame of a headset recentred facing +x
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(**cfg), verbose=False)
    return robot, ctrl, tp


def engage(ctrl, tp):
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    assert tp._servo_step() is not None and tp.s.clutch


# --------------------------------------------------------------------------------------------
# defaults
# --------------------------------------------------------------------------------------------
def test_proven_4dof_defaults_are_baked_in(monkeypatch, tmp_path):
    assert (R.DEFAULT_K_TRANS, R.DEFAULT_K_ROT, R.DEFAULT_TAU_FRAC, R.DEFAULT_POSTURE_STIFFNESS) == (600.0, 30.0, 1.5, 2.0)
    arm = R.FrankaArm()                                   # constructs without connecting
    p = arm.servo_params
    assert (p["translational_stiffness"], p["rotational_stiffness"], p["tau_frac"], p["posture_stiffness"]) == (600.0, 30.0, 1.5, 2.0)
    assert arm.gripper_read_count == 0 and arm.gripper_read_ms_last == 0.0
    # the CLI passes the same defaults through configure_servo
    seen = []

    class Rec(FakeRobot):
        def configure_servo(self, mode="impedance", **params):
            seen.append((mode, dict(params)))
            super().configure_servo(mode, **params)

    monkeypatch.setattr(T, "FakeRobot", Rec)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rc = T.main(["--dry-run", "--fake-controller", "--duration", "0.2", "--log", str(tmp_path / "d.csv")])
    assert rc == 0 and len(seen) == 1
    mode, params = seen[0]
    assert mode == "impedance" and params["translational_stiffness"] == 600.0 and params["rotational_stiffness"] == 30.0
    assert params["tau_frac"] == 1.5 and params["posture_stiffness"] == 2.0
    assert "K=600 N/m, 30 Nm/rad" in buf.getvalue() and "tau_frac=1.5" in buf.getvalue() and "leash 30 mm" in buf.getvalue()
    # the wrist joints bind: with the defaults the spring saturates at 15.9 N / 4.6 Nm (clips 26.5 mm / 8.8 deg)
    f, m, j = R.wrench_bounds_for_torque_fraction(1.5, 600.0, 30.0, 0.03, math.radians(10), R.POSTURE_TORQUE_SHARE)
    assert j == 4 and 15.8 < f < 16.0 and 4.5 < m < 4.7
    assert abs(f / 600.0 - 0.0265) < 5e-4 and abs(math.degrees(m / 30.0) - 8.8) < 0.1


# --------------------------------------------------------------------------------------------
# --leash-m
# --------------------------------------------------------------------------------------------
def test_leash_bounds_the_commanded_target_and_holds_the_excess_back():
    robot, ctrl, tp = make(FakeRobot(verbose=False, servo_alpha=0.1).connect(), pos_scale=1.0, leash_m=0.03, max_step_m=1.0)
    engage(ctrl, tp)
    ee0 = tp.s.ref_ee[:3, 3].copy()
    ctrl.pose[:3, 3] += [0, 0, -0.10]                     # hand 10 cm forward in one go -> raw target +10 cm x
    tp._input_step(time.time())
    assert np.allclose(tp.s.raw_target[:3, 3] - ee0, [0.10, 0, 0])
    actual = robot.get_state()["ee_pose"][:3, 3].copy()
    new = tp._servo_step()
    assert np.isclose(np.linalg.norm(new[:3, 3] - actual), 0.03), "first command exactly leash_m ahead of the measured EE"
    assert np.allclose(new[:3, 3] - actual, [0.03, 0, 0]), "along the hand direction"
    assert np.isclose(tp.s.leash_held_m, 0.07)
    assert np.allclose(tp.s.raw_target[:3, 3] - ee0, [0.10, 0, 0]), "the excess is held back, not dropped"
    # every later tick: still within the leash of the EE measured at that tick, and the target keeps advancing
    xs = []
    for _ in range(300):
        tp._input_step(time.time())
        actual = robot.get_state()["ee_pose"][:3, 3].copy()
        new = tp._servo_step()
        assert np.linalg.norm(new[:3, 3] - actual) <= 0.03 + 1e-9
        xs.append(new[0, 3])
    assert all(b >= a - 1e-12 for a, b in zip(xs, xs[1:])), "monotone advance toward the raw target"
    assert np.allclose(tp.s.target[:3, 3], tp.s.raw_target[:3, 3], atol=1e-6), "full displacement reached"
    assert np.linalg.norm(robot.get_state()["ee_pose"][:3, 3] - (ee0 + [0.10, 0, 0])) < 1e-3
    assert tp.s.leash_held_m == 0.0


def test_leash_zero_disables_and_leash_is_logged(tmp_path):
    robot, ctrl, tp = make(FakeRobot(verbose=False, servo_alpha=0.1).connect(), pos_scale=1.0, leash_m=0.0, max_step_m=1.0)
    engage(ctrl, tp)
    ctrl.pose[:3, 3] += [0, 0, -0.10]
    tp._input_step(time.time())
    new = tp._servo_step()
    assert np.allclose(new[:3, 3], tp.s.raw_target[:3, 3]), "no leash: the 10 cm target is commanded at once"
    assert tp.s.leash_held_m == 0.0
    # CLI plumbing
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rc = T.main(["--dry-run", "--fake-controller", "--duration", "0.2", "--leash-m", "0.012", "--log", str(tmp_path / "l.csv")])
    assert rc == 0 and "leash 12 mm" in buf.getvalue()


class DqFake(FakeRobot):
    """FakeRobot whose reported joint velocities are set by the test."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.dq = np.zeros(7)

    def get_state(self):
        st = super().get_state()
        st["dq"] = self.dq.copy()
        return st


def test_dq_leash_scales_the_lead_down_to_the_arm_as_a_joint_nears_its_velocity_limit():
    robot = DqFake(verbose=False, servo_alpha=0.1).connect()
    robot, ctrl, tp = make(robot, pos_scale=1.0, leash_m=0.03, max_step_m=1.0, dq_leash_start=0.5, dq_leash_full=0.8)
    engage(ctrl, tp)
    ee0 = tp.s.ref_ee[:3, 3].copy()
    ctrl.pose[:3, 3] += [0, 0, -0.10]                     # hand 10 cm forward -> raw target +10 cm x
    tp._input_step(time.time())
    # below the start fraction: the position leash alone (3 cm lead)
    robot.dq[6] = 0.4 * T.FR3_DQ_MAX[6]
    actual = robot.get_state()["ee_pose"].copy()
    new = tp._servo_step()
    assert np.isclose(np.linalg.norm(new[:3, 3] - actual[:3, 3]), 0.03)
    assert np.isclose(tp.s.dq_frac, 0.4) and tp.s.dq_leash_scale == 1.0 and not tp.s.dq_leash_active and tp.s.dq_leash_count == 0
    # at / past the full fraction: the reference is placed ON the measured pose, the hand target is kept
    robot.dq[6] = 0.85 * T.FR3_DQ_MAX[6]
    actual = robot.get_state()["ee_pose"].copy()
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        new = tp._servo_step()
    assert np.allclose(new, actual, atol=1e-12), "zero lead: the spring stops pulling"
    assert tp.s.dq_leash_active and tp.s.dq_leash_scale == 0.0 and tp.s.dq_leash_joint == 6 and tp.s.dq_leash_count == 1
    assert np.allclose(tp.s.raw_target[:3, 3] - ee0, [0.10, 0, 0]), "the hand target is held, not dropped"
    assert "JOINT-VELOCITY LEASH: joint 7 at 85 %" in buf.getvalue()
    # halfway between start and full: half the lead (0.65 -> scale 0.5 -> 15 mm of the 30 mm leash)
    robot.dq[6] = 0.65 * T.FR3_DQ_MAX[6]
    actual = robot.get_state()["ee_pose"].copy()
    new = tp._servo_step()
    assert np.isclose(np.linalg.norm(new[:3, 3] - actual[:3, 3]), 0.015, atol=1e-6) and np.isclose(tp.s.dq_leash_scale, 0.5)
    assert tp.s.dq_leash_count == 2
    # calm again: the full 3 cm lead is back and the arm goes on to the hand target
    robot.dq[:] = 0.0
    actual = robot.get_state()["ee_pose"].copy()
    new = tp._servo_step()
    assert np.isclose(np.linalg.norm(new[:3, 3] - actual[:3, 3]), 0.03) and not tp.s.dq_leash_active and tp.s.dq_leash_count == 2
    for _ in range(300):
        tp._input_step(time.time())
        tp._servo_step()
    assert np.linalg.norm(robot.get_state()["ee_pose"][:3, 3] - (ee0 + [0.10, 0, 0])) < 1e-3


def test_fr3_velocity_envelope_matches_libfranka_and_collapses_at_a_position_limit():
    lo, up = R.fr3_joint_velocity_limits(T.HOME_Q)
    assert np.allclose(up, R.FR3_DQ_MAX), "away from every upper limit: the nominal values"
    assert np.allclose(lo[[0, 2, 4, 5, 6]], -R.FR3_DQ_MAX[[0, 2, 4, 5, 6]])
    assert -2.1 < lo[1] < -2.0 and -2.1 < lo[3] < -2.0, "the envelope already shrinks ~1 rad out: joints 2 and 4 at home"
    q = T.HOME_Q.copy()
    q[3] = -3.0                                             # elbow 48 mrad from its lower limit (-3.0481)
    lo, up = R.fr3_joint_velocity_limits(q)
    assert np.isclose(lo[3], 0.30 - math.sqrt(8.0 * (3.0481 - 3.0)), atol=1e-9) and -0.4 < lo[3] < -0.2
    assert np.isclose(up[3], R.FR3_DQ_MAX[3]), "away from the limit: the full value"
    q[3] = R.FR3_Q_MIN[3]
    assert R.fr3_joint_velocity_limits(q)[0][3] == 0.0, "zero at the limit"
    q = T.HOME_Q.copy()
    q[5] = -0.5                                             # joint 6 near its lower limit (-0.54092)
    lo, up = R.fr3_joint_velocity_limits(q)
    assert -0.5 < lo[5] < 0.0 and np.isclose(up[5], R.FR3_DQ_MAX[5])


def test_dq_leash_uses_the_position_dependent_limit_toward_a_joint_limit_only():
    robot = DqFake(verbose=False, servo_alpha=0.1).connect()
    robot, ctrl, tp = make(robot, pos_scale=1.0, leash_m=0.03, max_step_m=1.0, dq_leash_start=0.5, dq_leash_full=0.8,
                           qlim_soft_deg=0.0)               # the velocity leash alone (the limit guard has its own tests)
    engage(ctrl, tp)
    ctrl.pose[:3, 3] += [0, 0, -0.10]
    tp._input_step(time.time())
    robot._q = T.HOME_Q.copy()
    robot._q[3] = -3.0                                      # elbow 48 mrad from its lower limit
    robot.dq[3] = -0.30                                     # ... and moving toward it at 0.3 rad/s (11 % of nominal)
    actual = robot.get_state()["ee_pose"].copy()
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        new = tp._servo_step()
    assert np.allclose(new, actual, atol=1e-12), "0.3 of 0.32 rad/s allowed -> the reference is put on the arm"
    assert tp.s.dq_leash_joint == 3 and tp.s.dq_frac > 0.9 and tp.s.dq_leash_active
    assert "joint 4 at" in buf.getvalue() and "NEAR ITS POSITION LIMIT" in buf.getvalue()
    robot.dq[3] = +0.30                                     # the same speed AWAY from the limit: full 2.62 allowed
    actual = robot.get_state()["ee_pose"].copy()
    new = tp._servo_step()
    assert np.isclose(np.linalg.norm(new[:3, 3] - actual[:3, 3]), 0.03) and not tp.s.dq_leash_active
    assert np.isclose(tp.s.dq_frac, 0.30 / 2.62, atol=1e-6)


def test_rotation_leash_caps_the_orientation_lead_and_holds_the_rest_back():
    robot = DqFake(verbose=False, servo_alpha=0.1).connect()
    robot, ctrl, tp = make(robot, dof=6, rot_scale=1.0, max_step_deg=90.0, leash_deg=10.0)
    engage(ctrl, tp)
    c, s_ = math.cos(math.radians(30)), math.sin(math.radians(30))
    ctrl.pose[:3, :3] = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ ctrl.pose[:3, :3]   # 30 deg turn of the hand
    tp._input_step(time.time())
    actual = robot.get_state()["ee_pose"].copy()
    new = tp._servo_step()
    lead = math.degrees(np.linalg.norm(T.matrix_to_rotvec(new[:3, :3] @ actual[:3, :3].T)))
    assert np.isclose(lead, 10.0, atol=1e-6) and np.isclose(tp.s.leash_held_deg, 20.0, atol=0.5)
    raw_lead = math.degrees(np.linalg.norm(T.matrix_to_rotvec(tp.s.raw_target[:3, :3] @ actual[:3, :3].T)))
    assert raw_lead > 29, "the hand's full turn is kept in the raw target"
    for _ in range(400):
        tp._input_step(time.time())
        actual = robot.get_state()["ee_pose"].copy()
        new = tp._servo_step()
        assert math.degrees(np.linalg.norm(T.matrix_to_rotvec(new[:3, :3] @ actual[:3, :3].T))) <= 10.0 + 1e-6
    err = math.degrees(np.linalg.norm(T.matrix_to_rotvec(tp.s.raw_target[:3, :3] @ robot.get_state()["ee_pose"][:3, :3].T)))
    assert err < 0.5 and tp.s.leash_held_deg == 0.0, "the arm gets the whole 30 deg in the end"


def test_leashes_keep_serving_the_frozen_target_after_the_grip_is_released():
    robot = DqFake(verbose=False, servo_alpha=0.1).connect()
    robot, ctrl, tp = make(robot, pos_scale=1.0, leash_m=0.03, max_step_m=1.0, dq_leash_start=0.5, dq_leash_full=0.8)
    engage(ctrl, tp)
    ee0 = tp.s.ref_ee[:3, 3].copy()
    ctrl.pose[:3, 3] += [0, 0, -0.10]
    tp._input_step(time.time())
    tp._servo_step()                                        # commanded 3 cm ahead, arm starts moving
    ctrl.buttons["RG"] = False                              # let go: the target freezes where it was commanded
    tp._input_step(time.time())
    assert not tp.s.clutch and tp.s.hold
    goal = tp.s.target.copy()
    n0 = tp.s.servo_count
    # calm joints: the frozen goal is served as is, and never moves
    new = tp._servo_step()
    assert new is not None and np.allclose(new, goal) and np.allclose(tp.s.target, goal) and tp.s.servo_count == n0 + 1
    assert "hold" in tp._status(1.0, 60.0, 30.0)
    # a joint racing toward its limit during the settle: the command collapses onto the arm, the goal is kept
    robot._q = T.HOME_Q.copy()
    robot._q[5] = 4.45                                      # joint 6 70 mrad from its upper limit (4.5205) ...
    robot.dq[5] = +0.35                                     # ... moving into it at 0.35 rad/s (allowed 0.53 there -> 66 %)
    actual = robot.get_state()["ee_pose"].copy()
    with contextlib.redirect_stdout(io.StringIO()):
        new = tp._servo_step()
    assert tp.s.dq_leash_active and tp.s.dq_leash_joint == 5 and tp.s.dq_leash_count == 1
    assert np.linalg.norm(new[:3, 3] - actual[:3, 3]) < np.linalg.norm(goal[:3, 3] - actual[:3, 3]) - 1e-6
    assert np.allclose(tp.s.target, goal), "the frozen goal is not rewritten by the leash"
    # calm again (and the joint back in range): the goal is reached
    robot.dq[:] = 0.0
    robot._q = T.HOME_Q.copy()
    for _ in range(300):
        tp._servo_step()
    assert np.linalg.norm(robot.get_state()["ee_pose"][:3, 3] - goal[:3, 3]) < 1e-3
    # a new latch ends the hold
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    assert tp.s.clutch and not tp.s.hold
    # a servo error ends it too (the controller is gone)
    ctrl.buttons["RG"] = False
    tp._input_step(time.time())
    assert tp.s.hold
    robot.servo = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("motion aborted by reflex"))
    with contextlib.redirect_stdout(io.StringIO()):
        tp._servo_tick()
    assert not tp.s.hold and tp.s.grip_blocked


def test_frankaarm_stop_after_a_reflex_does_not_raise():
    arm = R.FrankaArm.__new__(R.FrankaArm)
    class Robot:
        is_in_control = False
        def join_motion(self):
            raise RuntimeError('libfranka: Move command aborted: motion aborted by reflex! ["joint_velocity_violation"]')
        def stop(self): pass
    arm._tracking, arm._franky, arm._robot = object(), None, Robot()
    arm._require = lambda: arm._robot
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        arm._end_tracking()                                 # must swallow the reflex and clear the tracking motion
    assert arm._tracking is None and "already ended" in buf.getvalue()


def test_fr3_kinematics_match_home_pose_and_finite_difference_jacobian():
    Th = R.fr3_fk(T.HOME_Q)
    assert np.allclose(Th[:3, 3], [0.307, 0.0, 0.487], atol=2e-3), Th[:3, 3]
    assert np.allclose(Th[:3, 2], [0, 0, -1], atol=1e-3), "fingers down at home"
    q = T.HOME_Q + np.array([0.3, -0.2, 0.1, 0.4, -0.5, 0.2, 0.6])
    J = R.fr3_jacobian(q)
    eps = 1e-6
    for j in range(7):
        dq = np.zeros(7); dq[j] = eps
        Tp, Tm = R.fr3_fk(q + dq), R.fr3_fk(q - dq)
        v = (Tp[:3, 3] - Tm[:3, 3]) / (2 * eps)
        w = T.matrix_to_rotvec(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * eps)
        assert np.allclose(J[:3, j], v, atol=1e-5) and np.allclose(J[3:, j], w, atol=1e-5), f"joint {j + 1}"


def test_joint_limit_guard_holds_then_pushes_out_and_never_touches_the_way_out():
    robot, ctrl, tp = make(k_trans=600.0, k_rot=30.0, qlim_soft_deg=15.0, qlim_hard_deg=5.0, qlim_push=0.1)
    K = np.array([600.0] * 3 + [30.0] * 3)
    def tau(lead, q, j):
        return float(R.fr3_jacobian(q)[:, j] @ (K * lead))
    # far from every limit: untouched
    lead = np.array([0.02, 0.0, 0.0, 0.0, 0.1, 0.0])
    out, j, mode = tp._joint_limit_guard(lead.copy(), T.HOME_Q.copy())
    assert j == -1 and mode == "" and np.array_equal(out, lead)
    # joint 6 10 deg from its upper limit (between soft and hard): the toward-limit torque is halved
    q = T.HOME_Q.copy(); q[5] = R.FR3_Q_MAX[5] - math.radians(10.0)
    u = R.fr3_jacobian(q)[:, 5]
    lead_in = 0.02 * u / np.linalg.norm(u)                  # a lead that drives joint 6 positive (toward the limit)
    assert tau(lead_in, q, 5) > 0
    out, j, mode = tp._joint_limit_guard(lead_in.copy(), q)
    assert j == 5 and mode == "hold" and np.isclose(tau(out, q, 5), 0.5 * tau(lead_in, q, 5), rtol=1e-6)
    # the same lead the other way (away from the limit): untouched
    out, j, mode = tp._joint_limit_guard(-lead_in.copy(), q)
    assert mode == "" and np.array_equal(out, -lead_in)
    # 3 deg from the limit: pushed out with 5 % of 12 Nm, whatever the hand asks
    q[5] = R.FR3_Q_MAX[5] - math.radians(3.0)
    for lead in (lead_in, -lead_in, np.zeros(6)):
        out, j, mode = tp._joint_limit_guard(lead.copy(), q)
        assert j == 5 and mode == "push" and np.isclose(tau(out, q, 5), -0.1 * 12.0, rtol=1e-6)
    # past the limit too
    q[5] = R.FR3_Q_MAX[5] + math.radians(4.0)
    out, j, mode = tp._joint_limit_guard(lead_in.copy(), q)
    assert mode == "push" and tau(out, q, 5) < 0
    # a LOWER limit: joint 4 (elbow) near -3.05 -> the push is positive, 5 % of 87 Nm
    q = T.HOME_Q.copy(); q[3] = R.FR3_Q_MIN[3] + math.radians(2.0)
    out, j, mode = tp._joint_limit_guard(np.zeros(6), q)
    assert j == 3 and mode == "push" and np.isclose(tau(out, q, 3), +0.1 * 87.0, rtol=1e-6)


def test_wrist_singularity_guard_keeps_joint_6_away_from_0_and_180_deg():
    robot, ctrl, tp = make(k_trans=600.0, k_rot=30.0, qlim_soft_deg=15.0, qlim_hard_deg=5.0, qlim_push=0.1,
                           sing_soft_deg=12.0, sing_hard_deg=6.0)
    K = np.array([600.0] * 3 + [30.0] * 3)
    def tau(lead, q, j):
        return float(R.fr3_jacobian(q)[:, j] @ (K * lead))
    # home (q6 = 90 deg): untouched
    lead = np.array([0.02, 0.0, 0.0, 0.0, 0.1, 0.0])
    assert tp._joint_limit_guard(lead.copy(), T.HOME_Q.copy())[1:] == (-1, "")
    # the 2026-11-30 10:39 working posture, q6 = 168 deg (12 deg out): untouched, the margins start there
    q = T.HOME_Q.copy(); q[3] = -2.65; q[4] = -0.75; q[5] = math.pi - math.radians(12.0); q[6] = 0.43
    u = R.fr3_jacobian(q)[:, 5]
    lead_in = 0.02 * u / np.linalg.norm(u)
    assert tp._joint_limit_guard(lead_in.copy(), q)[1:] == (-1, "")
    # 9 deg below 180 (inside soft 12, outside hard 6): a lead that drives joint 6 further up keeps
    # (1 - (12 - 9) / (12 - 6)) = 1/2 of its torque, the other way is untouched
    q[5] = math.pi - math.radians(9.0)
    u = R.fr3_jacobian(q)[:, 5]
    lead_in = 0.02 * u / np.linalg.norm(u)
    assert tau(lead_in, q, 5) > 0
    out, j, mode = tp._joint_limit_guard(lead_in.copy(), q)
    assert j == 5 and mode == "sing-hold" and np.isclose(tau(out, q, 5), 0.5 * tau(lead_in, q, 5), rtol=1e-6)
    out, j, mode = tp._joint_limit_guard(-lead_in.copy(), q)
    assert mode == "" and np.array_equal(out, -lead_in)
    # 4 deg below 180: pushed down with 0.1 x 12 Nm whatever the hand asks; 4 deg above 180: pushed up
    q[5] = math.pi - math.radians(4.0)
    for lead in (lead_in, -lead_in, np.zeros(6)):
        out, j, mode = tp._joint_limit_guard(lead.copy(), q)
        assert j == 5 and mode == "sing-push" and np.isclose(tau(out, q, 5), -1.2, rtol=1e-6)
    q[5] = math.pi + math.radians(4.0)
    out, j, mode = tp._joint_limit_guard(np.zeros(6), q)
    assert mode == "sing-push" and np.isclose(tau(out, q, 5), +1.2, rtol=1e-6)
    # the other singular value, q6 = 0: 4 deg above it -> pushed up (away); 4 deg below it -> pushed down
    q = T.HOME_Q.copy(); q[5] = math.radians(4.0)
    out, j, mode = tp._joint_limit_guard(np.zeros(6), q)
    assert j == 5 and mode == "sing-push" and np.isclose(tau(out, q, 5), +1.2, rtol=1e-6)
    q[5] = -math.radians(4.0)
    out, j, mode = tp._joint_limit_guard(np.zeros(6), q)
    assert mode == "sing-push" and np.isclose(tau(out, q, 5), -1.2, rtol=1e-6)
    # a real position limit that is deeper wins: joint 4 at 2 deg from its lower limit beats q6 at 10 deg from 180
    q = T.HOME_Q.copy(); q[3] = R.FR3_Q_MIN[3] + math.radians(2.0); q[5] = math.pi - math.radians(10.0)
    out, j, mode = tp._joint_limit_guard(np.zeros(6), q)
    assert j == 3 and mode == "push"
    # off
    _, _, tp_off = make(sing_soft_deg=0.0, qlim_soft_deg=0.0)
    q = T.HOME_Q.copy(); q[5] = math.pi - math.radians(4.0)
    assert tp_off._joint_limit_guard(lead.copy(), q)[1:] == (-1, "")


class QFake(DqFake):
    """DqFake whose reported joint positions are set by the test as well."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.q_override = None

    def get_state(self):
        st = super().get_state()
        if self.q_override is not None:
            st["q"] = np.asarray(self.q_override, dtype=float).copy()
        return st


def test_rotation_leash_shrinks_next_to_the_wrist_singularity():
    robot = QFake(verbose=False, servo_alpha=0.1).connect()
    robot, ctrl, tp = make(robot, dof=6, rot_scale=1.0, max_step_deg=90.0, leash_deg=10.0,
                           sing_soft_deg=12.0, sing_hard_deg=6.0, qlim_soft_deg=0.0)
    tp._joint_limit_guard = lambda lead6, q: (lead6, -1, "")     # the guard's own push is tested elsewhere
    engage(ctrl, tp)
    c, s_ = math.cos(math.radians(30)), math.sin(math.radians(30))
    ctrl.pose[:3, :3] = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ ctrl.pose[:3, :3]   # 30 deg turn of the hand
    tp._input_step(time.time())

    def lead_deg():
        actual = robot.get_state()["ee_pose"].copy()
        new = tp._servo_step()
        return math.degrees(np.linalg.norm(T.matrix_to_rotvec(new[:3, :3] @ actual[:3, :3].T)))

    q = T.HOME_Q.copy()
    robot.q_override = q                       # q6 = 90 deg: the plain 10 deg leash
    assert np.isclose(lead_deg(), 10.0, atol=1e-6)
    q[5] = math.pi - math.radians(9.0)         # 9 deg out: half way between soft and hard -> 5 deg
    robot.q_override = q
    assert np.isclose(lead_deg(), 5.0, atol=1e-6)
    q[5] = math.pi - math.radians(3.0)         # inside the hard margin: the 30 % floor, 3 deg
    robot.q_override = q
    assert np.isclose(lead_deg(), 3.0, atol=1e-6)
    q[5] = math.radians(7.0)                   # the other singular value, q6 = 0: 7 deg out -> 1 deg of 6 -> 17 % -> floor 30 %
    robot.q_override = q
    assert np.isclose(lead_deg(), 3.0, atol=1e-6)


def test_logger_never_overwrites_a_log_that_has_data(tmp_path):
    path = str(tmp_path / "run.csv")
    with open(path, "w") as fh:
        fh.write("t,step\n1,x\n")
    lg = T.TeleopLogger(path)
    lg.close()
    assert lg.path == str(tmp_path / "run_2.csv") and open(path).read() == "t,step\n1,x\n"
    lg2 = T.TeleopLogger(path)                 # run_2 now exists (header) -> the next free name
    assert lg2.path == str(tmp_path / "run_3.csv")
    lg2.close()
    empty = str(tmp_path / "empty.csv")
    open(empty, "w").close()
    lg3 = T.TeleopLogger(empty)                # an empty file is simply taken
    assert lg3.path == empty
    lg3.close()


def test_contact_leash_scales_the_push_into_a_contact_and_leaves_everything_else_alone():
    robot = DqFake(verbose=False, servo_alpha=0.1).connect()
    robot, ctrl, tp = make(robot, pos_scale=1.0, leash_m=0.0, max_step_m=1.0, dq_leash_start=0.0, qlim_soft_deg=0.0,
                           sing_soft_deg=0.0, contact_n=8.0, contact_full_n=16.0)
    engage(ctrl, tp)
    ee0 = robot.get_state()["ee_pose"][:3, 3].copy()
    ctrl.pose[:3, 3] += [-0.02, -0.02, 0.0]    # hand: 2 cm to the left (headset -x) and 2 cm down (headset -y)
    tp._input_step(time.time())
    # no contact: the whole lead goes through
    robot._f_ext = np.zeros(3)
    new = tp._servo_step()
    lead = new[:3, 3] - robot.get_state()["ee_pose"][:3, 3]
    assert lead[2] < -0.015 and tp.s.contact_scale == 1.0 and tp.s.contact_count == 0 and tp.s.f_ext_n == 0.0
    # the table pushes UP on the hand with 12 N (half way between 8 and 16): the downward part of the lead is halved,
    # the lateral part is untouched
    robot._f_ext = np.array([0.0, 0.0, 12.0])
    ee = robot.get_state()["ee_pose"][:3, 3].copy()
    tp._input_step(time.time())
    new = tp._servo_step()
    full = tp.s.raw_target[:3, 3] - ee               # the unscaled lead this tick (alpha 1, no leash, no caps)
    lead = new[:3, 3] - ee
    assert np.isclose(tp.s.contact_scale, 0.5, atol=1e-6) and tp.s.contact_count == 1 and np.isclose(tp.s.f_ext_n, 12.0)
    assert lead[2] < 0 and np.isclose(lead[2], 0.5 * full[2], atol=1e-9)
    assert np.isclose(lead[0], full[0], atol=1e-9) and np.isclose(lead[1], full[1], atol=1e-9)
    # 20 N: the push is removed entirely (the command sits on the measured z), lateral still free
    robot._f_ext = np.array([0.0, 0.0, 20.0])
    ee = robot.get_state()["ee_pose"][:3, 3].copy()
    tp._input_step(time.time())
    new = tp._servo_step()
    assert tp.s.contact_scale == 0.0 and np.isclose(new[2, 3], ee[2], atol=1e-9) and abs(new[1, 3] - ee[1]) > 1e-4
    # a force the lead moves AWAY from (hand pulled up while the lead points down): untouched
    robot._f_ext = np.array([0.0, 0.0, -20.0])
    tp._input_step(time.time())
    tp._servo_step()
    assert tp.s.contact_scale == 1.0
    # while the gripper holds something the estimate carries the load: the leash stays out of it
    robot._f_ext = np.array([0.0, 0.0, 20.0])
    tp.s.gripper_closed = True
    tp._input_step(time.time())
    tp._servo_step()
    assert tp.s.contact_scale == 1.0 and tp.s.contact_count == 2
    tp.s.gripper_closed = False
    # off
    _, _, tp_off = make(DqFake(verbose=False).connect(), contact_n=0.0)
    assert tp_off.cfg.contact_n == 0.0


def test_clutched_posture_recovery_follows_the_grip():
    robot = FakeRobot(verbose=False, servo_alpha=0.1).connect()
    robot, ctrl, tp = make(robot, posture_k=10.0, qlim_soft_deg=0.0, sing_soft_deg=0.0)
    # constructing teleop puts the controller's nullspace in damping-only mode (no pull without the grip)
    assert robot.posture_pull == ((5,), 0.0) and not tp.s.posture_on
    tp._servo_step()                                         # unclutched tick: still off, no extra call
    assert robot.posture_pull_calls == [((5,), 0.0)]
    engage(ctrl, tp)                                         # the engage tick itself does not pull yet
    assert not tp.s.posture_on
    tp._input_step(time.time()); tp._servo_step()
    assert tp.s.posture_on and robot.posture_pull == ((5,), 10.0)
    tp._input_step(time.time()); tp._servo_step()
    assert robot.posture_pull_calls == [((5,), 0.0), ((5,), 10.0)]     # no re-sends while the state holds
    ctrl.buttons["RG"] = False                               # grip released: the held target is still served, pull off
    tp._input_step(time.time()); tp._servo_step()
    assert tp.s.hold and not tp.s.posture_on and robot.posture_pull == ((5,), 0.0)
    ctrl.buttons["RG"] = True                                # re-grip: on again after the engage tick
    tp._input_step(time.time()); tp._servo_step(); tp._input_step(time.time()); tp._servo_step()
    assert tp.s.posture_on
    tp._refuse("engage", "test", stop_robot=False)           # any refusal drops it at once
    assert not tp.s.posture_on and robot.posture_pull == ((5,), 0.0)
    # off by flag: the robot is never asked (the legacy weak all-joint pull stays as configured)
    robot2 = FakeRobot(verbose=False)
    robot2, ctrl2, tp2 = make(robot2.connect(), posture_k=0.0)
    engage(ctrl2, tp2); tp2._input_step(time.time()); tp2._servo_step()
    assert robot2.posture_pull_calls == [] and not tp2.s.posture_on


def test_trigger_home_runs_after_a_hold_with_the_grip_released():
    robot = FakeRobot(verbose=False, servo_alpha=0.5).connect()
    robot, ctrl, tp = make(robot, home_hold_s=1.0, home_countdown_s=0.0, home_lift_m=0.10, qlim_soft_deg=0.0, sing_soft_deg=0.0)
    t0 = time.time()
    # grip held: the trigger does nothing
    ctrl.buttons["RG"] = True; ctrl.buttons["RTr"] = True
    tp._input_step(t0); tp._input_step(t0 + 2.0)
    assert not tp.s.home_requested and tp.s.rtr_held_since is None
    ctrl.buttons["RG"] = False
    tp._input_step(t0 + 3.0)                       # grip released on this tick; the timer starts on the next one
    tp._input_step(t0 + 3.1)
    tp._input_step(t0 + 3.6)
    assert not tp.s.home_requested
    tp._input_step(t0 + 4.3)                       # 1.2 s held with the grip released
    assert tp.s.home_requested
    robot.log.clear()
    assert tp._servo_step() is None                # the servo thread runs the sequence (countdown 0 in the test)
    assert tp.s.home_count == 1 and not tp.s.homing and not tp.s.home_requested
    assert any("servo target" in line for line in robot.log)       # the lift went through the impedance servo
    assert any("stop()" in line for line in robot.log) and any("home(blocking=False" in line for line in robot.log)
    assert sum("stop()" in line for line in robot.log) == 1          # the tracker stop only: the motion was not cut short
    assert robot.log.index(next(l for l in robot.log if "stop()" in l)) < robot.log.index(next(l for l in robot.log if "home(" in l))
    assert np.allclose(robot.get_state()["ee_pose"], R.HOME_POSE) and tp.s.target is None
    assert "home_count" in T.TeleopLogger.COLUMNS and "home_count" in T.TeleopLogger.COUNTER_COLUMNS
    # the next grip re-latches from HOME as usual
    ctrl.buttons["RTr"] = False; ctrl.buttons["RG"] = True
    tp._input_step(t0 + 6.0); assert tp._servo_step() is not None and tp.s.clutch


def test_trigger_home_is_refused_while_holding_and_cancelled_when_released():
    robot = FakeRobot(verbose=False, servo_alpha=0.5).connect()
    robot, ctrl, tp = make(robot, home_hold_s=1.0, home_countdown_s=0.3, qlim_soft_deg=0.0, sing_soft_deg=0.0)
    t0 = time.time()
    # holding something: refused, nothing moves
    tp.s.gripper_closed = True; robot._gripper_width = 0.03
    ctrl.buttons["RTr"] = True
    tp._input_step(t0); tp._input_step(t0 + 1.2)
    assert tp.s.home_requested
    robot.log.clear(); tp._servo_step()
    assert tp.s.home_count == 0 and not any("home(" in l for l in robot.log)
    tp.s.gripper_closed = False; robot._gripper_width = 0.08
    # released during the countdown: cancelled
    tp._input_step(t0 + 2.0); tp._input_step(t0 + 3.2)
    assert tp.s.home_requested
    ctrl.buttons["RTr"] = False
    tp._input_step(t0 + 3.3)                       # rtr_held False before the servo thread gets to it
    tp._servo_step()
    assert tp.s.home_count == 0 and not any("home(" in l for l in robot.log) and not tp.s.homing
    # released during the JointMotion: robot.stop(), no home counted, the next grip re-latches where the arm is
    robot4 = FakeRobot(verbose=False, servo_alpha=0.5).connect()
    robot4, ctrl4, tp4 = make(robot4, home_hold_s=1.0, home_countdown_s=0.0, home_lift_m=0.0, qlim_soft_deg=0.0, sing_soft_deg=0.0)
    ctrl4.buttons["RTr"] = True
    tp4._input_step(t0); tp4._input_step(t0 + 1.2)
    assert tp4.s.home_requested
    robot4.log.clear()
    threading.Timer(0.1, lambda: setattr(tp4.s, "rtr_held", False)).start()   # the fake motion lasts 0.3 s
    tp4._servo_step()
    assert tp4.s.home_count == 0 and not tp4.s.homing
    assert any("home(blocking=False" in l for l in robot4.log) and sum("stop()" in l for l in robot4.log) == 2
    ctrl4.buttons["RTr"] = False; ctrl4.buttons["RG"] = True
    tp4._input_step(t0 + 3.0); assert tp4._servo_step() is not None and tp4.s.clutch
    # released during the lift: the hand holds where it got to
    robot5 = FakeRobot(verbose=False, servo_alpha=0.05).connect()
    robot5, ctrl5, tp5 = make(robot5, home_hold_s=1.0, home_countdown_s=0.0, home_lift_m=0.30, qlim_soft_deg=0.0, sing_soft_deg=0.0)
    ctrl5.buttons["RTr"] = True
    tp5._input_step(t0); tp5._input_step(t0 + 1.2)
    threading.Timer(0.15, lambda: setattr(tp5.s, "rtr_held", False)).start()
    tp5._servo_step()
    assert tp5.s.home_count == 0 and tp5.s.hold and tp5.s.target is not None
    assert not any("home(" in l for l in robot5.log)
    # off by flag
    _, ctrl3, tp3 = make(FakeRobot(verbose=False).connect(), home_hold_s=0.0)
    ctrl3.buttons["RTr"] = True
    tp3._input_step(t0); tp3._input_step(t0 + 5.0)
    assert not tp3.s.home_requested


def test_posture_pull_torque_is_the_posture_share_of_the_budget():
    arm = R.FrankaArm()                                      # tau_frac 1.5, share 0.2, smallest rating 12 Nm
    assert np.isclose(arm.posture_pull_torque(2), 0.2 * 1.5 * 12.0 / math.sqrt(2))
    assert np.isclose(arm.posture_pull_torque(7), 0.2 * 1.5 * 12.0 / math.sqrt(7))
    arm.set_posture_pull((4, 6), 10.0)                      # no tracker yet: remembered, applied when it starts
    assert arm._posture_pull == ((4, 6), 10.0)
    with pytest.raises(ValueError):
        arm.set_posture_pull((7,), 10.0)
    with pytest.raises(ValueError):
        arm.set_posture_pull((4,), -1.0)
    assert R.NULLSPACE_DAMPING > 0


def test_sim_posture_pull_only_moves_the_listed_joints_in_the_nullspace():
    from sim.sim_robot import SimRobot
    sim = SimRobot(verbose=False).connect()
    q = R.HOME_Q.copy()
    T_home = sim.get_state()["ee_pose"]
    # a vector gain on joints 5/7 with the arm at home: nothing to pull, the step is a no-op
    q1, _, _ = sim._ik_step(q, T_home, posture_gain=np.array([0, 0, 0, 0, 0.02, 0, 0.02]))
    assert np.allclose(q1, q, atol=1e-6)
    # wrist wound away from home: the pull on 5/7 acts, the hand pose is kept to first order
    q_w = q.copy(); q_w[4] += 0.6; q_w[6] -= 0.6
    p_w, R_w, _ = sim._fk(q_w)
    T_w = np.eye(4); T_w[:3, :3], T_w[:3, 3] = R_w, p_w
    q2, _, _ = sim._ik_step(q_w, T_w, posture_gain=np.array([0, 0, 0, 0, 0.02, 0, 0.02]))
    assert abs(q2[4] - q_w[4]) > 1e-4 and (q2[4] - q_w[4]) * (R.HOME_Q[4] - q_w[4]) > 0   # toward home
    p2, _, _ = sim._fk(q2)
    assert np.linalg.norm(p2 - p_w) < 1e-3
    sim.set_posture_pull((5,), 10.0)
    assert sim.posture_pull == ((5,), 10.0) and sim.posture_pull_calls == [((5,), 10.0)]
    assert np.isclose(sim.posture_pull_torque(1), 0.2 * 1.5 * 12.0)


def test_joint6_pull_selects_the_wrist_friendly_branch_station_1258():
    """Station 2026-11-30 12:58, 15 s: gripper level, fingers right-forward, hand close in and high. The arm sat at
    q6 = 142 deg on the branch that later slid to q6 = 170 with the base swung 80 deg. With the hand pose held, a
    nullspace pull of joint 6 toward 90 deg moves it onto the branch with the wrist clear of the singularity;
    the first version's joint-5/7 pull toward home does not."""
    from sim.sim_robot import SimRobot
    sim = SimRobot(verbose=False).connect()
    q0 = np.radians([-40, -80, 37, -153, -26, 142, 22])
    p0, R0, _ = sim._fk(q0)
    Tg = np.eye(4); Tg[:3, :3], Tg[:3, 3] = R0, p0
    def margin(qq):
        m6 = min(abs(180 - math.degrees(qq[5])), abs(math.degrees(qq[5])))
        ml = math.degrees(min(np.min(qq - R.FR3_Q_MIN), np.min(R.FR3_Q_MAX - qq)))
        return min(m6, ml)
    def settle(gain_vec):
        qq = q0.copy()
        for _ in range(3000):
            qq, pe, re_ = sim._ik_step(qq, Tg, posture_gain=np.array(gain_vec), max_dq=np.full(7, 0.02))
        return qq, pe, re_
    q6pull, pe, re_ = settle([0, 0, 0, 0, 0, 0.02, 0])
    assert pe < 1e-3 and re_ < math.radians(0.5)                      # the hand pose is kept
    assert math.degrees(q6pull[5]) < 110 and margin(q6pull) > 25     # wrist back near 90 deg, margins healthy
    q57pull, _, _ = settle([0, 0, 0, 0, 0.02, 0, 0.02])
    assert math.degrees(q57pull[5]) > 135 and margin(q57pull) < 22   # the old pull leaves it on the bad branch


def test_wrist_ring_detector_stops_the_controller_on_three_fast_reversals():
    robot = DqFake(verbose=False, servo_alpha=0.1).connect()
    robot, ctrl, tp = make(robot, pos_scale=1.0, dq_leash_start=0.0, qlim_soft_deg=0.0, sing_soft_deg=0.0,
                           ring_dq=1.0, ring_reversals=3)
    stops = []
    robot.stop = lambda: stops.append(time.time())
    engage(ctrl, tp)
    # a slow back-and-forth of joint 7 (0.5 rad/s) is an operator, not a ring
    for v in (0.5, -0.5, 0.5, -0.5, 0.5):
        robot.dq[6] = v
        tp._input_step(time.time())
        assert tp._servo_step() is not None
    assert tp.s.ring_count == 0 and tp.s.clutch
    # the 10:35 pattern on joint 7: -2.0, +2.8, -3.3, +3.5 rad/s on successive ticks -> trips on the third reversal
    seen = []
    for v in (-2.0, 2.8, -3.3, 3.5):
        robot.dq[6] = v
        tp._input_step(time.time())
        out = tp._servo_step()
        seen.append((tp.s.ring_count, tp.s.clutch))
    assert seen[:2] == [(0, True), (0, True)] and seen[2] == (0, True) and seen[3] == (1, False), seen
    assert stops and tp.s.grip_blocked and tp.s.guard_trips == 1 and "wrist-ring" in tp.s.last_guard
    assert "reversed direction 3 times" in tp.s.last_guard and "controller stopped" in tp.s.last_guard
    # joint 5 counter-rotation is caught the same way (fresh teleop, the window is per instance)
    robot2 = DqFake(verbose=False, servo_alpha=0.1).connect()
    robot2, ctrl2, tp2 = make(robot2, dq_leash_start=0.0, qlim_soft_deg=0.0, sing_soft_deg=0.0, ring_dq=1.0, ring_reversals=3)
    robot2.stop = lambda: None
    engage(ctrl2, tp2)
    for v in (1.5, -1.5, 1.5, -1.5):
        robot2.dq[4] = v
        tp2._input_step(time.time())
        tp2._servo_step()
    assert tp2.s.ring_count == 1 and "joint 5" in tp2.s.last_guard
    # a trip is logged and reported
    assert "fext_n" in T.TeleopLogger.COLUMNS and "contact_count" in T.TeleopLogger.COUNTER_COLUMNS \
        and "ring_count" in T.TeleopLogger.COUNTER_COLUMNS


def test_joint_limit_guard_acts_in_the_servo_step_and_is_logged(tmp_path):
    robot = DqFake(verbose=False, servo_alpha=0.1).connect()
    robot, ctrl, tp = make(robot, pos_scale=1.0, leash_m=0.03, max_step_m=1.0)
    engage(ctrl, tp)
    ctrl.pose[:3, 3] += [0, 0, -0.10]
    tp._input_step(time.time())
    robot._q = T.HOME_Q.copy(); robot._q[5] = R.FR3_Q_MAX[5] - math.radians(2.0)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        new = tp._servo_step()
    assert tp.s.qlim_mode == "push" and tp.s.qlim_joint == 5 and tp.s.qlim_count == 1
    assert "JOINT-LIMIT GUARD: joint 6 is 2 deg from its position limit" in buf.getvalue()
    st = tp._status(1.0, 60.0, 30.0)
    assert "qlim=j6(push)" in st and "tilt=" in st
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rc = T.main(["--dry-run", "--fake-controller", "--duration", "0.5", "--qlim-soft-deg", "12", "--log", str(tmp_path / "l.csv"),
                     "--tracking-report"])
    out = buf.getvalue()
    assert rc == 0 and "joint-limit guard 12/5 deg" in out and "joint-limit guard: 0 servo ticks" in out
    assert "contact leash 8-16 N" in out and "contact leash: 0 servo ticks" in out and "wrist-ring detector: 0 trip(s)" in out
    assert "clutched posture recovery joint 6 -> 90 deg, k=10 Nm/rad" in out
    assert "Hold the TRIGGER 1 s with the grip released = go HOME" in out
    with open(tmp_path / "l.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert "qlim_count" in rows[0] and "tilt_deg" in rows[0] and abs(float(rows[-1]["tilt_deg"])) < 1.0


def test_dq_leash_also_removes_the_rotation_lead_in_6dof_and_zero_disables():
    robot = DqFake(verbose=False, servo_alpha=0.1).connect()
    robot, ctrl, tp = make(robot, dof=6, rot_scale=1.0, max_step_deg=90.0, dq_leash_start=0.5, dq_leash_full=0.8, leash_deg=0.0)
    engage(ctrl, tp)
    c, s_ = math.cos(math.radians(20)), math.sin(math.radians(20))
    ctrl.pose[:3, :3] = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ ctrl.pose[:3, :3]   # 20 deg turn of the hand
    tp._input_step(time.time())
    actual = robot.get_state()["ee_pose"].copy()
    new = tp._servo_step()
    lead_deg = math.degrees(np.linalg.norm(T.matrix_to_rotvec(new[:3, :3] @ actual[:3, :3].T)))
    assert lead_deg > 15, f"a real rotation lead to begin with ({lead_deg:.1f} deg)"
    robot.dq[4] = 0.9 * T.FR3_DQ_MAX[4]
    actual = robot.get_state()["ee_pose"].copy()
    new = tp._servo_step()
    assert np.allclose(new[:3, :3], actual[:3, :3], atol=1e-12) and tp.s.dq_leash_joint == 4
    # disabled: the same joint speed changes nothing
    robot2 = DqFake(verbose=False, servo_alpha=0.1).connect()
    robot2, ctrl2, tp2 = make(robot2, pos_scale=1.0, leash_m=0.03, max_step_m=1.0, dq_leash_start=0.0)
    engage(ctrl2, tp2)
    ctrl2.pose[:3, 3] += [0, 0, -0.10]
    tp2._input_step(time.time())
    robot2.dq[6] = T.FR3_DQ_MAX[6]
    actual = robot2.get_state()["ee_pose"].copy()
    new = tp2._servo_step()
    assert np.isclose(np.linalg.norm(new[:3, 3] - actual[:3, 3]), 0.03) and not tp2.s.dq_leash_active


def test_dq_leash_is_logged_reported_and_on_the_cli(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rc = T.main(["--dry-run", "--fake-controller", "--duration", "0.5", "--dq-leash-start", "0.4", "--dq-leash-full", "0.9",
                     "--log", str(tmp_path / "l.csv"), "--tracking-report"])
    out = buf.getvalue()
    assert rc == 0 and "joint-velocity leash 40-90 % of the joint limits" in out
    assert "joint-velocity leash: 0 held servo ticks" in out
    with open(tmp_path / "l.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and "dq_frac" in rows[0] and "dq_leash_count" in rows[0] and int(float(rows[-1]["dq_leash_count"])) == 0
    assert "q4" in rows[0] and abs(float(rows[-1]["q4"]) - T.HOME_Q[3]) < 0.2


def test_leash_does_not_break_engage_and_tracking_guards():
    robot, ctrl, tp = make(pos_scale=1.0, leash_m=0.03, track_max_m=0.10)
    stops = []
    robot.stop = lambda: stops.append(True)
    engage(ctrl, tp)
    tp._servo_step()
    robot._pose[:3, 3] += [0, 0, 0.15]                    # the arm runs away on its own
    with contextlib.redirect_stdout(io.StringIO()):
        assert tp._servo_step() is None
    assert stops == [True] and tp.s.guard_trips == 1


# --------------------------------------------------------------------------------------------
# per-tick timing columns
# --------------------------------------------------------------------------------------------
class TimedFake(FakeRobot):
    """FakeRobot whose get_state / servo take a known time, plus FrankaArm-style gripper read counters."""

    def __init__(self, state_s=0.0, servo_s=0.0, **k):
        super().__init__(**k)
        self.state_s, self.servo_s = state_s, servo_s
        self.gripper_read_count = 0
        self.gripper_read_ms_last = 0.0

    def get_state(self):
        if self.state_s:
            time.sleep(self.state_s)
        return super().get_state()

    def servo(self, pose, dynamics=None):
        if self.servo_s:
            time.sleep(self.servo_s)
        super().servo(pose, dynamics)

    def fake_gripper_read(self, ms):
        self.gripper_read_count += 1
        self.gripper_read_ms_last = ms


def _drive(robot, tmp_path, ticks_idle=3, ticks_clutched=6):
    path = str(tmp_path / "timing.csv")
    ctrl = Ctrl()
    logger = T.TeleopLogger(path)
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(alpha=1.0, controller_timeout_s=10.0), verbose=False, logger=logger)
    for _ in range(ticks_idle):
        tp._input_step(time.time())
        tp._servo_tick()
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    for i in range(ticks_clutched):
        if i == 2:
            robot.fake_gripper_read(42.0)
        ctrl.pose[:3, 3] += [0, 0, -0.002]
        tp._input_step(time.time())
        tp._servo_tick()
    logger.close()
    return path, tp


def test_timing_columns_are_written_per_tick(tmp_path):
    import csv
    robot = TimedFake(state_s=0.004, servo_s=0.006, verbose=False).connect()
    path, tp = _drive(robot, tmp_path)
    rows = list(csv.DictReader(open(path)))
    assert rows and all(c in rows[0] for c in T.TeleopLogger.TIMING_COLUMNS + ("leash_held_mm",))
    assert rows[0]["dt_ms"] == "" and rows[0]["log_ms"] == "", "no previous tick / previous write on the first row"
    for r in rows[1:]:
        assert float(r["dt_ms"]) > 0 and float(r["tick_ms"]) > 0 and float(r["log_ms"]) >= 0
    # two get_state calls per clutched tick at >= 4 ms each; one per idle tick
    idle, clutched = rows[:3], rows[3:]
    assert all(4.0 <= float(r["state_read_ms"]) < 60 for r in idle) and all(r["servo_ms"] == "" for r in idle)
    assert all(8.0 <= float(r["state_read_ms"]) < 80 for r in clutched)
    assert all(6.0 <= float(r["servo_ms"]) < 60 for r in clutched)
    assert all(float(r["ctrl_read_ms"]) >= 0 for r in rows)
    assert all(float(r["tick_ms"]) >= float(r["state_read_ms"]) for r in rows)
    grip = [r["grip_read_ms"] for r in rows if r["grip_read_ms"] != ""]
    assert grip == ["42.000000"], "the one gripper read shows up once, on the tick it fell into"
    assert all(r["leash_held_mm"] == "" for r in idle) and all(float(r["leash_held_mm"]) >= 0 for r in clutched)
    rep = T.TrackingReport.from_csv(path)
    assert rep.timing is not None and rep.timing["rows"] == len(rows) - 1
    assert set(rep.timing["calls"]) >= {"state read", "set_reference", "log write", "controller read", "gripper read"}
    assert "loop timing: tick spacing median" in rep.format()


def test_stall_attribution_names_the_slow_call():
    n = 40
    dt = np.full(n, 33.3); dt[0] = np.nan
    cols = {c: np.zeros(n) for c in ("tick_ms", "ctrl_read_ms", "state_read_ms", "servo_ms", "log_ms")}
    cols["grip_read_ms"] = np.full(n, np.nan)
    cols["state_read_ms"][:] = 0.3
    cols["servo_ms"][:] = 0.2
    cols["log_ms"][:] = 0.1
    # stall 1: the previous tick's state read took 120 ms (reported on row 9, stall visible as dt on row 10)
    dt[10] = 130.0; cols["state_read_ms"][9] = 120.0
    # stall 2: a gripper read of 90 ms during the previous tick
    dt[20] = 100.0; cols["grip_read_ms"][19] = 90.0; cols["state_read_ms"][19] = 91.0   # the read is inside get_state
    # stall 3: the previous row's CSV write was slow (reported on the stall row itself)
    dt[30] = 80.0; cols["log_ms"][30] = 60.0
    # stall 4: nothing explains it (GIL held elsewhere / scheduler)
    dt[35] = 95.0
    tm = T.summarize_timing(dict(dt_ms=dt, **cols))
    assert tm["stalls"] == 4
    assert tm["attribution"] == {"state read": 1, "gripper read": 1, "log write": 1, "unattributed": 1}
    # a stall on the gripper read is a regression since the read moved to its own thread
    assert len(tm["regressions"]) == 1 and "gripper" in tm["regressions"][0]
    rep_txt = T.TrackingReport.compute(np.arange(n) * DT, np.zeros(n, bool), np.full((n, 3), np.nan), np.zeros((n, 3)),
                                       timing=dict(dt_ms=dt, **cols)).format()
    assert "REGRESSION: 1 stall(s)" in rep_txt
    cols["grip_read_ms"][19] = np.nan
    assert T.summarize_timing(dict(dt_ms=dt, **cols))["regressions"] == []
    assert tm["dt"]["max"] == 130.0 and tm["calls"]["gripper read"]["n"] == 1
    assert T.summarize_timing(None) is None
    # a log without timing columns -> report says so
    t = np.arange(20) * DT
    rep = T.TrackingReport.compute(t, np.zeros(20, bool), np.full((20, 3), np.nan), np.zeros((20, 3)))
    assert rep.timing is None and "no timing columns" in rep.format()


# --------------------------------------------------------------------------------------------
# scripts/quest_awake.sh against a fake adb
# --------------------------------------------------------------------------------------------
FAKE_ADB = r'''#!/usr/bin/env bash
# fake adb for tests: behaviour from $FAKE_ADB_MODE, every invocation appended to $FAKE_ADB_LOG
echo "$*" >> "$FAKE_ADB_LOG"
case "$1" in
  devices)
    echo "List of devices attached"
    case "$FAKE_ADB_MODE" in
      none) ;;
      unauth) printf '1WMHH8123\tunauthorized\n' ;;
      two) printf 'AAA\tdevice\nBBB\tdevice\n' ;;
      *) printf '1WMHH8123\tdevice\n' ;;
    esac
    exit 0 ;;
esac
# "-s SERIAL shell ..."
shift 2
if [ "$1 $2" = "shell dumpsys" ]; then
  echo "POWER MANAGER (dumpsys power)"
  if [ "$FAKE_ADB_MODE" = "asleep" ]; then echo "  mWakefulness=Asleep"; else echo "  mWakefulness=Awake"; fi
  echo "  mWakefulnessRaw=Awake"
  exit 0
fi
if [ "$FAKE_ADB_MODE" = "cmdfail" ] && [ "$3" = "put" ] && [ "$5" = "sleep_timeout" ]; then
  echo "Security exception: fake"; exit 255
fi
[ "$2" = "am" ] && echo "Broadcast completed: result=0"
exit 0
'''


def _run_quest(tmp_path, mode, *args):
    bin_dir = tmp_path / f"bin_{mode}"
    bin_dir.mkdir()
    adb = bin_dir / "adb"
    adb.write_text(FAKE_ADB)
    adb.chmod(adb.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / f"adb_{mode}.log"
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", FAKE_ADB_MODE=mode, FAKE_ADB_LOG=str(log))
    env.pop("ADB", None)
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "quest_awake.sh"), *args], env=env,
                       capture_output=True, text=True, timeout=30)
    calls = log.read_text().splitlines() if log.exists() else []
    return r.returncode, r.stdout, r.stderr, calls


def test_quest_awake_script_syntax_and_executable():
    path = os.path.join(ROOT, "scripts", "quest_awake.sh")
    assert os.stat(path).st_mode & stat.S_IXUSR
    assert subprocess.run(["bash", "-n", path], capture_output=True).returncode == 0


def test_quest_awake_fails_clearly_without_a_device(tmp_path):
    rc, out, err, calls = _run_quest(tmp_path, "none")
    assert rc == 1 and "no device in state 'device'" in err and calls == ["devices"], "stops right after adb devices"
    rc, out, err, calls = _run_quest(tmp_path, "unauth")
    assert rc == 1 and "unauthorized" in err and "USB-debugging prompt" in err and calls == ["devices"]
    rc, out, err, calls = _run_quest(tmp_path, "two")
    assert rc == 1 and "several devices" in err and calls == ["devices"]


def test_quest_awake_sends_the_four_commands_then_checks_wakefulness(tmp_path):
    rc, out, err, calls = _run_quest(tmp_path, "ok")
    assert rc == 0, (out, err)
    assert calls == [
        "devices",
        "-s 1WMHH8123 shell settings put system screen_off_timeout 1800000",
        "-s 1WMHH8123 shell settings put global sleep_timeout -1",
        "-s 1WMHH8123 shell settings put global stay_on_while_plugged_in 3",
        "-s 1WMHH8123 shell am broadcast -a com.oculus.vrpowermanager.prox_close",
        "-s 1WMHH8123 shell dumpsys power",
    ]
    assert "mWakefulness=Awake" in out and "OK - headset is Awake" in out
    # explicit serial among two ready devices
    rc, out, err, calls = _run_quest(tmp_path, "two", "-s", "BBB")
    assert rc == 0 and all(c.startswith("-s BBB ") for c in calls[1:])


def test_quest_awake_reports_not_awake_and_failed_commands(tmp_path):
    rc, out, err, calls = _run_quest(tmp_path, "asleep")
    assert rc == 2 and "mWakefulness=Asleep" in out and "not Awake" in err and len(calls) == 6
    rc, out, err, calls = _run_quest(tmp_path, "cmdfail")
    assert rc == 1 and "adb exited 255" in err and len(calls) == 3, "stops at the failing command"


def test_trigger_home_recovers_from_a_motion_generator_reflex_and_retries_once():
    """2026-12-08: libfranka aborted the trigger-home's JointMotion three times with a motion-generator discontinuity
    reflex (twice at the end of the move, once at its start while the arm was still moving from the lift). The
    sequence now waits for standstill, and when the move still ends in that reflex it recovers and either accepts
    (arm at HOME_Q) or issues the move once more; a second abort is reported like before."""
    robot = FakeRobot(verbose=False, servo_alpha=0.5).connect()
    robot, ctrl, tp = make(robot, home_hold_s=1.0, home_countdown_s=0.0, home_lift_m=0.10, qlim_soft_deg=0.0, sing_soft_deg=0.0)
    real_wait, real_home = robot.wait, robot.home
    far = np.array(R.HOME_Q) + 0.3
    fails = {"n": 1}

    def home(blocking=True, dynamics=1.0):
        real_home(blocking=blocking, dynamics=dynamics)
        if fails["n"]:
            robot._q = far.copy()                    # the aborted first move leaves the arm short of home

    def wait(timeout=None):
        real_wait(timeout)
        if fails["n"]:
            fails["n"] -= 1
            raise RuntimeError('libfranka: Move command aborted: motion aborted by reflex! '
                               '["joint_motion_generator_acceleration_discontinuity"]')
        return True
    robot.home, robot.wait = home, wait

    def request_home():
        tp.s.home_requested = False; tp.s.rtr_held_since = None
        ctrl.buttons["RTr"] = True
        t0 = time.time()
        tp._input_step(t0); tp._input_step(t0 + 0.1); tp._input_step(t0 + 1.3)
        assert tp.s.home_requested
        robot.log.clear()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            tp._servo_step()
        return out.getvalue()
    # case 1: abort, recovered, arm short of home -> one more move, which completes
    text = request_home()
    assert "ended in a motion-generator reflex" in text and "one more JointMotion" in text and "HOME: done" in text
    assert sum("recover()" in line for line in robot.log) == 1 and sum("home(blocking=False" in line for line in robot.log) == 2
    assert tp.s.home_count == 1 and not tp.s.grip_blocked
    # case 2: abort at the very end, recovered with the arm already at HOME_Q -> counts as done, no second move
    fails["n"] = 1
    robot.home = real_home
    text = request_home()
    assert "counting the move as done" in text and "HOME: done" in text
    assert sum("recover()" in line for line in robot.log) == 1 and sum("home(blocking=False" in line for line in robot.log) == 1
    assert tp.s.home_count == 2 and not tp.s.grip_blocked
    # a reflex that is NOT a motion-generator discontinuity is still reported and blocks the grip
    def wait_other(timeout=None):
        real_wait(timeout); raise RuntimeError("libfranka: Move command aborted: motion aborted by reflex! [\"joint_position_limits_violation\"]")
    robot.wait = wait_other
    text = request_home()
    assert "HOME failed" in text and tp.s.grip_blocked and tp.s.home_count == 2
