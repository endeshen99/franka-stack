"""Offline checks of the commanded-torque budget -> Cartesian wrench bound conversion (robot.py)."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot as R  # noqa: E402

CLIP_T, CLIP_R = 0.03, math.radians(10.0)


def test_wrench_bound_respects_every_joint_budget_and_binds_at_the_wrist():
    f, m, j = R.wrench_bounds_for_torque_fraction(0.5, R.DEFAULT_K_TRANS, R.DEFAULT_K_ROT, CLIP_T, CLIP_R)
    worst = f * R.FR3_LEVER_TRANS + m * R.FR3_LEVER_ROT          # worst-case |tau_i| under the box bound
    assert np.all(worst <= 0.5 * R.FR3_TAU_MAX + 1e-9)
    assert np.isclose(worst[j], 0.5 * R.FR3_TAU_MAX[j])          # the binding joint uses its whole budget
    assert j in (4, 5), "the 12 Nm wrist joints are expected to bind"
    assert f > 0 and m > 0
    # split follows the spring's own force/moment proportion
    assert np.isclose(m / f, (R.DEFAULT_K_ROT * CLIP_R) / (R.DEFAULT_K_TRANS * CLIP_T))
    # at the default fraction the torque bound, not the spring, is the active limit
    assert f < R.DEFAULT_K_TRANS * CLIP_T and m < R.DEFAULT_K_ROT * CLIP_R


def test_wrench_bound_scales_with_fraction_and_rejects_bad_input():
    f1, m1, _ = R.wrench_bounds_for_torque_fraction(0.5, 400.0, 30.0, CLIP_T, CLIP_R)
    f2, m2, _ = R.wrench_bounds_for_torque_fraction(1.0, 400.0, 30.0, CLIP_T, CLIP_R)
    assert np.isclose(f2, 2 * f1) and np.isclose(m2, 2 * m1)
    for bad in (0.0, -0.1, 2.5):                                  # 1.5 is the default since 2026-10-29
        with pytest.raises(ValueError):
            R.wrench_bounds_for_torque_fraction(bad, 400.0, 30.0, CLIP_T, CLIP_R)


def test_lever_arm_constants_cover_the_sampled_fr3_jacobian():
    mujoco = pytest.importorskip("mujoco")
    from sim.sim_robot import build_model

    m = build_model()
    d = mujoco.MjData(m)
    jids = [m.joint(f"fr3_joint{i}").id for i in range(1, 8)]
    qadr = [m.jnt_qposadr[j] for j in jids]
    dadr = [m.jnt_dofadr[j] for j in jids]
    lo = np.array([m.jnt_range[j][0] for j in jids])
    hi = np.array([m.jnt_range[j][1] for j in jids])
    site = m.site("ee_site").id
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    rng = np.random.default_rng(1)
    a, b = np.zeros(7), np.zeros(7)
    for _ in range(3000):
        q = lo + (hi - lo) * rng.random(7)
        for k in range(7):
            d.qpos[qadr[k]] = q[k]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_jacSite(m, d, jacp, jacr, site)
        a = np.maximum(a, np.abs(jacp[:, dadr]).sum(0))
        b = np.maximum(b, np.abs(jacr[:, dadr]).sum(0))
    assert np.all(a <= R.FR3_LEVER_TRANS + 1e-9), (a, R.FR3_LEVER_TRANS)
    assert np.all(b <= R.FR3_LEVER_ROT + 1e-9), (b, R.FR3_LEVER_ROT)


class _FakeFranky:
    """Stand-in for the franky module: records what _start_tracking builds, no network."""

    class Affine:
        def __init__(self, T):
            self.matrix = np.asarray(T)

    class CartesianReference:
        def __init__(self, target):
            self.target = target

    class PostureTask:
        def __init__(self, q, stiffness, damping=None, max_torque=None):
            self.q, self.stiffness, self.max_torque = np.asarray(q), stiffness, max_torque

    class CartesianImpedanceTrackingMotion:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.refs = []
            _FakeFranky.CartesianImpedanceTrackingMotion.instances.append(self)

        def set_reference(self, ref):
            self.refs.append(ref)

        def register_callback(self, cb):
            self.cb = cb


class _FakeFrankyRobot:
    relative_dynamics_factor = 0.1
    joined = True

    class _State:
        q = R.HOME_Q.copy()

    class _Pose:
        end_effector_pose = "current-pose"

    state = _State()
    current_pose = _Pose()
    is_in_control = False

    def move(self, motion, asynchronous=False):
        self.moved = motion
        self.moved_at_global = self.relative_dynamics_factor

    def join_motion(self, timeout=None):
        return self.joined

    def poll_motion(self):
        return not self.joined

    def stop(self):
        self.stopped = True


def _arm_with_fake_franky(**servo_params):
    arm = R.FrankaArm()
    arm._franky, arm._robot = _FakeFranky, _FakeFrankyRobot()
    arm.configure_servo("impedance", **servo_params)
    _FakeFranky.CartesianImpedanceTrackingMotion.instances.clear()
    return arm


def test_start_tracking_never_passes_force_constraints_and_bounds_via_clips(capsys):
    """Regression for 2026-10-28 21:51: franky's force_constraints is a force SETPOINT (it replaces the
    computed wrench), so passing it as a 'bound' made the arm lunge. The budget must go through the clips."""
    arm = _arm_with_fake_franky(tau_frac=0.5, translational_stiffness=400.0, rotational_stiffness=30.0,
                                translational_error_clip=0.03, rotational_error_clip=math.radians(10.0),
                                posture_stiffness=5.0)
    arm._start_tracking()
    m = _FakeFranky.CartesianImpedanceTrackingMotion.instances[-1]
    kw = m.kwargs
    assert "force_constraints" not in kw
    f, mm, j = R.wrench_bounds_for_torque_fraction(0.5, 400.0, 30.0, 0.03, math.radians(10.0), R.POSTURE_TORQUE_SHARE)
    assert np.allclose(kw["translational_error_clip"], f / 400.0) and kw["translational_error_clip"][0] < 0.03
    assert np.allclose(kw["rotational_error_clip"], mm / 30.0) and kw["rotational_error_clip"][0] < math.radians(10.0)
    # the spring wrench K * clip now respects the (task share of the) per-joint budget in every configuration
    worst = 400.0 * kw["translational_error_clip"][0] * R.FR3_LEVER_TRANS + 30.0 * kw["rotational_error_clip"][0] * R.FR3_LEVER_ROT
    assert np.all(worst <= (1 - R.POSTURE_TORQUE_SHARE) * 0.5 * R.FR3_TAU_MAX + 1e-9)
    assert kw["posture_task"].max_torque is not None and 0 < kw["posture_task"].max_torque < 1.0
    assert m.refs and m.refs[0].target == "current-pose", "seeded with the current pose (zero spring force)"
    assert arm.tau_bounds[2] == j
    assert "bounded through the error clips" in capsys.readouterr().out


def test_start_tracking_without_tau_frac_keeps_configured_clips():
    arm = _arm_with_fake_franky(tau_frac=None, translational_error_clip=0.03, rotational_error_clip=math.radians(10.0),
                                posture_stiffness=0.0)
    arm._start_tracking()
    kw = _FakeFranky.CartesianImpedanceTrackingMotion.instances[-1].kwargs
    assert "force_constraints" not in kw and "posture_task" not in kw
    assert np.allclose(kw["translational_error_clip"], 0.03) and np.allclose(kw["rotational_error_clip"], math.radians(10.0))
    assert arm.tau_bounds is None


def test_fake_and_sim_robots_accept_the_new_servo_params():
    r = R.FakeRobot(verbose=False).connect()
    r.configure_servo("impedance", translational_stiffness=R.DEFAULT_K_TRANS, tau_frac=0.3, tau_monitor=True)
    assert r.servo_params["tau_frac"] == 0.3
    from sim.sim_robot import SimRobot

    sim = SimRobot(verbose=False).connect()
    try:
        assert sim.servo_params["translational_stiffness"] == R.DEFAULT_K_TRANS
        sim.configure_servo("impedance", tau_frac=0.3)
        assert sim.servo_params["tau_frac"] == 0.3
    finally:
        sim.close()


def test_start_tracking_prints_the_binding_joint_rating_and_the_above_one_caveat(capsys):
    arm = _arm_with_fake_franky(tau_frac=1.5, translational_stiffness=600.0, rotational_stiffness=30.0,
                                translational_error_clip=0.03, rotational_error_clip=math.radians(10.0),
                                posture_stiffness=2.0)
    arm._start_tracking()
    out = capsys.readouterr().out
    assert "tau_frac=1.5" in out and "binding joint 5: worst-case 14.4 of its 12 Nm rating" in out
    assert "clip 26.5 mm" in out and "clip 8.8 deg" in out and "tau_frac > 1" in out and "tau_J_range_violation" in out
    kw = _FakeFranky.CartesianImpedanceTrackingMotion.instances[-1].kwargs
    assert np.allclose(kw["translational_error_clip"], 0.0265, atol=1e-4)
    arm = _arm_with_fake_franky(tau_frac=1.0, translational_stiffness=600.0, rotational_stiffness=30.0,
                                translational_error_clip=0.03, rotational_error_clip=math.radians(10.0),
                                posture_stiffness=2.0)
    arm._start_tracking()
    out = capsys.readouterr().out
    assert "worst-case 9.6 of its 12 Nm rating" in out and "tau_frac > 1" not in out


class _JointMotion:
    def __init__(self, q, reference_type, relative_dynamics_factor=1.0):
        if not 0 < relative_dynamics_factor <= 1.0:            # franky: RelativeDynamicsFactor is bounded (0, 1]
            raise TypeError(f"Value {relative_dynamics_factor} is out of bounds (0, 1] for parameter velocity")
        self.q, self.factor = np.asarray(q), relative_dynamics_factor


def test_home_dynamics_above_one_raises_the_global_factor_for_the_motion_only():
    """Station 2026-11-30 13:5x: --home-dyn 2.0 was passed per motion and franky refused it; the 0.2 of full dynamics
    is now served by the global factor for the duration of the motion."""
    arm = R.FrankaArm()
    fk = type("FK", (), {"JointMotion": _JointMotion, "ReferenceType": type("RT", (), {"Absolute": 0})})
    arm._franky, arm._robot = fk, _FakeFrankyRobot()
    arm._robot_dynamics = 0.1
    arm.home(blocking=True, dynamics=2.0)                       # blocking: raised for the move, restored after
    assert arm._robot.moved.factor == 1.0 and abs(arm._robot.moved_at_global - 0.2) < 1e-9
    assert arm._robot.relative_dynamics_factor == 0.1
    arm.home(blocking=True, dynamics=0.5)                       # <= 1: passed per motion, global untouched
    assert arm._robot.moved.factor == 0.5 and arm._robot.moved_at_global == 0.1
    arm._robot.joined = False                                   # asynchronous: restored once the motion has finished
    arm.home(blocking=False, dynamics=2.0)
    assert arm._robot.relative_dynamics_factor == 0.2 and arm.is_moving()
    assert arm._robot.relative_dynamics_factor == 0.2
    arm._robot.joined = True
    assert not arm.is_moving() and arm._robot.relative_dynamics_factor == 0.1
    arm._robot.joined = False
    arm.home(blocking=False, dynamics=20.0)                     # capped at full dynamics
    assert arm._robot.relative_dynamics_factor == 1.0
    arm.stop()                                                  # a stop restores it too
    assert arm._robot.stopped and arm._robot.relative_dynamics_factor == 0.1
