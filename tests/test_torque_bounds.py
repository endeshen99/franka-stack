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
    for bad in (0.0, -0.1, 1.5):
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
