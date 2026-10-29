"""MuJoCo SimRobot checks. Headless, no viewer, no franky, no network."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot as R  # noqa: E402
from sim.sim_robot import PHYSICS_DT, SCENE_PATH, SimRobot, build_model  # noqa: E402

GRASP_Z = 0.065


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = max(-1.0, min(1.0, (np.trace(Ra @ Rb.T) - 1.0) / 2.0))
    return math.degrees(math.acos(c))


@pytest.fixture(scope="module")
def model():
    return build_model(SCENE_PATH)


@pytest.fixture
def sim():
    r = SimRobot(verbose=False).connect(relative_dynamics_factor=0.3)
    yield r
    r.close()


def test_scene_loads(model):
    assert abs(model.opt.timestep - PHYSICS_DT) < 1e-12
    names = {model.joint(i).name for i in range(model.njnt)}
    assert {f"fr3_joint{i}" for i in range(1, 8)} <= names
    assert {"hand/finger_joint1", "hand/finger_joint2", "cup_free"} <= names
    assert model.site("ee_site").id >= 0 and model.camera("scene_cam").id >= 0
    assert model.body("cup").id >= 0 and model.body("scale").id >= 0
    assert model.nu == 8, "7 arm position actuators + 1 hand tendon actuator"
    cup_geom = model.geom("cup_geom")
    assert np.isclose(model.body_mass[model.body("cup").id], 0.25)
    assert np.isclose(cup_geom.friction[0], 0.8)


def test_home_matches_real_ready_pose(sim):
    st = sim.get_state()
    assert np.allclose(st["q"], R.HOME_Q, atol=1e-6), "SimRobot starts at the ready configuration"
    assert np.allclose(st["ee_pos"], R.HOME_POSE[:3, 3], atol=2e-3), "EE site reproduces O_T_EE at HOME_Q"
    assert rot_angle_deg(st["ee_pose"][:3, :3], R.HOME_POSE[:3, :3]) < 0.5


def test_home_reaches_ready_pose(sim):
    sim.move_joints(R.HOME_Q + 0.2)
    assert np.allclose(sim.get_state()["q"], R.HOME_Q + 0.2, atol=5e-3)
    sim.home()
    st = sim.get_state()
    assert np.allclose(st["q"], R.HOME_Q, atol=5e-3)
    assert np.linalg.norm(st["ee_pos"] - R.HOME_POSE[:3, 3]) < 5e-3
    assert st["errors"] == "" and st["has_errors"] is False


def test_move_ee_reaches_target(sim):
    T = R.ee_delta_to_pose(sim.get_state()["ee_pose"], dpos=[0.10, -0.10, -0.10], drot=[0, 0, math.radians(20)])
    sim.move_ee(T)
    st = sim.get_state()
    assert np.linalg.norm(st["ee_pos"] - T[:3, 3]) < 5e-3, "within 5 mm"
    assert rot_angle_deg(st["ee_pose"][:3, :3], T[:3, :3]) < 2.0, "within 2 deg"
    assert not sim.is_moving()


def test_move_ee_unreachable_raises(sim):
    T = R.HOME_POSE.copy()
    T[:3, 3] = [1.5, 0.0, 0.5]
    with pytest.raises(ValueError):
        sim.move_ee(T)
    assert np.allclose(sim.get_state()["q"], R.HOME_Q, atol=1e-6), "nothing moved"


def test_gripper_grasps_and_lifts_cup(sim):
    cup0 = sim.body_pos("cup")
    grasp = R.HOME_POSE.copy()
    grasp[:3, 3] = [cup0[0], cup0[1], GRASP_Z]
    above = grasp.copy()
    above[2, 3] += 0.10
    sim.move_ee(above)
    sim.move_ee(grasp)
    fut = sim.gripper_grasp(width=0.0, force=20.0)
    assert sim.gripper_width > 0.07, "returns before the fingers move"
    assert fut.wait(5.0) and fut.get() is True
    assert abs(sim.gripper_width - 0.06) < 0.005, "fingers stopped on the 6 cm cup"
    lifted = grasp.copy()
    lifted[2, 3] += 0.10
    sim.move_ee(lifted)
    sim.step(0.5)
    cup1 = sim.body_pos("cup")
    assert cup1[2] - cup0[2] > 0.08, f"cup lifted with the EE (dz={cup1[2] - cup0[2]:.3f})"
    assert np.linalg.norm(sim.get_state()["ee_pos"] - lifted[:3, 3]) < 5e-3
    sim.gripper_move(0.08).wait(3.0)
    sim.step(1.0)
    assert sim.body_pos("cup")[2] < cup0[2] + 0.02, "released cup falls back onto the table"


def test_get_state_matches_fake_robot(sim):
    fake = R.FakeRobot(verbose=False).connect().get_state()
    st = sim.get_state()
    assert set(st) == set(fake)
    for k, v in fake.items():
        if isinstance(v, np.ndarray):
            assert isinstance(st[k], np.ndarray) and st[k].shape == v.shape, k
        else:
            assert type(st[k]) is type(v), k
    assert st["errors"] == "" and st["has_errors"] is False
    q = st["ee_quat"]
    assert np.isclose(np.linalg.norm(q), 1.0) and q[3] >= 0
    assert np.allclose(R.quat_to_matrix(q), st["ee_pose"][:3, :3], atol=1e-9)
    assert np.allclose(st["ee_pos"], st["ee_pose"][:3, 3])
    assert np.isclose(st["gripper_width"], sim.gripper_width)


def test_servo_converges_like_fake_robot(sim):
    target = R.ee_delta_to_pose(sim.get_state()["ee_pose"], [0, 0, 0.1], [0, 0, 0])
    for _ in range(40):
        sim.servo(target)
    assert np.allclose(sim.get_state()["ee_pos"], target[:3, 3], atol=2e-3), "servo converges"
    sim.stop()
    assert not sim.is_moving()
    assert sim.recover() is True


def test_configure_servo_contract(sim):
    sim.configure_servo("pose")
    assert sim.servo_mode == "pose"
    sim.configure_servo("impedance", translational_stiffness=600.0)
    assert sim.servo_params["translational_stiffness"] == 600.0
    with pytest.raises(ValueError):
        sim.configure_servo("bogus")
    with pytest.raises(ValueError):
        sim.configure_servo("impedance", nope=1)


def test_realtime_mode_smoke():
    import time

    r = SimRobot(realtime=True, verbose=False).connect(relative_dynamics_factor=0.3)
    try:
        t0 = time.time()
        r.move_joints(R.HOME_Q + 0.05)
        assert time.time() - t0 < 5.0 and np.allclose(r.get_state()["q"], R.HOME_Q + 0.05, atol=5e-3)
        fut = r.gripper_move(0.04, speed=0.2)
        assert fut.wait(3.0) and abs(r.gripper_width - 0.04) < 3e-3
        target = R.ee_delta_to_pose(r.get_state()["ee_pose"], [0, 0, 0.03], [0, 0, 0])
        for _ in range(20):
            r.servo(target)
            time.sleep(1 / 30)
        assert np.linalg.norm(r.get_state()["ee_pos"] - target[:3, 3]) < 5e-3
        r.stop()
    finally:
        r.close()


def test_sim_module_never_imports_franky():
    # On a machine where franky is installed another test may already have imported it (robot.py imports
    # it lazily on connect), so only assert on sys.modules when this test runs in a clean process.
    franky_preloaded = "franky" in sys.modules
    import sim.sim_robot as sr

    if not franky_preloaded:
        assert "franky" not in sys.modules
    src = open(sr.__file__).read()
    assert "import franky" not in src and "socket" not in src
