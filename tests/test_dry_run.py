"""Offline checks: pose math against franky.Affine, and FakeRobot behaviour. No network."""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot as R  # noqa: E402


def test_quat_roundtrip_matches_franky():
    import pytest

    franky = pytest.importorskip("franky")  # Linux + real-robot venv only; skipped on the Mac

    rng = np.random.default_rng(0)
    for _ in range(50):
        rv = rng.normal(size=3)
        Rm = R.rotvec_to_matrix(rv)
        q = R.matrix_to_quat(Rm)
        assert np.allclose(R.quat_to_matrix(q), Rm, atol=1e-9)
        a = franky.Affine(np.block([[Rm, rng.normal(size=(3, 1))], [np.zeros((1, 3)), 1]]))
        fq = a.quaternion
        if fq[3] < 0:
            fq = -fq
        assert np.allclose(fq, q, atol=1e-9), (fq, q)
        assert np.allclose(a.matrix[:3, :3], Rm)


def test_ee_delta_to_pose_base_frame():
    T = R.HOME_POSE.copy()
    T2 = R.ee_delta_to_pose(T, dpos=[0.01, -0.02, 0.03], drot=[0, 0, math.pi / 2])
    assert np.allclose(T2[:3, 3], T[:3, 3] + [0.01, -0.02, 0.03])
    # rotation about base z by 90 deg turns the EE's base-frame x axis by 90 deg (HOME_POSE itself is yawed by
    # WORKSPACE_YAW, so it is not +x to begin with)
    assert np.allclose(T2[:3, 0], R.rot_z(math.pi / 2) @ T[:3, 0], atol=1e-9)
    assert np.allclose(R.rot_z(-R.WORKSPACE_YAW) @ T[:3, 0], [1, 0, 0], atol=1e-9), "at yaw 0 the EE x axis is base +x"
    # zero delta is identity
    assert np.allclose(R.ee_delta_to_pose(T, [0, 0, 0], [0, 0, 0]), T)


def test_fake_robot_flow():
    fr = R.FakeRobot(verbose=False).connect()
    st = fr.get_state()
    assert st["q"].shape == (7,) and st["ee_pose"].shape == (4, 4) and st["ee_quat"].shape == (4,)
    fr.move_joints(R.HOME_Q + 0.1)
    assert np.allclose(fr.get_state()["q"], R.HOME_Q + 0.1)
    fr.home()
    assert np.allclose(fr.get_state()["q"], R.HOME_Q)

    target = R.ee_delta_to_pose(fr.get_state()["ee_pose"], [0, 0, 0.1], [0, 0, 0])
    for _ in range(40):
        fr.servo(target)
    assert np.allclose(fr.get_state()["ee_pos"], target[:3, 3], atol=1e-4), "servo converges"

    fut = fr.gripper_grasp(0.02, force=10, speed=0.5)
    assert fr.gripper_width > 0.02, "returned before the move finished (background thread)"
    assert fut.wait(5.0) and fut.get() is True
    assert abs(fr.gripper_width - 0.02) < 1e-9
    fr.stop()
    assert fr.recover() is True


def test_frankaarm_does_not_connect_on_construction():
    arm = R.FrankaArm()
    assert not arm.connected
    try:
        arm.get_state()
    except RuntimeError:
        pass
    else:
        raise AssertionError("get_state before connect should raise")



def test_frankaarm_gripper_width_is_polled_by_its_own_thread_only():
    import time
    from robot import FrankaArm, DEFAULT_COLLISION_TORQUE_NM, DEFAULT_COLLISION_FORCE_N

    class FakeHand:
        reads = 0
        @property
        def width(self):
            FakeHand.reads += 1
            return 0.05 + 0.001 * FakeHand.reads

    arm = FrankaArm()                 # no connect(): nothing touches the network
    arm._gripper = FakeHand()
    assert arm.gripper_width != arm.gripper_width or FakeHand.reads == 0, "no thread yet: the cache (NaN) is returned"
    assert FakeHand.reads == 0, "reading the property never reads the Hand"
    arm.gripper_poll_s = 0.1
    arm._start_gripper_thread()
    time.sleep(0.45)
    for _ in range(100):
        arm.gripper_width
    n = FakeHand.reads
    assert 3 <= n <= 6, f"polled at ~10 Hz for 0.45 s, got {n} reads"
    assert arm.gripper_width == 0.05 + 0.001 * n, "the cache holds the latest poll"
    arm.close()
    assert (DEFAULT_COLLISION_TORQUE_NM, DEFAULT_COLLISION_FORCE_N) == (20.0, 20.0)


def test_clamp_pose_toward_limits_distance_and_angle():
    import math
    from robot import clamp_pose_toward, rotvec_to_matrix, HOME_POSE, pose_discontinuity_budget
    measured = np.array(HOME_POSE, dtype=float)
    target = measured.copy()
    target[:3, 3] += [0.10, 0.0, 0.0]
    target[:3, :3] = rotvec_to_matrix([0, 0, math.radians(40)]) @ measured[:3, :3]
    out = clamp_pose_toward(target, measured, 0.02, math.radians(5))
    assert np.isclose(np.linalg.norm(out[:3, 3] - measured[:3, 3]), 0.02)
    R_rel = out[:3, :3] @ measured[:3, :3].T
    ang = math.acos(max(-1, min(1, (np.trace(R_rel) - 1) / 2)))
    assert np.isclose(math.degrees(ang), 5.0, atol=1e-6)
    near = measured.copy(); near[:3, 3] += [0.005, 0, 0]
    assert np.allclose(clamp_pose_toward(near, measured, 0.02, 0.1), near), "inside the clamp: unchanged"
    b = pose_discontinuity_budget()
    assert np.isclose(b["acc_jump_m_s2"], 4.5) and np.isclose(b["acc_jump_rad_s2"], 8.5)


def test_fake_robot_configure_servo():
    from robot import FakeRobot
    r = FakeRobot(verbose=False).connect()
    r.configure_servo("pose")
    assert r.servo_mode == "pose"
    r.configure_servo("impedance", translational_stiffness=600.0)
    assert r.servo_params["translational_stiffness"] == 600.0
    try:
        r.configure_servo("bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("bad mode accepted")

if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f"PASS {name} ({time.time() - t0:.2f}s)")
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    raise SystemExit(1 if fails else 0)
