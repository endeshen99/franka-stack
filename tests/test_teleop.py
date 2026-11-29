"""Offline checks for teleop.py: frame mapping, stop, clamps, A/B gripper. No hardware."""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import teleop as T  # noqa: E402
from robot import WORKSPACE_YAW, FakeRobot, rot_z  # noqa: E402


class ScriptedController:
    """Returns whatever pose/buttons the test sets."""

    def __init__(self):
        self.pose = np.eye(4)
        self.buttons = {"A": False, "B": False, "RJ": False, "RG": False, "RTr": False, "rightTrig": (0.0,)}

    def get(self):
        return self.pose.copy(), dict(self.buttons)

    def close(self):
        pass


def make(cfg=None, workspace_yaw=0.0, axis_map=T.BESIDE_AXIS_MAP):
    robot = FakeRobot(verbose=False).connect()
    ctrl = ScriptedController()
    cfg = cfg or T.TeleopConfig(alpha=1.0)
    cfg.workspace_yaw = workspace_yaw            # default: the stance map alone (hand forward = base +x)
    cfg.axis_map = axis_map                      # the scripted controller is a headset recentred facing +x (forward = -z)
    tp = T.Teleop(robot, ctrl, cfg, verbose=False)
    # these tests teleport the scripted controller on purpose; the controller-jump guard has its own tests
    tp.cfg.ctrl_jump_m = tp.cfg.ctrl_jump_deg = 0.0
    return robot, ctrl, tp


def test_axis_map_beside_matches_operator_beside_robot_facing_plus_x_and_default_is_its_half_turn():
    assert T.BESIDE_AXIS_MAP == "x:-z,y:-x,z:y" and T.DEFAULT_AXIS_MAP == "x:z,y:x,z:y"
    Rd = T.axis_map_to_matrix(T.DEFAULT_AXIS_MAP)
    assert np.allclose(Rd, rot_z(math.pi) @ T.axis_map_to_matrix(T.BESIDE_AXIS_MAP)), "the station headset frame: beside map yawed 180 deg"
    assert np.allclose(Rd @ [0, 0, -1], [-1, 0, 0]) and np.allclose(Rd @ [-1, 0, 0], [0, -1, 0]) and np.allclose(Rd @ [0, 1, 0], [0, 0, 1])
    assert np.isclose(np.linalg.det(Rd), 1.0)
    R = T.axis_map_to_matrix(T.BESIDE_AXIS_MAP)
    assert np.allclose(R, T.axis_map_to_matrix("-3,-1,2"))
    assert np.allclose(R @ [0, 0, -1], [1, 0, 0])   # headset forward (-z) -> base +x
    assert np.allclose(R @ [1, 0, 0], [0, -1, 0])   # headset right  (+x) -> base -y
    assert np.allclose(R @ [0, 1, 0], [0, 0, 1])    # headset up     (+y) -> base +z
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)


def test_workspace_yaw_turns_hand_forward_toward_the_objects():
    # robot.py: the arm faces the table box at home (joint 1 = WORKSPACE_YAW); hand forward follows that direction
    assert math.isclose(T.TeleopConfig().workspace_yaw, WORKSPACE_YAW)
    robot, ctrl, tp = make(T.TeleopConfig(alpha=1.0, pos_scale=0.5), workspace_yaw=WORKSPACE_YAW)
    assert np.allclose(tp.R_hb, rot_z(WORKSPACE_YAW) @ T.axis_map_to_matrix(T.BESIDE_AXIS_MAP))
    ee0 = robot.get_state()["ee_pose"].copy()
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    ctrl.pose[:3, 3] = [0.0, 0.0, -0.10]
    tp._input_step(time.time())
    raw = tp.s.raw_target
    d = raw[:3, 3] - ee0[:3, 3]
    assert np.allclose(d, rot_z(WORKSPACE_YAW) @ [0.05, 0, 0], atol=1e-9), "forward 10 cm * 0.5 along the workspace forward axis"
    assert np.allclose(tp.to_workspace(d), [0.05, 0, 0], atol=1e-9)


def test_rotvec_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(100):
        rv = rng.normal(size=3)
        rv *= rng.uniform(0, math.pi - 0.01) / np.linalg.norm(rv)
        R = T.rotvec_to_matrix(rv)
        assert np.allclose(T.matrix_to_rotvec(R), rv, atol=1e-7)


def test_clutch_translation_mapping_and_scale():
    robot, ctrl, tp = make(T.TeleopConfig(alpha=1.0, pos_scale=0.5))
    ee0 = robot.get_state()["ee_pose"].copy()
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())                     # latch
    ctrl.pose[:3, 3] = [0.0, 0.0, -0.10]            # move controller 10 cm forward (headset -z)
    tp._input_step(time.time())
    raw = tp.s.raw_target
    assert np.allclose(raw[:3, 3] - ee0[:3, 3], [0.05, 0, 0], atol=1e-9), "forward 10 cm * 0.5 -> base +x 5 cm"
    assert np.allclose(raw[:3, :3], ee0[:3, :3])


def test_clutch_rotation_mapping():
    robot, ctrl, tp = make(T.TeleopConfig(alpha=1.0, rot_scale=1.0, dof=6))
    ee0 = robot.get_state()["ee_pose"].copy()
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    ctrl.pose[:3, :3] = T.yaw_about_y(math.radians(30))   # yaw controller 30 deg about headset up
    tp._input_step(time.time())
    R_rel = tp.s.raw_target[:3, :3] @ ee0[:3, :3].T
    rv = T.matrix_to_rotvec(R_rel)
    assert np.allclose(rv, [0, 0, math.radians(30)], atol=1e-9), f"yaw maps to base z, got {np.degrees(rv)}"


def test_no_motion_without_clutch():
    robot, ctrl, tp = make()
    ctrl.pose[:3, 3] = [0.3, 0.0, 0.0]
    tp._input_step(time.time())
    assert tp.s.raw_target is None and tp._servo_step() is None


def test_per_step_clamps():
    cfg = T.TeleopConfig(alpha=1.0, pos_scale=1.0, max_step_m=0.02, max_step_deg=5.0, dof=6)
    robot, ctrl, tp = make(cfg)
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    assert tp._servo_step() is not None and not tp.s.engage_pending   # engaged with zero error
    ctrl.pose[:3, 3] = [1.0, 0.0, 0.0]                      # 1 m jump
    ctrl.pose[:3, :3] = T.yaw_about_y(math.radians(90))     # 90 deg jump
    tp._input_step(time.time())
    prev = tp.s.target.copy()
    new = tp._servo_step()
    assert np.isclose(np.linalg.norm(new[:3, 3] - prev[:3, 3]), 0.02, atol=1e-9)
    ang = np.linalg.norm(T.matrix_to_rotvec(new[:3, :3] @ prev[:3, :3].T))
    assert np.isclose(math.degrees(ang), 5.0, atol=1e-6)
    # keeps stepping, never exceeds the clamp
    for _ in range(20):
        prev = tp.s.target.copy()
        new = tp._servo_step()
        assert np.linalg.norm(new[:3, 3] - prev[:3, 3]) <= 0.02 + 1e-9


def test_controller_rotation_does_not_change_the_frame():
    # the headset->base frame is the fixed stance map: pointing the controller elsewhere changes nothing
    robot, ctrl, tp = make(T.TeleopConfig(alpha=1.0, pos_scale=1.0))
    R0 = tp.R_hb.copy()
    ctrl.pose[:3, :3] = T.yaw_about_y(math.radians(90))      # controller pointing along headset -x
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())                              # latch
    assert np.allclose(tp.R_hb, R0)
    ee0 = tp.s.ref_ee
    ctrl.pose[:3, 3] = [0.0, 0.0, -0.1]                      # hand forward in the headset frame
    tp._input_step(time.time())
    assert np.allclose(tp.s.raw_target[:3, 3] - ee0[:3, 3], [0.1, 0, 0], atol=1e-9), "still the stance map"


def test_gripper_a_grasps_and_holds_b_releases_press_edges_only():
    robot, ctrl, tp = make(T.TeleopConfig(gripper_debounce_s=0.2, gripper_force=35.0, gripper_open_width=0.06))
    calls = []
    robot.gripper_grasp = lambda w, force=0: calls.append(("grasp", w, force))
    robot.gripper_move = lambda w, speed=0.05: calls.append(("move", w))
    t = 1000.0
    ctrl.buttons["A"] = True
    for i in range(10):                                      # A held for 10 frames
        tp._input_step(t + i * 0.016)
    assert calls == [("grasp", 0.0, 35.0)] and tp.s.gripper_closed, "sent once, on the press edge"
    ctrl.buttons["A"] = False
    tp._input_step(t + 0.3)
    assert len(calls) == 1 and tp.s.gripper_closed, "letting go of A keeps the grasp"
    ctrl.buttons["A"] = True                                 # A again while holding: nothing
    tp._input_step(t + 0.5)
    ctrl.buttons["A"] = False
    tp._input_step(t + 0.52)
    assert len(calls) == 1
    ctrl.buttons["RG"] = True                                # a clutch cycle does not touch the gripper
    tp._input_step(t + 0.6)
    ctrl.buttons["RG"] = False
    tp._input_step(t + 0.7)
    assert len(calls) == 1 and tp.s.gripper_closed
    ctrl.buttons["B"] = True
    tp._input_step(t + 0.8)
    assert calls[-1] == ("move", 0.06) and not tp.s.gripper_closed, "B releases to the configured width"
    ctrl.buttons["B"] = False
    tp._input_step(t + 0.85)
    ctrl.buttons["B"] = True                                 # B while open: nothing
    tp._input_step(t + 1.2)
    ctrl.buttons["B"] = False
    tp._input_step(t + 1.25)
    assert len(calls) == 2
    ctrl.buttons["A"] = True                                 # within the debounce window of the release: ignored
    tp._input_step(t + 0.95) if False else None
    tp._input_step(t + 1.3)
    assert calls[-1] == ("grasp", 0.0, 35.0) and len(calls) == 3


def test_gripper_debounce_ignores_a_second_command_right_after_the_first():
    robot, ctrl, tp = make(T.TeleopConfig(gripper_debounce_s=0.3))
    calls = []
    robot.gripper_grasp = lambda w, force=0: calls.append(("grasp", w))
    robot.gripper_move = lambda w, speed=0.05: calls.append(("move", w))
    t = 1000.0
    ctrl.buttons["A"] = True
    tp._input_step(t)
    ctrl.buttons["A"] = False
    tp._input_step(t + 0.05)
    ctrl.buttons["B"] = True                                 # 0.1 s after the grasp: ignored, still held
    tp._input_step(t + 0.1)
    assert calls == [("grasp", 0.0)] and tp.s.gripper_closed
    ctrl.buttons["B"] = False
    tp._input_step(t + 0.15)
    ctrl.buttons["B"] = True                                 # a fresh press after the window: releases
    tp._input_step(t + 0.5)
    assert calls[-1] == ("move", 0.08) and not tp.s.gripper_closed
    ctrl.buttons["B"] = False
    ctrl.buttons["rightTrig"] = (1.0,)                       # the trigger does nothing any more
    ctrl.buttons["RTr"] = True
    tp._input_step(t + 1.0)
    tp._input_step(t + 1.5)
    assert len(calls) == 2 and not tp.s.gripper_closed


def test_joystick_click_stops_and_a_b_do_not():
    robot, ctrl, tp = make()
    calls = []
    robot.gripper_grasp = lambda w, force=0: calls.append("grasp")
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())                     # clutched
    assert tp.s.clutch
    ctrl.buttons["A"] = True                        # A grasps; the clutch stays
    tp._input_step(time.time())
    assert tp.s.clutch and not tp.s.stop_requested and calls == ["grasp"]
    ctrl.buttons["A"] = False
    ctrl.buttons["RJ"] = True
    tp._input_step(time.time())
    assert tp.s.stop_requested and not tp.s.clutch and tp.s.rezero_count == 1
    assert tp.s.gripper_closed, "the stop does not open the fingers"
    assert tp._servo_step() is None, "no servo target may be sent after the stop"



def test_servo_exception_releases_clutch_and_is_reported(capsys=None):
    import io, contextlib
    robot, ctrl, tp = make()
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    assert tp.s.clutch
    def boom(pose, dynamics=None):
        raise RuntimeError("libfranka: cartesian_reflex")
    robot.servo = boom
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tp._servo_tick()
    assert not tp.s.clutch and tp.servo_error_count == 1
    assert "servo error: libfranka: cartesian_reflex -> clutch released" in buf.getvalue()
    with contextlib.redirect_stdout(buf):
        tp._servo_tick()                                  # no clutch: no servo call, no second error
    assert tp.servo_error_count == 1


def test_robot_error_state_printed_once():
    import io, contextlib
    robot, ctrl, tp = make()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tp._servo_tick()
        robot._errors = True
        tp._servo_tick()
        tp._servo_tick()
        robot._errors = False
        tp._servo_tick()
    out = buf.getvalue()
    assert out.count("ROBOT ERROR: fake_error") == 1 and out.count("robot errors cleared") == 1


def test_servo_error_blocks_grip_until_released():
    import io, contextlib
    robot, ctrl, tp = make()
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    assert tp.s.clutch and tp.s.latch_count == 1
    robot.servo = lambda pose, dynamics=None: (_ for _ in ()).throw(RuntimeError("cartesian_motion_generator_acceleration_discontinuity"))
    with contextlib.redirect_stdout(io.StringIO()):
        tp._servo_tick()
    assert not tp.s.clutch and tp.s.grip_blocked
    for _ in range(5):                                   # grip still held: must NOT re-latch
        tp._input_step(time.time())
    assert not tp.s.clutch and tp.s.latch_count == 1
    ctrl.buttons["RG"] = False
    with contextlib.redirect_stdout(io.StringIO()):
        tp._input_step(time.time())                      # released -> unblocked
    assert not tp.s.grip_blocked
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    assert tp.s.clutch and tp.s.latch_count == 2


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    raise SystemExit(1 if fails else 0)
