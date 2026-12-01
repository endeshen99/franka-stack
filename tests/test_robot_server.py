"""The benchmark robot server's guards, on FakeRobot (no physics) and SimRobot (MuJoCo)."""
from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import HOME_POSE, FakeRobot, matrix_to_quat, quat_to_matrix  # noqa: E402
from scripts.robot_server import Box, GuardedRobot, RobotServer  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fake():
    r = FakeRobot(verbose=False, servo_alpha=1.0).connect()
    return GuardedRobot(r, "fake", hz=200.0, box=Box((0.20, 0.75), (-0.45, 0.45), (0.005, 0.70)))


def test_cartesian_target_is_clamped_to_the_box_and_the_step():
    g = _fake()
    p0, q0 = HOME_POSE[:3, 3].copy(), matrix_to_quat(HOME_POSE[:3, :3])
    r = g.servo_pose(p0 + [0.02, 0.0, 0.0], q0)            # inside the step and the box: unchanged
    assert not r["clamped"] and np.allclose(r["cmd_pos"], p0 + [0.02, 0, 0])
    r = g.servo_pose(p0 + [0.30, 0.0, 0.0], q0)            # 28 cm further: capped at 5 cm from the last command
    assert r["clamped"] and abs(np.linalg.norm(np.array(r["cmd_pos"]) - (p0 + [0.02, 0, 0])) - 0.05) < 1e-9
    r = g.servo_pose([0.5, 0.0, -0.20], q0)                 # below the floor: z clamps to 0.005, then the step cap
    assert r["clamped"] and r["cmd_pos"][2] >= 0.005 - 1e-9
    big = quat_to_matrix(q0)
    from robot import rotvec_to_matrix
    r = g.servo_pose(np.array(r["cmd_pos"]), matrix_to_quat(rotvec_to_matrix([0, 0, 1.0]) @ big))
    assert r["clamped"]                                     # 57 deg of yaw in one call: capped at 15
    assert g.clamp_count == 3
    assert g.state()["cmd_pos"] == r["cmd_pos"]


def test_joint_target_is_clamped_to_limits_and_step():
    g = _fake()
    q0 = np.array(g.state()["q"])
    r = g.servo_joints(q0 + 0.1)
    assert not r["clamped"] and np.allclose(r["cmd_q"], q0 + 0.1)
    r = g.servo_joints(q0 + 1.0)                            # 0.9 rad further: 0.2 per call
    assert r["clamped"] and np.allclose(r["cmd_q"], q0 + 0.3)
    r = g.servo_joints(np.full(7, 9.0))
    assert r["clamped"] and np.all(np.array(r["cmd_q"]) <= g.q_max + 1e-9)


def test_gripper_closes_with_grasp_and_opens_with_move():
    g = _fake()
    g.robot.log.clear()
    assert g.gripper(0.02)["grasp"] is True
    assert any("gripper_grasp" in line for line in g.robot.log)
    g.robot.log.clear()
    assert g.gripper(0.08)["grasp"] is False
    assert any("gripper_move" in line for line in g.robot.log)


def test_home_stops_streaming_and_resets_the_reference():
    g = _fake()
    g.servo_pose(HOME_POSE[:3, 3] + [0.02, 0, 0], matrix_to_quat(HOME_POSE[:3, :3]))
    st = g.home()
    assert st["cmd_pos"] is None and np.allclose(st["ee_pos"], HOME_POSE[:3, 3], atol=1e-6)
    assert any("home(" in line for line in g.robot.log)


def test_frames_are_jpeg_and_sized_from_the_fake_cameras():
    from cameras import Cameras
    g = GuardedRobot(FakeRobot(verbose=False).connect(), "fake", cameras=Cameras(dry_run=True))
    fr = g.frames()
    assert set(fr) == {"shoulder", "wrist"}
    import base64
    import cv2
    dec = {k: cv2.imdecode(np.frombuffer(base64.b64decode(v["jpeg"]), np.uint8), cv2.IMREAD_COLOR) for k, v in fr.items()}
    assert dec["shoulder"].shape == (360, 640, 3) and dec["wrist"].shape == (480, 640, 3)   # 16:9 ZED kept, 4:3 D405
    fr = g.frames(["wrist"], sizes={"wrist": [320, 240]})
    assert cv2.imdecode(np.frombuffer(base64.b64decode(fr["wrist"]["jpeg"]), np.uint8), cv2.IMREAD_COLOR).shape == (240, 320, 3)


def test_json_lines_transport_round_trip():
    g = _fake()
    srv = RobotServer(("127.0.0.1", 0), g)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        s = socket.create_connection(srv.server_address)
        f = s.makefile("rwb")

        def call(op, **kw):
            f.write((json.dumps({"id": 1, "op": op, **kw}) + "\n").encode()); f.flush()
            return json.loads(f.readline())

        assert call("info")["result"]["backend"] == "fake"
        r = call("servo_pose", pos=[0.4, 0.0, 0.3], quat_xyzw=matrix_to_quat(HOME_POSE[:3, :3]).tolist())
        assert r["ok"] and r["result"]["clamped"]
        bad = call("nope")
        assert not bad["ok"] and "unknown op" in bad["error"]
        s.close()
    finally:
        srv.shutdown()


@pytest.mark.skipif(os.environ.get("MUJOCO_GL", "") == "" and not os.environ.get("DISPLAY"), reason="needs MUJOCO_GL=egl")
def test_sim_backend_places_the_cube_and_streams_toward_a_target():
    pytest.importorskip("mujoco")
    from scripts.robot_server import build_parser, make_backend
    g = make_backend(build_parser().parse_args(["--backend", "sim", "--port", "0", "--no-sim-realtime"]))
    try:
        g.home()
        g.place("red_cube", [0.55, 0.10, 0.001]); g.place("target_marker", [0.55, -0.10, 0.0])
        g.settle(0.5)
        b = g.bodies(["red_cube/red_cube", "target_marker/target"])
        assert abs(b["red_cube/red_cube"][2]) < 0.01 and abs(b["target_marker/target"][1] + 0.10) < 1e-6
        st = g.state(); p = np.array(st["ee_pos"]); q = st["ee_quat"]
        goal = p + [0.0, 0.0, -0.10]
        for _ in range(45):                                 # 3 s of sim at 15 Hz, 5 cm steps allowed
            g.servo_pose(goal, q)
        p1 = np.array(g.state()["ee_pos"])
        assert p1[2] < p[2] - 0.08, (p, p1)
        fr = g.frames()
        assert set(fr) == {"shoulder", "wrist"}
    finally:
        g.close()


def test_a_command_waits_out_one_control_period_before_returning():
    g = _fake()
    g.hz = 20.0
    q0 = matrix_to_quat(HOME_POSE[:3, :3])
    t0 = time.perf_counter()
    for _ in range(4):
        g.servo_pose(HOME_POSE[:3, 3] + [0.01, 0, 0], q0)
    assert time.perf_counter() - t0 >= 4 * 0.05 - 0.005


@pytest.mark.skipif(os.environ.get("MUJOCO_GL", "") == "" and not os.environ.get("DISPLAY"), reason="needs MUJOCO_GL=egl")
def test_realtime_sim_converges_while_nobody_commands():
    pytest.importorskip("mujoco")
    from scripts.robot_server import build_parser, make_backend
    g = make_backend(build_parser().parse_args(["--backend", "sim", "--port", "0"]))
    try:
        assert g.realtime and g.info()["realtime"]
        g.home()
        st = g.state(); p = np.array(st["ee_pos"]); q = st["ee_quat"]
        goal = p + [0.0, 0.0, -0.10]
        g.servo_pose(goal, q)                      # one command, 5 cm step cap -> half way at most
        time.sleep(1.0)                            # the physics thread keeps tracking the reference
        p1 = np.array(g.state()["ee_pos"])
        assert np.linalg.norm(p1 - (p + [0, 0, -0.05])) < 0.01, (p, p1)
        lag = g.state()["rt_lag_s"]
        assert lag is not None and lag < 0.5, lag
        g.settle(0.2)
    finally:
        g.close()
