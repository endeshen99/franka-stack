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
    r = g.servo_joints(q0 + 1.0)                            # 0.9 rad further: the 0.1 rad continuity clamp binds
    assert r["clamped"] and np.allclose(r["cmd_q"], q0 + 0.2)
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
        g.place("red_cube", [0.55, 0.10, None]); g.place("target_marker", [0.55, -0.10, None])   # z None: on the table
        g.settle(0.5)
        b = g.bodies(["red_cube/red_cube", "target_marker/target"])
        assert abs(b["red_cube/red_cube"][2] - g.plane.top_z(0.55, 0.10)) < 0.004 and abs(b["target_marker/target"][1] + 0.10) < 1e-6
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


# --------------------------------------------------------------------------------------
# the measured table plane (2026-11-30 station session)
# --------------------------------------------------------------------------------------
def test_table_plane_from_the_station_points_sets_the_floor():
    from scripts.robot_server import FLOOR_MARGIN_M, TablePlane
    pl = TablePlane.from_station_points()
    assert abs(pl.a - 0.0281) < 0.002 and abs(pl.b) < 0.005 and abs(pl.c - 0.0070) < 0.003, pl.as_dict()
    assert 1.4 < pl.as_dict()["tilt_deg_about_y"] < 1.8
    box = Box((0.20, 0.90), (-0.65, 0.65), (0.005, 0.70), plane=pl)
    x, y = 0.4717, -0.084                                   # the cube mark: touch reading 0.0204
    assert abs(box.floor(x, y) - (pl.touch_z(x, y) + FLOOR_MARGIN_M)) < 1e-9
    assert abs(box.floor(x, y) - 0.0324) < 0.003
    assert box.floor(0.87, 0.0) > box.floor(0.25, 0.0) + 0.015    # the floor rises with x like the table
    assert box.clamp(np.array([x, y, 0.0]))[2] == pytest.approx(box.floor(x, y))
    assert box.clamp(np.array([x, y, 0.30]))[2] == pytest.approx(0.30)
    flat = Box((0.20, 0.75), (-0.45, 0.45), (0.012, 0.70))
    assert flat.floor(0.8, 0.0) == 0.012 and flat.as_dict()["plane"] is None
    assert Box((0.2, 0.9), (-0.6, 0.6), (0.20, 0.70), plane=pl).floor(x, y) == 0.20   # never below the box's z_min


def test_sim_table_matches_the_measured_plane():
    mujoco = pytest.importorskip("mujoco")
    from scripts.robot_server import PAD_BELOW_EE_M, STATION_POINTS
    m = mujoco.MjModel.from_xml_path(os.path.join(REPO, "sim", "scenes", "table_bench.xml"))
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    pts = json.load(open(STATION_POINTS))["points"]
    gid = np.zeros(1, dtype=np.int32)
    checked = 0
    for name, rows in pts.items():
        for x, y, z in rows:
            if z > 0.2 or name.startswith("edge_"):         # home-pose reading; edge rays graze the box
                continue
            dist = mujoco.mj_ray(m, d, np.array([x, y, 0.5]), np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
            assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(gid[0])) == "table_top", name
            sim_touch = 0.5 - dist + PAD_BELOW_EE_M
            assert abs(sim_touch - z) < 0.004, (name, x, y, z, sim_touch)
            checked += 1
    assert checked >= 5


def test_sim_place_on_the_table_uses_the_plane_and_the_floor_follows_it():
    pytest.importorskip("mujoco")
    from scripts.robot_server import build_parser, make_backend
    g = make_backend(build_parser().parse_args(["--backend", "sim", "--port", "0", "--no-sim-realtime"]))
    try:
        assert g.plane is not None and g.info()["box"]["plane"]["source"].endswith("station_points.json")
        x, y = 0.4717, -0.084
        g.place("red_cube", [x, y, None]); g.place("target_marker", [0.4188, 0.1914, None])
        g.settle(0.5)
        b = g.bodies(["red_cube/red_cube", "target_marker/target"])
        assert abs(b["red_cube/red_cube"][2] - g.plane.top_z(x, y)) < 0.004, b     # resting on the tilted table
        assert abs(b["target_marker/target"][2] - g.plane.top_z(0.4188, 0.1914)) < 1e-6
        q = g.state()["ee_quat"]
        for _ in range(40):
            r = g.servo_pose([x, y, 0.0], q)
        assert r["clamped"] and abs(r["cmd_pos"][2] - g.box.floor(x, y)) < 1e-9
    finally:
        g.close()


# --------------------------------------------------------------------------------------
# pointing: locate(pixel of the last served frame) -> base-frame point
# --------------------------------------------------------------------------------------
def test_locate_in_sim_hits_the_cube_top_from_both_cameras():
    pytest.importorskip("mujoco")
    from real2sim import extrinsics as ext
    from scripts.robot_server import build_parser, make_backend
    g = make_backend(build_parser().parse_args(["--backend", "sim", "--port", "0", "--no-sim-realtime"]))
    try:
        x, y = 0.4717, -0.084
        g.place("red_cube", [x, y, None]); g.place("target_marker", [0.4188, 0.1914, None]); g.settle(0.5)
        sizes = {"shoulder": (640, 360), "wrist": (640, 480)}
        with pytest.raises(ValueError, match="take a picture"):
            g.locate("shoulder", 10, 10, 640, 360)
        g.frames(list(sizes), sizes={k: list(v) for k, v in sizes.items()}, with_depth=True)
        t0 = time.perf_counter()
        g.frames(list(sizes), sizes={k: list(v) for k, v in sizes.items()}, with_depth=True)
        assert time.perf_counter() - t0 < 0.5                      # the snapshot must not make frames slow
        top = np.array(g.bodies(["red_cube/red_cube"])["red_cube/red_cube"]) + [0, 0, 0.038]
        for cam, (w, h) in sizes.items():
            d = g.robot.get_rgbd(cam, data=g._frame_cache[cam]["snap"])
            uv = ext.project(d["K"], d["T_cam_base"], top)
            nw, nh = g.robot.camera_resolution(cam)
            u, v = (uv[0] + 0.5) * w / nw - 0.5, (uv[1] + 0.5) * h / nh - 0.5     # the pixel the policy would name
            r = g.locate(cam, round(u), round(v), w, h)
            assert r["method"] == "depth" and np.linalg.norm(np.array(r["point"]) - top) < 0.01, (cam, r, top)
            assert abs(r["above_table_m"] - 0.038) < 0.006, (cam, r)
        r = g.locate("shoulder", 200, 300, 640, 360)               # bare table
        assert abs(r["above_table_m"]) < 0.003 and r["method"] == "depth"
        with pytest.raises(ValueError, match="outside"):
            g.locate("shoulder", 640, 10, 640, 360)
        r = g.locate("shoulder", 320, 0, 640, 360)                  # top row: the room floor beyond the table
        assert r["above_table_m"] < -0.3 and r["camera_distance_m"] > 1.5
    finally:
        g.close()


def test_locate_on_the_fake_backend_uses_the_calibrated_cameras_and_the_table_plane():
    from real2sim import extrinsics as ext
    from scripts.robot_server import build_parser, make_backend
    g = make_backend(build_parser().parse_args(["--backend", "fake", "--port", "0"]))
    try:
        assert g.calibration["T_base_cam"] is not None and g.calibration["T_ee_cam"] is not None
        g.frames(["shoulder", "wrist"], sizes={"shoulder": [640, 360], "wrist": [640, 480]})
        # shoulder: the ZED looks across the table from the left edge; the image centre meets the table top
        r = g.locate("shoulder", 320, 180, 640, 360)
        p = np.array(r["point"])
        assert r["method"] == "table_plane" and abs(r["above_table_m"]) < 1e-6
        assert 0.1 < p[0] < 0.9 and -0.62 < p[1] < 0.59, p
        assert abs(p[2] - g.plane.top_z(p[0], p[1])) < 1e-6
        # the same pixel projected back lands where it was asked
        K = ext.shoulder_K((1280, 720))
        uv = ext.project(K, g.calibration["T_base_cam"], p)
        assert abs(uv[0] - (320.5 * 2 - 0.5)) < 1e-3 and abs(uv[1] - (180.5 * 2 - 0.5)) < 1e-3
        # wrist: the fake arm's EE pose at home looks down; the point is on the plane under the hand
        r = g.locate("wrist", 320, 240, 640, 480)
        p = np.array(r["point"]); ee = g._measured_pose()[:3, 3]
        assert r["method"] == "table_plane" and abs(r["above_table_m"]) < 1e-6
        assert np.linalg.norm(p[:2] - ee[:2]) < 0.25, (p, ee)
        assert r["camera_distance_m"] > 0.1
    finally:
        g.close()


def test_extrinsics_round_trip_and_plane_intersection():
    from real2sim import extrinsics as ext
    T = np.eye(4); T[:3, 3] = [0.3, 0.6, 0.7]
    T[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)    # looking straight down
    K = ext.shoulder_K((1280, 720))
    p = np.array([0.45, 0.5, 0.02])
    uv = ext.project(K, T, p)
    o, d = ext.pixel_ray(K, T, *uv)
    assert np.allclose(ext.ray_plane_point(o, d, 0.02), p, atol=1e-9)
    assert np.allclose(ext.unproject(K, T, uv[0], uv[1], 0.68), p, atol=1e-9)
    with pytest.raises(ValueError):
        ext.ray_plane_point(o, -d, 0.02)
    assert np.allclose(ext.scale_K(K, (1280, 720), (640, 360))[0, 0], K[0, 0] / 2)


def test_zed_raw_model_undistorts_pixels_consistently():
    """The UVC fallback: the raw-left model from the ZED factory file (if present on this box) and the
    undistortion round trip; a rectified-model ray and a raw-model ray agree near the image centre."""
    import real2sim.extrinsics as ext
    K = np.array([[533.59, 0.0, 629.53], [0.0, 533.735, 353.6185], [0.0, 0.0, 1.0]])
    dist = np.array([-0.0732301, 0.0534948, 0.000496262, -0.000130644, -0.0214078])
    for (x, y) in ((0.0, 0.0), (0.3, -0.2), (-0.55, 0.4)):
        u, v = ext.distort_point(K, dist, x, y)
        xx, yy = ext.undistort_pixel(K, dist, u, v)
        assert abs(xx - x) < 1e-6 and abs(yy - y) < 1e-6
    T = np.eye(4)
    o1, d1 = ext.pixel_ray(K, T, K[0, 2], K[1, 2], dist=dist)       # the principal point is undistorted
    assert np.allclose(d1, [0, 0, 1], atol=1e-9)
    raw = ext.zed_raw_left_model()
    if raw is None:
        pytest.skip("no ZED factory calibration file on this machine")
    Kr, dr = raw
    assert abs(Kr[0, 0] - 533.59) < 5 and abs(Kr[0, 2] - 629.5) < 5 and dr[0] < 0     # barrel distortion
    # the rectified model (SDK) and the raw model differ by the principal point: ~7 x 12 px at HD720
    assert 3 < ext.ZED_HD720_K[0, 2] - Kr[0, 2] < 15 and 5 < ext.ZED_HD720_K[1, 2] - Kr[1, 2] < 20


def test_recover_op_and_home_tolerates_a_reflex_at_the_end_of_the_move(monkeypatch):
    """2026-12-01: libfranka raised an acceleration-discontinuity reflex as the homing move finished, with the arm
    already at HOME_Q; home() must recover and continue instead of aborting the run."""
    g = _fake()
    assert g.recover()["recovered"] in (True, False) and "has_errors" in g.recover()
    calls = {"home": 0, "recover": 0}
    real_home = g.robot.home

    def flaky_home(blocking=True, dynamics=1.0):
        calls["home"] += 1
        real_home(blocking=blocking, dynamics=dynamics)          # the arm does arrive ...
        raise RuntimeError("ControlException: Motion finished commanded, but the robot is still moving!")

    def recover():
        calls["recover"] += 1
        return True

    monkeypatch.setattr(g.robot, "home", flaky_home)
    monkeypatch.setattr(g.robot, "recover", recover)
    st = g.home()                                                 # ... so this must not raise
    assert calls == {"home": 1, "recover": 1} and np.allclose(st["q"], HOME_POSE_Q if "HOME_POSE_Q" in globals() else g.robot.get_state()["q"])
    assert g._at_home()

    def bad_home(blocking=True, dynamics=1.0):
        raise RuntimeError("ControlException: something else entirely")
    monkeypatch.setattr(g.robot, "home", bad_home)
    monkeypatch.setattr(g, "_at_home", lambda: False)             # the arm did NOT arrive: the failure propagates
    with pytest.raises(RuntimeError):
        g.home()


def test_home_retries_once_when_a_stopped_streamed_motion_reports_preempted(monkeypatch):
    """2026-12-01: after a VLA trial (streamed JointMotions with return_when_finished=False), the next run's homing
    move raised 'libfranka: Move command preempted!' (franky rethrows the stopped motion's exception on the next
    move). The arm was not at home, so the old path re-raised; home() now retries the move once, and
    FrankaArm.stop() consumes the exception through join_motion()."""
    import types
    from robot import FrankaArm
    g = _fake()
    calls = {"home": 0}
    real_home = g.robot.home

    def preempted_once(blocking=True, dynamics=1.0):
        calls["home"] += 1
        if calls["home"] == 1:
            raise RuntimeError("ControlException: libfranka: Move command preempted!")
        real_home(blocking=blocking, dynamics=dynamics)

    monkeypatch.setattr(g.robot, "home", preempted_once)
    st = g.home()
    assert calls["home"] == 2 and np.allclose(st["q"], g.robot.get_state()["q"])
    # the driver side: stop() joins the stopped motion and swallows only the preemption message
    joined = []
    robot = types.SimpleNamespace(stop=lambda: None, join_motion=lambda: (joined.append(1), (_ for _ in ()).throw(RuntimeError("Move command preempted!")))[1])
    arm = FrankaArm.__new__(FrankaArm)
    arm._robot, arm._tracking, arm._joint_tracking, arm._gripper, arm._dyn_restore = robot, None, None, None, None
    arm.stop()
    assert joined == [1]
    robot.join_motion = lambda: (_ for _ in ()).throw(RuntimeError("Motion aborted by reflex!"))
    with pytest.raises(RuntimeError):
        arm.stop()




def _stub_arm():
    """FrankaArm over a stub franky: records moves and references, no robot."""
    import types
    from robot import FrankaArm, HOME_Q
    log = []

    class _Tracker:
        def __init__(self, **kw):
            self.kw, self.refs = kw, []
        def set_reference(self, ref):
            self.refs.append(np.asarray(ref.q, float))

    class _Ref:
        def __init__(self, q=None, dq=None, tau_ff=None):
            self.q = q

    class _Motion:
        def __init__(self, target, ref, relative_dynamics_factor, return_when_finished=True):
            self.target = np.asarray(target, float)

    fk = types.SimpleNamespace(JointImpedanceTrackingMotion=_Tracker, JointReference=_Ref, JointMotion=_Motion,
                               TorqueStopMotion=lambda: "TORQUE_STOP", ReferenceType=types.SimpleNamespace(Absolute="abs"))
    robot = types.SimpleNamespace(state=types.SimpleNamespace(q=HOME_Q.copy()), is_in_control=True,
                                  stop=lambda: log.append("STOP"), join_motion=lambda: log.append("JOIN"),
                                  move=lambda m, asynchronous=False: log.append((m, asynchronous)))
    arm = FrankaArm.__new__(FrankaArm)
    arm._franky, arm._robot, arm._tracking, arm._joint_tracking, arm._robot_dynamics = fk, robot, None, None, 0.1
    arm._gripper, arm._dyn_restore = None, None
    from robot import JOINT_SERVO_STIFFNESS
    arm.joint_servo_stiffness = JOINT_SERVO_STIFFNESS.copy()
    return arm, robot, log


def test_joint_servo_runs_a_joint_impedance_tracker_with_continuity_clamped_references():
    """2026-12-01: streamed JointMotions tripped joint_motion_generator_acceleration_discontinuity on the arm at
    effective dynamics 0.1 (pi05, step 51) and 0.05 (GR00T, step 96). servo_joints() now drives franky's
    JointImpedanceTrackingMotion (torque control, no motion-generator checks): one motion started on the first
    call, seeded at the measured joints, then set_reference per call, targets within 0.1 rad of the measured joints."""
    from robot import JOINT_SERVO_MAX_STEP_RAD, JOINT_SERVO_STIFFNESS, HOME_Q
    arm, robot, log = _stub_arm()
    far = HOME_Q + np.array([0.5, -0.4, 0.0, 0.3, 0.0, 0.0, -0.05])
    q1 = arm.servo_joints(far)
    moves = [e for e in log if isinstance(e, tuple)]
    assert len(moves) == 1 and moves[0][1] is True                      # one asynchronous move: the tracker
    tracker = moves[0][0]
    assert np.allclose(tracker.kw["stiffness"], JOINT_SERVO_STIFFNESS) and "lower_joint_limits" in tracker.kw
    assert np.allclose(tracker.refs[0], HOME_Q)                          # seeded at the measured joints
    assert np.allclose(np.abs(q1 - HOME_Q), np.minimum(np.abs(far - HOME_Q), JOINT_SERVO_MAX_STEP_RAD))
    assert np.allclose(tracker.refs[1], q1)
    arm.servo_joints(far)                                                # second call: reference only, no new motion
    assert len([e for e in log if isinstance(e, tuple)]) == 1 and len(tracker.refs) == 3
    # stop()/move_joints() ramp the tracker down with TorqueStopMotion + join, never Robot.stop()
    arm.stop()
    assert arm._joint_tracking is None and ("TORQUE_STOP", True) in log and log[-1] == "JOIN" and "STOP" not in log
    arm.servo_joints(far); log.clear()
    arm.move_joints(HOME_Q, blocking=False)
    kinds = [e[0] if isinstance(e, tuple) else e for e in log]
    assert kinds[0] == "TORQUE_STOP" and kinds[1] == "JOIN" and hasattr(kinds[2], "target")
    # a dead controller (reflex) surfaces the stored exception on the next call and is forgotten
    arm.servo_joints(far); robot.is_in_control = False
    robot.join_motion = lambda: (_ for _ in ()).throw(RuntimeError("Motion aborted by reflex!"))
    with pytest.raises(RuntimeError):
        arm.servo_joints(far)
    assert arm._joint_tracking is None
    # the guarded server uses that path for real/fake robots
    g = _fake()
    q0 = np.asarray(g.state()["q"], float)
    out = g.servo_joints((q0 + np.array([0.3, 0, 0, 0, 0, 0, 0])).tolist())
    assert out["clamped"] and abs(out["cmd_q"][0] - q0[0] - min(g.max_joint_step_rad, JOINT_SERVO_MAX_STEP_RAD)) < 1e-9


def test_zed_device_selection_by_model_and_wrist_camera_choice():
    """The ZED 2i stays the exterior camera and a ZED Mini (DROID's wrist camera) becomes the wrist, picked by model
    from the SDK's device list; serial overrides win; one camera is never both."""
    from cameras import Cameras, pick_zed_serials
    devs = [(38898172, "ZED2i"), (12345678, "ZED_M")]
    assert pick_zed_serials(devs) == (38898172, 12345678)
    assert pick_zed_serials(list(reversed(devs))) == (38898172, 12345678)
    assert pick_zed_serials([(38898172, "ZED2i")]) == (38898172, None)
    assert pick_zed_serials(devs, wrist_serial=38898172) == (38898172, None)
    assert pick_zed_serials([], exterior_serial=1, wrist_serial=2) == (1, 2)
    c = Cameras(dry_run=True, wrist="zedmini"); assert set(c.names) == {"zed_left", "zed_mini"}
    c = Cameras(dry_run=True, wrist="both"); assert set(c.names) == {"zed_left", "zed_mini", "realsense"}
    c = Cameras(dry_run=True); assert set(c.names) == {"zed_left", "realsense"}
    with pytest.raises(ValueError):
        Cameras(dry_run=True, wrist="webcam")
    # the server maps 'wrist' onto zed_mini and serves it 16:9 when asked for the Mini
    g = GuardedRobot(FakeRobot(verbose=False).connect(), "fake", cameras=Cameras(dry_run=True, wrist="zedmini"),
                     real_camera_map={"shoulder": "zed_left", "wrist": "zed_mini"},
                     image_sizes={"shoulder": (640, 360), "wrist": (640, 360)})
    fr = g.frames(["shoulder", "wrist"])
    assert set(fr) == {"shoulder", "wrist"} and (fr["wrist"]["width"], fr["wrist"]["height"]) == (640, 360)


def test_home_moves_again_when_an_end_of_move_reflex_leaves_the_arm_short_of_home(monkeypatch):
    """2026-12-01 evening: after a torque-tracker trial the homing move ended with 'Motion finished commanded, but
    the robot is still moving!' and the arm 0.05 rad from HOME_Q (outside HOME_TOL_RAD); home() recovers and
    issues the move once more instead of raising."""
    from robot import HOME_Q
    g = _fake()
    calls = {"home": 0, "recover": 0}
    real_home = g.robot.home

    def short_then_ok(blocking=True, dynamics=1.0):
        calls["home"] += 1
        if calls["home"] == 1:
            g.robot._q = HOME_Q + 0.05                      # ended short of home ...
            raise RuntimeError("ControlException: Motion finished commanded, but the robot is still moving! "
                               "[\"joint_motion_generator_acceleration_discontinuity\"]")
        real_home(blocking=blocking, dynamics=dynamics)   # ... the second move arrives

    def recover():
        calls["recover"] += 1
        return True

    monkeypatch.setattr(g.robot, "home", short_then_ok)
    monkeypatch.setattr(g.robot, "recover", recover)
    st = g.home()
    assert calls == {"home": 2, "recover": 1} and np.allclose(st["q"], HOME_Q, atol=1e-6)


def test_gripper_wait_returns_the_post_motion_width_and_state_carries_the_gripper_status():
    """2026-12-04 on the arm: move_to returned before the Hand had moved, the policy read the pre-command width,
    concluded the fingers had not responded and reopened. wait=True blocks until the command finished and reports
    the width read afterwards; grasp is explicit (libfranka closes fully whatever width a grasp is given)."""
    g = _fake()
    r = g.gripper(0.04, grasp=False, wait=True)
    assert r["grasp"] is False and r["done"] is True and r["error"] is None
    assert abs(r["gripper_width"] - 0.04) < 0.003                 # the fingers are there when the call returns
    assert abs(g.state()["gripper_width"] - 0.04) < 0.003
    r = g.gripper(0.0, grasp=True, wait=True)
    assert r["grasp"] is True and r["done"] is True and r["gripper_width"] < 0.003
    st = g.state()
    assert set(st) >= {"gripper_busy", "gripper_width_age_s", "gripper_result", "gripper_error"}
    assert st["gripper_busy"] is False and st["gripper_error"] is None
    # the non-blocking form is unchanged
    assert set(g.gripper(0.08)) == {"width", "grasp"}
