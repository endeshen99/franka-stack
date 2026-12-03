"""real2sim/calibrate.py offline: hand-eye solvers, conventions, detection, the fake rig end to end, the JSON
format, --apply-to-sim and the board PDF. No hardware, no GL (the MuJoCo renderer has its own gated module)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "real2sim"))
import calibrate as C  # noqa: E402


def _rand_T(rng, rot=1.0, trans=0.2):
    return C.make_T(C.rotvec_to_matrix(rng.normal(size=3) * rot), rng.normal(size=3) * trans)


# ---------------------------------------------------------------------------------------------
# geometry and conventions
# ---------------------------------------------------------------------------------------------
def test_euler_xyz_is_droid_scipy_extrinsic_and_roundtrips():
    rng = np.random.default_rng(0)
    for _ in range(300):
        R = C.rotvec_to_matrix(rng.normal(size=3) * 2.0)
        rx, ry, rz = C.matrix_to_euler_xyz(R)
        assert np.allclose(C.euler_xyz_to_matrix(rx, ry, rz), R, atol=1e-9)
    # extrinsic x then y then z == Rz Ry Rx (scipy from_euler("xyz"))
    rx, ry, rz = 0.3, -0.7, 1.9
    Rx = C.rotvec_to_matrix([rx, 0, 0]); Ry = C.rotvec_to_matrix([0, ry, 0]); Rz = C.rotvec_to_matrix([0, 0, rz])
    assert np.allclose(C.euler_xyz_to_matrix(rx, ry, rz), Rz @ Ry @ Rx)
    T = _rand_T(np.random.default_rng(1))
    assert np.allclose(C.pose6_to_T(C.T_to_pose6(T)), T, atol=1e-9)
    assert np.allclose(C.inv_T(T) @ T, np.eye(4), atol=1e-12)
    q = C.quat_wxyz_from_matrix(T[:3, :3])
    assert np.allclose(C.matrix_from_quat_wxyz(q), T[:3, :3], atol=1e-9)


def test_board_pose_from_three_corners_and_corner_roundtrip():
    rng = np.random.default_rng(2)
    T = _rand_T(rng)
    b = C.Board.scaled(100.0)
    pts = b.corners_base(T)
    assert np.allclose(C.board_pose_from_corners(*pts), T, atol=1e-9)
    assert np.isclose(np.linalg.norm(pts[1] - pts[0]), 0.20) and np.isclose(np.linalg.norm(pts[2] - pts[0]), 0.15)
    b2 = C.Board.scaled(101.0)                      # the printer scaled the page by 1 %
    assert np.isclose(b2.square_m, 0.0505) and np.isclose(b2.marker_m, 0.03838) and b2.size_m[0] == pytest.approx(0.202)


# ---------------------------------------------------------------------------------------------
# hand-eye solvers
# ---------------------------------------------------------------------------------------------
def _eye_in_hand_data(rng, n=15, noise_mm=0.0, noise_deg=0.0):
    X = C.make_T(C.rotvec_to_matrix(rng.normal(size=3) * 0.4), [0.06, 0.01, -0.15])
    T_bb = C.make_T(C.rotvec_to_matrix([3.0, 0.1, 0.2]), [0.4, 0.1, 0.0])
    poses = C.scripted_poses([0.45, 0.05, 0.0], n)
    T_cb = []
    for T in poses:
        Tc = C.inv_T(T @ X) @ T_bb
        if noise_mm or noise_deg:
            Tc = Tc @ C.make_T(C.rotvec_to_matrix(rng.normal(size=3) * math.radians(noise_deg)), rng.normal(size=3) * noise_mm / 1000)
        T_cb.append(Tc)
    return X, poses, T_cb, T_bb


@pytest.mark.parametrize("method", C.HANDEYE_METHODS)
def test_handeye_solvers_recover_eye_in_hand_exactly(method):
    rng = np.random.default_rng(10)
    X, poses, T_cb, _ = _eye_in_hand_data(rng)
    As, Bs = C.motion_pairs(poses, T_cb, eye_in_hand=True)
    S = C.SOLVERS[method](As, Bs)
    assert np.linalg.norm(S[:3, 3] - X[:3, 3]) < 1e-7 and C.rot_angle_deg(S[:3, :3] @ X[:3, :3].T) < 1e-6


@pytest.mark.parametrize("method", C.HANDEYE_METHODS)
def test_handeye_solvers_recover_eye_to_hand_exactly(method):
    rng = np.random.default_rng(11)
    poses = C.scripted_poses([0.45, 0.0, 0.0], 15)
    T_base_cam = C.make_T(C.rotvec_to_matrix([2.0, 0.3, -0.4]), [1.0, 0.3, 0.6])
    Xm = C.make_T(C.rotvec_to_matrix(rng.normal(size=3)), [0.03, -0.03, -0.09])
    T_cm = [C.inv_T(T_base_cam) @ T @ Xm for T in poses]
    As, Bs = C.motion_pairs(poses, T_cm, eye_in_hand=False)
    S = C.SOLVERS[method](As, Bs)
    assert np.linalg.norm(S[:3, 3] - Xm[:3, 3]) < 1e-7 and C.rot_angle_deg(S[:3, :3] @ Xm[:3, :3].T) < 1e-6
    T_bc = C.mean_transform([a @ S @ C.inv_T(c) for a, c in zip(poses, T_cm)])
    assert np.allclose(T_bc, T_base_cam, atol=1e-7)


def test_handeye_with_noise_agrees_across_methods_and_consistency_reflects_it():
    rng = np.random.default_rng(12)
    X, poses, T_cb, T_bb = _eye_in_hand_data(rng, n=20, noise_mm=1.0, noise_deg=0.1)
    As, Bs = C.motion_pairs(poses, T_cb, eye_in_hand=True)
    sols = C.solve_handeye(As, Bs)
    agr = C.solver_agreement(sols)
    assert agr["max_mm"] < 3.0 and agr["max_deg"] < 0.3
    for S in sols.values():
        assert np.linalg.norm(S[:3, 3] - X[:3, 3]) < 0.004 and C.rot_angle_deg(S[:3, :3] @ X[:3, :3].T) < 0.3
    spread = C.transform_spread([a @ sols["daniilidis"] @ b for a, b in zip(poses, T_cb)])
    assert 0.3 < spread["rms_mm"] < 4.0 and spread["rms_deg"] < 0.5 and spread["n"] == 20
    with pytest.raises(ValueError):
        C.solve_handeye(As[:2], Bs[:2])


def test_scripted_poses_cover_the_requested_envelope():
    poses = C.scripted_poses([0.45, 0.0, 0.0], 20, (0.25, 0.45), 25.0)
    assert len(poses) == 20
    heights = [T[2, 3] for T in poses]
    assert 0.2 < min(heights) and max(heights) <= 0.46
    tilts = [math.degrees(math.acos(min(1.0, -T[2, 2]))) for T in poses]          # approach axis vs straight down
    # tilts run from the floor (40 % of --tilt-deg: near fronto-parallel views have an ambiguous tilt) to the full value
    assert max(tilts) > 20 and max(tilts) <= 25.5 and C.TILT_FLOOR * 25.0 - 0.5 <= min(tilts) < 15
    # a zero floor still reaches (almost) straight down
    flat = C.scripted_poses([0.45, 0.0, 0.0], 20, (0.25, 0.45), 25.0, tilt_floor=0.0)
    assert min(math.degrees(math.acos(min(1.0, -T[2, 2]))) for T in flat) < 10
    for T in poses:
        assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)


# ---------------------------------------------------------------------------------------------
# detection on rendered images
# ---------------------------------------------------------------------------------------------
def test_board_detection_recovers_pose_and_rejects_partial_views():
    rig = C.FakeRig(C.Board.scaled(100.0), noise_px=0.0)
    T_cam_board = C.make_T(C.rotvec_to_matrix([0.2, -0.15, 0.1]), [-0.08, -0.05, 0.35])
    canvas = np.full((rig.wrist_size[1], rig.wrist_size[0]), 110, np.uint8)
    img = C.render_plane(canvas, rig.board_img, rig.board.size_m, T_cam_board, rig.K_wrist)
    d = C.detect_board(img, rig.board, rig.K_wrist, None)
    assert d.ok and d.n_corners == 6 and d.rms_px < 0.5
    assert np.linalg.norm(d.T_cam_obj[:3, 3] - T_cam_board[:3, 3]) < 0.002
    assert C.rot_angle_deg(d.T_cam_obj[:3, :3] @ T_cam_board[:3, :3].T) < 0.3
    # a board seen from behind is not drawn -> not detected
    T_back = C.make_T(C.rotvec_to_matrix([math.pi, 0, 0]) @ T_cam_board[:3, :3], T_cam_board[:3, 3])
    assert not C.detect_board(C.render_plane(canvas, rig.board_img, rig.board.size_m, T_back, rig.K_wrist), rig.board, rig.K_wrist, None).ok
    # only part of the board in view: fewer than 4 corners -> rejected with the count in the reason
    T_edge = C.make_T(np.eye(3), [0.22, -0.05, 0.30])          # most of the board beyond the right image edge
    d2 = C.detect_board(C.render_plane(canvas, rig.board_img, rig.board.size_m, T_edge, rig.K_wrist), rig.board, rig.K_wrist, None)
    assert not d2.ok and d2.n_corners < 4 and ("corners" in d2.reason or "not detected" in d2.reason)
    assert not C.detect_board(canvas, rig.board, rig.K_wrist, None).ok


def test_marker_detection_recovers_pose():
    rig = C.FakeRig(C.Board.scaled(100.0), noise_px=0.0, marker_m=0.06)
    T_cam_m = C.make_T(C.rotvec_to_matrix([math.pi - 0.2, 0.1, 0.05]), [0.05, -0.02, 0.9])
    canvas = np.full((rig.shoulder_size[1], rig.shoulder_size[0]), 100, np.uint8)
    img = C.render_plane(canvas, rig.marker_img, (0.06, 0.06), T_cam_m, rig.K_shoulder,
                         origin_px=(200.0, 200.0), y_down=False)
    d = C.detect_marker(img, rig.board, rig.marker_id, 0.06, rig.K_shoulder, None)
    # a single 60 mm marker at 0.9 m: the centre is good to a few mm, the tilt only to a few degrees
    assert d.ok and np.linalg.norm(d.T_cam_obj[:3, 3] - T_cam_m[:3, 3]) < 0.006
    assert C.rot_angle_deg(d.T_cam_obj[:3, :3] @ T_cam_m[:3, :3].T) < 4.0
    assert not C.detect_marker(img, rig.board, rig.marker_id + 1, 0.06, rig.K_shoulder, None).ok


# ---------------------------------------------------------------------------------------------
# fake rig end to end through main()
# ---------------------------------------------------------------------------------------------
def _run(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = C.main(args)
    return rc, buf.getvalue()


def test_fake_wrist_calibration_recovers_the_rig_and_writes_droid_json(tmp_path):
    out = str(tmp_path / "calibration.json")
    rc, log = _run(["--wrist", "--fake", "--n-poses", "14", "--out", out])
    assert rc == 0, log
    assert "poses used 14, rejected 0" in log and "solver agreement" in log and "wrote" in log
    data = json.load(open(out))
    key = f"{C.D405_SERIAL}_left"
    assert key in data and len(data[key]["pose"]) == 6 and data[key]["timestamp"] > 1.7e9
    m = data["matrices"][key]
    assert m["frame"] == "cam->gripper" and m["method"] == "daniilidis" and set(m["solutions"]) == set(C.HANDEYE_METHODS)
    T = np.asarray(m["T"])
    rig = C.FakeRig(C.Board.scaled(100.0))
    assert np.linalg.norm(T[:3, 3] - rig.T_ee_cam[:3, 3]) < 0.005 and C.rot_angle_deg(T[:3, :3] @ rig.T_ee_cam[:3, :3].T) < 0.5
    assert np.allclose(C.pose6_to_T(data[key]["pose"]), T, atol=1e-6), "DROID pose6 and the 4x4 agree"
    assert m["residual"]["rms_mm"] < 5 and m["residual"]["rms_deg"] < 1 and m["intrinsics"]["source"] == "fake rig"
    assert data["board"]["square_m"] == pytest.approx(0.05) and data["history"] == []
    # second run: the previous entry moves to history, the file keeps growing
    rc, _ = _run(["--wrist", "--fake", "--n-poses", "10", "--out", out, "--fake-seed", "3"])
    data2 = json.load(open(out))
    assert rc == 0 and len(data2["history"]) == 1 and data2["history"][0]["key"] == key
    assert data2["history"][0]["pose"] == data[key]["pose"]


def test_fake_shoulder_marker_solves_offset_and_from_board_and_keeps_other_entries(tmp_path):
    out = str(tmp_path / "calibration.json")
    rc, log = _run(["--wrist", "--fake", "--n-poses", "10", "--out", out])
    assert rc == 0
    rc, log = _run(["--shoulder", "--fake", "--n-poses", "16", "--gripper-marker-mm", "60", "--out", out])
    assert rc == 0, log
    data = json.load(open(out))
    assert f"{C.D405_SERIAL}_left" in data and f"{C.ZED_SERIAL}_left" in data, "the wrist entry survives a shoulder write"
    m = data["matrices"][f"{C.ZED_SERIAL}_left"]
    rig = C.FakeRig(C.Board.scaled(100.0), marker_m=0.06)
    T = np.asarray(m["T"])
    assert m["frame"] == "cam->base" and m["marker_offset"].startswith("solved") and "lever_m" in m["residual"]
    assert np.linalg.norm(T[:3, 3] - rig.T_base_cam[:3, 3]) < 0.01 and C.rot_angle_deg(T[:3, :3] @ rig.T_base_cam[:3, :3].T) < 0.5
    Xm = np.asarray(m["T_ee_marker"])
    assert np.linalg.norm(Xm[:3, 3] - rig.T_ee_marker[:3, 3]) < 0.01, "marker centre offset solved from the point residual"
    assert "marker centres: point residual" in log
    # from-board quick recalibration, with the touch helper producing the board pose
    bp = str(tmp_path / "board_pose.json")
    rc, log = _run(["--touch", "--fake", "--touch-out", bp])
    assert rc == 0 and os.path.exists(bp) and "edge lengths 200.0 / 150.0 mm" in log
    assert np.allclose(np.asarray(json.load(open(bp))["T_base_board"]), rig.T_base_board, atol=1e-9)
    rc, log = _run(["--shoulder-from-board", "--fake", "--board-pose", bp, "--frames", "3", "--out", out])
    assert rc == 0, log
    m2 = json.load(open(out))["matrices"][f"{C.ZED_SERIAL}_left"]
    T2 = np.asarray(m2["T"])
    assert m2["mode"] == "shoulder-from-board" and m2["frames"] == 3
    assert np.linalg.norm(T2[:3, 3] - rig.T_base_cam[:3, 3]) < 0.01 and C.rot_angle_deg(T2[:3, :3] @ rig.T_base_cam[:3, :3].T) < 0.5


def test_residual_gate_refuses_to_write(tmp_path):
    out = str(tmp_path / "calibration.json")
    rc, log = _run(["--wrist", "--fake", "--n-poses", "12", "--fake-ee-noise-mm", "15", "--out", out])
    assert rc == 4 and "REFUSING TO WRITE" in log and not os.path.exists(out)
    rc, log = _run(["--wrist", "--fake", "--n-poses", "12", "--out", out, "--no-write"])
    assert rc == 0 and "nothing written" in log and not os.path.exists(out)


def test_cli_guards():
    with pytest.raises(SystemExit):
        _run(["--wrist", "--fake", "--robot-run"])
    with pytest.raises(SystemExit):
        _run(["--fake"])
    assert C.load_board_pose("0.35, 0.1, 0.0, 3.14159265, 0, 0")[2, 2] == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        C.load_board_pose("1 2 3")


# ---------------------------------------------------------------------------------------------
# --apply-to-sim
# ---------------------------------------------------------------------------------------------
def test_apply_to_sim_rewrites_the_shoulder_camera_and_the_wrist_pose(tmp_path, monkeypatch):
    out = str(tmp_path / "calibration.json")
    scene = str(tmp_path / "table_cup.xml")
    xml = open(C.SCENE_XML).read()                 # the scene's relative paths must survive the copy to tmp
    xml = xml.replace("../../third_party", os.path.join(ROOT, "third_party")).replace('file="assets/', f'file="{os.path.dirname(C.SCENE_XML)}/assets/')
    open(scene, "w").write(xml)
    rc, _ = _run(["--wrist", "--fake", "--n-poses", "10", "--out", out])
    assert rc == 0
    bp = str(tmp_path / "bp.json")
    _run(["--touch", "--fake", "--touch-out", bp])
    rc, log = _run(["--shoulder-from-board", "--fake", "--board-pose", bp, "--frames", "2", "--out", out,
                    "--apply-to-sim", "--scene", scene])
    assert rc == 0, log
    data = json.load(open(out))
    T_bc = np.asarray(data["matrices"][f"{C.ZED_SERIAL}_left"]["T"])
    xml = open(scene).read()
    import re
    tag = re.search(r'<camera name="shoulder"[^>]*>', xml).group(0)
    pos = np.array([float(v) for v in re.search(r'pos="([^"]*)"', tag).group(1).split()])
    xy = np.array([float(v) for v in re.search(r'xyaxes="([^"]*)"', tag).group(1).split()])
    assert np.allclose(pos, T_bc[:3, 3], atol=1e-4) and 'fovy="67.91"' in tag
    R_mj = np.column_stack([xy[:3], xy[3:], np.cross(xy[:3], xy[3:])])
    assert np.allclose(R_mj @ np.diag([1, -1, -1]), T_bc[:3, :3], atol=1e-3), "MuJoCo camera axes = OpenCV axes with y,z flipped"
    sim = data["sim"]
    assert len(sim["wrist_cam_pos_hand"]) == 3 and len(sim["wrist_cam_quat_hand"]) == 4
    # the scene compiles with the rewritten camera, and SimRobot's true shoulder extrinsics equal T_base_cam
    pytest.importorskip("mujoco")
    import sim.sim_robot as S
    monkeypatch.setenv("FRANKA_CALIBRATION_JSON", out)
    pos_w, quat_w, src = S.wrist_camera_pose()
    assert src == out and np.allclose(pos_w, sim["wrist_cam_pos_hand"])
    robot = S.SimRobot(scene_path=scene, realtime=False, verbose=False)
    try:
        T_true = robot.camera_extrinsics("shoulder", nominal=False)
        assert np.allclose(T_true, T_bc, atol=2e-3)
        # the wrist camera's pose in the hand frame round-trips through the sim: T_base_cam = T_base_ee T_ee_cam
        T_ee_cam = np.asarray(data["matrices"][f"{C.D405_SERIAL}_left"]["T"])
        T_base_ee = np.asarray(robot.get_state()["ee_pose"])
        assert np.allclose(robot.camera_extrinsics("wrist", nominal=False), T_base_ee @ T_ee_cam, atol=2e-3)
    finally:
        robot.close()
    monkeypatch.setenv("FRANKA_CALIBRATION_JSON", "")
    assert S.wrist_camera_pose()[2] == "nominal"


# ---------------------------------------------------------------------------------------------
# --print-board
# ---------------------------------------------------------------------------------------------
def test_print_board_writes_a_valid_pdf_with_the_ruler(tmp_path):
    pdf = str(tmp_path / "board.pdf")
    rc, log = _run(["--print-board", pdf])
    assert rc == 0 and "ruler 100 mm" in log
    raw = open(pdf, "rb").read()
    assert raw.startswith(b"%PDF-1.4") and raw.rstrip().endswith(b"%%EOF")
    assert b"/Subtype /Image" in raw and b"/Width 2362 /Height 1772" in raw, "200 x 150 mm at 300 dpi"
    assert b"100 mm ruler" in raw and b"/Helvetica" in raw
    info = C.write_board_pdf(str(tmp_path / "b2.pdf"), C.Board.scaled(100.0))
    assert info["page_w_mm"] == pytest.approx(230.0) and info["image_px"] == (2362, 1772)
    if shutil.which("pdfinfo"):
        txt = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
        assert "Pages:" in txt and "1" in txt.split("Pages:")[1].splitlines()[0]
        w_pt, h_pt = (float(v) for v in txt.split("Page size:")[1].split("pts")[0].replace("x", " ").split())
        assert abs(w_pt / 72 * 25.4 - 230.0) < 0.5 and abs(h_pt / 72 * 25.4 - 220.0) < 0.5


def test_mujoco_rig_geometry_without_rendering():
    """The rig's board must sit above the table (a coplanar face z-fights with the table texture), the scene's cup
    must be parked off the board, and both cameras must see every board corner. Needs mujoco but no GL."""
    pytest.importorskip("mujoco")
    with contextlib.redirect_stdout(io.StringIO()):
        rig = C.MujocoRig(C.Board())
    m, d = rig.robot.model, rig.robot.data
    gid = m.geom("calib_board/calib_board").id
    top = d.geom_xpos[gid][2] + m.geom_size[gid][2]
    assert math.isclose(top, C.MujocoRig.BOARD_TOP_Z, abs_tol=1e-6) and top >= 0.001
    cx, cy = d.geom_xpos[gid][:2]
    hx, hy = m.geom_size[gid][:2]
    cup = d.xpos[m.body("cup").id]
    assert not ((cx - hx - 0.03 < cup[0] < cx + hx + 0.03) and (cy - hy - 0.03 < cup[1] < cy + hy + 0.03)), \
        "cup stands on the board"
    for cam in ("wrist", "shoulder"):
        assert rig.board_in_view(cam, margin_px=10), f"{cam} camera does not see the whole board"
    rig.robot.close() if hasattr(rig.robot, "close") else None


# ---------------------------------------------------------------------------------------------
# joint-space driving of the calibration poses (the arm's Cartesian generator trips reflexes on short hops)
# ---------------------------------------------------------------------------------------------
def test_joint_planner_solves_the_default_poses_for_the_rig_and_the_real_board():
    pytest.importorskip("mujoco")
    import robot as R
    planner = C.JointPlanner()
    try:
        for center in ([0.15, 0.38, 0.025], [0.45, 0.025, 0.0]):      # the real board (= the fake rigs', 2026-10-30), an off-axis spot
            poses = C.scripted_poses(center, 20)
            q_turn = np.asarray(R.HOME_Q, dtype=float).copy()
            q_turn[0] = math.atan2(center[1], center[0])
            hover = C.make_T(R.HOME_POSE[:3, :3], np.array(center) + [0, 0, C.HOVER_M])
            q_h = planner.ik(hover, q_turn)
            assert q_h is not None, f"hover above {center} has no joint solution"
            planned = C.plan_joint_poses(planner, poses, q_h, center, log=lambda *_: None)
            qs = [w for _, w in planned if w is not None]
            assert len(qs) >= 18, f"{len(qs)}/20 poses plannable over {center}"
            # the last waypoint of each pose really reaches it, every joint move stays within the bound and the limits
            q_prev = q_h
            for T, wps in planned:
                if wps is None:
                    continue
                for w in wps:
                    assert math.degrees(np.max(np.abs(w - q_prev))) <= C.MAX_JOINT_DELTA_DEG + 1e-6
                    assert np.all(w > planner.q_min) and np.all(w < planner.q_max)
                    q_prev = w
                T_fk = planner.fk(wps[-1])
                assert np.linalg.norm(T_fk[:3, 3] - T[:3, 3]) < 1e-3 and C.rot_angle_deg(T_fk[:3, :3] @ T[:3, :3].T) < 0.5
    finally:
        planner.close()


def test_plan_splits_large_joint_steps_into_waypoints_and_variants_shrink_toward_straight_down():
    pytest.importorskip("mujoco")
    import robot as R
    planner = C.JointPlanner()
    try:
        center = np.array([0.45, 0.025, 0.0])
        poses = C.scripted_poses(center, 6, tilt_deg=25.0)
        q0 = planner.ik(C.make_T(R.HOME_POSE[:3, :3], center + [0, 0, 0.35]), R.HOME_Q)
        tight = C.plan_joint_poses(planner, poses, q0, center, max_delta_deg=3.0, log=lambda *_: None)
        loose = C.plan_joint_poses(planner, poses, q0, center, max_delta_deg=180.0, log=lambda *_: None)
        assert all(w is not None for _, w in tight) and all(w is not None for _, w in loose)
        assert all(len(w) == 1 for _, w in loose), "no split needed with a 180 deg bound"
        assert sum(len(w) for _, w in tight) > 3 * len(poses), "a 3 deg bound needs many intermediate waypoints"
        for (T_t, wt), (T_l, wl) in zip(tight, loose):
            assert np.allclose(wt[-1], wl[-1], atol=1e-6), "same final configuration, only the path differs"
        # variants shrink toward straight-down over the centre
        T = poses[3]
        T4 = C._pose_variants(T, center, 4)
        assert C.rot_angle_deg(T4[:3, :3] @ R.HOME_POSE[:3, :3].T) < C.rot_angle_deg(T[:3, :3] @ R.HOME_POSE[:3, :3].T)
        assert np.linalg.norm(T4[:2, 3] - center[:2]) < np.linalg.norm(T[:2, 3] - center[:2]) + 1e-9
    finally:
        planner.close()


def test_visit_poses_moves_in_joint_space_when_planned_and_recovers_once_on_a_reflex():
    """A stub robot: move_joints raises a libfranka-style reflex once (recovered, retried), twice (run aborted)."""
    class Stub:
        def __init__(self, fail_at):
            self.fail_at, self.calls, self.recovered, self.q = list(fail_at), [], 0, None

        def move_joints(self, q, blocking=True, dynamics=1.0):
            self.calls.append(("joints", np.round(q, 3).tolist()))
            if self.fail_at and self.fail_at[0] == len(self.calls):
                self.fail_at.pop(0)
                raise RuntimeError("libfranka: Move command aborted: motion aborted by reflex! "
                                   '["cartesian_motion_generator_velocity_discontinuity"] control_command_success_rate: 1.0')
            self.q = np.asarray(q)

        def move_ee(self, T, blocking=True, dynamics=1.0):
            self.calls.append(("ee", np.round(T[:3, 3], 3).tolist()))

        def recover(self):
            self.recovered += 1
            return True

        def get_state(self):
            return {"ee_pose": np.eye(4), "q": np.zeros(7)}

    class Cam:
        def grab(self):
            return np.zeros((8, 8), dtype=np.uint8)

    poses = [C.make_T(np.eye(3), [0.4, 0.0, 0.3 + 0.01 * i]) for i in range(4)]
    qs = [[np.full(7, 0.1 * i)] for i in range(4)]       # one waypoint per pose
    nodet = lambda g: C.Detection(False, None, 0, float("nan"), "board not detected")   # noqa: E731
    log = []
    # one reflex on the 2nd move: recovered and retried, all 4 poses visited in joint space
    rb = Stub(fail_at=[2])
    samples = C.visit_poses(rb, poses, Cam(), nodet, 0.1, 0.0, joint_targets=qs, log=log.append)
    assert [c[0] for c in rb.calls] == ["joints"] * 5 and rb.recovered == 1 and len(samples) == 4
    assert any("velocity_discontinuity" in l and "control_command_success_rate" in l for l in log), "full message logged"
    # two reflexes in a row on the 3rd pose: the run aborts with the two poses captured so far
    rb = Stub(fail_at=[3, 4])
    samples = C.visit_poses(rb, poses, Cam(), nodet, 0.1, 0.0, joint_targets=qs, log=log.append)
    assert len(samples) == 2 and rb.recovered == 2 and any("ABORTING" in l for l in log)   # once to retry, once after the abort
    # a pose without a joint solution is skipped, not moved to
    rb = Stub(fail_at=[])
    samples = C.visit_poses(rb, poses, Cam(), nodet, 0.1, 0.0, joint_targets=[qs[0], None, qs[2], qs[3]], log=log.append)
    assert len(rb.calls) == 3 and samples[1].detection.reason == "no joint solution"
    # without joint targets (FakeRobot) the moves are Cartesian
    rb = Stub(fail_at=[])
    C.visit_poses(rb, poses, Cam(), nodet, 0.1, 0.0, log=log.append)
    assert [c[0] for c in rb.calls] == ["ee"] * 4


# ---------------------------------------------------------------------------------------------
# ZED Mini wrist camera (rev-5 bracket, 2026-12-03): poses aimed through the nominal camera pose
# ---------------------------------------------------------------------------------------------
def test_zedmini_nominal_pose_matches_the_bracket_geometry():
    T = C.ZEDMINI_T_EE_CAM_NOMINAL
    assert np.allclose(T[:3, 3], [-0.062, 0.0315, 0.0455 - C.EE_OFFSET_HAND])
    assert np.allclose(T[:3, 2], [math.sin(math.radians(30)), 0.0, math.cos(math.radians(30))]), "optical axis 30 deg inboard-and-down"
    assert np.allclose(T[:3, 0], [0.0, -1.0, 0.0]), "image right = -y_hand"
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3)) and np.linalg.det(T[:3, :3]) > 0


def test_ee_poses_for_camera_put_the_nominal_camera_on_the_scripted_frames():
    centre = [0.5, 0.0, 0.0]
    cam = C.scripted_poses(centre, 12)
    ee = C.ee_poses_for_camera(cam, C.ZEDMINI_T_EE_CAM_NOMINAL)
    for T_cam, T_ee in zip(cam, ee):
        assert np.allclose(T_ee @ C.ZEDMINI_T_EE_CAM_NOMINAL, T_cam, atol=1e-9)
        # the camera's optical axis still passes by the board centre (within the deliberate lateral spread)
        d = np.asarray(centre) - T_cam[:3, 3]
        miss = np.linalg.norm(d - np.dot(d, T_cam[:3, 2]) * T_cam[:3, 2])
        assert miss < C.SPREAD_M + 1e-9
    tilts = [math.degrees(math.acos(-T[2, 2])) for T in ee]
    assert 50 < max(tilts) < 60, "the EE leans up to the bracket tilt plus the scripted tilt"


def test_fake_zedmini_wrist_calibration_recovers_the_offset_camera_and_writes_its_serial(tmp_path):
    out = str(tmp_path / "calibration.json")
    rc, log = _run(["--wrist", "--wrist-camera", "zedmini", "--fake", "--n-poses", "14", "--out", out, "--apply-to-sim",
                    "--scene", str(tmp_path / "no_scene.xml")])
    assert rc == 0, log
    assert "ZED Mini wrist: EE poses derived" in log and "poses used 14, rejected 0" in log
    data = json.load(open(out))
    key = f"{C.ZEDMINI_SERIAL}_left"
    assert key in data and f"{C.D405_SERIAL}_left" not in data
    T = np.asarray(data["matrices"][key]["T"])
    rig = C.FakeRig(C.Board.scaled(100.0), wrist_camera="zedmini")
    # the rig's camera is 5 mm / 2.5 deg off the nominal the poses were aimed with; the solution finds the true one
    assert np.linalg.norm(rig.T_ee_cam[:3, 3] - C.ZEDMINI_T_EE_CAM_NOMINAL[:3, 3]) > 0.004
    assert np.linalg.norm(T[:3, 3] - rig.T_ee_cam[:3, 3]) < 0.002 and C.rot_angle_deg(T[:3, :3] @ rig.T_ee_cam[:3, :3].T) < 0.2
    assert data["matrices"][key]["intrinsics"]["size"] == [1920, 1080]
    sim = data["sim"]
    assert sim["wrist_cam_serial"] == C.ZEDMINI_SERIAL and 55 < sim["wrist_cam_fovy_deg"] < 65
    # the sim block follows the camera that is on the hand: a later D405 write would take it back
    assert C.latest_wrist_key(data) == key


def test_apply_to_sim_prefers_the_most_recently_written_wrist_camera(tmp_path):
    out = str(tmp_path / "calibration.json")
    assert _run(["--wrist", "--fake", "--n-poses", "10", "--out", out])[0] == 0
    assert _run(["--wrist", "--wrist-camera", "zedmini", "--fake", "--n-poses", "10", "--out", out])[0] == 0
    data = json.load(open(out))
    assert f"{C.D405_SERIAL}_left" in data["matrices"] and f"{C.ZEDMINI_SERIAL}_left" in data["matrices"]
    assert C.latest_wrist_key(data) == f"{C.ZEDMINI_SERIAL}_left"
    data[f"{C.D405_SERIAL}_left"]["timestamp"] = 4.0e9
    assert C.latest_wrist_key(data) == f"{C.D405_SERIAL}_left"


def test_zedmini_refuses_the_mujoco_rig():
    with pytest.raises(SystemExit):
        _run(["--wrist", "--wrist-camera", "zedmini", "--fake", "--fake-renderer", "mujoco"])
