"""Wrist-camera scan pipeline (real2sim/scan_pipeline.py + scripts/scan_object.py) on the sim backend: sweep the
twin's wrist camera round the red cube with depth noise, fuse, fit, score, emit, check.  Needs a GL context
(MUJOCO_GL=egl)."""
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.environ.setdefault("MUJOCO_GL", "egl")

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")
sp = pytest.importorskip("real2sim.scan_pipeline")
so = pytest.importorskip("scan_object")

CUBE = (0.4717, -0.084)
CUBE_HALF = 0.019


def test_look_at_pose_points_the_approach_axis_at_the_target():
    T = so.look_at_pose([0.2, 0.0, 0.3], [0.5, 0.0, 0.0])
    z = T[:3, 2]
    want = np.array([0.3, 0.0, -0.3]) / np.linalg.norm([0.3, 0.0, -0.3])
    assert np.allclose(z, want, atol=1e-6)
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-9)
    assert T[0, 0] > 0.5                                   # x stays close to the base +x


def test_sweep_has_the_ring_and_the_top_view_at_the_right_distance():
    vps = so.sweep_poses([0.5, 0.0, 0.0], radius=0.3, elevation_deg=55.0, n_ring=4, top_height=0.35)
    assert [v["name"] for v in vps] == ["ring0", "ring1", "ring2", "ring3", "top"]
    for v in vps[:4]:
        assert abs(np.linalg.norm(v["T"][:3, 3] - [0.5, 0.0, 0.0]) - 0.3) < 1e-9
        assert v["T"][2, 3] > 0.2
    assert np.allclose(vps[4]["T"][:3, 3], [0.5, 0.0, 0.35])
    assert np.allclose(vps[4]["T"][:3, 2], [0, 0, -1], atol=1e-9)


def test_box_distance_is_zero_on_the_surface_and_positive_off_it():
    part = {"type": "box", "size": [0.02, 0.02, 0.02], "pos": [0, 0, 0.02], "quat": [1, 0, 0, 0]}
    p = np.array([[0.02, 0.0, 0.02], [0.0, 0.0, 0.04], [0.05, 0.0, 0.02], [0.0, 0.0, 0.02]])
    d = sp.part_distance(p, part)
    assert np.allclose(d[:2], 0.0, atol=1e-9) and abs(d[2] - 0.03) < 1e-9 and abs(d[3] - 0.02) < 1e-9
    cyl = {"type": "cylinder", "size": [0.03, 0.045], "pos": [0, 0, 0.045], "quat": [1, 0, 0, 0]}
    assert abs(sp.part_distance(np.array([[0.03, 0.0, 0.045]]), cyl)[0]) < 1e-9
    assert abs(sp.part_distance(np.array([[0.0, 0.0, 0.09]]), cyl)[0]) < 1e-9


TRUE_YAW_DEG = 20.0


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    """A clean 38 mm cube (emitted by the pipeline itself: the scene's own red_cube is a lumpy phone scan) placed
    in the twin at a known pose, then scanned with depth noise."""
    import math
    from scripts.robot_server import REPO as SREPO, build_parser, make_backend
    out = str(tmp_path_factory.mktemp("scan_cube"))
    truth = {"name": "test_cube", "pose": {"pos": [0, 0, 0], "yaw_deg": 0.0, "symmetry_deg": 90.0},
             "parts": [{"type": "box", "size": [CUBE_HALF] * 3, "pos": [0, 0, CUBE_HALF], "quat": [1, 0, 0, 0], "rgb": [230, 120, 30]}]}
    xml = sp.emit(truth, name="test_cube", out_dir=os.path.join(out, "assets"), mass_g=30.0)
    marker = os.path.join(SREPO, "sim", "assets", "target_marker", "target_marker.xml")
    g = make_backend(build_parser().parse_args(["--backend", "sim", "--port", "0", "--no-sim-realtime", "--asset", xml, "--asset", marker]))
    try:
        yaw = math.radians(TRUE_YAW_DEG)
        g.place("test_cube", [CUBE[0], CUBE[1], None], [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        g.place("target_marker", [0.4188, 0.1914, None])
        g.settle(0.5)
        call = lambda op, **args: g.dispatch(op, args)   # noqa: E731
        plane = sp.table_plane_from_station()
        views = so.capture(call, CUBE, out, plane, noise=True, log=lambda s: None)
        yield {"views": views, "out": out, "plane": plane, "g": g}
    finally:
        g.close()


def test_sweep_reaches_most_viewpoints_and_captures_depth(scan):
    cap = json.load(open(os.path.join(scan["out"], "capture.json")))
    wrist = [v for v in cap["views"] if v["camera"] == "wrist"]
    assert len(wrist) >= 4, cap["skipped"]
    assert all(v["valid_fraction"] > 0.3 for v in wrist)
    assert any(v["camera"] == "shoulder" for v in cap["views"])


def test_fuse_fit_score_emit_check_recover_the_cube(scan):
    views, plane, out = scan["views"], scan["plane"], scan["out"]
    f = sp.fuse(views, plane, CUBE)
    assert len(f["xyz"]) > 500, f["segmentation"]
    cons = [c["median_m"] for c in f["consistency"] if c["median_m"] is not None]
    assert cons and max(cons) < 0.006                              # exact poses: views agree to the voxel scale
    prims = sp.fit_auto(f["xyz"], plane, f["rgb"], name="scan_cube_test")
    part = prims["parts"][0]
    assert part["type"] == "box", prims["fit"]["candidates"]
    assert np.allclose(part["size"], [CUBE_HALF] * 3, atol=0.003), part["size"]
    assert abs(prims["height_m"] - 2 * CUBE_HALF) < 0.004
    assert np.linalg.norm(np.array(prims["pose"]["pos"][:2]) - CUBE) < 0.005, prims["pose"]
    assert prims["pose"]["symmetry_deg"] == 90.0
    yaw_err = (prims["pose"]["yaw_deg"] - TRUE_YAW_DEG + 45.0) % 90.0 - 45.0
    assert abs(yaw_err) < 4.0, prims["pose"]
    assert part.get("rgb") and part["rgb"][0] > part["rgb"][2]      # an orange-red cube
    s = sp.score(prims, f["xyz"], views, f["masks"])
    assert s["mean_dist_m"] < 0.003
    ious = [v["iou"] for v in s["views"] if v["iou"] is not None]
    assert ious and np.mean(ious) > 0.6, s["views"]
    xml = sp.emit(prims, name="scan_cube_test", out_dir=out, mass_g=30.0)
    assert os.path.exists(xml)
    c = sp.check(xml, prims)
    assert c["stable"], c
    # pose only from the shoulder view with the shape known
    shoulder = [v for v in views if str(v["camera"]) == "shoulder"]
    r = sp.pose_from_views(shoulder, prims, plane, CUBE)
    assert r["ok"] and np.linalg.norm(np.array(r["pose"]["pos"][:2]) - CUBE) < 0.008, r
    assert abs((r["pose"]["yaw_deg"] - TRUE_YAW_DEG + 45.0) % 90.0 - 45.0) < 6.0, r


CUP = (0.45, 0.05)
CUP_R, CUP_H = 0.030, 0.090


@pytest.fixture(scope="module")
def scan_cup(tmp_path_factory):
    """A clean cylinder (a cup seen from outside) placed in the twin and scanned with depth noise."""
    from scripts.robot_server import REPO as SREPO, build_parser, make_backend
    out = str(tmp_path_factory.mktemp("scan_cup"))
    truth = {"name": "test_cup", "pose": {"pos": [0, 0, 0], "yaw_deg": 0.0, "symmetry_deg": 0.0},
             "parts": [{"type": "cylinder", "size": [CUP_R, CUP_H / 2], "pos": [0, 0, CUP_H / 2], "quat": [1, 0, 0, 0], "rgb": [60, 90, 200]}]}
    xml = sp.emit(truth, name="test_cup", out_dir=os.path.join(out, "assets"), mass_g=250.0)
    marker = os.path.join(SREPO, "sim", "assets", "target_marker", "target_marker.xml")
    g = make_backend(build_parser().parse_args(["--backend", "sim", "--port", "0", "--no-sim-realtime", "--asset", xml, "--asset", marker]))
    try:
        g.place("test_cup", [CUP[0], CUP[1], None])
        g.place("target_marker", [0.4188, 0.1914, None])
        g.settle(0.5)
        call = lambda op, **args: g.dispatch(op, args)   # noqa: E731
        plane = sp.table_plane_from_station()
        views = so.capture(call, CUP, out, plane, noise=True, log=lambda s: None)
        yield {"views": views, "out": out, "plane": plane}
    finally:
        g.close()


def test_cylinder_is_recovered_with_its_radius_and_height(scan_cup):
    views, plane = scan_cup["views"], scan_cup["plane"]
    f = sp.fuse(views, plane, CUP)
    prims = sp.fit_auto(f["xyz"], f["plane"], f["rgb"], name="scan_cup_test")
    part = prims["parts"][0]
    assert part["type"] == "cylinder", prims["fit"]["candidates"]
    assert abs(part["size"][0] - CUP_R) < 0.003, part["size"]
    assert abs(prims["height_m"] - CUP_H) < 0.004, prims["height_m"]
    assert np.linalg.norm(np.array(prims["pose"]["pos"][:2]) - CUP) < 0.005, prims["pose"]
    assert part["rgb"][2] > part["rgb"][0]                         # a blue cup
    s = sp.score(prims, f["xyz"], views, f["masks"])
    assert s["mean_dist_m"] < 0.003
    assert np.mean([v["iou"] for v in s["views"] if v["iou"] is not None]) > 0.6, s["views"]
