"""Key-pose extensions for chained stages: per-part off-centre grasps, object frames, a press without a grasp, a
waypoint path, plan chaining with a place onto another object, and the clearance rule."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from keypose import checks as C  # noqa: E402
from keypose.grasps import FINGER_LEN, R_TOP_DOWN, generate  # noqa: E402
from keypose.plan import load_plan, path_offsets, resolve, resolve_path  # noqa: E402
from keypose.primitives import Primitives  # noqa: E402
from keypose.runner import Chain, Runner  # noqa: E402
from keypose.state import CUBE_HALF, CUBE_MARK, TARGET_MARK, KnownPose, ObjectState, RobotState, SimBody, StateQuery, WorldState, object_from_prims, station_table  # noqa: E402

pytest.importorskip("mujoco")

DRIPPER = {"name": "dripper", "pose": {"pos": [0.45, 0.0, 0.0], "yaw_deg": 30.0, "symmetry_deg": 0.0}, "height_m": 0.09,
           "parts": [{"name": "body", "type": "cylinder", "size": [0.055, 0.045], "pos": [0, 0, 0.045], "quat": [1, 0, 0, 0]},
                     {"name": "tab", "type": "box", "size": [0.02, 0.008, 0.005], "pos": [0.075, 0.0, 0.065], "quat": [1, 0, 0, 0]}]}


def _world(objs, T_hand=None):
    T = np.eye(4); T[:3, :3] = R_TOP_DOWN; T[:3, 3] = [0.3, 0.0, 0.49]
    return WorldState(0.0, RobotState(T if T_hand is None else T_hand, np.zeros(7), 0.08, None, False, {}), {o.name: o for o in objs},
                      np.array([0.42, 0.19, 0.012]), lambda x, y: 0.012)


def test_part_grasp_sits_on_the_handle_tab_when_the_body_is_too_wide():
    o = object_from_prims(DRIPPER, source="known")
    assert len(o.parts) == 2 and o.height == pytest.approx(0.09)
    g = generate(o, wrist_yaw=0.0)
    assert g and all(x.part == "tab" for x in g)               # 11 cm body does not fit; the tab does (both of its sides)
    assert g[0].across == "y" and g[0].width_expected == pytest.approx(0.016)
    assert g[0].z_obj == pytest.approx(0.067)
    p = g[0].T_base(o)[:3, 3]
    yaw = math.radians(30.0)
    assert np.allclose(p[:2], [0.45 + 0.075 * math.cos(yaw), 0.0 + 0.075 * math.sin(yaw)], atol=1e-9)   # the tab, in the base frame
    d = (math.degrees(g[0].yaw_base(o)) - 30.0) % 180.0
    assert min(d, 180.0 - d) < 1e-6                             # fingers across the tab's narrow side


def test_part_grasp_is_dropped_when_a_taller_neighbour_would_hit_the_hand():
    kettle = {"name": "kettle", "pose": {"pos": [0.5, 0.1, 0.0], "yaw_deg": 0.0}, "height_m": 0.22,
              "parts": [{"name": "body", "type": "cylinder", "size": [0.08, 0.10], "pos": [0, 0, 0.10], "quat": [1, 0, 0, 0]},
                        {"name": "arch", "type": "box", "size": [0.03, 0.01, 0.01], "pos": [0, 0, 0.21], "quat": [1, 0, 0, 0]},
                        {"name": "low_tab", "type": "box", "size": [0.02, 0.008, 0.005], "pos": [0.09, 0.0, 0.02], "quat": [1, 0, 0, 0]}]}
    g = generate(object_from_prims(kettle, source="known"), wrist_yaw=0.0)
    assert g and all(x.part == "arch" for x in g)              # the low tab sits under the body's wall: the hand would hit it
    assert g[0].z_obj == pytest.approx(0.212) and g[0].width_expected == pytest.approx(0.02)
    assert 0.20 < g[0].z_obj + FINGER_LEN                       # the body top is below the hand body for the arch grasp


def test_single_part_objects_generate_as_before():
    cube = ObjectState("cube", np.array([0.47, -0.08, 0.012]), math.radians(20.0), "box", [CUBE_HALF] * 3, 2 * CUBE_HALF, 90.0, "known")
    g = generate(cube, 0.0)
    assert len(g) == 2 and g[0].xy_obj == (0.0, 0.0) and g[0].part is None and g[0].z_obj == pytest.approx(0.021)


def test_object_frame_and_target_on_object_resolve_against_the_named_object():
    cube = ObjectState("cube", np.array([0.47, -0.08, 0.012]), 0.0, "box", [CUBE_HALF] * 3, 2 * CUBE_HALF, 90.0, "known")
    mug = ObjectState("mug", np.array([0.42, 0.19, 0.012]), math.radians(90.0), "cylinder", [0.04, 0.04], 0.08, 0.0, "known")
    w = _world([cube, mug])
    g = generate(cube, 0.0)[0]
    T = resolve({"name": "x", "frame": "target", "object": "mug", "offset": [0, 0, 0.08]}, w, cube, g, np.eye(4))
    assert np.allclose(T[:3, 3], [0.42, 0.19, 0.012 + 0.08 + g.z_obj + 0.08])              # held cube's bottom lands on the mug top
    assert np.allclose(T[:3, :3], g.T_base(cube)[:3, :3])                                   # no twist while carrying
    T2 = resolve({"name": "y", "frame": "object", "object": "mug", "anchor": "top", "offset": [0.05, 0, 0.06]}, w, cube, None, np.eye(4))
    assert np.allclose(T2[:3, 3], [0.42, 0.19 + 0.05, 0.012 + 0.08 + 0.06])                # offset in the mug's (yaw 90) axes
    assert np.allclose(T2[:3, :3], np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float))   # top-down at the mug's yaw
    with pytest.raises(ValueError):
        resolve({"name": "z", "frame": "grasp"}, w, cube, None, np.eye(4))


def test_spiral_path_starts_at_r0_and_ends_on_the_frame_pose():
    pts = path_offsets({"type": "spiral", "r0": 0.03, "r1": 0.0, "turns": 2, "points_per_turn": 24})
    assert len(pts) == 49 and np.allclose(pts[0], [0.03, 0, 0]) and np.allclose(pts[-1], [0, 0, 0], atol=1e-12)
    cube = ObjectState("cube", np.array([0.47, -0.08, 0.012]), 0.0, "box", [CUBE_HALF] * 3, 2 * CUBE_HALF, 90.0, "known")
    w = _world([cube]); g = generate(cube, 0.0)[0]
    plan = load_plan("pick_spiral_place")
    step = next(s for s in plan["steps"] if s["name"] == "spiral")
    path = resolve_path(step, w, cube, g, np.eye(4))
    assert np.allclose(path[-1][:3, 3], [0.42, 0.19, 0.012 + g.z_obj + 0.10])


def test_object_on_object_goal():
    mug = ObjectState("mug", np.array([0.42, 0.19, 0.012]), 0.0, "cylinder", [0.04, 0.04], 0.08, 0.0, "sim")
    cube = ObjectState("cube", np.array([0.425, 0.185, 0.012]), 0.0, "box", [CUBE_HALF] * 3, 2 * CUBE_HALF, 90.0, "sim", extra={"lift": 0.081, "tilt_deg": 1.0})
    ok, info = C.object_on_object(_world([cube, mug]), cube, "mug")
    assert ok and abs(info["dz_mm"] - 1.0) < 1e-6
    cube.extra["lift"] = 0.0                                                   # fell to the table beside the mug
    assert C.object_on_object(_world([cube, mug]), cube, "mug")[0] is False


# ----- the twin ------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    """The bench scene plus a solid 8 cm x 8 cm 'mug' emitted by the scan pipeline (the cup asset is hollow)."""
    from real2sim import scan_pipeline as sp
    from scripts.robot_server import BENCH_ASSETS, build_parser, make_backend
    out = str(tmp_path_factory.mktemp("mug"))
    prims = {"name": "mug_stub", "pose": {"pos": [0, 0, 0], "yaw_deg": 0.0, "symmetry_deg": 0.0},
             "parts": [{"type": "cylinder", "size": [0.04, 0.04], "pos": [0, 0, 0.04], "quat": [1, 0, 0, 0], "rgb": [240, 240, 240]}]}
    xml = sp.emit(prims, name="mug_stub", out_dir=out, mass_g=300.0)
    args = ["--backend", "sim", "--port", "0", "--no-sim-realtime"]
    for a in BENCH_ASSETS + [xml]:
        args += ["--asset", a]
    g = make_backend(build_parser().parse_args(args))
    try:
        yield g
    finally:
        g.close()


def _setup(g, log=None):
    call = lambda op, **a: g.dispatch(op, a)   # noqa: E731
    table = station_table()
    prims = Primitives(call, log=log)
    objects = {"cube": SimBody(call, "cube", "red_cube/red_cube", table=table),
               "mug": SimBody(call, "mug", "mug_stub/mug_stub", "cylinder", [0.04, 0.04], 0.0, table)}
    return call, prims, StateQuery(call, objects, TARGET_MARK, table, target_body="target_marker/target")


def _place(g, cube_xy, yaw_deg=0.0, mug_xy=(0.42, 0.19)):
    yaw = math.radians(yaw_deg)
    g.place("red_cube", [cube_xy[0], cube_xy[1], None], [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    g.place("mug_stub", [mug_xy[0], mug_xy[1], None])
    g.place("target_marker", [TARGET_MARK[0], TARGET_MARK[1], None])
    g.settle(0.5)


def test_sim_press_on_the_cube_top_stops_at_its_height(sim):
    call, prims, query = _setup(sim)
    prims.home()
    _place(sim, (0.47, -0.08), 10.0, mug_xy=(0.30, 0.35))
    r = Runner(prims, query, load_plan("press_top"), object_name="cube", log=lambda s: None)
    tr = r.run_trial(0, {})
    assert tr.error is None, tr.error
    assert tr.success is True and tr.stage == "retreated", (tr.stage, tr.failure, tr.steps)
    press = next(s for s in tr.steps if s["step"] == "press")
    assert press["contact"] and abs(press["dz_mm"]) < 15.0, press
    assert tr.grasp is None and tr.attempts == 1


def test_sim_chain_places_the_cube_on_the_mug_then_presses_it(sim, tmp_path):
    call, prims, query = _setup(sim)
    plans = [load_plan("pick_place_on_object"), load_plan("press_top") | {"object": "cube"}]
    chain = Chain(prims, query, plans, log=lambda s: None)
    rows = []
    for i, (xy, yaw) in enumerate([((0.47, -0.08), 0.0), ((0.50, -0.05), 30.0)]):
        prims.home()
        _place(sim, xy, yaw)
        tr = chain.run_trial(i, {"x": xy[0], "y": xy[1], "yaw_deg": yaw})
        rows.append(tr)
        assert tr.error is None and tr.success is True, (tr.stage, tr.failure)
    first = rows[0].final["plans"][0]
    assert first["success"] and abs(first["final"]["dx_mm"]) < 20 and abs(first["final"]["dz_mm"]) < 20, first["final"]
    assert first["clearance_m"] >= 0.16 and first["clearance_m"] > 0.15             # raised above the mug for the held cube (plan says 0.15)
    lower = next(s for s in first["steps"] if s["step"] == "lower")
    assert lower["ok"] and abs(lower["dz_mm"]) < 20                               # contact where the cube meets the mug top
    assert rows[0].stage == "press_top:retreated" and rows[0].stage_index == len(chain.stages)
    # the chain stops at the first failed plan: a press on a cube that is not there
    sim.place("red_cube", [0.30, -0.30, None]); sim.settle(0.3)
    wrong = StateQuery(call, {"cube": KnownPose("cube", (0.47, -0.08), 0.0, table=station_table()), "mug": query.objects["mug"]}, TARGET_MARK, station_table())
    bad = Chain(prims, wrong, [load_plan("press_top") | {"object": "cube"}, load_plan("pick_place_on_object")], log=lambda s: None)
    prims.home()
    tr = bad.run_trial(0, {})
    assert tr.success is False and tr.failure.startswith("press_top") and len(tr.final["plans"]) == 1


def test_sim_spiral_plan_places_the_cube(sim):
    call, prims, query = _setup(sim)
    prims.home()
    _place(sim, (0.46, -0.09), -20.0, mug_xy=(0.30, 0.35))
    r = Runner(prims, query, load_plan("pick_spiral_place"), object_name="cube", log=lambda s: None)
    tr = r.run_trial(0, {})
    assert tr.error is None and tr.success is True, (tr.stage, tr.failure)
    sp = next(s for s in tr.steps if s["step"] == "spiral")
    assert sp["ok"] and sp["result"]["length_m"] > 0.18                            # two turns from 3 cm in: ~0.19 m of arc plus the approach
