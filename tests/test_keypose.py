"""Key-pose controller: grasp generation, plan resolution, and pick-and-place trials in the twin and on the fake arm."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keypose import checks as C  # noqa: E402
from keypose.grasps import R_TOP_DOWN, generate  # noqa: E402
from keypose.plan import STAGES, load_plan, resolve  # noqa: E402
from keypose.primitives import Primitives  # noqa: E402
from keypose.runner import Runner  # noqa: E402
from keypose.state import CUBE_HALF, CUBE_MARK, TARGET_MARK, KnownPose, ObjectState, SimBody, StateQuery, station_table  # noqa: E402

pytest.importorskip("mujoco")


def _cube(yaw_deg: float, half=CUBE_HALF) -> ObjectState:
    return ObjectState("cube", np.array([0.47, -0.08, 0.012]), math.radians(yaw_deg), "box", [half, half, half], 2 * half, 90.0, "known")


def test_box_grasp_aligns_the_fingers_with_the_faces_and_turns_the_least():
    for yaw in (0.0, 20.0, 40.0, -30.0):
        g = generate(_cube(yaw), wrist_yaw=0.0)
        assert g, yaw
        # fingers across a face: the base yaw of the hand differs from the cube's by a multiple of 90 deg
        d = (math.degrees(g[0].yaw_base(_cube(yaw))) - yaw) % 90.0
        assert min(d, 90.0 - d) < 1e-6, (yaw, d)
        assert abs(math.degrees(g[0].yaw_base(_cube(yaw)))) <= 45.0 + 1e-6      # never more than 45 deg from where the wrist is
        assert abs(g[0].z_obj - 0.021) < 1e-9                                   # the demos' grasp height for the cube
        assert abs(g[0].width_expected - 0.038) < 1e-9


def test_rectangular_box_prefers_the_narrow_side_and_too_wide_sides_are_dropped():
    o = ObjectState("bar", np.zeros(3), 0.0, "box", [0.045, 0.015, 0.02], 0.04, 180.0, "known")
    g = generate(o, wrist_yaw=0.0)
    assert [x.across for x in g] == ["y"]                 # 9 cm across x does not fit a 7.5 cm opening
    assert abs(g[0].width_expected - 0.03) < 1e-9
    o2 = ObjectState("slab", np.zeros(3), 0.0, "box", [0.045, 0.040, 0.02], 0.04, 180.0, "known")
    assert generate(o2, 0.0) == []                        # nothing fits -> flagged by the caller


def test_cylinder_grasp_is_across_the_diameter_at_the_current_wrist_yaw():
    o = ObjectState("cup", np.zeros(3), 0.0, "cylinder", [0.03, 0.045], 0.09, 0.0, "known")
    g = generate(o, wrist_yaw=0.3)
    assert len(g) == 1 and abs(g[0].yaw_obj - 0.3) < 1e-9 and abs(g[0].width_expected - 0.06) < 1e-9
    assert abs(g[0].z_obj - 0.047) < 1e-9


def test_plan_resolves_pre_grasp_above_the_object_and_pre_place_above_the_target():
    from keypose.state import RobotState, WorldState
    obj = _cube(20.0)
    g = generate(obj, 0.0)[0]
    T_home = np.eye(4); T_home[:3, :3] = R_TOP_DOWN; T_home[:3, 3] = [0.3, 0.0, 0.49]
    world = WorldState(0.0, RobotState(T_home, np.zeros(7), 0.08, None, False, {}), {"cube": obj}, np.array([0.42, 0.19, 0.012]), lambda x, y: 0.012)
    plan = load_plan(None)
    steps = {s["name"]: s for s in plan["steps"]}
    T = resolve(steps["pre_grasp"], world, obj, g, T_home)
    assert np.allclose(T[:3, 3], [0.47, -0.08, 0.012 + 0.021 + 0.10])
    assert abs(-T[2, 2] - 1.0) < 1e-9                                                  # fingers down
    T2 = resolve(steps["pre_place"], world, obj, g, T_home)
    assert np.allclose(T2[:3, 3], [0.42, 0.19, 0.012 + 0.021 + 0.10])
    assert np.allclose(T2[:3, :3], T[:3, :3])                                          # no twist while carrying
    assert resolve(steps["close"], world, obj, g, T_home) is None


# ----- the twin -----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sim_server():
    from scripts.robot_server import build_parser, make_backend
    g = make_backend(build_parser().parse_args(["--backend", "sim", "--port", "0", "--no-sim-realtime"]))
    try:
        yield g
    finally:
        g.close()


def _sim_runner(g, log=None):
    call = lambda op, **a: g.dispatch(op, a)   # noqa: E731
    table = station_table()
    prims = Primitives(call, log=log)
    query = StateQuery(call, {"cube": SimBody(call, "cube", "red_cube/red_cube", table=table)}, TARGET_MARK, table, target_body="target_marker/target")
    return prims, query, Runner(prims, query, load_plan(None), log=log or (lambda s: None))


def _place(g, x, y, yaw_deg):
    yaw = math.radians(yaw_deg)
    g.place("red_cube", [x, y, None], [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    g.place("target_marker", [TARGET_MARK[0], TARGET_MARK[1], None])
    g.settle(0.5)


def test_sim_state_query_reads_the_cube_pose_and_the_target(sim_server):
    g = sim_server
    _place(g, 0.49, -0.10, 25.0)
    prims, query, _ = _sim_runner(g)
    w = query.query()
    o = w.obj()
    assert np.allclose(o.pos[:2], [0.49, -0.10], atol=0.003) and abs(math.degrees(o.yaw) - 25.0) < 2.0
    assert abs(o.extra["lift"]) < 0.004 and o.height == pytest.approx(0.038)
    assert np.allclose(w.target[:2], TARGET_MARK, atol=1e-6)
    assert w.robot.width > 0.07 and w.robot.f_ext is not None


def test_sim_pick_and_place_succeeds_over_random_cube_poses(sim_server):
    g = sim_server
    rng = np.random.default_rng(1)
    prims, query, runner = _sim_runner(g)
    results = []
    for i in range(8):
        prims.home()
        x, y, yaw = CUBE_MARK[0] + rng.uniform(-0.05, 0.05), CUBE_MARK[1] + rng.uniform(-0.05, 0.05), rng.uniform(-45, 45)
        _place(g, x, y, yaw)
        tr = runner.run_trial(i, {"x": x, "y": y, "yaw_deg": yaw})
        results.append(tr)
        assert tr.error is None, tr.error
    fails = [(t.start, t.stage, t.failure) for t in results if not t.success]
    assert not fails, fails
    assert all(t.stage == STAGES[-1] for t in results)
    assert all(abs(t.final["dx_mm"]) < 20 and abs(t.final["dy_mm"]) < 20 for t in results)


def test_sim_grasp_check_fails_cleanly_when_the_object_is_not_where_the_state_says(sim_server):
    """A wrong object pose (3 cm off): the fingers close on air, the width check fails, the trial reports the stage
    reached and tries the next candidate instead of carrying nothing to the target."""
    g = sim_server
    _place(g, 0.47, -0.08, 0.0)
    call = lambda op, **a: g.dispatch(op, a)   # noqa: E731
    table = station_table()
    prims = Primitives(call)
    prims.home()
    wrong = KnownPose("cube", (0.47 + 0.03, -0.08 + 0.03), 0.0, table=table)
    query = StateQuery(call, {"cube": wrong}, TARGET_MARK, table)
    runner = Runner(prims, query, load_plan(None), log=lambda s: None)
    tr = runner.run_trial(0, {})
    assert tr.error is None
    assert not tr.success and tr.stage in ("reached", None) and "width_matches" in (tr.failure or ""), (tr.stage, tr.failure)
    assert tr.attempts >= 2                                 # the second candidate was tried


# ----- the real-arm code path, on the fake backend ---------------------------------------------------------------------
def test_fake_arm_runs_the_real_side_plumbing_without_poses_op():
    from scripts.robot_server import build_parser, make_backend
    g = make_backend(build_parser().parse_args(["--backend", "fake", "--port", "0", "--hz", "200"]))
    try:
        call = lambda op, **a: g.dispatch(op, a)   # noqa: E731
        with pytest.raises(RuntimeError):
            call("poses", names=["x"])
        table = station_table()
        prims = Primitives(call)
        query = StateQuery(call, {"cube": KnownPose("cube", CUBE_MARK, 10.0, table=table)}, TARGET_MARK, table)
        runner = Runner(prims, query, load_plan(None), log=lambda s: None)
        tr = runner.run_trial(0, {})
        assert tr.error is None, tr.error
        # the fake fingers close fully on nothing and the fake arm never meets the table: the width check stops the trial
        assert tr.success is not True and tr.stage == "reached", (tr.stage, tr.failure)
        assert tr.attempts == 2
    finally:
        g.close()
