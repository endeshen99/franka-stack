"""--trace-api / audit.md and --camera-jitter."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent import audit as A  # noqa: E402
from agent.runner import parse_jitter, run_trials  # noqa: E402
from sim.sim_robot import SimRobot  # noqa: E402
from tasks import make_task, task_assets  # noqa: E402

# an implementor-style skill: reads both cameras, moves relative to a perceived pose, carries a fallback literal it
# never executes (the practised skills are not used here: their fallbacks fire whenever the layout they were
# practised in changes, which is exactly what the audit is for)
SKILL_SRC = '''import numpy as np
def run():
    get_rgbd('shoulder')
    get_rgbd('wrist')
    ee, q = get_ee_pose()
    if ee is None:
        ee = np.array([0.47, -0.10, 0.25])      # never taken
    move_ee([ee[0], ee[1], ee[2] - 0.05], q)
'''


@pytest.fixture(scope="module")
def sim():
    r = SimRobot(verbose=False, extra_assets=task_assets("cube_on_target")).connect(relative_dynamics_factor=1.0)
    yield r
    r.close()


def test_camera_jitter_moves_true_pose_but_not_reported_pose(sim):
    for cam in ("shoulder", "wrist"):
        assert np.allclose(sim.camera_extrinsics(cam, True), sim.camera_extrinsics(cam, False), atol=1e-9)
    j = sim.set_camera_jitter(0.02, 3.0, np.random.default_rng(3))
    for cam in ("shoulder", "wrist"):
        Tn, Tt = sim.camera_extrinsics(cam, True), sim.camera_extrinsics(cam, False)
        dp = np.linalg.norm(Tn[:3, 3] - Tt[:3, 3])
        ang = np.degrees(np.arccos(np.clip((np.trace(Tn[:3, :3].T @ Tt[:3, :3]) - 1) / 2, -1, 1)))
        assert 0 < dp <= 0.02 + 1e-9 and 0 < ang <= 3.0 + 1e-6
        assert abs(dp - j[cam]["dpos_m"]) < 1e-9 and abs(ang - j[cam]["ddeg"]) < 1e-6
        assert np.allclose(sim.get_rgbd(cam)["T_cam_base"], Tn), "the skill is told the nominal pose"
    sim.set_camera_jitter(0.0, 0.0, np.random.default_rng(0))
    for cam in ("shoulder", "wrist"):
        assert np.allclose(sim.camera_extrinsics(cam, True), sim.camera_extrinsics(cam, False), atol=1e-9)


def test_jitter_is_reseeded_per_trial_and_recorded(sim):
    task = make_task("cup_on_scale", sim)
    src = "def run():\n    get_rgbd('shoulder')\n"
    res = run_trials(task, src, 2, 0, verbose=False, mode="implementor", camera_jitter=(0.01, 1.0), full_trace=True)
    js = [t["camera_jitter"] for t in res["trials"]]
    assert all(0 < v["dpos_m"] <= 0.01 and 0 <= v["ddeg"] <= 1.0 for j in js for v in j.values())
    assert js[0] != js[1]
    assert res["camera_jitter"] == {"dpos_m": 0.01, "ddeg": 1.0}
    assert parse_jitter("0.02,3") == (0.02, 3.0)
    with pytest.raises(ValueError):
        parse_jitter("0.02")


def test_trace_and_audit(sim, tmp_path):
    task = make_task("cube_on_target", sim)
    src = SKILL_SRC
    res = run_trials(task, src, 2, 0, verbose=False, mode="implementor", full_trace=True)
    assert all(t["n_calls"] == len(t["trace"]) for t in res["trials"]), "full traces kept"
    path = A.write_run_artifacts(str(tmp_path), res, src, task, "implementor")
    traces = sorted(os.listdir(tmp_path / "traces"))
    assert traces == ["trace_seed00.json", "trace_seed01.json"]
    tr = json.load(open(tmp_path / "traces" / traces[0]))
    assert tr["calls"] and {"t", "call", "args", "result"} <= set(tr["calls"][0])
    md = open(path).read()
    assert "## API functions used" in md and "`get_rgbd`" in md and "`move_ee`" in md
    assert "## Scene facts shown to the agent" in md and "shoulder" in md and "Gripper" in md or "gripper" in md
    assert "## Camera reads" in md and "shoulder@" in md and "wrist@" in md
    assert "## Hard-coded fallback check" in md
    # the (0.47, -0.10, 0.25) fallback is in the source but never executed
    assert "[0.47, -0.1, 0.25]" in md and "**0**" in md
    # a skill that moves to a literal position is caught
    lit = "def run():\n    get_rgbd('shoulder')\n    move_ee([0.47, -0.10, 0.25], (1, 0, 0, 0))\n"
    res2 = run_trials(task, lit, 1, 0, verbose=False, mode="implementor", full_trace=True, safety={"max_move_m": 1.0})
    fb = A.fallback_hits(res2["trials"], A.numeric_literals(lit))
    assert fb["n_hits"] == 1 and fb["trials_with_hits"] == [0]


def test_asset_placement_and_frame_sink(tmp_path):
    from agent.runner import pair_assets, resolve_position, run_trial
    xml = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sim", "assets", "red_cube", "red_cube.xml")
    r = SimRobot(verbose=False, extra_assets=[xml]).connect(relative_dynamics_factor=1.0)
    try:
        task = make_task("cup_on_scale", r)
        placements = pair_assets([xml], ["cup+0,0.12,0"])
        assert placements == [("red_cube", "cup+0,0.12,0")]
        frames = []
        src = "def run():\n    get_rgbd('shoulder')\n    get_rgbd('wrist')\n"
        res = run_trial(task, src, seed=1, mode="implementor", asset_positions=placements,
                        frame_sink=lambda cam, f, t: frames.append((cam, f["rgb"].shape, t)))
        cup, cube = r.body_pos("cup"), r.body_pos("red_cube/red_cube")
        assert abs(np.linalg.norm(cube[:2] - cup[:2]) - 0.12) < 0.01, "cube placed 12 cm from the (randomised) cup"
        assert abs(cube[2]) < 0.005, "resting on the table"
        assert [c for c, _, _ in frames] == ["shoulder", "wrist"] and frames[0][1] == (720, 1280, 3)
        # a second reset with another seed moves the cup and the cube follows
        run_trial(task, src, seed=2, mode="implementor", asset_positions=placements)
        cup2, cube2 = r.body_pos("cup"), r.body_pos("red_cube/red_cube")
        assert np.linalg.norm(cup2[:2] - cup[:2]) > 0.01 and abs(np.linalg.norm(cube2[:2] - cup2[:2]) - 0.12) < 0.01
        assert np.allclose(resolve_position(r, "0.5,0.1,0.0"), [0.5, 0.1, 0.0])
    finally:
        r.close()
