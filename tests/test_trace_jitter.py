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
from tasks import make_task  # noqa: E402

SKILL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent", "skills", "cup_on_scale_implementor_clean.py")


@pytest.fixture(scope="module")
def sim():
    r = SimRobot(verbose=False).connect(relative_dynamics_factor=1.0)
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
    task = make_task("cup_on_scale", sim)
    src = open(SKILL).read()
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
    # the clean skill has the (0.47, -0.10) / (0.45, 0.15) fallbacks in its source but never executes them
    assert "[0.47, -0.1]" in md and "**0**" in md
    # a skill that moves to a literal position is caught
    lit = "def run():\n    get_rgbd('shoulder')\n    move_ee([0.47, -0.10, 0.25], (1, 0, 0, 0))\n"
    res2 = run_trials(task, lit, 1, 0, verbose=False, mode="implementor", full_trace=True)
    fb = A.fallback_hits(res2["trials"], A.numeric_literals(lit))
    assert fb["n_hits"] == 1 and fb["trials_with_hits"] == [0]
