"""cube_on_target: reset distribution, predicate, trajectory criteria, the hand-written reference skill, and the
task-asset plumbing (SimRobot attaches the cube and marker because the task says so). Headless, no LLM."""
from __future__ import annotations

import math
import os
import sys

import mujoco
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import robot as R  # noqa: E402
from agent.runner import run_trials  # noqa: E402
from sim.sim_robot import SimRobot  # noqa: E402
from tasks import make_task, task_assets  # noqa: E402
from tasks.cube_on_target import (CUBE_EDGE, CUBE_XY, RESET_RANGE, TARGET_XY, CubeOnTarget)  # noqa: E402

REF_SKILL = os.path.join(ROOT, "agent", "reference_skill_cube.py")


@pytest.fixture(scope="module")
def sim():
    r = SimRobot(verbose=False, extra_assets=task_assets("cube_on_target")).connect(relative_dynamics_factor=1.0)
    yield r
    r.close()


@pytest.fixture
def task(sim) -> CubeOnTarget:
    return make_task("cube_on_target", sim)


def set_cube(task: CubeOnTarget, base_pos, tilt_deg=0.0, axis=(1, 0, 0), settle_s=0.3):
    d, a = task.robot.data, task._cube_qadr
    d.qpos[a:a + 3] = base_pos
    h = math.radians(tilt_deg) / 2
    ax = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    d.qpos[a + 3:a + 7] = [math.cos(h), *(math.sin(h) * ax)]
    d.qvel[task._cube_dadr:task._cube_dadr + 6] = 0
    mujoco.mj_forward(task.robot.model, d)
    if settle_s:
        task.robot.step(settle_s)


def test_task_assets_are_attached_and_named():
    assets = task_assets("cube_on_target")
    assert len(assets) == 2 and all(os.path.exists(a) for a in assets)
    assert task_assets("cup_on_scale") == []


def test_reset_samples_within_ranges_and_parks_the_cup_and_scale(task):
    rng = np.random.default_rng(1)
    xs, ys = [], []
    for _ in range(25):
        task.reset(rng)
        p, q = task.get_object_pose("cube")
        xs.append(p[0]); ys.append(p[1])
        off = R.base_to_workspace([p[0] - CUBE_XY[0], p[1] - CUBE_XY[1], 0.0])   # the reset square is workspace-aligned
        assert abs(off[0]) <= RESET_RANGE + 1e-6 and abs(off[1]) <= RESET_RANGE + 1e-6
        assert R.TABLE_X[0] < p[0] < R.TABLE_X[1] and R.TABLE_Y[0] < p[1] < R.TABLE_Y[1], "on the real table"
        assert abs(p[2] - CUBE_EDGE / 2) < 3e-3, "centre of an upright cube on the table"
        t, _ = task.get_object_pose("target")
        assert np.allclose(t[:2], TARGET_XY) and abs(t[2] - 0.001) < 1e-6
        st = task.robot.get_state()
        assert np.allclose(st["q"], R.HOME_Q, atol=5e-3) and st["gripper_width"] > 0.079
        assert task.elapsed() < 1e-9
        m, d = task.robot.model, task.robot.data
        assert d.xpos[m.body("scale").id][2] < -0.3 and d.xpos[m.body("cup").id][2] < -0.3, "parked under the table"
    assert max(xs) - min(xs) > 0.06 and max(ys) - min(ys) > 0.06
    assert "cube" in task.description and "marker" in task.description


def test_predicate_accepts_a_cube_resting_on_the_marker(task):
    task.reset(np.random.default_rng(0))
    t, _ = task.get_object_pose("target")
    set_cube(task, [t[0], t[1], 0.0025])
    ok, reason = task.success()
    assert ok and reason == "", reason
    # any face up counts as upright: lay the cube on a side face (its body z axis then points along world +x, so
    # the origin sits half an edge off the centre) and let it settle onto the marker
    set_cube(task, [t[0] - CUBE_EDGE / 2, t[1], 0.03], tilt_deg=90.0, axis=(0, 1, 0), settle_s=0.8)
    ok, reason = task.success()
    assert ok, reason


def test_predicate_rejects_each_failure_mode(task):
    task.reset(np.random.default_rng(0))
    assert task.success()[1].startswith("cube_off_target")
    t, _ = task.get_object_pose("target")
    set_cube(task, [t[0], t[1], 0.0025], tilt_deg=30.0, settle_s=0.0)
    assert task.success()[1].startswith("cube_tilted")
    set_cube(task, [t[0], t[1], 0.0025 + 0.03], settle_s=0.0)
    assert task.success()[1].startswith("cube_not_on_target")
    set_cube(task, [0.45, 0.0, -0.6], settle_s=0.0)
    assert task.success()[1] == "fell_off_table"
    set_cube(task, [t[0], t[1], 0.0025])
    task.robot.gripper_move(0.03).wait(3.0)
    assert task.success()[1].startswith("gripper_not_released")
    task.robot.gripper_move(0.08).wait(3.0)


def test_trajectory_criteria_release_height_and_drop(task):
    task.reset(np.random.default_rng(0))
    # release() called while holding the cube high above the marker -> released_<h>m_above_target
    t, _ = task.get_object_pose("target")
    task._was_grasped = True
    task._cube_grasped = lambda: True       # pretend the fingers hold it
    set_cube(task, [t[0], t[1], 0.08], settle_s=0.0)
    task.on_release()
    assert task._traj_fail.startswith("released_0.08m_above_target"), task._traj_fail
    # a free cube falling fast -> dropped_from
    del task._cube_grasped                  # back to the real contact check
    task.reset(np.random.default_rng(0))
    set_cube(task, [t[0], t[1], 0.30], settle_s=0.0)
    task.robot.data.qvel[task._cube_dadr + 2] = -1.0
    task.observe(task.robot)
    assert task._traj_fail.startswith("dropped_from"), task._traj_fail
    assert not task.success()[0]


def test_reference_skill_passes_honest(task):
    src = open(REF_SKILL).read()
    res = run_trials(task, src, 4, 0, verbose=False, honest_grasp=True)
    assert res["successes"] == 4, res["failure_modes"]


def test_scene_and_implementor_facts_mention_the_geometry(task):
    facts = task.scene_facts()
    assert "0.029" in facts and "table_z" in facts and "target" in facts
    imp = task.implementor_facts()
    assert set(imp) >= {"cube", "target", "cameras", "gripper"} and "blue" in imp["target"]


def test_zero_shot_loop_writes_the_skill_without_running_trials(tmp_path, monkeypatch):
    """--trials 0: one model call, the skill is saved, no sim trial is run, exit code 0."""
    from agent import loop as L
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    calls = {"n": 0}
    canned = "Analysis.\n```python\n" + open(REF_SKILL).read() + "```\n"

    def fake_complete(self, system, user, images=None):
        calls["n"] += 1
        assert "cube_on_target" in user and "get_object_pose" in user
        return {"text": canned, "usage": {"input_tokens": 10, "output_tokens": 5, "stop_reason": "end_turn"}}

    monkeypatch.setattr(L.LLM, "complete", fake_complete)
    ran = {"n": 0}
    monkeypatch.setattr(L, "run_trials", lambda *a, **k: ran.__setitem__("n", ran["n"] + 1))
    out = str(tmp_path / "zs")
    rc = L.main(["--task", "cube_on_target", "--trials", "0", "--max-iters", "1", "--honest-grasp", "--out", out])
    assert rc == 0 and calls["n"] == 1 and ran["n"] == 0
    skill = open(os.path.join(out, "iter_1", "skill.py")).read()
    assert "def run" in skill
    import json
    summary = json.load(open(os.path.join(out, "summary.json")))
    assert summary["zero_shot"] is True and summary["reached_target"] is False and summary["trials"] == 0
