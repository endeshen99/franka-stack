"""Task reset/predicate, sandbox, and the reference skill through the runner. Headless, no LLM."""
from __future__ import annotations

import math
import os
import re
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot as R  # noqa: E402
from agent import skills_api as S  # noqa: E402
from agent.runner import failure_mode, run_trial, run_trials  # noqa: E402
from sim.sim_robot import SimRobot  # noqa: E402
from tasks import make_task  # noqa: E402
from tasks.cup_on_scale import CUP_X, CUP_Y, SCALE_CENTER, CupOnScale  # noqa: E402  (CUP_X/CUP_Y: workspace frame)

REF_SKILL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent", "reference_skill.py")


@pytest.fixture(scope="module")
def sim():
    r = SimRobot(verbose=False).connect(relative_dynamics_factor=1.0)
    yield r
    r.close()


@pytest.fixture
def task(sim):
    return make_task("cup_on_scale", sim)


def set_cup(task: CupOnScale, pos, tilt_deg=0.0, axis=(1, 0, 0)):
    d, a = task.robot.data, task._cup_qadr
    d.qpos[a:a + 3] = pos
    h = math.radians(tilt_deg) / 2
    ax = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    d.qpos[a + 3:a + 7] = [math.cos(h), *(math.sin(h) * ax)]
    d.qvel[task._cup_dadr:task._cup_dadr + 6] = 0
    mujoco.mj_forward(task.robot.model, d)


def test_reset_samples_within_ranges(task):
    rng = np.random.default_rng(1)
    xs, ys = [], []
    for _ in range(30):
        task.reset(rng)
        p, q = task.get_object_pose("cup")
        w = R.base_to_workspace(p)                 # the reset box is axis-aligned with the workspace frame
        xs.append(w[0]); ys.append(w[1])
        assert CUP_X[0] - 1e-6 <= w[0] <= CUP_X[1] + 1e-6 and CUP_Y[0] - 1e-6 <= w[1] <= CUP_Y[1] + 1e-6
        assert R.TABLE_X[0] < p[0] < R.TABLE_X[1] and R.TABLE_Y[0] < p[1] < R.TABLE_Y[1], "on the real table rectangle"
        assert abs(p[2] - 0.045) < 2e-3, "upright on the table"
        st = task.robot.get_state()
        assert np.allclose(st["q"], R.HOME_Q, atol=5e-3) and st["gripper_width"] > 0.079
        sp, _ = task.get_object_pose("scale")
        assert np.allclose(sp, SCALE_CENTER)
        assert task.elapsed() < 1e-9
    assert max(xs) - min(xs) > 0.05 and max(ys) - min(ys) > 0.03, "distribution is actually sampled"
    assert "cup" in task.description and "scale" in task.description


def test_predicate_accepts_hand_placed_success(task):
    task.reset(np.random.default_rng(0))
    set_cup(task, [SCALE_CENTER[0], SCALE_CENTER[1], 0.02 + 0.045])
    task.robot.step(0.5)
    ok, reason = task.success()
    assert ok and reason == "", reason


def test_predicate_rejects_each_failure_mode(task):
    rng = np.random.default_rng(0)
    task.reset(rng)                                   # cup on the table, not on the scale
    assert task.success()[1].startswith("cup_off_target")
    set_cup(task, [SCALE_CENTER[0], SCALE_CENTER[1], 0.02 + 0.045], tilt_deg=20)
    assert task.success()[1].startswith("cup_tilted")
    set_cup(task, [SCALE_CENTER[0], SCALE_CENTER[1], 0.02 + 0.045 + 0.03])   # hovering 3 cm above
    assert task.success()[1].startswith("cup_not_on_scale")
    set_cup(task, [0.45, 0.0, -0.5])
    assert task.success()[1] == "fell_off_table"
    task.reset(rng)
    set_cup(task, [SCALE_CENTER[0], SCALE_CENTER[1], 0.02 + 0.045])
    task.robot.gripper_grasp(0.0).wait(3.0)             # fingers closed on nothing
    task.robot.step(0.5)
    assert task.success()[1].startswith("gripper_not_released")


def test_predicate_still_grasped_and_timeout_and_exception(task):
    still = """
def run():
    cup, _ = get_object_pose("cup")
    scale, _ = get_object_pose("scale")
    move_ee([cup[0], cup[1], cup[2] + 0.12], (1, 0, 0, 0))
    move_ee([cup[0], cup[1], cup[2] + 0.02])
    grasp()
    move_ee([scale[0], scale[1], 0.01 + 0.045 + 0.02 + 0.03])   # hold the cup 3 cm above the scale, do not release
"""
    r = run_trial(task, still, seed=0, safety={"max_move_m": 1.0})
    assert r["reason"] == "still_grasped", r["reason"]
    r = run_trial(task, "def run():\n    sleep(70)\n", seed=0)
    assert r["reason"] == "timeout" and r["sim_time"] >= 60
    r = run_trial(task, "def run():\n    raise ValueError('boom')\n", seed=0)
    assert r["reason"] == "exception: ValueError: boom"
    r = run_trial(task, "def run():\n    move_ee([2.0, 0, 0.5])\n", seed=0, safety={"max_move_m": 1.0})
    assert r["reason"].startswith("exception: ValueError")
    assert failure_mode("cup_off_target_0.07m") == "cup_off_target"
    assert failure_mode("exception: ValueError: x") == "exception_ValueError"


@pytest.mark.parametrize("src", [
    "import os\ndef run(): pass",
    "from subprocess import run\ndef run(): pass",
    "def run():\n    __import__('os')",
    "def run():\n    ().__class__",
    "def run():\n    open('x')",
    "def run():\n    eval('1')",
    "import numpy as np\nimport sys\ndef run(): pass",
    "x = 1",                       # no run()
    "def run(:\n  pass",           # syntax error
])
def test_sandbox_rejects(src):
    with pytest.raises(S.SkillSourceError):
        S.check_source(src)


def test_sandbox_allows_math_numpy_and_hides_everything_else(task):
    src = "import math\nimport numpy as np\ndef run():\n    return math.pi, np.zeros(3), get_ee_pose()[0]\n"
    api = S.SkillAPI(task.robot, task)
    run = S.load_skill(src, api)
    pi, z, p = run()
    assert pi == math.pi and z.shape == (3,) and p.shape == (3,)
    ns = S.make_namespace(api)
    assert "robot" not in ns and "mujoco" not in ns and "open" not in ns["__builtins__"]
    with pytest.raises(S.SkillSourceError):
        S.load_skill("def run():\n    import os\n", api)
    with pytest.raises(S.SkillSourceError):   # runtime import guard too
        ns["__builtins__"]["__import__"]("os")


def test_reference_skill_passes(task):
    src = open(REF_SKILL).read()
    res = run_trials(task, src, n=20, seed0=0, verbose=False)
    assert res["successes"] >= 18, res["failure_modes"]


def test_trajectory_criteria_release_height_and_drop(task):
    high = """
def run():
    cup, _ = get_object_pose("cup"); scale, _ = get_object_pose("scale")
    move_ee([cup[0], cup[1], cup[2] + 0.12], (1, 0, 0, 0)); move_ee([cup[0], cup[1], cup[2] + 0.02]); grasp()
    move_ee([cup[0], cup[1], 0.25]); move_ee([scale[0], scale[1], 0.25])
    move_ee([scale[0], scale[1], 0.02 + 0.045 + 0.02 + 0.10]); release()     # cup base 10 cm above the scale
"""
    r = run_trial(task, high, seed=0, safety={"max_move_m": 1.0})
    m = re.fullmatch(r"released_([-\d.]+)m_above_scale", r["reason"])
    assert m and 0.07 < float(m.group(1)) < 0.12, r["reason"]
    # a free fall that is not a release(): knock the held cup loose by opening early is covered above, so
    # simulate a drop directly: lift the free cup and let it fall during the settle second
    task.reset(np.random.default_rng(0))
    set_cup(task, [SCALE_CENTER[0], SCALE_CENTER[1], 0.02 + 0.045 + 0.15])
    task.robot.step_callback = task.observe
    task.robot.step(0.6)
    task.robot.step_callback = None
    ok, reason = task.success()
    assert not ok and reason.startswith("dropped_from_"), reason
    assert task.peak_fall_speed > 0.3
    # v2 (8 mm release) stays under the fall-speed limit
    r = run_trial(task, open(os.path.join(os.path.dirname(REF_SKILL), "skills", "cup_on_scale_sonnet_v2_honest.py")).read(),
                  seed=0, honest_grasp=True, safety={"max_move_m": 1.0})
    assert r["success"], r["reason"]
