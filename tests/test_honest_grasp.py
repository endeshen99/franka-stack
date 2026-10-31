"""honest-grasp mode (pose freeze between grasp and release) and the gripper API functions."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot as R  # noqa: E402
from agent import skills_api as S  # noqa: E402
from agent.runner import run_trial  # noqa: E402
from sim.sim_robot import SimRobot  # noqa: E402
from tasks import make_task  # noqa: E402


@pytest.fixture(scope="module")
def sim():
    r = SimRobot(verbose=False).connect(relative_dynamics_factor=1.0)
    yield r
    r.close()


@pytest.fixture
def task(sim):
    t = make_task("cup_on_scale", sim)
    t.reset(np.random.default_rng(0))
    return t


def lift_cup(api: S.SkillAPI):
    cup, _ = api.get_object_pose("cup")
    api.move_ee([cup[0], cup[1], cup[2] + 0.12], (1, 0, 0, 0))
    api.move_ee([cup[0], cup[1], cup[2] + 0.02])
    ok = api.grasp()
    api.move_ee([cup[0], cup[1], 0.25])
    return cup, ok


def test_default_mode_reports_live_pose_after_lift(task):
    api = S.SkillAPI(task.robot, task, max_move_m=1.0)
    cup0, ok = lift_cup(api)
    assert ok and api.is_grasped()
    cup1, _ = api.get_object_pose("cup")
    assert cup1[2] > cup0[2] + 0.15, "privileged: the live pose follows the hand"


def test_honest_mode_freezes_pose_until_release(task):
    api = S.SkillAPI(task.robot, task, honest_grasp=True, max_move_m=1.0)
    cup0, ok = lift_cup(api)
    assert ok
    cup1, q1 = api.get_object_pose("cup")
    assert np.allclose(cup1, cup0, atol=1e-6), "frozen at the grasp-time observation"
    scale, _ = api.get_object_pose("scale")
    assert np.allclose(scale, task.get_object_pose("scale")[0]), "other objects frozen too (they did not move)"
    live = task.get_object_pose("cup")[0]
    assert live[2] > cup0[2] + 0.15, "the sim cup really is up in the hand"
    api.move_ee([cup0[0], cup0[1], cup0[2] + 0.025])        # set it down (dropped from 20 cm it may topple)
    api.release()
    assert not api.is_grasped()
    task.robot.step(1.0)
    cup2, _ = api.get_object_pose("cup")
    assert np.allclose(cup2, task.get_object_pose("cup")[0]), "live again after release"
    assert abs(cup2[2] - 0.045) < 0.01, "the dropped cup is back on the table"


def test_gripper_functions_on_sim(task):
    api = S.SkillAPI(task.robot, task, max_move_m=1.0)
    assert not api.is_grasped()
    assert abs(api.get_gripper_width() - 0.08) < 2e-3
    cup, _ = api.get_object_pose("cup")
    api.move_ee([cup[0], cup[1], cup[2] + 0.12], (1, 0, 0, 0))
    api.move_ee([cup[0], cup[1], cup[2] + 0.02])
    assert api.grasp() is True and api.is_grasped() is True
    assert abs(api.get_gripper_width() - 0.057) < 0.006, "6 cm cup between the pads"
    api.release()
    assert api.is_grasped() is False and api.get_gripper_width() > 0.075
    # closing on nothing (hand lifted clear of the cup first): width ends near 0
    api.move_ee([cup[0], cup[1], 0.25])
    assert isinstance(api.grasp(), bool)
    assert api.get_gripper_width() < 0.01


def test_gripper_functions_on_fakerobot():
    class T:
        object_names = ["cup"]
        time_limit_s = 60.0

        def elapsed(self):
            return 0.0

        def get_object_pose(self, name):
            return np.array([0.4, 0.0, 0.045]), np.array([0, 0, 0, 1.0])

    fake = R.FakeRobot(verbose=False).connect()
    api = S.SkillAPI(fake, T(), honest_grasp=True)
    assert api.get_gripper_width() == pytest.approx(0.08) and api.is_grasped() is False
    ok = api.grasp()
    assert ok is True and api.is_grasped() is True and api.get_gripper_width() < 1e-6
    api.release()
    assert api.is_grasped() is False and api.get_gripper_width() == pytest.approx(0.08)


def test_sandbox_exposes_new_functions_and_docs(task):
    ns = S.make_namespace(S.SkillAPI(task.robot, task))
    assert callable(ns["get_gripper_width"]) and callable(ns["is_grasped"])
    docs = S.api_docs()
    assert "get_gripper_width() -> float" in docs and "is_grasped() -> bool" in docs


def test_run_trial_threads_honest_flag(task):
    src = """
def run():
    cup, _ = get_object_pose('cup')
    move_ee([cup[0], cup[1], cup[2] + 0.12], (1, 0, 0, 0)); move_ee([cup[0], cup[1], cup[2] + 0.02]); grasp()
    move_ee([cup[0], cup[1], 0.25])
    c, _ = get_object_pose('cup')
    if c[2] > 0.1:
        raise RuntimeError('saw the cup move with the hand')
    release()
"""
    r = run_trial(task, src, seed=0, honest_grasp=True, safety={"max_move_m": 1.0})
    assert not r["reason"].startswith("exception"), r["reason"]
    r = run_trial(task, src, seed=0, honest_grasp=False, safety={"max_move_m": 1.0})
    assert r["reason"] == "exception: RuntimeError: saw the cup move with the hand"
