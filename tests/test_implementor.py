"""Implementor mode: sandbox, camera API functions, capture hooks, runner/loop plumbing."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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


def test_implementor_sandbox_rejects_get_object_pose_and_allows_cv2(task):
    with pytest.raises(S.SkillSourceError, match="not available in implementor mode"):
        S.check_source("def run():\n    get_object_pose('cup')\n", mode="implementor")
    S.check_source("def run():\n    get_object_pose('cup')\n", mode="privileged")   # still fine there
    with pytest.raises(S.SkillSourceError):
        S.check_source("import cv2\ndef run(): pass\n", mode="privileged")
    S.check_source("import cv2\nimport numpy as np\ndef run(): pass\n", mode="implementor")
    api = S.SkillAPI(task.robot, task, mode="implementor")
    ns = S.make_namespace(api)
    assert "get_object_pose" not in ns and "get_rgbd" in ns and "pixel_to_base" in ns and "cv2" in ns
    run = S.load_skill("import cv2\ndef run():\n    return cv2.__version__ if False else 1\n", api) if False else None
    run = S.load_skill("import cv2\ndef run():\n    f = get_rgbd('shoulder')\n    return cv2.cvtColor(f['rgb'], cv2.COLOR_RGB2HSV).shape\n", api)
    assert run() == (720, 1280, 3)
    with pytest.raises(S.SkillSourceError):
        ns["__builtins__"]["__import__"]("os")
    docs = S.api_docs("implementor")
    assert "get_rgbd(cam)" in docs and "pixel_to_base(cam, u, v" in docs and "get_object_pose" not in docs


def test_pixel_to_base_through_api_and_captures(task):
    api = S.SkillAPI(task.robot, task, mode="implementor")
    with pytest.raises(RuntimeError, match="call get_rgbd"):
        api.pixel_to_base("wrist", 10, 10)
    cup = task.robot.body_pos("cup")
    api.move_ee([cup[0], cup[1], 0.30], (1, 0, 0, 0))
    f = api.get_rgbd("wrist")
    rgb = f["rgb"].astype(int)
    red = (rgb[..., 0] > 150) & (rgb[..., 1] < 90) & (rgb[..., 2] < 90)
    vs, us = np.nonzero(red)
    p = api.pixel_to_base("wrist", us.mean(), vs.mean())
    assert np.linalg.norm(p[:2] - cup[:2]) < 0.01 and abs(p[2] - 0.09) < 0.01
    p2 = api.pixel_to_base("wrist", us.mean(), vs.mean(), depth=float(np.nanmedian(f["depth"][vs, us])))
    assert np.linalg.norm(p2 - p) < 0.01
    with pytest.raises(ValueError):
        api.pixel_to_base("wrist", us.mean(), vs.mean(), depth=float("nan"))
    api.move_ee([cup[0], cup[1], cup[2] + 0.02])
    api.grasp()
    moments = [c["moment"] for c in api.captures]
    assert moments == ["first_move", "grasp"]
    for c in api.captures:
        assert set(c["frames"]) == {"shoulder", "wrist"} and c["frames"]["wrist"]["rgb"].shape == (720, 1280, 3)
    api.release()


def test_run_trial_implementor_keeps_captures_only_on_failure(task):
    bad = "def run():\n    get_rgbd('shoulder')\n    move_ee([0.19, 0.37, 0.25], (1, 0, 0, 0))\n"
    r = run_trial(task, bad, seed=0, mode="implementor")
    assert not r["success"] and [c["moment"] for c in r["captures"]] == ["first_move"]
    r = run_trial(task, "def run():\n    get_object_pose('cup')\n", seed=0, mode="implementor")
    assert r["reason"].startswith("exception: rejected source") and "implementor" in r["reason"]
    noisy = run_trial(task, bad, seed=0, mode="implementor", depth_noise=True)
    d = noisy["captures"][0]["frames"]["wrist"]["depth"]
    assert np.isnan(d).mean() > 0.02, "wrist depth outside 0.07-0.50 m is NaN with the noise model"
