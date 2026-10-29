"""--real mode of agent/runner.py exercised on FakeRobot (no robot, no franky, no mujoco needed)."""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent.real as real  # noqa: E402
import agent.runner as runner  # noqa: E402
from robot import FakeRobot  # noqa: E402

SKILL_V1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent", "skills", "cup_on_scale_sonnet_v1.py")


def write_skill(tmp_path, body: str) -> str:
    p = tmp_path / "skill.py"
    p.write_text(body)
    return str(p)


def base_args(tmp_path, skill: str, *extra: str):
    return ["--skill", skill, "--real", "--fake", "--auto-score", "s", "--trials", "2",
            "--log-dir", str(tmp_path / "logs"),
            "--object-pose", "cup", "0.47,-0.10,0.045", "--object-pose", "scale", "0.45,0.15,0.02",
            "--max-move-m", "1.0", *extra]


def test_real_without_robot_run_refuses(tmp_path, capsys, monkeypatch):
    skill = write_skill(tmp_path, "def run():\n    home()\n")
    calls = []
    monkeypatch.setattr(real, "make_robot", lambda args: _Spy(calls))
    rc = runner.main(["--skill", skill, "--real", "--trials", "1", "--log-dir", str(tmp_path),
                      "--object-pose", "cup", "0.47,-0.10,0.045"])
    out = capsys.readouterr().out
    assert rc == 2 and "refusing to connect" in out and "--robot-run" in out
    assert calls == [], "nothing may touch the robot without --robot-run"
    assert "cup" in out and "0.47" in out, "object poses are printed even when refusing"


class _Spy:
    def __init__(self, calls):
        self.calls = calls

    def __getattr__(self, name):
        def f(*a, **k):
            self.calls.append(name)
            raise AssertionError(f"robot.{name} called")
        return f


def test_parse_object_pose():
    n, p, q = real.parse_object_pose("cup", "0.47,-0.10,0.045")
    assert n == "cup" and np.allclose(p, [0.47, -0.10, 0.045]) and np.allclose(q, [0, 0, 0, 1])
    n, p, q = real.parse_object_pose("cup", "0.4, 0, 0.1, 0, 0, 2, 0")
    assert np.allclose(q, [0, 0, 1, 0]), "quaternion is normalised"
    for bad in ("0.4,0", "a,b,c", "1,2,3,4", "1,2,3,0,0,0,0"):
        with pytest.raises(ValueError):
            real.parse_object_pose("cup", bad)


def test_workspace_check():
    real.check_workspace([0.45, -0.1, 0.05])
    with pytest.raises(ValueError, match="below the table"):
        real.check_workspace([0.45, -0.1, -0.02])
    with pytest.raises(ValueError, match="from the base"):
        real.check_workspace([0.9, 0.3, 0.2])
    with pytest.raises(ValueError, match="above"):
        real.check_workspace([0.4, 0.0, 1.5])


def test_real_path_end_to_end_on_fakerobot(tmp_path, capsys):
    # the skill reads the cup before and after grasping; both reads must be the typed pose
    skill = write_skill(tmp_path, """
def run():
    c0, q0 = get_object_pose('cup')
    s, _ = get_object_pose('scale')
    move_ee([c0[0], c0[1], 0.25], (1, 0, 0, 0))
    move_ee([c0[0], c0[1], c0[2] + 0.005])
    grasp(30.0)
    move_ee([c0[0], c0[1], 0.22])
    c1, q1 = get_object_pose('cup')
    if not (np.allclose(c0, c1) and np.allclose(q0, q1)):
        raise RuntimeError('pose changed after grasp')
    if not np.allclose(c1, [0.47, -0.10, 0.045]):
        raise RuntimeError('not the typed pose')
    move_ee([s[0], s[1], 0.22]); release(); move_ee_relative([0, 0, 0.1]); sleep(0.05)
""")
    rc = runner.main(base_args(tmp_path, skill))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "[auto]" in out and "Arm will move to HOME" in out and "press Enter to start trial 2" in out
    assert "2/2 succeeded" in out
    run_dirs = [d for d in os.listdir(tmp_path / "logs") if d.startswith("real_") and d.endswith("_cup_on_scale")]
    assert len(run_dirs) == 1
    run_dir = tmp_path / "logs" / run_dirs[0]
    rows = list(csv.DictReader(open(run_dir / "results.csv")))
    assert [r["trial"] for r in rows] == ["1", "2"] and all(r["success"] == "1" for r in rows)
    assert set(rows[0]) == {"trial", "success", "reason", "duration_s", "errors"}
    state = list(csv.DictReader(open(run_dir / "trial_01_state.csv")))
    assert state and {"t", "t_rel", "trial", "ee_x", "ee_qw", "gripper_width", "errors"} <= set(state[0])
    assert float(state[-1]["gripper_width"]) > 0.07, "gripper re-opened by release()"


def test_real_path_failures_are_scored_automatically(tmp_path, capsys):
    below = write_skill(tmp_path, "def run():\n    move_ee([0.45, -0.1, -0.05])\n")
    rc = runner.main(base_args(tmp_path, below, "--trials", "1"))
    out = capsys.readouterr().out
    assert rc == 1 and "exception: ValueError: workspace" in out and "below the table" in out

    missing = write_skill(tmp_path, "def run():\n    get_object_pose('bottle')\n")
    rc = runner.main(base_args(tmp_path, missing, "--trials", "1"))
    out = capsys.readouterr().out
    assert rc == 1 and "KeyError" in out and "bottle" in out and "--object-pose" in out


def test_robot_errors_end_the_trial(tmp_path, capsys):
    skill = write_skill(tmp_path, "def run():\n    move_ee([0.45, -0.1, 0.2])\n    move_ee([0.45, -0.1, 0.1])\n")
    fake = FakeRobot(verbose=False)
    orig = fake.move_ee

    def move_then_fault(*a, **k):
        orig(*a, **k)
        fake._errors = True          # a reflex after the first move: get_state()['errors'] == 'fake_error'
    fake.move_ee = move_then_fault
    import argparse  # build args the way runner does, then inject the faulting FakeRobot
    ns = argparse.Namespace(skill=skill, task="cup_on_scale", trials=1, real=True, sim=False, seed=0, robot_run=False,
                            fake=True, ip="172.16.0.2", global_dyn=0.1, collision_nm=20.0, collision_n=20.0,
                            object_pose=[["cup", "0.47,-0.10,0.045"], ["scale", "0.45,0.15,0.02"]], auto_score="s",
                            log_dir=str(tmp_path / "logs"), max_move_m=1.0, reach_tol_m=0.01, reach_tol_deg=5.0)
    rc = real.run_real(ns, robot=fake)
    out = capsys.readouterr().out
    assert rc == 1 and "FAIL fake_error" in out


def test_sonnet_v1_skill_runs_on_fakerobot_and_rereads_typed_pose(tmp_path, capsys):
    rc = runner.main(base_args(tmp_path, SKILL_V1, "--trials", "1"))
    out = capsys.readouterr().out
    assert rc == 0, out
    run_dir = next(d for d in (tmp_path / "logs").iterdir())
    state = list(csv.DictReader(open(run_dir / "trial_01_state.csv")))
    # with the typed (not tracked) cup pose, off_z = 0.045 - 0.22 and the release height lands ~0.24 m
    zs = [float(r["ee_z"]) for r in state if r["ee_z"]]
    assert max(zs) > 0.2


def test_sim_cli_still_works(tmp_path, capsys):
    pytest.importorskip("mujoco")
    ref = os.path.join(os.path.dirname(SKILL_V1), "..", "reference_skill.py")
    rc = runner.main(["--skill", ref, "--sim", "--trials", "2"])   # reference skill respects the cap
    out = capsys.readouterr().out
    assert rc == 0 and "2/2 succeeded" in out
