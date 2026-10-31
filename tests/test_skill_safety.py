"""Per-move cap, reach check, move_down_until_contact, operator stop."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot as R  # noqa: E402
from agent import skills_api as S  # noqa: E402
from agent.runner import failure_mode, run_trial  # noqa: E402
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


def test_move_cap_rejects_long_moves_and_tells_the_agent_to_step(task):
    api = S.SkillAPI(task.robot, task)
    with pytest.raises(ValueError, match="exceeds the per-move cap.*break the path into steps"):
        api.move_ee([0.60, -0.30, 0.05], (1, 0, 0, 0))      # 0.61 m from home: a runaway command
    api.move_ee([0.185, 0.374, 0.10], (1, 0, 0, 0))         # 0.41 m: a normal home-to-workspace reach (cube nominal)
    with pytest.raises(ValueError, match="per-move cap"):
        api.move_ee_relative([0.0, 0.50, 0.0])
    loose = S.SkillAPI(task.robot, task, max_move_m=1.0)
    loose.move_ee([0.60, -0.30, 0.10], (1, 0, 0, 0))        # cap raised: allowed
    assert "0.45 m" in S.api_docs() and S.MAX_MOVE_M == 0.45


def test_reach_check_ends_trial_when_blocked(task):
    cup = task.robot.body_pos("cup")
    blocked = f"""
def run():
    move_ee([{cup[0]}, {cup[1]}, 0.40], (1, 0, 0, 0))   # waypoint keeps every move under the 0.30 m cap
    move_ee([{cup[0]}, {cup[1]}, 0.25])
    move_ee([{cup[0]}, {cup[1]}, 0.03])          # pads 2 cm below the rim: fine
    move_ee([{cup[0]}, {cup[1]}, -0.01])         # into the table: the palm hits the cup / fingers hit the table
"""
    r = run_trial(task, blocked, seed=0)
    assert r["reason"].startswith("move_not_reached_"), r["reason"]
    assert failure_mode(r["reason"]) == "move_not_reached"
    dist = float(r["reason"].split("_")[3].rstrip("m"))
    assert dist > 0.01


def test_move_down_until_contact_places_despite_wrong_scale_height(task):
    """The skill believes the scale top is 1 cm higher than it is; the contact search still places the cup."""
    skill = """
def run():
    cup, _ = get_object_pose('cup'); scale, _ = get_object_pose('scale')
    top_believed = scale[2] + 0.01 + 0.01        # 1 cm too high
    move_ee([cup[0], cup[1], 0.40], (1, 0, 0, 0)); move_ee([cup[0], cup[1], 0.25]); move_ee([cup[0], cup[1], cup[2] + 0.02]); grasp()
    move_ee([cup[0], cup[1], 0.25]); move_ee([scale[0], scale[1], 0.25])
    move_ee([scale[0], scale[1], top_believed + 0.045 + 0.02 + 0.02])   # cup base 2 cm above the believed top
    r = move_down_until_contact(0.06)
    if not r['contact']:
        raise RuntimeError('no contact')
    release()
    move_ee_relative([0, 0, 0.10])
"""
    r = run_trial(task, skill, seed=0, full_trace=True)
    assert r["success"], r["reason"]
    c = [x for x in r["trace"] if x["call"] == "move_down_until_contact"][0]
    assert c["result"]["contact"] is True
    assert 0.012 < c["result"]["travelled_m"] < 0.045, c["result"]      # margin + 1 cm height error, minus how low the cup sits in the hand
    # and without anything below, it travels the full distance and reports no contact
    task.reset(np.random.default_rng(0))                   # fresh clock: the trial above used most of the 60 s
    api = S.SkillAPI(task.robot, task, max_move_m=1.0)      # one long hop to free air is fine for this check
    api.move_ee([0.45, -0.3, 0.30], (1, 0, 0, 0))
    res = api.move_down_until_contact(0.05)
    assert res["contact"] is False and abs(res["travelled_m"] - 0.05) < 0.003


def test_ext_force_on_all_backends(task):
    assert np.allclose(R.FakeRobot(verbose=False).connect().ext_force(), 0)
    f_free = task.robot.ext_force()
    assert np.linalg.norm(f_free) < 0.5, "nothing touching the hand"
    api = S.SkillAPI(task.robot, task)
    cup = task.robot.body_pos("cup")
    api.move_ee([cup[0], cup[1], 0.40], (1, 0, 0, 0))
    api.move_ee([cup[0], cup[1], 0.25])
    api.move_ee([cup[0], cup[1], cup[2] + 0.02])
    api.grasp()
    api.move_ee([cup[0], cup[1], 0.25])
    f_held = task.robot.ext_force()
    assert abs(abs(f_held[2]) - 0.25 * 9.81) < 1.0, f"holding 250 g shows up as ~2.5 N: {f_held}"
    api.release()


def test_operator_stop_flag_ends_the_call(task):
    api = S.SkillAPI(task.robot, task)
    api.stop_requested = True
    with pytest.raises(S.OperatorStop):
        api.move_ee([0.45, -0.1, 0.30], (1, 0, 0, 0))


def test_real_mode_dry_run_still_passes(tmp_path, capsys):
    import agent.runner as runner
    skill = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent", "skills", "cup_on_scale_sonnet_v2_honest.py")
    rc = runner.main(["--skill", skill, "--real", "--fake", "--auto-score", "s", "--trials", "1",
                      "--log-dir", str(tmp_path), "--object-pose", "cup", "0.19,0.37,0.045",
                      "--object-pose", "scale", "-0.06,0.43,0.02", "--max-move-m", "1.0"])
    out = capsys.readouterr().out
    assert rc == 0 and "1/1 succeeded" in out
