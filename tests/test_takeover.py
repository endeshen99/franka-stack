"""Takeover mode: the Quest controller inside the robot server hands the arm from the policy to the human and back,
the recorder labels who drove, the bench swallows the policy's stale chunk, and the converter cuts the human
segments out as training episodes (correction data for the fine-tuning loop)."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import recorder as R  # noqa: E402
import teleop as T  # noqa: E402
from cameras import Cameras  # noqa: E402
from robot import HOME_Q, FakeRobot  # noqa: E402
from robot_server import Box, GuardedRobot, Takeover, attach_recorder  # noqa: E402

HAVE_PYARROW = importlib.util.find_spec("pyarrow") is not None
HAVE_BENCH = importlib.util.find_spec("inspect_robots") is not None


class Hand:
    """A right controller the test holds: ``grip`` / ``a`` / ``rj`` and a pose that jitters like a tracked one."""

    def __init__(self) -> None:
        self.pose = np.eye(4)
        self.pose[:3, 3] = [0.1, 1.2, -0.4]
        self.grip = self.a = self.rj = False
        self.rng = np.random.default_rng(0)

    def get(self):
        p = self.pose.copy()
        p[:3, 3] += self.rng.normal(0.0, 1e-5, size=3)
        return p, T._buttons(grip=self.grip, a=self.a, rj=self.rj)

    def close(self) -> None:
        pass


def _wait(cond, timeout=2.0, msg="condition"):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {msg}")


def _server(tmp_path):
    g = GuardedRobot(FakeRobot(verbose=False, servo_alpha=1.0).connect(), "fake", cameras=Cameras(dry_run=True), hz=200.0,
                     box=Box((0.20, 0.75), (-0.45, 0.45), (0.005, 0.70)))
    rec = attach_recorder(g, str(tmp_path / "eps"), hz=60.0)
    rec.verbose = False
    hand = Hand()
    tk = Takeover(g, hand, T.TeleopConfig(alpha=1.0, servo_hz=60.0, input_hz=120.0))
    tk.start()
    return g, rec, hand, tk


def test_grip_hands_the_arm_to_the_human_and_back_and_the_recorder_labels_both(tmp_path):
    g, rec, hand, tk = _server(tmp_path)
    try:
        assert tk.cfg.release_mode == "free" and tk.cfg.gripper_needs_clutch and tk.cfg.home_hold_s == 0
        g.record_start("pick up the cube", source="harness:pi05")
        q0 = np.array(g.state()["q"])
        r = g.servo_joints(q0 + 0.01)
        assert "takeover" not in r and not g.state()["takeover"]
        # A/B do nothing while the policy drives
        n_grasp = sum("gripper_grasp" in line for line in g.robot.log)
        hand.a = True; time.sleep(0.05); hand.a = False; time.sleep(0.15)
        assert sum("gripper_grasp" in line for line in g.robot.log) == n_grasp
        time.sleep(0.1)
        # squeeze: client ops refused, the controller moves the arm
        hand.grip = True
        _wait(lambda: g.state()["takeover"], msg="takeover")
        assert g.servo_joints(q0 + 0.02) == {"takeover": True, "clamped": False, "cmd_q": None}
        assert g.gripper(0.02)["takeover"] is True
        p_before = np.array(g.state()["ee_pos"])
        for _ in range(20):
            hand.pose[0, 3] += 0.004
            time.sleep(0.02)
        time.sleep(0.1)
        moved = float(np.linalg.norm(np.array(g.state()["ee_pos"]) - p_before))
        assert moved > 0.01, f"the human's hand did not move the arm ({moved * 1000:.1f} mm)"
        hand.a = True; time.sleep(0.05); hand.a = False
        _wait(lambda: sum("gripper_grasp" in line for line in g.robot.log) == n_grasp + 1, msg="grasp from the hand")
        with pytest.raises(RuntimeError):
            g.home()
        # release: hands straight back; the first client command is clamped from where the arm IS
        hand.grip = False
        _wait(lambda: not g.state()["takeover"], msg="hand-back")
        time.sleep(0.05)
        q_now = np.array(g.state()["q"])
        r = g.servo_joints(q_now + 0.3)
        assert "takeover" not in r and np.all(np.abs(np.array(r["cmd_q"]) - q_now) <= 0.1 + 1e-6)
        assert g.state()["takeover_count"] == 1
        time.sleep(0.05)
        s = g.record_stop(success=None)
        ep = R.load_episode(s["dir"])
        ctrl = ep["steps"]["control"]
        assert ctrl.dtype == np.int8 and set(np.unique(ctrl)) == {1, 2}
        segs = ep["meta"]["interventions"]
        assert len(segs) == 1 and segs[0][1] - segs[0][0] == ep["meta"]["human_steps"] > 10
        assert ctrl[0] == 1 and ctrl[-1] == 1 and ep["meta"]["control_start"] == "policy"
        who = [e["who"] for e in ep["events"] if e["kind"] == "control"]
        assert who == ["human", "policy"]
        assert np.isfinite(ep["steps"]["cmd_ee_pos"][segs[0][0] + 5]).all(), "the human's Cartesian targets were recorded"
        # joystick click: the client is asked to end the trial; homing clears the flag
        hand.rj = True
        _wait(lambda: g.state()["operator_stop"], msg="operator stop")
        hand.rj = False
        time.sleep(0.05)
        g.home()
        assert not g.state()["operator_stop"]
        # the teleop's own stop flag was consumed: a later grip still takes over
        hand.grip = True
        _wait(lambda: g.state()["takeover"], msg="second takeover")
        hand.grip = False
        _wait(lambda: not g.state()["takeover"], msg="second hand-back")
    finally:
        tk.stop()


def test_human_segments_split_the_selected_frames():
    from episodes_to_lerobot import human_segments
    control = np.array([1] * 10 + [2] * 20 + [1] * 5 + [2] * 3 + [1] * 2, dtype=np.int8)
    idx = np.arange(0, 40, 2)
    segs = human_segments(control, idx, min_frames=4)
    assert [(k, s[0], s[-1]) for k, s in segs] == [(0, 10, 28)]        # the 3-step takeover is too short
    assert human_segments(np.ones(40, dtype=np.int8), idx, 4) is None  # no takeover at all
    assert human_segments(control, idx, 100) == []                      # all too short


def _takeover_episode(tmp_path, n_policy=30, n_human=40):
    robot = FakeRobot(verbose=False).connect()
    rec = R.EpisodeRecorder(str(tmp_path / "eps"), robot=robot, frame_source=R.frames_from_cameras(Cameras(dry_run=True)),
                            hz=60.0, backend="fake", verbose=False)
    rec.set_control("policy")
    d = rec.start("pick up the cube")
    T_ = robot.get_state()["ee_pose"].copy()
    for who, n in (("policy", n_policy), ("human", n_human), ("policy", n_policy)):
        rec.set_control(who)
        for _ in range(n):
            T_[0, 3] += 0.001
            robot.servo(T_)
            rec.set_command(ee_pose=T_)
            time.sleep(1 / 60)
    rec.stop(success=None)
    return d


@pytest.mark.skipif(not HAVE_PYARROW, reason="pyarrow (harness venv) needed for the LeRobot conversion")
def test_conversion_keeps_only_the_human_segment_of_a_takeover_episode(tmp_path):
    from episodes_to_lerobot import convert
    _takeover_episode(tmp_path)
    s = convert(str(tmp_path / "eps"), str(tmp_path / "ds"), fps=15.0, frames_mode="human", min_segment_frames=5, verbose=False)
    rows = [json.loads(l) for l in open(tmp_path / "ds" / "meta" / "episodes.jsonl")]
    assert s["episodes"] == 1 and rows[0]["control"] == "human" and rows[0]["segment"] == 0
    a, b = rows[0]["source_steps"]
    ep = R.load_episode(R.list_episodes(str(tmp_path / "eps"))[0])
    assert (ep["steps"]["control"][a:b] == 2).all() and 5 <= rows[0]["length"] <= 12
    info = json.load(open(tmp_path / "ds" / "meta" / "info.json"))
    assert info["franka_stack"]["frames"] == "human" and info["total_frames"] == rows[0]["length"]
    # the same episode converted whole keeps every frame
    s2 = convert(str(tmp_path / "eps"), str(tmp_path / "ds_all"), fps=15.0, verbose=False)
    assert s2["frames"] > s["frames"] and json.loads(open(tmp_path / "ds_all" / "meta" / "episodes.jsonl").readline())["control"] == "all"


# ----- the bench side ----------------------------------------------------------------------------------------------
class FakeLink:
    """robot_server over the wire, scripted: ``takeover`` / ``operator_stop`` flip what state() and the ops report."""

    def __init__(self) -> None:
        self.q = HOME_Q.copy()
        self.takeover = self.operator_stop = False
        self.calls = []

    def connected(self):
        return True

    def connect(self):
        return self

    def close(self):
        pass

    def call(self, op, **args):
        self.calls.append(op)
        if op == "state":
            return {"q": self.q.tolist(), "dq": [0.0] * 7, "ee_pos": [0.4, 0.0, 0.3], "ee_quat": [1.0, 0.0, 0.0, 0.0],
                    "gripper_width": 0.08, "f_ext": [0.0] * 3, "has_errors": False, "errors": "", "clamp_count": 0,
                    "takeover": self.takeover, "operator_stop": self.operator_stop, "time": time.time()}
        if op == "servo_joints":
            if self.takeover:
                return {"takeover": True, "clamped": False, "cmd_q": None}
            self.q = np.asarray(args["q"], dtype=float)
            return {"clamped": False, "cmd_q": list(self.q)}
        if op == "home":
            return self.call("state")
        return {}

    def frames(self, cameras=None, sizes=None, with_depth=False):
        img = np.zeros((360, 640, 3), np.uint8)
        return {c: (img, time.time()) for c in (cameras or ("shoulder", "wrist"))}


@pytest.mark.skipif(not HAVE_BENCH, reason="inspect_robots (harness venv) needed for the embodiment")
def test_embodiment_swallows_the_stale_chunk_around_a_takeover_and_ends_on_the_joystick():
    from inspect_robots.types import Action
    from inspect_robots.scene import Scene
    from franka_bench.embodiment import FrankaEmbodiment
    link = FakeLink()
    emb = FrankaEmbodiment(mode="joint", backend="fake", attended=False, hz=200.0, link=link)
    emb.reset(Scene(id="s", instruction="pick"))
    act = lambda d: Action(data=np.concatenate([HOME_Q + d, [0.0]]))  # noqa: E731
    r = emb.step(act(0.01))
    assert np.allclose(link.q, HOME_Q + 0.01) and "takeover" not in r.info
    link.takeover = True
    r = emb.step(act(0.02))                             # refused by the server: learnt from the op's reply
    assert r.info["takeover"] is True and r.info["takeovers"] == 1 and np.allclose(link.q, HOME_Q + 0.01)
    link.calls.clear()
    r = emb.step(act(0.03))                             # known takeover: nothing is sent, only state is read
    assert "servo_joints" not in link.calls and r.info["takeover"] is True
    link.q = HOME_Q + 0.5                               # the human moved the arm
    link.takeover = False
    link.calls.clear()
    r = emb.step(act(0.04))                             # stale: 0.46 rad from the arm -> dropped
    assert "servo_joints" not in link.calls and np.allclose(link.q, HOME_Q + 0.5) and r.info["takeover"] is False
    r = emb.step(act(0.52))                             # fresh: within reach -> sent
    assert np.allclose(link.q, HOME_Q + 0.52) and r.info["resume_dropped"] == 1
    link.operator_stop = True
    r = emb.step(act(0.53))
    assert r.truncated and r.termination_reason == "operator_stop" and "stop" in link.calls


def test_takeover_latch_keeps_the_orientation_the_policy_left(tmp_path):
    """4-DOF takeover: the held orientation is the arm's at the grip, not the session's first latch (home)."""
    g, rec, hand, tk = _server(tmp_path)
    try:
        assert tk.cfg.orientation_hold == "latch"
        hand.grip = True
        _wait(lambda: g.state()["takeover"], msg="first takeover (home orientation)")
        hand.grip = False
        _wait(lambda: not g.state()["takeover"], msg="hand-back")
        # the policy tilts the hand 15 deg about y, then the human grips again
        from robot import HOME_POSE, rotvec_to_matrix
        T_ = HOME_POSE.copy()
        T_[:3, :3] = rotvec_to_matrix(np.array([0.0, np.radians(15.0), 0.0])) @ T_[:3, :3]
        g.robot.servo(T_)
        time.sleep(0.05)
        R_before = np.asarray(g.robot.get_state()["ee_pose"])[:3, :3].copy()
        hand.grip = True
        _wait(lambda: g.state()["takeover"], msg="second takeover")
        time.sleep(0.3)
        R_after = np.asarray(g.robot.get_state()["ee_pose"])[:3, :3]
        angle = np.degrees(np.arccos(np.clip((np.trace(R_after @ R_before.T) - 1) / 2, -1, 1)))
        assert angle < 1.0, f"the grip rotated the hand by {angle:.1f} deg (snap back to the session's first latch)"
        assert np.allclose(tk.tp.s.hold_R, R_before, atol=1e-6)
        hand.grip = False
        _wait(lambda: not g.state()["takeover"], msg="hand-back 2")
    finally:
        tk.stop()


def test_takeover_checks_measure_and_apply_a_yawed_headset_frame(tmp_path):
    """The server runs teleop's tracking + alignment checks before serving; a yawed frame is corrected (the arm untouched)."""
    import contextlib, io
    g = GuardedRobot(FakeRobot(verbose=False, servo_alpha=1.0).connect(), "fake", cameras=Cameras(dry_run=True), hz=200.0,
                     box=Box((0.20, 0.75), (-0.45, 0.45), (0.005, 0.70)))
    ctrl = T.ScriptedCheckController(reaction_s=0.1, axis_map=T.BESIDE_AXIS_MAP, frame_yaw_deg=40.0)
    tk = Takeover(g, ctrl, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0))
    T.AlignmentCheck.COUNTDOWN_S = 0.0
    T.TrackingCheck.COUNTDOWN_S = 0.0
    tk.start()
    try:
        log0 = len(g.robot.log)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = tk.run_checks(timeout=8.0, attempts=1)
        assert ok, buf.getvalue()
        assert abs(np.degrees(tk.cfg.headset_yaw) + 40.0) < 3.0
        assert not any("servo" in line for line in g.robot.log[log0:]), "the checks commanded the arm"
        assert not g.state()["takeover"]
    finally:
        tk.stop()
