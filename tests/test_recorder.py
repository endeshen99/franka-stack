"""Episode recording (recorder.py) through teleop and the robot server, replay planning, LeRobot conversion. No hardware."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import recorder as R  # noqa: E402
import teleop as T  # noqa: E402
from cameras import Cameras  # noqa: E402
from robot import HOME_POSE, FakeRobot  # noqa: E402
from scripts.robot_server import Box, GuardedRobot, attach_recorder  # noqa: E402
from scripts import replay_episode as RP  # noqa: E402

HAVE_PYARROW = importlib.util.find_spec("pyarrow") is not None


def _fake_recorder(tmp_path, hz=60.0, cameras=True):
    robot = FakeRobot(verbose=False).connect()
    src = R.frames_from_cameras(Cameras(dry_run=True)) if cameras else None
    rec = R.EpisodeRecorder(str(tmp_path / "eps"), robot=robot, frame_source=src, hz=hz, backend="fake", verbose=False)
    return robot, rec


def _drive(robot, rec, n=30, dt=1 / 60, grasp_at=10):
    T_ = HOME_POSE.copy()
    for i in range(n):
        T_[0, 3] += 0.002
        robot.servo(T_)
        rec.set_command(ee_pose=T_)
        if i == grasp_at:
            robot.gripper_grasp(0.0, force=30)
            rec.set_command(gripper=0.0, grasp=True)
        time.sleep(dt)


def test_recorder_writes_steps_videos_events_and_meta(tmp_path):
    robot, rec = _fake_recorder(tmp_path)
    assert not rec.recording and rec.status()["recording"] is False
    d = rec.start("pick up the red cube", subtask="grasp", note="first")
    assert rec.recording and rec.status()["task"] == "pick up the red cube"
    _drive(robot, rec)
    s = rec.stop(success=True, note="clean")
    assert s["dir"] == d and s["success"] is True and s["start_state"] == "reset" and s["n_steps"] >= 15
    ep = R.load_episode(d)
    st, m = ep["steps"], ep["meta"]
    n = m["n_steps"]
    assert m["format"] == R.FORMAT and m["task"] == "pick up the red cube" and m["subtask"] == "grasp"
    assert m["note"] == "first | clean" and m["source"] == "teleop" and m["backend"] == "fake" and m["robot"] == "FakeRobot"
    assert st["q"].shape == (n, 7) and st["ee_quat"].shape == (n, 4) and st["cmd_ee_pos"].shape == (n, 3)
    assert np.isnan(st["cmd_q"]).all(), "a Cartesian episode has no joint commands"
    assert np.isfinite(st["cmd_ee_pos"][-1]).all() and st["cmd_age_s"][-1] < 0.5
    assert set(np.unique(st["cmd_grasp"])) <= {-1, 1} and st["cmd_grasp"][-1] == 1 and st["cmd_gripper"][-1] == 0.0
    assert [e["kind"] for e in ep["events"]] == ["gripper"] and ep["events"][0]["grasp"] is True
    assert sorted(m["cameras"]) == ["shoulder", "wrist"]
    assert m["cameras"]["shoulder"]["width"] == 640 and m["cameras"]["shoulder"]["height"] == 360
    assert m["cameras"]["wrist"]["width"] == 640 and m["cameras"]["wrist"]["height"] == 480
    for cam in ("shoulder", "wrist"):
        frames = list(R.read_video(os.path.join(d, cam + ".avi")))
        assert len(frames) == n, "one video frame per step"
        assert frames[0].shape == (m["cameras"][cam]["height"], m["cameras"][cam]["width"], 3)
        assert st[f"frame_new_{cam}"].shape == (n,) and st[f"frame_ts_{cam}"].shape == (n,)
    assert "ep_" in R.summarize(ep) and "success=True" in R.summarize(ep)
    assert R.list_episodes(str(tmp_path / "eps")) == [d]


def test_start_state_follows_homing_and_discard_removes_the_directory(tmp_path):
    robot, rec = _fake_recorder(tmp_path, cameras=False)
    d1 = rec.start("a")
    time.sleep(0.05)
    assert rec.stop()["start_state"] == "reset", "the first episode after start-up counts as a reset"
    d2 = rec.start("a")
    time.sleep(0.05)
    assert rec.stop()["start_state"] == "continued", "no homing since the last episode"
    rec.mark_reset()
    assert rec.start("b", start_state="continued") and rec.stop()["start_state"] == "continued", "explicit wins"
    rec.mark_reset()
    d4 = rec.start("b")
    time.sleep(0.05)
    with pytest.raises(RuntimeError):
        rec.start("c")
    assert rec.discard() == os.path.basename(d4) and not os.path.exists(d4)
    assert rec.discard() is None
    with pytest.raises(RuntimeError):
        rec.stop()
    with pytest.raises(ValueError):
        rec.start("")
    with pytest.raises(ValueError):
        rec.start("x", start_state="weird")
    assert os.path.isdir(d1) and os.path.isdir(d2) and len(rec.episodes) == 3


def test_recorder_without_cameras_records_state_only(tmp_path):
    robot, rec = _fake_recorder(tmp_path, cameras=False)
    d = rec.start("state only")
    _drive(robot, rec, n=10)
    rec.stop(success=False)
    ep = R.load_episode(d)
    assert ep["meta"].get("cameras", {}) == {} and ep["meta"]["success"] is False
    assert not [f for f in os.listdir(d) if f.endswith(".avi")]


class _Ctrl:
    def __init__(self):
        self.pose = np.eye(4)
        self.buttons = {"A": False, "B": False, "RJ": False, "RG": False, "RTr": False, "rightTrig": (0.0,)}

    def get(self):
        return self.pose.copy(), dict(self.buttons)

    def close(self):
        pass


def test_teleop_reports_served_targets_and_gripper_taps_to_the_recorder(tmp_path):
    robot = FakeRobot(verbose=False).connect()
    rec = R.EpisodeRecorder(str(tmp_path / "eps"), robot=robot, frame_source=None, hz=60.0, backend="fake", verbose=False)
    ctrl = _Ctrl()
    cfg = T.TeleopConfig(alpha=1.0)
    cfg.workspace_yaw, cfg.axis_map = 0.0, T.BESIDE_AXIS_MAP
    tp = T.Teleop(robot, ctrl, cfg, verbose=False, recorder=rec)
    tp.cfg.ctrl_jump_m = tp.cfg.ctrl_jump_deg = 0.0
    robot.gripper_wait = lambda timeout=None: True
    assert "no task" in tp.record_command("r")
    assert tp.record_command("t pick up the red cube").endswith("'pick up the red cube'")
    assert tp.record_command("u grasp") and tp.subtask == "grasp"
    msg_r = tp.record_command("r")
    assert "REC #1 this session" in msg_r and "[record] recording ->" in msg_r
    assert rec.recording and tp.record_command("?") == tp.RECORD_HELP
    t = 1000.0
    ctrl.buttons["RG"] = True
    tp._input_step(t)                                    # latch
    for i in range(1, 8):
        ctrl.pose[:3, 3] = [0.0, 0.0, -0.01 * i]           # hand forward
        tp._input_step(t + 0.016 * i)
        tp._servo_tick()
        time.sleep(0.02)
    ctrl.buttons["RG"] = False
    tp._input_step(t + 0.2)
    tp._servo_tick()                                     # the tick after the release stamps clutch=0
    time.sleep(0.05)
    ctrl.buttons["A"] = True
    tp._input_step(t + 0.3)
    ctrl.buttons["A"] = False
    tp._input_step(t + 0.35)                             # tap = grasp
    time.sleep(0.05)
    assert tp.record_command("n cube between the fingers").startswith("[record] noted")
    msg = tp.record_command("d")
    assert msg.startswith("[record] saved") and "success=True" in msg and not rec.recording
    ep = R.load_episode(rec.episodes[-1]["dir"])
    st = ep["steps"]
    assert ep["meta"]["task"] == "pick up the red cube" and ep["meta"]["subtask"] == "grasp"
    served = ~np.isnan(st["cmd_ee_pos"]).any(axis=1)
    assert served.any(), "the servo ticks reported their Cartesian targets"
    assert st["cmd_ee_pos"][served][-1][0] > HOME_POSE[0, 3], "the target moved forward (+x) with the hand"
    kinds = [e["kind"] for e in ep["events"]]
    assert kinds.count("gripper") == 1 and "note" in kinds
    assert st["cmd_grasp"][-1] == 1 and st["cmd_gripper"][-1] == 0.0
    assert st["clutch"].dtype == np.int8 and (st["clutch"] == 1).any() and st["clutch"][-1] == 0, "clutch column follows the grip"
    assert tp.record_command("x") == "[record] not recording"
    assert tp.record_command("c").startswith("[record] the next episode")
    tp.record_command("r")
    assert rec.status()["recording"]
    msg_f = tp.record_command("f")
    assert "[record] saved" in msg_f and "#2 this session" in msg_f and rec.episodes[-1]["start_state"] == "continued"
    assert rec.episodes[-1]["success"] is False
    tp.shutdown()


def test_robot_server_records_commands_from_every_op_and_homing_marks_a_reset(tmp_path):
    g = GuardedRobot(FakeRobot(verbose=False, servo_alpha=1.0).connect(), "fake", cameras=Cameras(dry_run=True), hz=200.0,
                     box=Box((0.20, 0.75), (-0.45, 0.45), (0.005, 0.70)))
    rec = attach_recorder(g, str(tmp_path / "eps"), hz=60.0)
    rec.verbose = False
    assert g.record_status() == {"enabled": True, "recording": False, "episodes": 0, "root": rec.root}
    r = g.dispatch("record_start", {"task": "pick up the cube", "source": "harness:pi05", "extra": {"scene": "s1"}})
    assert r["recording"] and os.path.isdir(r["dir"])
    q0 = np.array(g.state()["q"])
    for i in range(6):
        g.servo_joints(q0 + 0.01 * (i + 1))
    g.gripper(0.03)
    time.sleep(0.05)
    s = g.dispatch("record_stop", {"success": None, "note": "max_wall_seconds"})
    assert s["n_steps"] > 0 and s["success"] is None
    ep = R.load_episode(s["dir"])
    st, m = ep["steps"], ep["meta"]
    assert m["source"] == "harness:pi05" and m["scene"] == "s1" and m["server"]["hz"] == 200.0 and m["note"] == "max_wall_seconds"
    assert np.isfinite(st["cmd_q"][-1]).all() and np.isnan(st["cmd_ee_pos"][-1]).all(), "a joint-driven episode"
    assert st["cmd_gripper"][-1] == 0.03 and st["cmd_grasp"][-1] == 1 and sorted(m["cameras"]) == ["shoulder", "wrist"]
    assert m["start_state"] == "reset"
    # a Cartesian episode after no homing: continued; after home(): reset
    g.record_start("again")
    g.servo_pose(HOME_POSE[:3, 3] + [0.01, 0, 0], [0, 0, 0, 1])
    time.sleep(0.03)
    s2 = g.record_stop(success=True)
    assert s2["start_state"] == "continued"
    st2 = R.load_episode(s2["dir"])["steps"]
    assert np.isfinite(st2["cmd_ee_pos"][-1]).all() and np.isnan(st2["cmd_q"][-1]).all()
    g.home()
    g.record_start("third")
    time.sleep(0.03)
    assert g.record_stop()["start_state"] == "reset"
    assert g.record_stop() == {"recording": False}
    g.record_start("dropped")
    assert g.record_stop(discard=True)["discarded"].startswith("ep_")
    assert len(R.list_episodes(rec.root)) == 3
    g2 = GuardedRobot(FakeRobot(verbose=False).connect(), "fake", hz=200.0)
    with pytest.raises(RuntimeError):
        g2.record_start("no recorder")
    assert g2.record_status() == {"enabled": False, "recording": False}


def test_replay_plan_and_open_loop_replay_through_the_guarded_robot(tmp_path):
    robot, rec = _fake_recorder(tmp_path, cameras=False, hz=60.0)
    d = rec.start("replay me")
    _drive(robot, rec, n=24, dt=1 / 60, grasp_at=12)
    rec.stop(success=True)
    ep = R.load_episode(d)
    steps = RP.plan(ep, hz=15.0)
    assert 3 <= len(steps) <= 12 and all("pos" in s for s in steps[1:]) and sum("gripper" in s for s in steps) == 1
    g = GuardedRobot(FakeRobot(verbose=False, servo_alpha=1.0).connect(), "fake", hz=15.0,     # the server's rate = the plan's
                     box=Box((0.20, 0.75), (-0.45, 0.45), (0.005, 0.70)))
    calls = []

    def call(op, **args):
        calls.append(op)
        return g.dispatch(op, args)
    r = RP.replay(ep, call, speed=100.0, home=True, sleep=lambda s: None)
    assert r["ok"] and calls[0] == "info" and calls[1] == "home"
    assert r["pose_commands"] == len(steps) - sum("pos" not in s for s in steps) and r["gripper_commands"] == 1
    assert r["joint_commands"] == 0 and r["tracking_mm"]["final"] < 20
    assert any("gripper_grasp" in line for line in g.robot.log)


@pytest.mark.skipif(not HAVE_PYARROW, reason="pyarrow (harness venv) needed for the LeRobot conversion")
def test_lerobot_conversion_layout_columns_and_meta(tmp_path):
    from scripts import episodes_to_lerobot as L
    import pyarrow.parquet as pq
    robot, rec = _fake_recorder(tmp_path, hz=60.0)
    for i, task in enumerate(["pick up the red cube", "pick up the red cube", "put the cube on the marker"]):
        rec.start(task, start_state="reset")
        time.sleep(0.15)                       # idle lead-in to trim
        _drive(robot, rec, n=24, grasp_at=6)
        time.sleep(0.1)
        rec.stop(success=(i != 1))
    out = str(tmp_path / "lerobot")
    s = L.convert(str(tmp_path / "eps"), out, fps=15.0, trim_idle=True, only_success=True, gr00t=True, verbose=False)
    assert s["episodes"] == 2 and s["tasks"] == ["pick up the red cube", "put the cube on the marker"]
    assert len(s["skipped"]) == 1 and "success=False" in s["skipped"][0][1]
    info = json.load(open(os.path.join(out, "meta", "info.json")))
    assert info["codebase_version"] == "v2.1" and info["fps"] == 15.0 and info["total_episodes"] == 2 and info["total_videos"] == 4
    assert info["total_frames"] == s["frames"] and info["splits"] == {"train": "0:2"}
    feats = info["features"]
    assert feats["observation.images.exterior_image_1_left"]["shape"] == [360, 640, 3]
    assert feats["observation.images.wrist_image_left"]["shape"] == [480, 640, 3]
    assert feats["observation.state"]["shape"] == [8] and feats["action"]["shape"] == [8]
    assert "annotation.human.action.task_description" in feats
    tasks = [json.loads(l) for l in open(os.path.join(out, "meta", "tasks.jsonl"))]
    assert tasks == [{"task_index": 0, "task": "pick up the red cube"}, {"task_index": 1, "task": "put the cube on the marker"}]
    eps = [json.loads(l) for l in open(os.path.join(out, "meta", "episodes.jsonl"))]
    assert eps[0]["episode_index"] == 0 and eps[0]["tasks"] == ["pick up the red cube"] and eps[1]["tasks"] == ["put the cube on the marker"]
    stats = [json.loads(l) for l in open(os.path.join(out, "meta", "episodes_stats.jsonl"))]
    assert len(stats) == 2 and np.asarray(stats[0]["stats"]["observation.images.wrist_image_left"]["mean"]).shape == (3, 1, 1)
    assert len(stats[0]["stats"]["action"]["mean"]) == 8
    mod = json.load(open(os.path.join(out, "meta", "modality.json")))
    assert mod["state"] == {"joint_position": {"start": 0, "end": 7}, "gripper_position": {"start": 7, "end": 8}}
    assert mod["action"]["joint_velocity"] == {"start": 0, "end": 7} and "human.action.task_description" in mod["annotation"]
    assert mod["video"]["wrist_image_left"] == {"original_key": "observation.images.wrist_image_left"}
    tbl = pq.read_table(os.path.join(out, "data", "chunk-000", "episode_000001.parquet"))
    n = tbl.num_rows
    assert n == eps[1]["length"] and n >= 4
    cols = set(tbl.column_names)
    assert {"observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index", "next.done",
            "next.reward", "annotation.human.action.task_description", "action.joint_position", "action.cartesian_position",
            "observation.cartesian_position"} <= cols
    assert tbl.column("episode_index").to_pylist() == [1] * n and tbl.column("task_index").to_pylist() == [1] * n
    assert tbl.column("frame_index").to_pylist() == list(range(n)) and tbl.column("next.done").to_pylist()[-1] is True
    assert tbl.column("index").to_pylist()[0] == eps[0]["length"]
    ts = tbl.column("timestamp").to_pylist()
    assert abs(ts[1] - ts[0] - 1 / 15) < 1e-6
    state = np.array(tbl.column("observation.state").to_pylist())
    action = np.array(tbl.column("action").to_pylist())
    assert state.shape == (n, 8) and action.shape == (n, 8)
    assert np.all((action[:, :7] >= -1) & (action[:, :7] <= 1)), "DROID-normalised velocities"
    assert action[-1, 7] == 1.0, "the grasp command maps to gripper 1 = closed"
    assert np.allclose(action[-1, :7], 0.0), "the last frame's velocity is zero"
    # the video has one frame per parquet row
    import cv2
    cap = cv2.VideoCapture(os.path.join(out, "videos", "chunk-000", "observation.images.wrist_image_left", "episode_000001.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n
    cap.release()
    with pytest.raises(FileExistsError):
        L.convert(str(tmp_path / "eps"), out, verbose=False)
    # without trimming the leading idle frames stay
    s2 = L.convert(str(tmp_path / "eps"), str(tmp_path / "lerobot2"), fps=15.0, trim_idle=False, verbose=False)
    assert s2["episodes"] == 3 and s2["frames"] > s["frames"]


@pytest.mark.skipif(not HAVE_PYARROW, reason="pyarrow not installed")
def test_trim_clutch_cuts_the_unclutched_pauses_from_the_column_or_the_teleop_log(tmp_path):
    from scripts import episodes_to_lerobot as L
    robot, rec = _fake_recorder(tmp_path, hz=60.0)
    rec.start("pick up the red cube", start_state="reset")
    rec.set_clutch(True)
    _drive(robot, rec, n=24, grasp_at=6)                 # 0.4 s clutched, the grasp inside
    rec.set_clutch(False)
    time.sleep(0.4)                                      # grip released: the arm stands still
    rec.set_clutch(True)
    _drive(robot, rec, n=24, grasp_at=99)
    rec.stop(success=True)
    ep_dir = rec.episodes[-1]["dir"]
    ep = R.load_episode(ep_dir)
    cl = ep["steps"]["clutch"]
    assert set(np.unique(cl)) <= {0, 1} and (cl == 0).sum() >= 15 and (cl == 1).sum() >= 30
    clutched, keep = L.clutch_keep_mask(ep, str(tmp_path / "no-logs"))
    assert np.array_equal(clutched, cl == 1) and keep.sum() >= clutched.sum()
    cams = ["shoulder", "wrist"]
    idx_all = L.select_frames(ep["steps"], 15.0, False, cams)
    idx_cut = L.select_frames(ep["steps"], 15.0, False, cams, keep=keep)
    assert len(idx_cut) < len(idx_all) and np.all(keep[idx_cut]), "no unclutched step survives the cut"
    assert len(idx_cut) >= 0.6 * len(idx_all) - 2, "about a third of the recording was the pause"
    tk = np.diff(ep["steps"]["t"][idx_cut])
    assert tk.max() > 0.3, "the cut frames span the pause in wall-clock time"
    s_all = L.convert(str(tmp_path / "eps"), str(tmp_path / "all"), fps=15.0, verbose=False)
    s_cut = L.convert(str(tmp_path / "eps"), str(tmp_path / "cut"), fps=15.0, trim_clutch=True, verbose=False)
    assert 0 < s_cut["frames"] < s_all["frames"]
    info = json.load(open(os.path.join(str(tmp_path / "cut"), "meta", "info.json")))
    assert info["franka_stack"]["trim_clutch"] is True and info["franka_stack"]["clutch_event_margin_s"] == 0.3
    # an older episode without the column: the teleop CSV log of the run supplies the clutch state
    steps = dict(np.load(os.path.join(ep_dir, "steps.npz")))
    del steps["clutch"]
    np.savez_compressed(os.path.join(ep_dir, "steps.npz"), **steps)
    ep2 = R.load_episode(ep_dir)
    assert "clutch" not in ep2["steps"]
    with pytest.raises(RuntimeError, match="no teleop log"):
        L.clutch_keep_mask(ep2, str(tmp_path / "no-logs"))
    logs = tmp_path / "logs"
    logs.mkdir()
    t = ep2["steps"]["t"]
    name = time.strftime("teleop_%Y%m%d_%H%M%S.csv", time.localtime(t[0] - 2.0))
    with open(logs / name, "w") as f:
        f.write("t,clutch,other\n")
        f.write(f"{t[0] - 1.0:.6f},0,x\n")
        for ti, ci in zip(t, cl):
            f.write(f"{ti + 0.004:.6f},{int(ci)},x\n")      # 4 ms after each step, as a 30 Hz log would be
        f.write(f"{t[-1] + 1.0:.6f},0,x\n")
    clutched2, keep2 = L.clutch_keep_mask(ep2, str(logs))
    assert np.array_equal(clutched2, cl == 1)
    s_log = L.convert(str(tmp_path / "eps"), str(tmp_path / "cut-log"), fps=15.0, trim_clutch=True, teleop_logs=str(logs), verbose=False)
    assert s_log["frames"] == s_cut["frames"]
    with pytest.raises(RuntimeError, match="no teleop log"):
        L.convert(str(tmp_path / "eps"), str(tmp_path / "cut-nolog"), fps=15.0, trim_clutch=True, teleop_logs=str(tmp_path / "no-logs"), verbose=False)


def _synthetic_avi(path, n=40, glitch_at=(10,), garbled_from=None, seed=0, stall=()):
    import cv2
    rng = np.random.default_rng(seed)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (160, 120))
    base = np.linspace(0, 255, 160, dtype=np.float32)[None, :].repeat(120, 0)
    for k in range(n):
        if k in glitch_at or (garbled_from is not None and k >= garbled_from):
            f = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        else:
            kk = min(stall) - 1 if k in stall else k                    # a stall repeats the frame before it
            f = np.clip(np.roll(base, 3 * kk, axis=1), 0, 255).astype(np.uint8)[:, :, None].repeat(3, 2)
        vw.write(f)
    vw.release()


def test_video_glitches_finds_isolated_frames_and_garbled_streams(tmp_path):
    from scripts import episodes_to_lerobot as L
    ok = str(tmp_path / "ok.avi")
    _synthetic_avi(ok, glitch_at=(10, 20, 21))          # a one-frame and a two-frame glitch
    bad, abrupt, n = L.video_glitches(ok)
    assert n == 40 and bad == {10, 20, 21} and abrupt == 5, (bad, abrupt)
    assert L.glitch_free_index(10, bad, n) == 9 and L.glitch_free_index(11, bad, n) == 11 and L.glitch_free_index(21, bad, n) == 19
    assert not R.stream_garbled(abrupt, n), "two jumps in 40 frames is a glitch, not a garbled stream"
    garbled = str(tmp_path / "garbled.avi")
    _synthetic_avi(garbled, glitch_at=(), garbled_from=25)
    bad2, abrupt2, n2 = L.video_glitches(garbled)
    assert abrupt2 >= 12 and R.stream_garbled(abrupt2, n2), "noise frames keep jumping: a garbled stream"
    stalled = str(tmp_path / "stalled.avi")                 # 2026-12-08 acd9: stale frames, two garbled ones, then the scene moved on
    _synthetic_avi(stalled, glitch_at=(30, 31), stall=(22, 23, 24, 25, 26, 27, 28, 29))
    bad3, abrupt3, n3 = L.video_glitches(stalled)
    assert {30, 31} <= bad3 and not R.stream_garbled(abrupt3, n3), (bad3, abrupt3)


def test_recorder_counts_abrupt_frames_and_teleop_warns(tmp_path):
    robot = FakeRobot(verbose=False).connect()
    src = R.frames_from_cameras(Cameras(dry_run=True))
    calls = {"n": 0}

    def glitchy():
        out = src()
        calls["n"] += 1
        if calls["n"] == 5 and "wrist" in out:
            fr = dict(out["wrist"])
            fr["rgb"] = np.random.default_rng(1).integers(0, 255, fr["rgb"].shape, dtype=np.uint8)
            out["wrist"] = fr
        return out
    rec = R.EpisodeRecorder(str(tmp_path / "eps"), robot=robot, frame_source=glitchy, hz=60.0, backend="fake", verbose=False)
    rec.start("pick", start_state="reset")
    _drive(robot, rec, n=20)
    s = rec.stop(success=True)
    assert s["abrupt_frames"]["wrist"] == 2 and s["abrupt_frames"]["shoulder"] == 0, s["abrupt_frames"]
    m = R.load_episode(s["dir"])["meta"]
    assert m["abrupt_frames"] == s["abrupt_frames"]
    import types
    stub = types.SimpleNamespace(episodes=[1], root=str(tmp_path / "eps"))
    quiet = dict(s)
    assert "CAMERA GARBLED" not in T._saved_block(stub, quiet)
    loud = dict(s, abrupt_frames={"wrist": 40, "shoulder": 0}, n_steps=700)
    out = T._saved_block(stub, loud)
    assert "CAMERA GARBLED" in out and "wrist jumped abruptly on 40 frames" in out


@pytest.mark.skipif(not HAVE_PYARROW, reason="pyarrow not installed")
def test_trim_still_cuts_clutched_standstills_but_keeps_the_gripper_dwell(tmp_path):
    from scripts import episodes_to_lerobot as L
    robot, rec = _fake_recorder(tmp_path, hz=60.0)
    rec.start("pick up the red cube", start_state="reset")
    rec.set_clutch(True)
    _drive(robot, rec, n=24, grasp_at=99)
    time.sleep(0.6)                                      # clutched hover: nothing commanded, arm still
    _drive(robot, rec, n=30, grasp_at=28)                # the grasp 0.47 s later: its dwell must survive
    time.sleep(0.3)
    rec.stop(success=True)
    ep = R.load_episode(rec.episodes[-1]["dir"])
    keep = L.still_keep_mask(ep)
    t = ep["steps"]["t"]
    cut = np.flatnonzero(~keep)
    assert cut.size >= 15, "the 0.6 s hover is cut"
    assert t[cut[-1]] - t[cut[0]] >= 0.3
    g = [e["t"] for e in ep["events"] if e["kind"] == "gripper"][0]
    assert np.all(np.abs(t[cut] - g) > 0.5), "nothing within 0.5 s of the gripper command is cut"
    s_all = L.convert(str(tmp_path / "eps"), str(tmp_path / "all"), fps=15.0, verbose=False)
    s_still = L.convert(str(tmp_path / "eps"), str(tmp_path / "still"), fps=15.0, trim_still=True, verbose=False)
    assert 0 < s_still["frames"] < s_all["frames"]
    info = json.load(open(os.path.join(str(tmp_path / "still"), "meta", "info.json")))
    assert info["franka_stack"]["trim_still"] is True and info["franka_stack"]["glitch_frames_replaced"] == 0
