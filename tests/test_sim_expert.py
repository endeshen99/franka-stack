"""The scripted expert (robot_server --takeover script): on the simulator it recognises the policy's hover over the cube,
takes the arm over the way the Quest grip does, grasps and lifts like the demonstrations, hands back; in finish mode it
completes the task. Frames are labelled control=expert and the converter cuts them out."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import recorder as R  # noqa: E402
from robot import HOME_POSE, matrix_to_quat  # noqa: E402
from robot_server import BENCH_ASSETS, BENCH_SCENE, SERVO_PARAMS, Box, GuardedRobot, TablePlane, STATION_POINTS, attach_recorder  # noqa: E402
import sim_expert as X  # noqa: E402

HAVE_PYARROW = importlib.util.find_spec("pyarrow") is not None
CUBE_XY, MARK_XY = (0.4717, -0.084), (0.4188, 0.1914)


def _sim_server(tmp_path, finish_after=75.0):
    from sim.sim_robot import SimRobot
    robot = SimRobot(scene_path=BENCH_SCENE, verbose=False, servo_dt=1.0 / 30.0, realtime=False, extra_assets=list(BENCH_ASSETS))
    robot.configure_servo("impedance", **SERVO_PARAMS)
    robot.connect(relative_dynamics_factor=1.0)
    box = Box((0.20, 0.75), (-0.45, 0.45), (0.012, 0.70), plane=TablePlane.from_station_points(STATION_POINTS))
    g = GuardedRobot(robot, "sim", hz=30.0, box=box, realtime=False, image_sizes={"shoulder": (128, 72), "wrist": (128, 72)})
    rec = attach_recorder(g, str(tmp_path / "eps"), hz=10.0)
    rec.verbose = False
    g.home()
    g.place("red_cube", [CUBE_XY[0], CUBE_XY[1], None])
    g.place("target_marker", [MARK_XY[0], MARK_XY[1], None])
    g.settle(0.5)
    tk = X.ScriptedTakeover(g, hz=30.0, trigger=X.Trigger(finish_after=finish_after, grace_s=0.5), seed=0, log=lambda s: None)
    tk.start()
    return g, rec, tk


def _hover_pose(g, z=0.25):
    T = HOME_POSE.copy()
    T[:3, 3] = [CUBE_XY[0], CUBE_XY[1], z]
    return T


def _drive(g, T, seconds):
    """The 'policy': stream the same Cartesian target (sim time only advances through commands here)."""
    q = matrix_to_quat(T[:3, :3]).tolist()
    t0 = g.robot.sim_time
    while g.robot.sim_time - t0 < seconds:
        r = g.servo_pose(T[:3, 3].tolist(), q)
        if r.get("takeover"):
            time.sleep(0.002)        # the expert steps the sim while it drives
    return g.state()


def _cube(g):
    return np.asarray(g.bodies(["red_cube/red_cube"])["red_cube/red_cube"], dtype=float)


def _until(cond, seconds, msg):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out: {msg}")


@pytest.mark.timeout(300)
def test_hover_triggers_a_grasp_and_lift_then_hands_back(tmp_path):
    g, rec, tk = _sim_server(tmp_path)
    try:
        g.record_start("Pick up the small orange cube and place it on the black tape mark.")
        T = _hover_pose(g)
        _drive(g, T, 1.5)                                    # reach the hover
        st = _drive(g, T, 4.0)                               # hover: the expert must take over within the 3 s window
        assert g.takeover_count >= 1, "the hover did not trigger a correction"
        _until(lambda: not g.state()["takeover"], 300.0, "the correction to finish")
        c = tk.corrections[-1]
        assert c["trigger"] == "hover" and c["ok"], c
        cube = _cube(g)
        assert cube[2] > 0.05, f"the cube was not lifted (z {cube[2]:.3f})"
        assert g.state()["gripper_width"] < 0.05
        # the policy resumes: a command from where the arm is is accepted again
        st = g.state()
        r = g.servo_pose(st["ee_pos"], st["ee_quat"])
        assert not r.get("takeover")
        d = g.record_stop(success=None)
        m = json.load(open(os.path.join(d["dir"], "meta.json")))
        assert m["expert_steps"] > 0 and m["interventions"], m
        ev = [json.loads(l) for l in open(os.path.join(d["dir"], "events.jsonl"))]
        kinds = [(e["kind"], e.get("phase"), e.get("ok")) for e in ev if e["kind"] in ("expert", "control")]
        assert ("expert", "begin", None) in kinds and ("expert", "end", True) in kinds, kinds
    finally:
        tk.stop()
        g.close()


@pytest.mark.timeout(300)
def test_finish_mode_completes_the_task_and_the_converter_cuts_the_segment(tmp_path):
    g, rec, tk = _sim_server(tmp_path, finish_after=0.0)
    try:
        g.record_start("Pick up the small orange cube and place it on the black tape mark.")
        T = _hover_pose(g, z=0.45)
        _drive(g, T, 1.0)
        _until(lambda: g.takeover_count >= 1, 20.0, "the finish takeover")
        _until(lambda: not g.state()["takeover"], 600.0, "the task to finish")
        c = tk.corrections[-1]
        assert c["trigger"] == "finish" and c["ok"], c
        cube = _cube(g)
        assert abs(cube[0] - MARK_XY[0]) < 0.02 and abs(cube[1] - MARK_XY[1]) < 0.02, f"cube at {cube}"
        assert g.state()["gripper_width"] > 0.06
        d = g.record_stop(success=True)
        m = json.load(open(os.path.join(d["dir"], "meta.json")))
        # the recorder is wall-clock paced (10 Hz here) while this sim runs faster than real time, so the step
        # count scales with render speed: a dozen steps since the 20 ms renders, ~40 with the old 100 ms ones
        assert m["expert_steps"] >= 8 and len(m["interventions"]) == 1, m
        if not HAVE_PYARROW:
            pytest.skip("pyarrow not installed in this venv")
        import episodes_to_lerobot as E
        out = str(tmp_path / "ds")
        info = E.convert(str(tmp_path / "eps"), out, fps=15.0, frames_mode="human", min_segment_frames=5, verbose=False)
        eps = [json.loads(l) for l in open(os.path.join(out, "meta", "episodes.jsonl"))]
        assert len(eps) == 1 and eps[0]["control"] == "expert", eps
    finally:
        tk.stop()
        g.close()
