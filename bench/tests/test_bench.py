"""franka_bench: declaration conformance (no hardware) and an end-to-end run against the sim robot server."""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from inspect_robots.conformance import assert_embodiment_conformant, check_policy_interfaces
from inspect_robots.eval import eval as ir_eval
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.registry import registered
from inspect_robots.types import Action, ActionChunk, Termination

from franka_bench.embodiment import FrankaEmbodiment, franka_eef, franka_joint, matrix_to_rotvec, rotvec_to_matrix
from franka_bench.link import RobotLink, RobotLinkError
from franka_bench.tasks import cube_pick

REPO = Path(__file__).resolve().parents[2]
ROBOT_PY = REPO / ".venv" / "bin" / "python"


def test_declarations_are_conformant_for_both_interfaces_and_backends():
    for mode in ("eef", "joint"):
        for backend in ("sim", "real"):
            assert_embodiment_conformant(FrankaEmbodiment(mode=mode, backend=backend).info)
    check_policy_interfaces([franka_eef(backend="sim").info, franka_joint(backend="sim").info])


def test_registry_sees_the_plugins():
    assert {"franka_eef", "franka_joint"} <= set(registered("embodiment"))
    assert "cube_pick" in registered("task")
    t = cube_pick(trials=2, seconds=10.0, scorer="auto")
    assert t.epoch_spec.count == 2 and t.scenes[0].target.kind == "cube_on_target"
    assert cube_pick(scorer="operator").task_rubrics[0].name == "placed"


def test_rotation_helpers_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        rv = rng.normal(size=3)
        rv *= rng.uniform(0.0, 3.0) / np.linalg.norm(rv)   # magnitudes below pi round-trip
        assert np.allclose(matrix_to_rotvec(rotvec_to_matrix(rv)), rv, atol=1e-9)


# ----- end to end against scripts/robot_server.py --backend sim ------------------------------------------------
@pytest.fixture(scope="module")
def sim_server():
    if not ROBOT_PY.exists():
        pytest.skip("robot venv not found")
    env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
    proc = subprocess.Popen([str(ROBOT_PY), str(REPO / "scripts" / "robot_server.py"), "--backend", "sim", "--port", "0"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=str(REPO))
    port = None
    deadline = time.time() + 120
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        m = re.search(r"ready on 127\.0\.0\.1:(\d+)", line)
        if m:
            port = int(m.group(1))
            break
    if port is None:
        proc.kill()
        pytest.skip("sim robot server did not start (mujoco/EGL missing?)")
    # drain the server's output (a full pipe would stall its prints) and keep the tail for a post-mortem
    tail: list = []

    def _drain():
        for line in proc.stdout:
            tail.append(line.rstrip())
            del tail[:-60]
    threading.Thread(target=_drain, daemon=True).start()
    yield port
    try:
        RobotLink(port=port).call("close")
    except Exception:
        pass
    try:
        proc.wait(timeout=10) if proc.poll() is None else None
    except subprocess.TimeoutExpired:
        # a hung server: ask it for every thread's stack (robot_server registers SIGUSR1 with faulthandler),
        # give it a moment to write them, then kill it so no zombie keeps the port
        import signal
        proc.send_signal(signal.SIGUSR1)
        time.sleep(1.0)
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=5)
    time.sleep(0.2)   # let the drain thread pick up the last lines
    print(f"[sim_server] exit code {proc.returncode}; last output lines:\n" + "\n".join(tail))


class _Oracle:
    """A scripted pick-and-place in the eef space using the sim's privileged body positions."""

    def __init__(self, link: RobotLink, info):
        self.link = link
        self.info = PolicyInfo(name="oracle", action_space=info.action_space,
                               observation_space=info.observation_space, control_hz=15.0,
                               terminal_actions=frozenset({"done"}))
        self.config = PolicyConfig(action_horizon=30)
        self.phase = 0
        self.rv = np.zeros(3)

    def reset(self, scene):
        self.phase = 0

    def _chunk(self, target_xyz, grip, steps=30):
        return ActionChunk(actions=[Action(data=np.array([*target_xyz, *self.rv, grip])) for _ in range(steps)],
                           control_hz=15.0)

    def act(self, observation):
        b = self.link.call("bodies", names=["red_cube/red_cube", "target_marker/target"])
        cube, tgt = np.array(b["red_cube/red_cube"]), np.array(b["target_marker/target"])
        plan = [(cube + [0, 0, 0.12], 1.0), (cube + [0, 0, 0.020], 1.0), (cube + [0, 0, 0.020], 0.0),
                (cube + [0, 0, 0.15], 0.0), (tgt + [0, 0, 0.15], 0.0), (tgt + [0, 0, 0.02], 0.0),
                (tgt + [0, 0, 0.02], 1.0), (tgt + [0, 0, 0.15], 1.0)]
        if self.phase >= len(plan):
            return ActionChunk(actions=[], terminal=Termination("done", "placed"))
        xyz, grip = plan[self.phase]
        self.phase += 1
        return self._chunk(xyz, grip, steps=45 if self.phase in (3, 7) else 30)


def test_oracle_places_the_cube_through_the_full_stack(sim_server, tmp_path):
    emb = franka_eef(backend="sim", port=sim_server, attended=False)
    link = RobotLink(port=sim_server)
    policy = _Oracle(link, emb.info)
    task = cube_pick(trials=1, seconds=40.0, scorer="auto")
    logs = ir_eval(task, policy, emb, log_dir=str(tmp_path), guard=["clamp", "delta-limit"], grader=None)
    emb.close(); link.close()
    assert len(logs) == 1
    log = logs[0]
    assert log.status == "success", log.error
    # the embodiment terminated the trial with privileged success and the scorer saw it
    assert log.results.metrics["success_at_end"] == 1.0, log.results
    assert log.results.errored_trials == 0


def test_guard_clamps_and_images_arrive(sim_server):
    emb = franka_eef(backend="sim", port=sim_server, attended=False)
    obs = emb.reset(cube_pick(scorer="auto").scenes[0], seed=1)
    assert set(obs.images) == {"shoulder", "wrist"} and obs.images["wrist"].shape == (480, 640, 3)
    assert obs.images["shoulder"].shape == (360, 640, 3)
    s0 = obs.state["eef_state"].copy()
    assert np.allclose(s0[3:6], 0.0, atol=1e-6) and s0[6] > 0.9
    far = s0.copy(); far[0] = 2.0; far[2] = -1.0           # outside the box: the plugin clips, the server clamps
    res = emb.step(Action(data=far))
    s1 = res.observation.state["eef_state"]
    assert 0.2 <= s1[0] <= 0.75 and s1[2] >= 0.0 and not res.terminated
    assert res.info["clamp_count"] >= 1
    emb.close()


def test_pour_over_subtasks_are_registered_with_their_ladders():
    from franka_bench.tasks import POUR_OVER, pour_over
    assert len(POUR_OVER) == 6
    for name in POUR_OVER:
        t = pour_over(subtask=name, trials=3)
        assert t.name == f"pour_over_{name}" and t.epoch_spec.count == 3
        assert t.task_rubrics[0].name == "stage" and name in t.scenes[0].id
        assert "Stage ladder" in t.scenes[0].metadata["rubric"]
    assert pour_over(subtask="pour").max_seconds == 480.0
    with pytest.raises(ValueError):
        pour_over(subtask="grind")


def test_privileged_success_means_the_cube_covers_the_mark():
    emb = franka_eef(backend="sim")
    target = cube_pick(scorer="auto").scenes[0].target

    class _L:
        def __init__(self, c): self.c = c
        def call(self, op, **kw): return {"red_cube/red_cube": self.c, "target_marker/target": [0.55, -0.10, 0.0]}

    st = {"gripper_width": 0.08}
    emb._link = _L([0.569, -0.081, 0.001])       # 1.9 cm off-centre: the 3.8 cm cube still covers the tape mark
    assert emb._privileged_success(target, st)[0]
    emb._link = _L([0.572, -0.081, 0.001])       # 2.2 cm: not any more
    assert not emb._privileged_success(target, st)[0]
    assert not emb._privileged_success(target, {"gripper_width": 0.028})[0]   # still held


def test_privileged_success_dripper_on_mug_means_seated_upright_released_and_held_for_a_second():
    from franka_bench.tasks import pour_over
    emb = franka_eef(backend="sim")
    emb._success_hold = 0
    target = pour_over(subtask="place_dripper", scorer="auto").scenes[0].target
    mug = {"pos": [0.4188, 0.1914, 0.0], "quat_wxyz": [1, 0, 0, 0]}

    class _L:
        def __init__(self, pos, quat=(1, 0, 0, 0)): self.d = {"pos": pos, "quat_wxyz": list(quat)}
        def call(self, op, **kw):
            assert op == "body_poses"
            return {"v60_dripper/v60_dripper": self.d, "ycb_mug/ycb_mug": mug}

    open_ = {"gripper_width": 0.08}
    emb._link = _L([0.428, 0.185, 0.0813 + 0.004])        # 1.1 cm off the mug axis, foot 4 mm above the rim height
    for _ in range(14):
        ok, info = emb._privileged_success(target, open_)
        assert not ok and info["seated"] and info["released"]      # right place, not held for 1 s yet
    assert emb._privileged_success(target, open_)[0]               # 15th consecutive step
    emb._link = _L([0.428, 0.185, 0.0813 + 0.004], quat=(0.9659, 0.2588, 0, 0))   # 30 deg over: toppling
    ok, info = emb._privileged_success(target, open_)
    assert not ok and info["dripper_tilt_deg"] == pytest.approx(30.0, abs=0.1) and emb._success_hold == 0
    emb._link = _L([0.445, 0.185, 0.0813])                 # 2.7 cm off: past the foot ring, not seated
    assert not emb._privileged_success(target, open_)[1]["seated"]
    emb._link = _L([0.4188, 0.1914, 0.0])                   # on the table next to the mug, not on it
    assert not emb._privileged_success(target, open_)[1]["seated"]
    emb._link = _L([0.4188, 0.1914, 0.0813])
    for _ in range(20):
        assert not emb._privileged_success(target, {"gripper_width": 0.01})[0]   # seated but still in the hand


class _DripperOracle:
    """Scripted place_dripper in the eef space with privileged poses: pinch the rim wall on the dripper's -y side
    with the gripper rolled 30 deg about base x so the pads lie flush on the 30-deg cone wall (fingers close along
    base y at the start orientation; a vertical pinch wedges the dripper out, a pinch on the handle tab lets it
    swing 27 deg), lift, carry over the mug, set the foot ring down on the rim, release."""

    RIM_R, HEIGHT, MUG_H = 0.0586, 0.102, 0.0813
    GRASP_BELOW_RIM = 0.012                       # EE point (between the pad centres) this far below the rim
    ROLL = (math.radians(30.0), 0.0, 0.0)         # rotvec applied on the left of the start orientation

    def __init__(self, link: RobotLink, info):
        self.link = link
        self.info = PolicyInfo(name="dripper_oracle", action_space=info.action_space,
                               observation_space=info.observation_space, control_hz=15.0,
                               terminal_actions=frozenset({"done"}))
        self.config = PolicyConfig(action_horizon=30)
        self.phase = 0

    def reset(self, scene):
        self.phase = 0

    def act(self, observation):
        b = self.link.call("bodies", names=["v60_dripper/v60_dripper", "ycb_mug/ycb_mug"])
        d, mug = np.array(b["v60_dripper/v60_dripper"]), np.array(b["ycb_mug/ycb_mug"])
        grasp = d + [0.0, -self.RIM_R, self.HEIGHT - self.GRASP_BELOW_RIM]
        ee_over_mug = mug + [0.0, -self.RIM_R, 0.0]        # same offset from the dripper axis while held
        base_to_ee = self.HEIGHT - self.GRASP_BELOW_RIM      # dripper base = EE z - this
        if self.phase == 0:
            self.plan = [(grasp + [0, 0, 0.08], 1.0), (grasp, 1.0), (grasp, 0.0), (grasp + [0, 0, 0.12], 0.0),
                         (ee_over_mug + [0, 0, self.MUG_H + 0.03 + base_to_ee], 0.0),
                         (ee_over_mug + [0, 0, self.MUG_H + 0.003 + base_to_ee], 0.0),
                         (ee_over_mug + [0, 0, self.MUG_H + 0.003 + base_to_ee], 1.0),
                         (ee_over_mug + [0, 0, self.MUG_H + 0.10 + base_to_ee], 1.0)]
        if self.phase >= len(self.plan):
            return ActionChunk(actions=[], terminal=Termination("done", "placed"))
        xyz, grip = self.plan[self.phase]
        self.phase += 1
        steps = 45 if self.phase in (3, 7) else 30
        return ActionChunk(actions=[Action(data=np.array([*xyz, *self.ROLL, grip])) for _ in range(steps)],
                           control_hz=15.0)


def test_oracle_places_the_dripper_on_the_mug_through_the_full_stack(sim_server, tmp_path):
    from franka_bench.tasks import pour_over
    emb = franka_eef(backend="sim", port=sim_server, attended=False)
    link = RobotLink(port=sim_server)
    policy = _DripperOracle(link, emb.info)
    task = pour_over(subtask="place_dripper", trials=1, seconds=60.0, scorer="auto")
    logs = ir_eval(task, policy, emb, log_dir=str(tmp_path), guard=["clamp", "delta-limit"], grader=None)
    emb.close(); link.close()
    log = logs[0]
    assert log.status == "success", log.error
    assert log.results.metrics["success_at_end"] == 1.0, log.results
    assert log.results.errored_trials == 0


@pytest.fixture(scope="module")
def fake_server():
    if not ROBOT_PY.exists():
        pytest.skip("robot venv not found")
    proc = subprocess.Popen([str(ROBOT_PY), str(REPO / "scripts" / "robot_server.py"), "--backend", "fake", "--port", "0"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(REPO))
    port = None
    deadline = time.time() + 60
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        m = re.search(r"ready on 127\.0\.0\.1:(\d+)", line)
        if m:
            port = int(m.group(1))
            break
    if port is None:
        proc.kill()
        pytest.skip("fake robot server did not start")
    yield port
    try:
        RobotLink(port=port).call("close")
    except Exception:
        pass
    if proc.poll() is None:
        proc.wait(timeout=10)


class _Nudge:
    """The station rehearsal policy: one small move, then done (no privileged information)."""

    def __init__(self, info):
        self.info = PolicyInfo(name="nudge", action_space=info.action_space, observation_space=info.observation_space,
                               control_hz=15.0, terminal_actions=frozenset({"done"}))
        self.config = PolicyConfig(action_horizon=5)
        self.n = 0

    def reset(self, scene):
        self.n = 0

    def act(self, observation):
        self.n += 1
        if self.n > 2:
            return ActionChunk(actions=[], terminal=Termination("done", "rehearsal"))
        s = observation.state["eef_state"].copy(); s[2] -= 0.02
        return ActionChunk(actions=[Action(data=s) for _ in range(5)], control_hz=15.0)


def test_pointing_tool_is_offered_and_locates_the_cube(sim_server):
    from inspect_robots.tools import ToolLibrary
    emb = franka_eef(backend="sim", port=sim_server, attended=False, pointing=True)
    assert_embodiment_conformant(emb.info)
    assert "locate" in emb.info.docs
    lib = emb.contribute_tools(emb.info.action_space)
    assert isinstance(lib, ToolLibrary) and lib.names == ("locate",)
    fn = lib.schemas()[0]["function"]
    assert fn["name"] == "locate" and set(fn["parameters"]["required"]) == {"camera", "x", "y", "note"}
    assert len(franka_eef(backend="sim", port=sim_server, pointing=False).contribute_tools(None)) == 0
    task = cube_pick(trials=1, seconds=10.0, scorer="auto")
    obs = emb.reset(task.scenes[0], seed=0)
    cube = np.array(emb._link.call("bodies", names=["red_cube/red_cube"])["red_cube/red_cube"])
    # find the cube's pixel in the wrist image the policy received by asking the sim to project it
    import json
    K = None
    r = lib.execute("locate", json.dumps({"camera": "wrist", "x": 320, "y": 240, "note": "image centre"}), obs)
    assert r.error is None and "method depth" in r.note and "offset from the fingertip point" in r.note
    # scan a coarse grid of the shoulder image: every pixel that lands on the cube top (3.8 cm above the cube's
    # origin) must report a point inside the cube's 3.8 cm footprint (the mm-level accuracy is tested server-side)
    hits = []
    for x in range(300, 460, 8):
        for y in range(120, 240, 6):
            rr = lib.execute("locate", json.dumps({"camera": "shoulder", "x": x, "y": y, "note": "scan"}), obs)
            if rr.error:
                continue
            m = re.search(r"x=(-?\d+\.\d+), y=(-?\d+\.\d+), z=(-?\d+\.\d+)", rr.note)
            p = np.array([float(v) for v in m.groups()])
            if p[2] > cube[2] + 0.03:
                hits.append(p)
    assert hits, "no grid pixel landed on the cube top"
    for p in hits:
        assert np.all(np.abs(p[:2] - cube[:2]) < 0.021) and abs(p[2] - cube[2] - 0.038) < 0.006, (p, cube)
    bad = lib.execute("locate", json.dumps({"camera": "wrist", "x": 5000, "y": 1, "note": "n"}), obs)
    assert bad.error and "outside" in bad.error
    assert lib.execute("locate", json.dumps({"camera": "wrist", "x": 1, "y": 1}), obs).error
    emb.close()


def test_droid_camera_names_make_franka_joint_compatible_with_the_openpi_policy(sim_server):
    """Item 8: robocurve's openpi adapter (inspect-robots-franka) reads 'exterior_cam' / 'wrist_cam' and
    'joint_pos' (8-D). -E camera_names renames our shoulder/wrist for it; the server keeps its names."""
    from inspect_robots.compat import check_compatibility
    from inspect_robots.registry import resolve
    emb = franka_joint(backend="sim", port=sim_server, attended=False, camera_names="exterior_cam,wrist_cam")
    assert_embodiment_conformant(emb.info)
    assert emb.info.observation_space.camera_names == frozenset({"exterior_cam", "wrist_cam"})
    obs = emb.reset(cube_pick(scorer="auto").scenes[0], seed=0)
    assert set(obs.images) == {"exterior_cam", "wrist_cam"} and obs.images["exterior_cam"].shape == (360, 640, 3)
    assert obs.state["joint_pos"].shape == (8,)
    try:
        policy = resolve("policy", "openpi")
    except Exception as exc:                       # the plugin is optional on a dev box
        pytest.skip(f"openpi policy not installed: {exc}")
    report = check_compatibility(policy, emb)
    errors = [i for i in report.issues if i.severity == "error"]
    assert not errors, [str(i) for i in errors]
    with pytest.raises(ValueError):
        franka_joint(backend="sim", camera_names="same,same")


def test_q_at_the_homing_gate_ends_the_run_with_the_log_written(fake_server, tmp_path, monkeypatch):
    """Trial 1 on the arm (2026-12-01) was lost from the EvalLog by a Ctrl-C at the next gate; `q` there must
    instead stop the run through Readiness(False), keeping the finished trials."""
    from inspect_robots.eval import eval as ir_eval
    answers = iter(["", "", "q"])                 # trial 1: home gate, place gate; trial 2: q at the home gate
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    emb = franka_eef(backend="fake", port=fake_server, attended=True)
    task = cube_pick(trials=2, seconds=20.0, scorer="operator")
    log = ir_eval(task, _Nudge(emb.info), emb, log_dir=str(tmp_path), fail_on_error=False, operator_input=None) \
        if "operator_input" in ir_eval.__code__.co_varnames else \
        ir_eval(task, _Nudge(emb.info), emb, log_dir=str(tmp_path), fail_on_error=False)
    log = log[0] if isinstance(log, list) else log
    assert len(log.samples) == 1, [s.id for s in log.samples]
    assert "operator ended the run" in str(log.error), log.error
    assert list(tmp_path.glob("*.json")), "the log file must exist after q"


def test_station_flow_rehearsal_on_the_fake_backend(fake_server, tmp_path):
    """The real code path (operator-placed scene, no privileged success) end to end, unattended, with the
    operator rubric: the trial runs, nothing errors, and the verdict is left to the (absent) operator."""
    emb = franka_eef(backend="fake", port=fake_server, attended=False)
    assert emb.health().ok, emb.health()
    assert "cube_on_target" not in emb.info.supported_target_kinds
    task = cube_pick(trials=1, seconds=20.0, scorer="operator")
    logs = ir_eval(task, _Nudge(emb.info), emb, log_dir=str(tmp_path), grader=None)
    emb.close()
    assert logs[0].results.errored_trials == 0, logs[0]


def test_a_reflex_during_a_command_ends_the_trial_as_a_collision_not_the_run(fake_server):
    """2026-12-01: a finger landed on the cube, libfranka raised cartesian_reflex, the EmbodimentFault aborted the
    run. Now: the trial terminates with reason "collision", the server is asked to recover, the run goes on."""
    emb = franka_eef(backend="fake", port=fake_server, attended=False)
    obs = emb.reset(cube_pick(scorer="operator").scenes[0])
    real_call = emb._link.call
    calls = []

    def flaky(op, **kw):
        calls.append(op)
        if op == "servo_pose":
            raise RobotLinkError("servo_pose: ControlException: libfranka: Move command aborted: motion aborted by reflex! [\"cartesian_reflex\"]")
        return real_call(op, **kw)

    emb._link.call = flaky
    from inspect_robots.types import Action
    a = np.concatenate([obs.state["eef_state"][:6], [1.0]])
    res = emb.step(Action(data=a))
    assert res.terminated and res.termination_reason == "collision" and "reflex" in res.info["fault"]
    assert "recover" in calls and res.observation.state.get("eef_state") is not None
    emb._link.call = real_call

    def other(op, **kw):
        if op == "servo_pose":
            raise RobotLinkError("robot server connection lost during 'servo_pose'")
        return real_call(op, **kw)
    emb._link.call = other
    with pytest.raises(RobotLinkError):                       # anything that is not a reflex still propagates
        emb.step(Action(data=a))
    emb._link.call = real_call


# ----- item 8: GR00T N1.7 DROID through NVIDIA's policy server -------------------------------------------------
@pytest.fixture(scope="module")
def mock_gr00t():
    """scripts/mock_gr00t_server.py on a free port (ZMQ REP, msgpack-numpy, DROID-shaped modality config)."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, os.path.join(REPO, "scripts", "mock_gr00t_server.py"), "--port", str(port),
                             "--latency-s", "0.01", "--video-t", "2"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    line = proc.stdout.readline()
    assert "serving" in line, line
    yield port
    proc.kill(); proc.wait()


def test_gr00t_droid_policy_builds_droid_observations_and_absolute_joint_chunks(mock_gr00t, fake_server):
    from inspect_robots.compat import check_compatibility
    from franka_bench.gr00t import DROID_EEF_ROTATION_CORRECT, Gr00tDroidPolicy, eef_9d, resize_with_pad
    # geometry helpers
    v = eef_9d([0.3, 0.0, 0.5], [0, 0, 0, 1])
    assert v.shape == (9,) and np.allclose(v[:3], [0.3, 0, 0.5]) and np.allclose(v[3:], DROID_EEF_ROTATION_CORRECT[:2].reshape(6))
    assert resize_with_pad(np.zeros((360, 640, 3), np.uint8), 180, 320).shape == (180, 320, 3)
    padded = resize_with_pad(np.full((480, 640, 3), 255, np.uint8), 180, 320)
    assert padded[90, 160].tolist() == [255, 255, 255] and padded[90, 2].tolist() == [0, 0, 0]   # 4:3 letterboxed
    # compat with our joint interface under DROID camera names
    emb = franka_joint(backend="fake", port=fake_server, attended=False, camera_names="exterior_cam,wrist_cam")
    pol = Gr00tDroidPolicy(port=mock_gr00t, execution_horizon=5, timeout_s=5.0)
    assert not check_compatibility(pol, emb).errors
    pol.bind(emb.info)
    scene = cube_pick(scorer="operator").scenes[0]
    obs = emb.reset(scene); pol.reset(scene)
    req = pol.build_observation(obs)
    assert set(req["video"]) == {"exterior_image_1_left", "wrist_image_left"}
    assert req["video"]["exterior_image_1_left"].shape == (1, 2, 180, 320, 3) and req["video"]["exterior_image_1_left"].dtype == np.uint8
    assert set(req["state"]) == {"eef_9d", "gripper_position", "joint_position"}
    assert req["state"]["joint_position"].shape == (1, 1, 7) and req["state"]["eef_9d"].shape == (1, 1, 9)
    assert float(req["state"]["gripper_position"].reshape(-1)[0]) == pytest.approx(0.0)         # open -> DROID 0
    assert req["language"] == {"annotation.language.language_instruction": [[scene.instruction]]}
    chunk = pol.act(obs)
    q = obs.state["joint_pos"][:7]
    assert len(chunk) == 5 and chunk.actions[0].data.shape == (8,)
    assert abs(chunk.actions[0].data[0] - (q[0] + 0.01)) < 1e-5 and abs(chunk.actions[4].data[0] - (q[0] + 0.05)) < 1e-5
    assert np.allclose(chunk.actions[0].data[1:7], q[1:7]) and chunk.actions[0].data[7] == 1.0   # DROID 0 -> open
    assert chunk.inference_latency_s is not None and chunk.control_hz == 15.0
    # a full eval through the harness, playing the chunks on the fake arm
    task = cube_pick(trials=1, seconds=3.0, scorer="operator")
    log = ir_eval(task, pol, emb, log_dir=str(Path(os.environ.get("TMPDIR", "/tmp")) / "gr00t_eval"), fail_on_error=False)
    log = log[0] if isinstance(log, list) else log
    assert log.samples and log.samples[0].termination_reasons and log.samples[0].error is None, log.samples[0].error
    pol.close()


def test_wall_clock_budget_truncates_a_vla_trial(fake_server):
    """The harness budget is control steps; a VLA on the arm makes ~5 steps/s of wall time, so -E wall_seconds caps
    real minutes. The step after the budget truncates with reason max_wall_seconds (not an error, not a failure)."""
    emb = franka_joint(backend="fake", port=fake_server, attended=False, wall_seconds=0.3)
    scene = cube_pick(scorer="operator").scenes[0]
    obs = emb.reset(scene)
    q = np.asarray(obs.state["joint_pos"], float)
    r = emb.step(Action(data=q)); assert not r.truncated and r.info["wall_s"] < 0.3
    time.sleep(0.35)
    r = emb.step(Action(data=q))
    assert r.truncated and r.termination_reason == "max_wall_seconds" and not r.terminated


def test_rotate_turns_the_wrist_image_for_the_policy_and_maps_pointing_pixels_back(fake_server):
    """2026-12-01 preview: our D405 is rolled 180 deg relative to DROID's wrist convention (moving the hand along +x
    goes DOWN in our image, UP in DROID's). -E rotate=wrist=180 rotates the policy-facing image; the pointing tool
    maps pixels back to the raw frame before asking the server."""
    raw = franka_joint(backend="fake", port=fake_server, attended=False, camera_names="exterior_cam,wrist_cam")
    rot = franka_joint(backend="fake", port=fake_server, attended=False, camera_names="exterior_cam,wrist_cam", rotate="wrist=180")
    scene = cube_pick(scorer="operator").scenes[0]
    a, b = raw.reset(scene), rot.reset(scene)
    # the fake camera stamps the time into the blue channel: compare the static channels
    def close(x, y):   # the fake frames drift by a count or two between two fetches
        return x.shape == y.shape and float(np.mean(np.abs(x.astype(int) - y.astype(int)))) < 3.0
    assert close(b.images["wrist_cam"][..., :2], np.rot90(a.images["wrist_cam"], 2)[..., :2])
    assert not close(b.images["wrist_cam"][..., :2], a.images["wrist_cam"][..., :2])     # it really is rotated
    assert close(b.images["exterior_cam"][..., :2], a.images["exterior_cam"][..., :2])
    assert rot.info.observation_space.cameras == raw.info.observation_space.cameras   # 180 keeps the sizes
    assert rot._unrotate_pixel("wrist", 0, 0, 640, 480) == (639, 479, 640, 480)
    assert rot._unrotate_pixel("shoulder", 5, 7, 640, 360) == (5, 7, 640, 360)
    r90 = franka_joint(backend="fake", port=fake_server, attended=False, rotate="wrist=90")
    spec = {c.name: (c.width, c.height) for c in r90.info.observation_space.cameras}
    assert spec["wrist"] == (480, 640)                        # swapped for a quarter turn
    img = r90.reset(scene).images["wrist"]; assert img.shape[:2] == (640, 480)
    # a quarter turn maps the rotated image's corner back to a raw corner
    assert r90._unrotate_pixel("wrist", 0, 0, 480, 640) == (639, 0, 640, 480)
    with pytest.raises(ValueError):
        franka_joint(backend="fake", port=fake_server, attended=False, rotate="wrist=45")


def test_grip_commands_finish_before_the_next_observation_and_partial_grips_position_the_fingers(sim_server):
    """2026-12-04 on the arm: a move_to with grip 0.5 came back with the pre-command width (the Hand had not
    moved yet), the agent concluded the fingers were dead and reopened. Now a grip change blocks until the fingers
    stop, so the readback in the same step is the real opening; and only grip <= 0.05 is a force grasp (libfranka
    closes fully whatever width a grasp is given), any other grip is a position move to that opening."""
    emb = franka_eef(backend="sim", port=sim_server, attended=False)
    obs = emb.reset(cube_pick(scorer="auto").scenes[0], seed=3)
    s0 = obs.state["eef_state"].copy()
    hold = np.array([*s0[:3], 0.0, 0.0, 0.0, 1.0])

    def grip(g):
        a = hold.copy(); a[6] = g
        return emb.step(Action(data=a)).observation.state["gripper_width"][0]
    assert abs(grip(0.5) - 0.04) < 0.004                  # a partial grip is a 40 mm opening, read back at once
    assert abs(grip(0.25) - 0.02) < 0.004
    assert grip(0.0) < 0.006                              # the force grasp closes on nothing
    assert abs(grip(1.0) - 0.08) < 0.004
    emb.close()


def test_pour_over_hint_is_appended_to_the_instruction_and_recorded():
    from franka_bench.tasks import pour_over
    bare = pour_over(subtask="place_dripper", trials=1)
    hinted = pour_over(subtask="place_dripper", trials=1, hint=" Grasp the dripper by its handle tab. ")
    assert hinted.scenes[0].instruction == bare.scenes[0].instruction + " Grasp the dripper by its handle tab."
    assert hinted.metadata["hint"] == "Grasp the dripper by its handle tab." and bare.metadata["hint"] is None
