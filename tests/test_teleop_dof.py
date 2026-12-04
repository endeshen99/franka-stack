"""Offline tests for the reworked teleop control convention (2026-10-28): --dof 4/6, fixed stance map,
relative-on-engage, engage/tracking guards, --require-home, alignment check. FakeRobot + scripted
controller only; nothing here touches franky or the network."""
from __future__ import annotations

import contextlib
import io
import math
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import teleop as T  # noqa: E402
from robot import HOME_Q, FakeRobot  # noqa: E402


class Ctrl:
    def __init__(self):
        self.pose = np.eye(4)
        self.pose[:3, 3] = [0.1, 1.2, -0.4]
        self.buttons = T._buttons()

    def get(self):
        return self.pose.copy(), dict(self.buttons)

    def close(self):
        pass


def make(**cfg):
    robot = FakeRobot(verbose=False).connect()
    ctrl = Ctrl()
    # these tests teleport the scripted controller on purpose; the controller-jump guard has its own tests
    cfg.setdefault("ctrl_jump_m", 0.0)
    cfg.setdefault("ctrl_jump_deg", 0.0)
    cfg.setdefault("workspace_yaw", 0.0)      # these tests check the stance map alone (forward = base +x)
    cfg.setdefault("axis_map", T.BESIDE_AXIS_MAP)   # the scripted hand moves in the frame of a headset recentred facing +x
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(alpha=1.0, **cfg), verbose=False)
    return robot, ctrl, tp


def rot_err_deg(Ta, Tb):
    return math.degrees(np.linalg.norm(T.matrix_to_rotvec(Ta[:3, :3] @ Tb[:3, :3].T)))


def engage(ctrl, tp, controller_rot=None):
    if controller_rot is not None:
        ctrl.pose[:3, :3] = controller_rot
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    assert tp.s.clutch and tp.s.engage_pending
    return tp._servo_step()


# (f) ------------------------------------------------------------------------------------------
def test_beside_map_is_operator_beside_robot_hand_forward_is_plus_x():
    assert T.DEFAULT_DOF == 4 and T.TeleopConfig().dof == 4
    R = T.axis_map_to_matrix(T.BESIDE_AXIS_MAP)
    assert np.allclose(R @ [0, 0, -1], [1, 0, 0]), "hand forward (headset -z) -> robot +x (arm reach direction)"
    assert np.allclose(R @ [-1, 0, 0], [0, 1, 0]), "hand left (headset -x) -> robot +y"
    assert np.allclose(R @ [0, 1, 0], [0, 0, 1]), "hand up -> robot +z"
    assert np.isclose(np.linalg.det(R), 1.0)
    # the 180 deg rotated map (the station default since 2026-11-29: the headset's tracking frame is yawed) inverts
    # forward in the headset frame; the alignment check decides which one is in force
    assert np.allclose(T.axis_map_to_matrix(T.DEFAULT_AXIS_MAP) @ [0, 0, -1], [-1, 0, 0])
    robot, ctrl, tp = make(pos_scale=1.0)
    assert np.allclose(tp.R_hb, R), "R_hb is exactly the fixed map: no yaw term"
    engage(ctrl, tp)
    ee0 = tp.s.ref_ee.copy()
    ctrl.pose[:3, 3] += [0, 0, -0.1]
    tp._input_step(time.time())
    assert np.allclose(tp.s.raw_target[:3, 3] - ee0[:3, 3], [0.1, 0, 0], atol=1e-9)


def test_translation_is_relative_on_engage_never_absolute():
    robot, ctrl, tp = make(pos_scale=1.0)
    for start in ([0.1, 1.2, -0.4], [2.0, -1.0, 3.0], [-5.0, 0.3, 0.0]):   # wherever the hand is in the headset frame
        ctrl.buttons["RG"] = False
        tp._input_step(time.time())
        ctrl.pose[:3, 3] = start
        ee_before = robot.get_state()["ee_pose"].copy()
        engage(ctrl, tp)
        assert np.allclose(tp.s.raw_target, ee_before), "first tick after engage: target == measured EE"
        assert np.allclose(tp.s.target, ee_before)


# (a) ------------------------------------------------------------------------------------------
def test_dof4_controller_rotation_never_changes_gripper_orientation():
    robot, ctrl, tp = make(dof=4, pos_scale=1.0)
    engage(ctrl, tp)
    R_ee0 = tp.s.ref_ee[:3, :3].copy()
    rng = np.random.default_rng(0)
    for _ in range(25):
        rv = rng.normal(size=3)
        rv *= rng.uniform(0.1, 3.0) / np.linalg.norm(rv)
        ctrl.pose[:3, :3] = T.rotvec_to_matrix(rv)           # arbitrary wrist rotations
        ctrl.pose[:3, 3] += rng.normal(scale=0.01, size=3)
        tp._input_step(time.time())
        new = tp._servo_step()
        assert np.allclose(tp.s.raw_target[:3, :3], R_ee0, atol=1e-12)
        assert np.allclose(new[:3, :3], R_ee0, atol=1e-12)
    assert rot_err_deg(robot.get_state()["ee_pose"], tp.s.ref_ee) < 1e-9


# (b) ------------------------------------------------------------------------------------------
def test_dof4_engage_with_any_controller_orientation_commands_no_orientation_delta():
    rng = np.random.default_rng(1)
    for _ in range(10):
        robot, ctrl, tp = make(dof=4)
        rv = rng.normal(size=3)
        rv *= rng.uniform(0.5, 3.1) / np.linalg.norm(rv)
        ee_before = robot.get_state()["ee_pose"].copy()
        new = engage(ctrl, tp, controller_rot=T.rotvec_to_matrix(rv))
        assert new is not None and tp.s.clutch, "engaged (zero first-tick error)"
        assert rot_err_deg(new, ee_before) < 1e-9 and np.allclose(new[:3, 3], ee_before[:3, 3])
        assert tp.s.guard_trips == 0


# (c) ------------------------------------------------------------------------------------------
def test_dof6_relative_on_engage_30deg_twist_gives_30deg_and_zero_first_tick_error():
    rng = np.random.default_rng(2)
    for _ in range(8):
        robot, ctrl, tp = make(dof=6, rot_scale=1.0, max_step_deg=90.0, leash_deg=0.0)
        rv = rng.normal(size=3)
        rv *= rng.uniform(0.5, 3.1) / np.linalg.norm(rv)
        R_hold = T.rotvec_to_matrix(rv)                       # however the controller is held at grip
        ee_before = robot.get_state()["ee_pose"].copy()
        new = engage(ctrl, tp, controller_rot=R_hold)
        assert rot_err_deg(new, ee_before) < 1e-9, "first post-latch tick: ~0 orientation error"
        # twist the controller 30 deg about the headset's vertical (y) axis from where it was held
        ctrl.pose[:3, :3] = T.yaw_about_y(math.radians(30)) @ R_hold
        tp._input_step(time.time())
        new = tp._servo_step()
        rel = T.matrix_to_rotvec(new[:3, :3] @ ee_before[:3, :3].T)
        assert np.isclose(math.degrees(np.linalg.norm(rel)), 30.0, atol=1e-6)
        assert np.allclose(rel / np.linalg.norm(rel), [0, 0, 1], atol=1e-9), "headset up maps to robot +z"


def test_no_absolute_orientation_frame_anywhere():
    # the only orientation state is the paired (controller, EE) reference captured at the latch
    robot, ctrl, tp = make(dof=6)
    assert not hasattr(tp.s, "R_yaw") and not hasattr(tp, "_rezero_forward")
    assert "yaw" not in {f.name for f in T.TeleopConfig.__dataclass_fields__.values()}


# (d) ------------------------------------------------------------------------------------------
def test_engage_guard_refuses_large_first_tick_translation_error():
    robot, ctrl, tp = make(pos_scale=1.0, engage_max_m=0.05)
    calls = []
    robot.servo = lambda pose, dynamics=None: calls.append(pose)
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())                               # latch
    ctrl.pose[:3, 3] += [0.0, 0.0, -0.08]                    # 8 cm glitch before the first servo tick
    tp._input_step(time.time())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert tp._servo_step() is None
    assert calls == [], "nothing commanded"
    assert not tp.s.clutch and tp.s.grip_blocked and tp.s.guard_trips == 1
    assert "ENGAGE GUARD" in buf.getvalue() and "80 mm" in buf.getvalue()
    for _ in range(3):                                        # held grip never re-engages
        tp._input_step(time.time())
    assert not tp.s.clutch
    ctrl.buttons["RG"] = False
    with contextlib.redirect_stdout(io.StringIO()):
        tp._input_step(time.time())
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())                               # re-press: fresh latch at the new hand pose
    assert tp.s.clutch and tp._servo_step() is not None and len(calls) == 1


def test_engage_guard_refuses_large_first_tick_orientation_error_independently():
    robot, ctrl, tp = make(dof=6, engage_max_deg=30.0, engage_max_m=10.0)   # translation limit effectively off
    calls = []
    robot.servo = lambda pose, dynamics=None: calls.append(pose)
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    ctrl.pose[:3, :3] = T.yaw_about_y(math.radians(40))      # 40 deg orientation glitch, no translation
    tp._input_step(time.time())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert tp._servo_step() is None
    assert calls == [] and not tp.s.clutch and "40 deg" in buf.getvalue()
    # dof 4 ignores controller orientation entirely, so the same glitch engages fine
    robot, ctrl, tp = make(dof=4, engage_max_deg=30.0)
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    ctrl.pose[:3, :3] = T.yaw_about_y(math.radians(40))
    tp._input_step(time.time())
    assert tp._servo_step() is not None and tp.s.clutch


def test_engage_guard_accepts_small_first_tick_error():
    robot, ctrl, tp = make(pos_scale=1.0, dof=6)
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    ctrl.pose[:3, 3] += [0.0, 0.0, -0.02]
    ctrl.pose[:3, :3] = T.yaw_about_y(math.radians(10))
    tp._input_step(time.time())
    assert tp._servo_step() is not None and tp.s.clutch and not tp.s.engage_pending


def test_tracking_guard_stops_a_runaway_controller():
    """The 21:51 failure shape: the commanded target stays put but the measured EE runs away."""
    robot, ctrl, tp = make(track_max_m=0.10)
    stops = []
    robot.stop = lambda: stops.append(True)
    engage(ctrl, tp)
    tp._servo_step()
    robot._pose[:3, 3] += [0.0, 0.0, 0.15]                  # arm moved 15 cm on its own
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert tp._servo_step() is None
    assert stops == [True] and not tp.s.clutch and tp.s.grip_blocked
    assert "TRACKING GUARD" in buf.getvalue() and "controller stopped" in buf.getvalue()


# (e) ------------------------------------------------------------------------------------------
class _AwayFromHome(FakeRobot):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._q = HOME_Q + np.array([0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3])   # tonight's start pose, roughly


def test_require_home_blocks_a_start_away_from_home(monkeypatch, tmp_path):
    monkeypatch.setattr(T, "FakeRobot", _AwayFromHome)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = T.main(["--dry-run", "--fake-controller", "--duration", "0.3", "--log", str(tmp_path / "a.csv")])
    out = buf.getvalue()
    assert rc == 2
    assert "REFUSING TO START" in out and "out of tolerance" in out and "q1" in out and "HOME_Q" in out
    assert "hold side grip to move" not in out, "the loop never started"
    with contextlib.redirect_stdout(io.StringIO()) as buf2:
        rc = T.main(["--dry-run", "--fake-controller", "--duration", "0.3", "--no-require-home",
                     "--log", str(tmp_path / "b.csv")])
    assert rc == 0 and "--no-require-home: continuing" in buf2.getvalue()


def test_check_home_helper():
    ok, q = T.check_home(FakeRobot(verbose=False).connect(), math.radians(5.0))
    assert ok and np.allclose(q, HOME_Q)
    assert not T.check_home(_AwayFromHome(verbose=False).connect(), math.radians(5.0))[0]


# alignment check ------------------------------------------------------------------------------
def _run_alignment(axis_map):
    robot = FakeRobot(verbose=False).connect()
    ctrl = T.ScriptedCheckController(reaction_s=0.1)
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(axis_map=axis_map, input_hz=120.0), verbose=False)
    servo_calls = []
    robot.servo = lambda pose, dynamics=None: servo_calls.append(pose)
    T.AlignmentCheck.COUNTDOWN_S = 0.0
    tp.start()
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = T.AlignmentCheck(tp, timeout=6.0).run()
    finally:
        tp.shutdown()
    return ok, buf.getvalue(), servo_calls, tp


def _run_tracking(lost=False):
    robot = FakeRobot(verbose=False).connect()
    ctrl = T.ScriptedCheckController(reaction_s=0.1)
    ctrl.lost = lost
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0), verbose=False)
    servo_calls = []
    robot.servo = lambda pose, dynamics=None: servo_calls.append(pose)
    T.TrackingCheck.COUNTDOWN_S = 0.0
    T.TrackingCheck.STILL_S = 0.5
    tp.start()
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = T.TrackingCheck(tp, timeout=8.0).run()
    finally:
        tp.shutdown()
    return ok, buf.getvalue(), servo_calls, tp


def test_tracking_check_passes_with_a_steadily_tracked_controller_and_commands_nothing():
    ok, out, servo_calls, tp = _run_tracking()
    assert ok, out
    assert servo_calls == [] and tp.s.latch_count == 0 and not tp.s.align_mode
    assert out.count("PASS") == 3 and "tracking OK" in out and tp.s.ctrl_jump_count == 0
    assert "tracking locked" in out and out.index("WAVE the controller") < out.index("HOLD the controller still")


def test_tracking_check_waits_for_an_asleep_controller_to_be_tracked():
    """Station 2026-11-30: an untracked controller reports the parked pose with 0.1 mm of jitter; the still step
    used to pass on it ("wandered 0 mm") and the sweep then failed on the lock-on jump. The wake step now waits."""
    robot = FakeRobot(verbose=False).connect()
    ctrl = T.ScriptedCheckController(reaction_s=0.1)
    ctrl.asleep_s = 1.5                                      # frozen for the first 1.5 s, then tracked (one jump)
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0), verbose=False)
    T.TrackingCheck.COUNTDOWN_S = 0.0
    T.TrackingCheck.STILL_S = 0.5
    tp.start()
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = T.TrackingCheck(tp, timeout=10.0).run()
    finally:
        tp.shutdown()
    out = buf.getvalue()
    assert ok, out
    assert tp.s.ctrl_jump_count >= 1 and "tracking locked" in out and "FROZEN" not in out


def test_tracking_still_step_fails_on_a_frozen_pose():
    robot = FakeRobot(verbose=False).connect()
    ctrl = T.ScriptedCheckController(reaction_s=0.1)
    ctrl.asleep_s = 60.0                                     # never tracked
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0), verbose=False)
    T.TrackingCheck.COUNTDOWN_S = 0.0
    T.TrackingCheck.STILL_S = 0.5
    tp.start()
    try:
        chk = T.TrackingCheck(tp, timeout=2.0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            chk.step_still()                                  # the still step alone, as the old check ran it
            chk.results.clear()
            ok = chk.run()                                    # the full check: the wake step times out first
    finally:
        tp.shutdown()
    out = buf.getvalue()
    assert "FROZEN" in out and "wandered 0." in out
    assert not ok and "never settled" in out and "not being tracked" in out


def test_tracking_check_fails_when_the_controller_teleports_mid_sweep():
    ok, out, servo_calls, tp = _run_tracking(lost=True)
    assert not ok and servo_calls == []
    assert "TRACKING FAILED" in out and "JUMPED" in out and "WEAR the headset" in out
    assert tp.s.ctrl_jump_count >= 1, out
    assert "still  PASS" in out and "sweep  FAIL" in out


def test_alignment_retries_a_flubbed_move_and_passes_on_the_second_attempt():
    robot = FakeRobot(verbose=False).connect()
    ctrl = T.ScriptedCheckController(reaction_s=0.1, axis_map=T.BESIDE_AXIS_MAP)
    ctrl.wrong_first = 1                                    # first attempt of every axis step goes mostly up
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0), verbose=False)
    T.AlignmentCheck.COUNTDOWN_S = 0.0
    tp.start()
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = T.AlignmentCheck(tp, timeout=6.0, attempts=3).run()
    finally:
        tp.shutdown()
    out = buf.getvalue()
    assert ok, out
    assert out.count("retry 2/3") == 3 and "attempt 2" in out, out       # every step flubbed once, then passed
    assert out.count("FAIL") == 3 and out.count("PASS") == 3 and "retry 3" not in out


def test_alignment_gives_up_after_the_configured_attempts():
    robot = FakeRobot(verbose=False).connect()
    ctrl = T.ScriptedCheckController(reaction_s=0.1, axis_map=T.BESIDE_AXIS_MAP)
    ctrl.wrong_first = 5
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0), verbose=False)
    T.AlignmentCheck.COUNTDOWN_S = 0.0
    tp.start()
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = T.AlignmentCheck(tp, timeout=6.0, attempts=2).run()
    finally:
        tp.shutdown()
    out = buf.getvalue()
    assert not ok and "ALIGNMENT FAILED" in out and out.count("retry 2/2") == 3 and "retry 3" not in out


def test_alignment_measures_a_yawed_headset_frame_applies_the_correction_and_passes_on_the_recheck():
    robot = FakeRobot(verbose=False).connect()
    ctrl = T.ScriptedCheckController(reaction_s=0.1, axis_map=T.BESIDE_AXIS_MAP, frame_yaw_deg=45.0)
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0), verbose=False)
    T.AlignmentCheck.COUNTDOWN_S = 0.0
    tp.start()
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            chk = T.AlignmentCheck(tp, timeout=6.0, attempts=1)
            ok = chk.run()
    finally:
        tp.shutdown()
    out = buf.getvalue()
    assert ok, out
    assert "rotated by +45 deg" in out and "Applying a -45 deg headset-yaw correction" in out and "--headset-yaw -45" in out, out
    assert abs(math.degrees(tp.cfg.headset_yaw) + 45.0) < 1.0 and abs(chk.yaw_applied_deg + 45.0) < 1.0
    assert out.count("ALIGNMENT CHECK") == 2 and "headset yaw -45 deg" in out and "ALIGNMENT FAILED" not in out
    # the corrected map is what the clutch uses: a true forward move of the (yawed) hand maps to workspace +x
    d_h = ctrl.axes["forward"]
    assert np.allclose(tp.R_map @ d_h, [1.0, 0.0, 0.0], atol=5e-3)        # the scripted moves jitter by a fraction of a degree
    # without auto-yaw the same session fails
    robot2 = FakeRobot(verbose=False).connect()
    ctrl2 = T.ScriptedCheckController(reaction_s=0.1, axis_map=T.BESIDE_AXIS_MAP, frame_yaw_deg=45.0)
    tp2 = T.Teleop(robot2, ctrl2, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0), verbose=False)
    tp2.start()
    try:
        with contextlib.redirect_stdout(io.StringIO()) as buf2:
            ok2 = T.AlignmentCheck(tp2, timeout=6.0, attempts=1, auto_yaw=False).run()
    finally:
        tp2.shutdown()
    assert not ok2 and "ALIGNMENT FAILED" in buf2.getvalue()
    # --headset-yaw given up front: passes first time
    robot3 = FakeRobot(verbose=False).connect()
    ctrl3 = T.ScriptedCheckController(reaction_s=0.1, axis_map=T.BESIDE_AXIS_MAP, frame_yaw_deg=45.0)
    tp3 = T.Teleop(robot3, ctrl3, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0, headset_yaw=math.radians(-45.0)), verbose=False)
    tp3.start()
    try:
        with contextlib.redirect_stdout(io.StringIO()) as buf3:
            ok3 = T.AlignmentCheck(tp3, timeout=6.0, attempts=1).run()
    finally:
        tp3.shutdown()
    assert ok3 and buf3.getvalue().count("ALIGNMENT CHECK") == 1


def test_frame_yaw_estimate_rejects_disagreement_wobble_and_vertical_moves():
    tp = T.Teleop(FakeRobot(verbose=False).connect(), None, T.TeleopConfig(), verbose=False)
    chk = T.AlignmentCheck(tp, timeout=1.0)
    def res(name, d, ok=False):
        return T.StepResult(name, ok, "", None, np.asarray(d, dtype=float))
    chk.results = [res("forward", [0.037, 0.042, 0.02]), res("left", [-0.044, 0.046, 0.004], True), res("up", [-0.03, 0, 0.05], True)]
    est = chk.estimate_frame_yaw()
    assert est is not None and 40 < math.degrees(est) < 50, est            # the 15:42 station numbers
    chk.results = [res("forward", [0.06, 0.005, 0.0]), res("left", [0.0, 0.06, 0.0], True)]
    assert chk.estimate_frame_yaw() is None, "5 deg is wobble"
    chk.results = [res("forward", [0.0, 0.06, 0.0]), res("left", [0.06, 0.0, 0.0])]
    assert chk.estimate_frame_yaw() is None, "forward +90, left -90: a mirror, not a yaw"
    chk.results = [res("forward", [0.01, 0.01, 0.06]), res("left", [0.0, 0.06, 0.0], True)]
    assert chk.estimate_frame_yaw() is None, "a mostly vertical move says nothing about yaw"


def test_alignment_passes_from_the_beside_stance_and_commands_nothing():
    ok, out, servo_calls, tp = _run_alignment(T.BESIDE_AXIS_MAP)
    assert ok, out
    assert servo_calls == [] and tp.s.latch_count == 0, "grip ignored, nothing commanded during alignment"
    assert out.count("PASS") == 3 and not tp.s.align_mode


def test_alignment_under_the_wrong_180deg_map_is_a_yaw_and_is_corrected_or_fails_loudly_without_auto_yaw():
    # a headset recentred facing +x under the 180 deg map (the station default): forward lands on -x. That is a
    # consistent 180 deg yaw, so the check corrects it for the session (the mapping is then identical to the
    # BESIDE map) and passes on the re-check; nothing is commanded either way.
    ok, out, servo_calls, tp = _run_alignment(T.DEFAULT_AXIS_MAP)
    assert ok and servo_calls == [] and tp.s.latch_count == 0, out
    assert "moved most along -x" in out and "rotated by" in out and "180 deg" in out and out.count("ALIGNMENT CHECK") == 2
    assert abs(abs(math.degrees(tp.cfg.headset_yaw)) - 180.0) < 2.0
    # with auto-yaw off it still fails loudly and suggests the map / the recentre
    robot = FakeRobot(verbose=False).connect()
    ctrl = T.ScriptedCheckController(reaction_s=0.1)
    tp2 = T.Teleop(robot, ctrl, T.TeleopConfig(axis_map=T.DEFAULT_AXIS_MAP, input_hz=120.0), verbose=False)
    tp2.start()
    try:
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            ok2 = T.AlignmentCheck(tp2, timeout=6.0, auto_yaw=False).run()
    finally:
        tp2.shutdown()
    out2 = buf.getvalue()
    assert not ok2 and "ALIGNMENT FAILED" in out2 and f"map that fits what you did: {T.BESIDE_AXIS_MAP}" in out2
    assert "headset tracking frame is yawed" in out2, "up passed, horizontal rotated -> recenter advice"


class _StillMovingAtGoController(T.ScriptedCheckController):
    """The operator is still travelling (up, 10 cm over 0.8 s from the moment the check starts) when the first
    step's countdown ends, then holds still; the scripted step moves play on top as usual."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.t_start = time.time()

    def get(self):
        pose, b = super().get()
        pose[:3, 3] += self.axes["up"] * 0.10 * self._ramp(time.time() - self.t_start, 0.0, 0.8)
        return pose, b


def test_alignment_waits_for_the_hand_to_rest_before_go_so_a_move_in_progress_is_not_measured():
    robot = FakeRobot(verbose=False).connect()
    ctrl = _StillMovingAtGoController(reaction_s=0.1, axis_map=T.BESIDE_AXIS_MAP)
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0), verbose=False)
    T.AlignmentCheck.COUNTDOWN_S = 0.0
    tp.start()
    try:
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            chk = T.AlignmentCheck(tp, timeout=6.0, attempts=1)
            ok = chk.run()
    finally:
        tp.shutdown()
    out = buf.getvalue()
    # measured from the start of the countdown the first move would be 6 cm of mostly +z and fail "forward";
    # measured from rest it is the clean 10 cm +x the script makes
    assert ok and "ALIGNMENT FAILED" not in out, out
    fwd = chk.results[0]
    assert fwd.name == "forward" and fwd.passed and fwd.delta is not None
    # (a step returns as soon as the hand has travelled HAND_MIN_M, so the recorded delta is ~6 cm, not the full 10)
    assert fwd.delta[0] > 0.055 and abs(fwd.delta[1]) < 0.01 and abs(fwd.delta[2]) < 0.01, fwd.delta
    assert "hold still a moment" in out, out          # the wait was long enough to say why GO had not come yet


def test_alignment_timed_out_moves_still_carry_their_delta_so_the_yaw_estimate_works():
    robot = FakeRobot(verbose=False).connect()
    ctrl = T.ScriptedCheckController(reaction_s=0.1, axis_map=T.BESIDE_AXIS_MAP, frame_yaw_deg=45.0)
    ctrl.HAND = 0.05                                   # every move stays below HAND_MIN_M (6 cm): all steps time out
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0), verbose=False)
    T.AlignmentCheck.COUNTDOWN_S = 0.0
    tp.start()
    try:
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            chk = T.AlignmentCheck(tp, timeout=2.5, attempts=1)
            ok = chk.run()
    finally:
        tp.shutdown()
    out = buf.getvalue()
    assert not ok and out.count("TIMEOUT: hand moved only 5.") == 6, out
    assert "Applying a -45 deg headset-yaw correction" in out and abs(chk.yaw_applied_deg + 45.0) < 2.0, out
    assert all(r.passed is None and r.delta is not None for r in chk.results)


def _sag(robot, deg):
    """Tilt the fake arm's actual pose by ``deg`` about base x (the hand sagging under the impedance spring)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    P = robot._pose.copy()
    P[:3, :3] = Rx @ P[:3, :3]
    robot._pose = P
    robot._target_pose = P.copy()


def test_dof4_holds_the_first_latch_orientation_across_grip_presses_so_sag_does_not_accumulate():
    robot, ctrl, tp = make(dof=4)
    R_home = robot.get_state()["ee_pose"][:3, :3].copy()
    for press in range(1, 9):
        engage(ctrl, tp)
        assert rot_err_deg(tp.s.ref_ee, np.block([[R_home, np.zeros((3, 1))], [np.zeros((1, 3)), 1]])) < 1e-9
        ctrl.buttons["RG"] = False
        tp._input_step(time.time())
        _sag(robot, 2.0)                                     # the hand sags 2 deg while the grip is released
    # after 8 presses with 2 deg of sag each, the commanded orientation is still home's (the old code: 16 deg off)
    engage(ctrl, tp)
    err = rot_err_deg(tp._compute_raw_target(ctrl.pose[:3, 3], ctrl.pose[:3, :3]),
                      np.block([[R_home, np.zeros((3, 1))], [np.zeros((1, 3)), 1]]))
    assert err < 1e-9, err
    # the position is re-taken from the actual pose at every press (no jump): ref_ee's translation is the robot's
    assert np.allclose(tp.s.ref_ee[:3, 3], robot.get_state()["ee_pose"][:3, 3])


def test_dof6_still_latches_the_actual_orientation():
    robot, ctrl, tp = make(dof=6)
    engage(ctrl, tp)
    ctrl.buttons["RG"] = False
    tp._input_step(time.time())
    _sag(robot, 5.0)
    engage(ctrl, tp)
    assert rot_err_deg(tp.s.ref_ee, robot.get_state()["ee_pose"]) < 1e-9


def test_alignment_corrects_a_yaw_that_still_passes_the_dominant_axis_test():
    """2026-12-04: a 43 deg yawed frame passed all three moves (forward = equal parts +x and +y) and the arm then moved
    diagonally under the hand; a rotation of YAW_CORRECT_DEG or more is corrected whether or not the moves passed."""
    robot = FakeRobot(verbose=False).connect()
    ctrl = T.ScriptedCheckController(reaction_s=0.1, axis_map=T.BESIDE_AXIS_MAP, frame_yaw_deg=40.0)
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(axis_map=T.BESIDE_AXIS_MAP, input_hz=120.0), verbose=False)
    T.AlignmentCheck.COUNTDOWN_S = 0.0
    tp.start()
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            chk = T.AlignmentCheck(tp, timeout=6.0, attempts=1)
            ok = chk.run()
    finally:
        tp.shutdown()
    out = buf.getvalue()
    assert ok, out
    assert chk.yaw_applied_deg is not None and abs(chk.yaw_applied_deg + 40.0) < 3.0, out
    assert abs(math.degrees(tp.cfg.headset_yaw) + 40.0) < 3.0 and out.count("ALIGNMENT CHECK") == 2
