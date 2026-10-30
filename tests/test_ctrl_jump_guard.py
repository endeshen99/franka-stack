"""Controller-jump guard (2026-10-29): a raw controller pose step beyond --ctrl-jump-m / --ctrl-jump-deg between
consecutive input ticks is lost Quest tracking -> target frozen, clutch dropped, release + re-grip required,
counted in the log and the tracking report. Scripted controller that teleports; FakeRobot only."""
from __future__ import annotations

import contextlib
import io
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import teleop as T  # noqa: E402
from robot import FakeRobot  # noqa: E402

TICK = 1.0 / 60.0


class TeleportController:
    """Scripted right controller: moves smoothly by ``step`` per tick, and teleports when told to."""

    def __init__(self):
        self.pose = np.eye(4)
        self.pose[:3, 3] = [0.1, 1.2, -0.4]
        self.buttons = T._buttons()
        self.step = np.zeros(3)

    def teleport(self, dpos=(0, 0, 0), drot_deg=0.0, axis=(0, 1, 0)):
        self.pose[:3, 3] += np.asarray(dpos, dtype=float)
        if drot_deg:
            rv = np.asarray(axis, dtype=float) / np.linalg.norm(axis) * math.radians(drot_deg)
            self.pose[:3, :3] = T.rotvec_to_matrix(rv) @ self.pose[:3, :3]

    def get(self):
        self.pose[:3, 3] += self.step
        return self.pose.copy(), dict(self.buttons)

    def close(self):
        pass


def make(**cfg):
    robot = FakeRobot(verbose=False).connect()
    ctrl = TeleportController()
    cfg.setdefault("alpha", 1.0)
    cfg.setdefault("controller_timeout_s", 10.0)
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(pos_scale=1.0, **cfg), verbose=False)
    return robot, ctrl, tp


def run_ticks(tp, t, n, dt=TICK):
    for _ in range(n):
        tp._input_step(t)
        t += dt
    return t


def test_jump_while_clutched_freezes_target_drops_clutch_and_requires_regrip():
    robot, ctrl, tp = make()
    servo_calls = []
    robot.servo = lambda pose, dynamics=None: servo_calls.append(pose.copy())
    t = 1000.0
    ctrl.step[:] = [0, 0, -0.005]                              # 0.3 m/s forward, a normal fast hand
    t = run_ticks(tp, t, 3)
    ctrl.buttons["RG"] = True
    t = run_ticks(tp, t, 1)
    assert tp._servo_step() is not None and tp.s.clutch        # engaged
    t = run_ticks(tp, t, 6)
    tp._servo_step()
    frozen = tp.s.target.copy()
    n_servo = len(servo_calls)
    # the glitch: 135 mm in one input tick (the 16:40 log), orientation untouched
    ctrl.teleport(dpos=(-0.014, 0.018, 0.134))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        t = run_ticks(tp, t, 1)
    out = buf.getvalue()
    # 135 mm teleport plus the 5 mm forward step of that tick -> 131 mm in one input tick
    assert "CTRL_JUMP GUARD" in out and "Quest tracking lost" in out and "jumped 131 mm" in out, out
    assert not tp.s.clutch and tp.s.grip_blocked and tp.s.raw_target is None
    assert tp.s.ctrl_jump_count == 1 and tp.s.guard_trips == 1 and tp.s.last_guard.startswith("ctrl_jump")
    assert 0.125 < tp.s.last_ctrl_jump[0] < 0.14 and tp.s.last_ctrl_jump[1] < 0.1
    # target frozen: no further servo commands, the last commanded target is untouched
    for _ in range(5):
        assert tp._servo_step() is None
    assert len(servo_calls) == n_servo and np.allclose(tp.s.target, frozen)
    # the held grip, now moving smoothly again, must NOT re-latch
    ctrl.step[:] = [0, 0, -0.002]
    with contextlib.redirect_stdout(io.StringIO()):
        t = run_ticks(tp, t, 10)
    assert not tp.s.clutch and tp.s.latch_count == 1 and tp.s.ctrl_jump_count == 1, "smooth motion after the jump is fine"
    # release, re-grip: fresh latch at the new pose, zero first-tick error, servo resumes
    ctrl.buttons["RG"] = False
    with contextlib.redirect_stdout(io.StringIO()):
        t = run_ticks(tp, t, 2)
    assert not tp.s.grip_blocked
    ctrl.buttons["RG"] = True
    t = run_ticks(tp, t, 1)
    assert tp.s.clutch and tp.s.latch_count == 2 and tp.s.engage_pending
    new = tp._servo_step()
    assert new is not None and len(servo_calls) == n_servo + 1
    assert np.allclose(new[:3, 3], robot.get_state()["ee_pose"][:3, 3], atol=1e-9)


def test_rotation_jump_trips_and_small_rotation_does_not():
    robot, ctrl, tp = make(ctrl_jump_deg=20.0)
    t = run_ticks(tp, 1000.0, 2)
    ctrl.buttons["RG"] = True
    t = run_ticks(tp, t, 1)
    tp._servo_step()
    ctrl.teleport(drot_deg=10.0)                                # fast wrist flick: allowed
    t = run_ticks(tp, t, 1)
    assert tp.s.clutch and tp.s.ctrl_jump_count == 0
    ctrl.teleport(drot_deg=30.0)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        t = run_ticks(tp, t, 1)
    assert not tp.s.clutch and tp.s.ctrl_jump_count == 1 and "30 deg" in buf.getvalue()


def test_smooth_fast_move_never_trips():
    robot, ctrl, tp = make()
    t = run_ticks(tp, 1000.0, 2)
    ctrl.buttons["RG"] = True
    t = run_ticks(tp, t, 1)
    tp._servo_step()
    ctrl.step[:] = [0.02, 0.0, -0.03]                           # 36 mm per tick = 2.2 m/s, still below 50 mm
    for _ in range(60):
        t = run_ticks(tp, t, 1)
        tp._servo_step()
    assert tp.s.clutch and tp.s.ctrl_jump_count == 0 and tp.s.guard_trips == 0


def test_thresholds_scale_with_a_late_input_thread():
    robot, ctrl, tp = make()
    t = run_ticks(tp, 1000.0, 2)
    ctrl.buttons["RG"] = True
    t = run_ticks(tp, t, 1)
    tp._servo_step()
    # the input thread stalled 100 ms (6 ticks): a 0.6 m/s hand moved 6 cm meanwhile -> not a glitch
    ctrl.teleport(dpos=(0, 0, -0.06))
    t = run_ticks(tp, t + 0.100, 1)
    assert tp.s.clutch and tp.s.ctrl_jump_count == 0
    # the same 6 cm within one nominal tick -> glitch
    ctrl.teleport(dpos=(0, 0, -0.06))
    with contextlib.redirect_stdout(io.StringIO()):
        t = run_ticks(tp, t, 1)
    assert not tp.s.clutch and tp.s.ctrl_jump_count == 1
    # the scaling is capped at 10 ticks (50 cm): a 0.5 s gap does not excuse a 60 cm jump
    ctrl.buttons["RG"] = False
    with contextlib.redirect_stdout(io.StringIO()):
        t = run_ticks(tp, t, 2)
    ctrl.buttons["RG"] = True
    t = run_ticks(tp, t, 1)
    tp._servo_step()
    ctrl.teleport(dpos=(0.6, 0, 0))
    with contextlib.redirect_stdout(io.StringIO()):
        t = run_ticks(tp, t + 0.5, 1)
    assert not tp.s.clutch and tp.s.ctrl_jump_count == 2


def test_jump_while_unclutched_is_counted_only_and_disable_flag():
    robot, ctrl, tp = make()
    t = run_ticks(tp, 1000.0, 2)
    ctrl.teleport(dpos=(0.2, 0, 0))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        t = run_ticks(tp, t, 1)
    assert tp.s.ctrl_jump_count == 1 and tp.s.guard_trips == 0 and not tp.s.grip_blocked
    assert "unclutched, counted only" in buf.getvalue()
    ctrl.buttons["RG"] = True                                   # the grip still works afterwards
    t = run_ticks(tp, t, 1)
    assert tp.s.clutch and tp._servo_step() is not None
    robot, ctrl, tp = make(ctrl_jump_m=0.0, ctrl_jump_deg=0.0)
    t = run_ticks(tp, 1000.0, 2)
    ctrl.buttons["RG"] = True
    t = run_ticks(tp, t, 1)
    tp._servo_step()
    ctrl.teleport(dpos=(0.5, 0, 0), drot_deg=90)
    t = run_ticks(tp, t, 1)
    assert tp.s.clutch and tp.s.ctrl_jump_count == 0, "guard disabled"


def test_jumps_are_logged_and_counted_in_the_tracking_report(tmp_path):
    path = str(tmp_path / "jump.csv")
    robot = FakeRobot(verbose=False).connect()
    ctrl = TeleportController()
    logger = T.TeleopLogger(path)
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(alpha=1.0, pos_scale=1.0, controller_timeout_s=10.0), verbose=False, logger=logger)
    now = [1000.0]
    tp.t_start = now[0]

    def tick():                                  # one servo tick = two input ticks
        for _ in range(2):
            tp._input_step(now[0])
            now[0] += TICK
        tp._servo_tick()

    for _ in range(3):
        tick()
    ctrl.buttons["RG"] = True
    for _ in range(6):
        tick()
    ctrl.teleport(dpos=(0, 0, 0.135))
    with contextlib.redirect_stdout(io.StringIO()):
        tick()                                   # clutched jump
    ctrl.buttons["RG"] = False
    for _ in range(3):
        tick()
    ctrl.teleport(dpos=(0.2, 0, 0))
    with contextlib.redirect_stdout(io.StringIO()):
        tick()                                   # unclutched jump
    for _ in range(3):
        tick()
    logger.close()
    import csv
    rows = list(csv.DictReader(open(path)))
    assert [int(r["ctrl_jump_count"]) for r in rows] == [0] * 9 + [1] * 4 + [2] * 4
    rep = T.TrackingReport.from_csv(path)
    assert rep.ctrl_jumps is not None and len(rep.ctrl_jumps) == 2
    assert rep.ctrl_jumps[0][1] is True and rep.ctrl_jumps[1][1] is False
    txt = rep.format()
    assert "controller jumps (lost tracking): 2 (1 while clutched -> clutch dropped, target frozen)" in txt
    # old logs without the column say so (a copy of this log with the counter columns stripped)
    old_path = str(tmp_path / "old.csv")
    with open(path) as src, open(old_path, "w", newline="") as dst:
        rd = csv.DictReader(src)
        keep = [c for c in rd.fieldnames if c not in T.TeleopLogger.COUNTER_COLUMNS]
        wr = csv.DictWriter(dst, fieldnames=keep, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rd)
    old = T.TrackingReport.from_csv(old_path)
    assert old.ctrl_jumps is None and "no ctrl_jump_count column" in old.format()


def test_cli_flags_are_plumbed(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rc = T.main(["--dry-run", "--fake-controller", "--duration", "0.2", "--ctrl-jump-m", "0.07", "--ctrl-jump-deg", "25",
                     "--log", str(tmp_path / "c.csv")])
    assert rc == 0 and "controller jump 70 mm / 25 deg per input tick" in buf.getvalue()
