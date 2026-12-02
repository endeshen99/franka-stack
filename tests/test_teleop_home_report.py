"""Offline tests for teleop --home-first (prompt, blocking slow home, satisfies --require-home) and
--tracking-report (statistics from the servo log). FakeRobot + scripted controllers only."""
from __future__ import annotations

import contextlib
import io
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import teleop as T  # noqa: E402
from robot import HOME_Q, FakeRobot  # noqa: E402

DT = 1.0 / 30.0


# --------------------------------------------------------------------------------------------
# --home-first
# --------------------------------------------------------------------------------------------
def _away_robot(events):
    class Away(FakeRobot):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._q = HOME_Q + np.array([0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3])

        def home(self, blocking=True, dynamics=1.0):
            events.append(("home", blocking, dynamics))
            super().home(blocking=blocking, dynamics=dynamics)

    return Away


def _main(args, tmp_path, name="log.csv"):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = T.main(["--dry-run", "--fake-controller", "--log", str(tmp_path / name), *args])
    return rc, buf.getvalue()


def test_home_first_counts_down_homes_slowly_then_require_home_is_satisfied(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(T, "FakeRobot", _away_robot(events))
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("no prompt without --home-confirm"))
    rc, out = _main(["--home-first", "--home-countdown-s", "0", "--duration", "0.3"], tmp_path)
    assert rc == 0, out
    assert events == [("home", True, T.HOME_DYN)], "exactly one blocking home() at the slow per-motion factor"
    i_table = out.index("out of tolerance")                       # current vs HOME_Q printed first
    i_prompt = out.index("Arm will move to HOME in 0 s")
    i_home = out.index("home() done")
    i_ok = out.index("start pose check (tolerance 5.0 deg per joint): OK")
    i_run = out.index("hold side grip to move")
    assert i_table < i_prompt < i_home < i_ok < i_run
    assert "REFUSING TO START" not in out and "q1" in out and "HOME_Q" in out
    assert f"{T.HOME_DYN:g} x robot 0.1 = {T.HOME_DYN * 0.1:.3f}" in out


def test_home_first_already_home_does_not_move(monkeypatch, tmp_path):
    events = []

    class AtHome(FakeRobot):
        def home(self, blocking=True, dynamics=1.0):
            events.append("home"); super().home(blocking=blocking, dynamics=dynamics)

    monkeypatch.setattr(T, "FakeRobot", AtHome)
    rc, out = _main(["--home-first", "--home-countdown-s", "0", "--duration", "0.3"], tmp_path)
    assert rc == 0 and events == [] and "already within tolerance of HOME_Q; not moving" in out
    assert "Arm will move" not in out and "hold side grip to move" in out


def test_home_first_q_or_eof_quits_without_moving(monkeypatch, tmp_path):
    for answer in ("q", "Q ", "quit"):
        events = []
        monkeypatch.setattr(T, "FakeRobot", _away_robot(events))
        monkeypatch.setattr("builtins.input", lambda *_, _a=answer: _a)
        rc, out = _main(["--home-first", "--home-confirm", "--duration", "0.3"], tmp_path)
        assert rc == 4 and events == [] and "nothing moved" in out
        assert "hold side grip to move" not in out and "REFUSING" not in out

    def eof(*_):
        raise EOFError

    events = []
    monkeypatch.setattr(T, "FakeRobot", _away_robot(events))
    monkeypatch.setattr("builtins.input", eof)
    rc, out = _main(["--home-first", "--home-confirm", "--duration", "0.3"], tmp_path)
    assert rc == 4 and events == []
    # Enter at the prompt homes
    events = []
    monkeypatch.setattr(T, "FakeRobot", _away_robot(events))
    monkeypatch.setattr("builtins.input", lambda *_: "")
    rc, out = _main(["--home-first", "--home-confirm", "--duration", "0.3"], tmp_path)
    assert rc == 0 and events == [("home", True, T.HOME_DYN)] and "Enter to continue" in out


def test_home_first_runs_after_connect_and_before_the_alignment_check(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(T, "FakeRobot", _away_robot(events))
    monkeypatch.setattr("builtins.input", lambda *_: "")

    class StubAlign:
        def __init__(self, tp, timeout=30.0, **kw):
            self.tp = tp

        def run(self):
            events.append(("align",))
            return False

    monkeypatch.setattr(T, "AlignmentCheck", StubAlign)
    rc, out = _main(["--home-first", "--home-countdown-s", "0", "--align", "--no-tracking-check", "--duration", "0.3"], tmp_path)
    assert rc == 3, "the stubbed alignment check fails -> exit 3"
    assert [e[0] for e in events] == ["home", "align"]
    assert out.index("connect(") < out.index("Arm will move to HOME") if "connect(" in out else True
    assert "hold side grip to move" not in out


def test_home_first_failure_is_reported_not_raised(monkeypatch, tmp_path):
    events = []
    Away = _away_robot(events)

    class Broken(Away):
        def home(self, blocking=True, dynamics=1.0):
            raise RuntimeError("libfranka: reflex")

    monkeypatch.setattr(T, "FakeRobot", Broken)
    rc, out = _main(["--home-first", "--home-countdown-s", "0", "--duration", "0.3"], tmp_path)
    assert rc == 2 and "home() FAILED" in out and "reflex" in out and "hold side grip" not in out


def test_home_first_helper_directly():
    robot = FakeRobot(verbose=False).connect()                      # at HOME: nothing moves
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        assert T.home_first(robot, math.radians(5), dynamics=0.25, robot_dyn=0.1, countdown_s=0.0) == 0
    assert not any("home(" in m for m in robot.log) and "not moving" in buf.getvalue()
    away = _away_robot([])(verbose=False).connect()                 # away from HOME: countdown then home()
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        assert T.home_first(away, math.radians(5), dynamics=0.25, robot_dyn=0.1, countdown_s=0.0) == 0
    assert any("dynamics=0.25" in m for m in away.log) and "Ctrl-C to abort" in buf.getvalue()
    away = _away_robot([])(verbose=False).connect()
    with contextlib.redirect_stdout(io.StringIO()):
        assert T.home_first(away, math.radians(5), ask=lambda _: "q", confirm=True) == 4
    assert not any("home(" in m for m in away.log)


# --------------------------------------------------------------------------------------------
# --tracking-report: pure computation on synthetic arrays
# --------------------------------------------------------------------------------------------
def _synthetic(alpha=0.25, relatch_at=None):
    """Latch at row 10, target +1 cm/tick in x for rows 11..20, hold 21..40, release at 41, log to row 130.
    The EE closes ``alpha`` of the remaining error per tick (FakeRobot-style first-order lag)."""
    n = 131
    t = np.arange(n) * DT
    clutch = np.zeros(n, bool)
    tgt = np.full((n, 3), np.nan)
    ee = np.tile([0.3, 0.0, 0.5], (n, 1))
    clutch[10:41] = True
    tgt[10] = ee[10]
    for i in range(11, n):
        tgt[i] = tgt[i - 1] + ([0.01, 0, 0] if i <= 20 else [0, 0, 0])
        ee[i] = ee[i - 1] + alpha * (tgt[i] - ee[i - 1])
    if relatch_at is not None:                  # grip again before the 2 s settle window ends
        clutch[relatch_at:] = True
        tgt[relatch_at] = ee[relatch_at]
        for i in range(relatch_at + 1, n):
            tgt[i] = tgt[relatch_at]
            ee[i] = ee[i - 1] + alpha * (tgt[i] - ee[i - 1])
    return t, clutch, tgt, ee


def test_report_error_stats_use_only_clutched_rows_with_data():
    t, clutch, tgt, ee = _synthetic()
    rep = T.TrackingReport.compute(t, clutch, tgt, ee)
    err = np.linalg.norm(tgt - ee, axis=1)
    sel = clutch & np.isfinite(err)
    assert rep.n_err == 31 and rep.segments == 1 and rep.rows == 131
    assert np.isclose(rep.err_mean_m, err[sel].mean()) and np.isclose(rep.err_p95_m, np.percentile(err[sel], 95))
    assert np.isclose(rep.err_max_m, err[sel].max()) and rep.err_max_m < 0.03 + 1e-9
    assert np.isclose(rep.clutched_s, t[40] - t[10])


def test_report_lag_is_time_from_target_stop_to_within_5mm_and_ignores_the_latch_jump():
    t, clutch, tgt, ee = _synthetic(alpha=0.25)
    rep = T.TrackingReport.compute(t, clutch, tgt, ee)
    err = np.linalg.norm(tgt - ee, axis=1)
    # the only stop event is row 21 (first tick with the target stationary); the latch at row 10 is not one,
    # nor is the release at 41 (the target was already still)
    j = next(k for k in range(21, 131) if err[k] <= 0.005)
    assert rep.lags_s == [pytest.approx(t[j] - t[21])] and rep.lag_interrupted == 0 and rep.lag_unsettled == 0
    assert 0.15 < rep.lags_s[0] < 0.25, "alpha 0.25 from a 3 cm steady-state lag: ~6 ticks"
    # a faster robot settles sooner
    fast = T.TrackingReport.compute(*_synthetic(alpha=0.6))
    assert fast.lags_s and fast.lags_s[0] < rep.lags_s[0]


def test_report_release_while_moving_counts_as_a_stop_event_and_interrupted_events_are_counted():
    t, clutch, tgt, ee = _synthetic()
    # variant: release at row 15 while the target is still moving -> stop event at the release row
    clutch2 = clutch.copy()
    clutch2[15:] = False
    tgt2 = tgt.copy()
    ee2 = ee.copy()
    for i in range(15, 131):                   # target frozen at row 14's value, EE converges
        tgt2[i] = tgt2[14]
        ee2[i] = ee2[i - 1] + 0.25 * (tgt2[i] - ee2[i - 1])
    rep = T.TrackingReport.compute(t, clutch2, tgt2, ee2)
    err = np.linalg.norm(tgt2 - ee2, axis=1)
    j = next(k for k in range(15, 131) if err[k] <= 0.005)
    assert rep.lags_s == [pytest.approx(t[j] - t[15])]
    # variant: target stops at 21, restarts at 23 before the EE settles -> interrupted, no lag sample
    tgt3 = tgt.copy()
    ee3 = ee.copy()
    for i in range(23, 41):
        tgt3[i] = tgt3[i - 1] + [0.01, 0, 0]
    for i in range(23, 131):
        ee3[i] = ee3[i - 1] + 0.25 * (tgt3[i] - ee3[i - 1])
    rep3 = T.TrackingReport.compute(t, clutch, tgt3, ee3)
    assert rep3.lag_interrupted == 1 and len(rep3.lags_s) == 1, "the final stop (release at 41) still settles"


def test_report_settled_error_two_seconds_after_release():
    t, clutch, tgt, ee = _synthetic()
    rep = T.TrackingReport.compute(t, clutch, tgt, ee)
    err = np.linalg.norm(tgt - ee, axis=1)
    k = next(k for k in range(41, 131) if t[k] >= t[41] + 2.0)
    assert len(rep.releases) == 1
    r = rep.releases[0]
    assert r.index == 1 and np.isclose(r.t_release, t[41])
    assert np.isclose(r.err_at_release_m, err[40]) and np.isclose(r.err_settled_m, err[k]) and r.note == ""
    assert r.err_settled_m < r.err_at_release_m
    # too short a log after the release -> not evaluated, says why
    short = T.TrackingReport.compute(t[:60], clutch[:60], tgt[:60], ee[:60])
    assert short.releases[0].err_settled_m is None and "log ended" in short.releases[0].note
    # re-latched inside the 2 s window -> not evaluated
    re = T.TrackingReport.compute(*_synthetic(relatch_at=60))
    assert re.releases[0].err_settled_m is None and "re-latched" in re.releases[0].note and re.segments == 2


def test_report_format_and_empty_log():
    rep = T.TrackingReport.compute(*_synthetic(), path="x.csv")
    txt = rep.format()
    assert "tracking report: x.csv (131 rows" in txt and "while clutched: mean" in txt and "p95" in txt
    assert "lag after the target stops (until the EE is within 5 mm): mean" in txt
    assert "settled error 2.0 s after release:" in txt and "#1 t=" in txt and "mm at release" in txt
    n = 20
    empty = T.TrackingReport.compute(np.arange(n) * DT, np.zeros(n, bool), np.full((n, 3), np.nan),
                                     np.zeros((n, 3)))
    e = empty.format()
    assert "no clutched samples" in e and "no settled stop events" in e and "(no releases)" in e
    assert math.isnan(empty.err_mean_m) and math.isnan(empty.lag_mean_s)


# --------------------------------------------------------------------------------------------
# --tracking-report from a real Teleop + FakeRobot servo log
# --------------------------------------------------------------------------------------------
class Ctrl:
    def __init__(self):
        self.pose = np.eye(4)
        self.pose[:3, 3] = [0.1, 1.2, -0.4]
        self.buttons = T._buttons()

    def get(self):
        return self.pose.copy(), dict(self.buttons)

    def close(self):
        pass


def test_report_from_a_fakerobot_servo_log(tmp_path):
    path = str(tmp_path / "run.csv")
    robot = FakeRobot(verbose=False, servo_alpha=0.25).connect()
    ctrl = Ctrl()
    logger = T.TeleopLogger(path)
    # controller_timeout_s: a perfectly still fake hand would otherwise trip the stale-pose watchdog
    # leash_m=0: this test measures the FakeRobot's own first-order lag (3 cm steady state at 1 cm/tick),
    # which the default 3 cm leash would otherwise cap
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(alpha=1.0, pos_scale=1.0, controller_timeout_s=10.0, leash_m=0.0),
                  verbose=False, logger=logger)
    now = [1000.0]
    tp.t_start = now[0]

    def tick():
        tp._servo_step()
        tp._log_row(now[0], robot.get_state())
        now[0] += DT

    for _ in range(5):
        tick()                                    # idle, no target yet
    ctrl.buttons["RG"] = True
    tp._input_step(now[0])                        # latch
    tick()
    for _ in range(10):                           # hand forward 1 cm per tick -> target +x 1 cm per tick
        ctrl.pose[:3, 3] += [0, 0, -0.01]
        tp._input_step(now[0])
        tick()
    for _ in range(20):                           # hand still: target holds, FakeRobot converges
        tp._input_step(now[0])
        tick()
    ctrl.buttons["RG"] = False
    tp._input_step(now[0])                        # release: target frozen; the leashes keep serving it
    for _ in range(70):
        tick()
    logger.close()

    rep = T.TrackingReport.from_csv(path)
    assert rep.rows == 106 and rep.segments == 1 and rep.n_err == 31
    assert 0.0 < rep.err_mean_m < 0.03 and rep.err_p95_m <= rep.err_max_m < 0.03 + 1e-6
    assert len(rep.lags_s) == 1 and 0.15 < rep.lags_s[0] < 0.25 and rep.lag_interrupted == rep.lag_unsettled == 0
    assert len(rep.releases) == 1
    r = rep.releases[0]
    assert r.err_settled_m is not None and r.err_settled_m < 1e-3
    # after the release the frozen target is still served (leashes active), so the EE keeps converging onto it:
    # settled error is no larger than at release, and far below the FakeRobot's 1 cm/tick lag
    assert r.err_settled_m <= r.err_at_release_m + 1e-9
    assert "#1 t=" in rep.format()


def test_tracking_report_flag_end_to_end(tmp_path):
    rc, out = _main(["--tracking-report", "--duration", "2.5"], tmp_path, "e2e.csv")
    assert rc == 0, out
    assert "[teleop] tracking report:" in out and "while clutched: mean" in out and "settled error 2.0 s after release" in out
    rep = T.TrackingReport.from_csv(str(tmp_path / "e2e.csv"))
    assert rep.n_err > 0 and rep.segments >= 1 and rep.releases, "FakeController grips from t=1 s and B releases at 2.5 s"
    assert rep.releases[-1].err_settled_m is None and "log ended" in rep.releases[-1].note
    # nothing clutched (B before the grip starts) -> graceful report
    rc, out = _main(["--tracking-report", "--duration", "0.5"], tmp_path, "short.csv")
    assert rc == 0 and "no clutched samples" in out


def test_home_first_retries_once_after_a_reflex_at_the_start_of_the_move(monkeypatch, tmp_path):
    """2026-12-02: libfranka aborted the homing move at 0.0 s (acceleration discontinuity, success rate 0.4);
    recover, then one more move, like the robot server's homing."""
    events = []
    Away = _away_robot(events)

    class ReflexOnce(Away):
        def home(self, blocking=True, dynamics=1.0):
            if not any(e[0] == "home" for e in events):
                events.append(("home", blocking, dynamics))
                self._errors = True
                raise RuntimeError("libfranka: Move command aborted: motion aborted by reflex! "
                                   "[\"joint_motion_generator_acceleration_discontinuity\"]")
            super().home(blocking=blocking, dynamics=dynamics)

        def recover(self):
            events.append(("recover",))
            return super().recover()

    monkeypatch.setattr(T, "FakeRobot", ReflexOnce)
    rc, out = _main(["--home-first", "--home-countdown-s", "0", "--duration", "0.3"], tmp_path)
    assert rc == 0, out
    assert [e[0] for e in events] == ["home", "recover", "home"]
    assert "ended in a reflex" in out and "one more homing move" in out and "home() done" in out
    assert "start pose check (tolerance 5.0 deg per joint): OK" in out


def test_home_first_accepts_a_reflex_that_ends_with_the_arm_at_home(monkeypatch, tmp_path):
    events = []
    Away = _away_robot(events)

    class ReflexAtHome(Away):
        def home(self, blocking=True, dynamics=1.0):
            super().home(blocking=blocking, dynamics=dynamics)     # the fake arrives (Away logs the event)...
            self._errors = True
            raise RuntimeError("libfranka: reflex at the end of the move")   # ...then libfranka complains

        def recover(self):
            events.append(("recover",))
            return super().recover()

    monkeypatch.setattr(T, "FakeRobot", ReflexAtHome)
    rc, out = _main(["--home-first", "--home-countdown-s", "0", "--duration", "0.3"], tmp_path)
    assert rc == 0, out
    assert [e[0] for e in events] == ["home", "recover"], "no second move when the arm is already at HOME_Q"
    assert "arm is at HOME_Q: continuing" in out


def test_home_first_recovers_a_robot_already_in_error_before_moving(monkeypatch, tmp_path):
    events = []
    Away = _away_robot(events)

    class InError(Away):
        def connect(self, *a, **k):
            r = super().connect(*a, **k)
            self._errors = True                      # left over from the previous session's reflex
            return r

        def recover(self):
            events.append(("recover",))
            return super().recover()

    monkeypatch.setattr(T, "FakeRobot", InError)
    rc, out = _main(["--home-first", "--home-countdown-s", "0", "--duration", "0.3"], tmp_path)
    assert rc == 0, out
    assert [e[0] for e in events] == ["recover", "home"]
    assert "recovering before the homing move" in out
