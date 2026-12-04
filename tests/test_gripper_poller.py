"""FrankaArm gripper thread (2026-10-29): the Franka Hand is only ever touched from one daemon thread;
get_state()/gripper_width read a cache. Stubs stand in for franky's Robot and Gripper; nothing touches the
network. Also the tau_frac 1.5 default and its printed bound line."""
from __future__ import annotations

import contextlib
import io
import math
import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot as R  # noqa: E402


class StubBoolFuture:
    """franky.BoolFuture stand-in: completes ``after_s`` after creation with ``value`` (or raises on get)."""

    def __init__(self, after_s=0.1, value=True, raise_msg=None):
        self.t_done = time.monotonic() + after_s
        self.value, self.raise_msg = value, raise_msg

    def wait(self, timeout=None):
        if timeout is None:
            time.sleep(max(0.0, self.t_done - time.monotonic()))
            return True
        return time.monotonic() >= self.t_done or (time.sleep(min(timeout, max(0.0, self.t_done - time.monotonic()))) or
                                                   time.monotonic() >= self.t_done)

    def get(self):
        if self.raise_msg:
            raise RuntimeError(self.raise_msg)
        return self.value


class StubGripper:
    """franky.Gripper stand-in whose network calls block for ``read_s`` (sleep releases the GIL like I/O)."""

    def __init__(self, read_s=0.08):
        self.read_s = read_s
        self.reads = 0
        self.read_threads = set()
        self.cmd_threads = set()
        self.cmds = []
        self.stopped = 0

    @property
    def width(self):
        self.read_threads.add(threading.current_thread().name)
        time.sleep(self.read_s)
        self.reads += 1
        return 0.02 + 0.001 * self.reads

    def move_async(self, width, speed):
        self.cmd_threads.add(threading.current_thread().name)
        self.cmds.append(("move", width, speed))
        time.sleep(self.read_s)                       # the command handshake blocks too
        return StubBoolFuture(after_s=0.15, value=True)

    def grasp_async(self, width, speed, force, eps_in, eps_out):
        self.cmd_threads.add(threading.current_thread().name)
        self.cmds.append(("grasp", width, force))
        time.sleep(self.read_s)
        if force < 0:
            raise RuntimeError("libfranka: gripper command rejected")
        return StubBoolFuture(after_s=0.15, value=force < 100, raise_msg=None if force < 1000 else "grasp failed")

    def open_async(self, speed):
        self.cmds.append(("open", speed))
        return StubBoolFuture(after_s=0.05, value=True)

    def stop(self):
        self.stopped += 1


class _Vec:
    def __init__(self, v):
        self._v = v

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._v, dtype=dtype)


class StubState:
    class _Aff:
        matrix = R.HOME_POSE.copy()

    class _Time:
        @staticmethod
        def to_sec():
            return 1.0

    O_T_EE = _Aff()
    q = R.HOME_Q.copy()
    dq = np.zeros(7)
    time = _Time()
    current_errors = "[]"
    last_motion_errors = "[]"


class StubRobot:
    state = StubState()
    has_errors = False
    is_in_control = False

    def stop(self):
        pass


def _arm(read_s=0.08, poll_s=0.1):
    arm = R.FrankaArm()                      # no connect(): nothing touches the network
    arm._robot = StubRobot()
    arm._gripper = StubGripper(read_s=read_s)
    arm.gripper_poll_s = poll_s
    arm._start_gripper_thread()
    return arm


def _wait_for(pred, timeout=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.005)
    return False


def test_get_state_returns_in_under_2ms_while_the_gripper_thread_reads_for_80ms():
    arm = _arm(read_s=0.08, poll_s=0.1)
    try:
        assert _wait_for(lambda: arm.gripper_read_count >= 1), "warm-up: the first poll must land"
        w0 = arm.gripper_width
        assert w0 > 0.02
        durations = []
        n_reads_before = arm.gripper_read_count
        t_end = time.monotonic() + 1.0
        while time.monotonic() < t_end:                     # spans ~10 polls of 80 ms each
            t0 = time.perf_counter()
            st = arm.get_state()
            durations.append((time.perf_counter() - t0) * 1000.0)
            assert math.isfinite(st["gripper_width"])
            time.sleep(0.002)
        # < 2 ms per call; the 95th percentile absorbs scheduler noise on a loaded box, and the worst case must
        # still be nowhere near the 80 ms read (a single wait for it would show as >= 80 ms)
        p95, worst = float(np.percentile(durations, 95)), max(durations)
        assert p95 < 2.0 and worst < 20.0, f"get_state p95 {p95:.2f} ms, worst {worst:.2f} ms while the gripper thread was reading"
        assert arm.gripper_read_count - n_reads_before >= 4, "the thread kept polling meanwhile"
        assert arm.gripper_width > w0, "the cache follows the polled value"
        assert arm.gripper_width_age_s < 0.5
        g = arm._gripper
        assert g.read_threads == {"franka-gripper"}, "width is only ever read on the gripper thread"
        assert g.reads >= 5 and arm.gripper_read_ms_last >= 80.0
    finally:
        arm.close()
    assert arm._gripper_thread is None and not any(t.name == "franka-gripper" for t in threading.enumerate())


def test_gripper_width_never_triggers_a_read_itself():
    arm = _arm(read_s=0.0, poll_s=10.0)       # thread parked: at most the first poll
    try:
        _wait_for(lambda: arm.gripper_read_count >= 1)
        n = arm.gripper_read_count
        for _ in range(500):
            arm.gripper_width
            arm.get_state()
        assert arm.gripper_read_count == n
    finally:
        arm.close()


def test_gripper_commands_run_on_the_worker_and_results_are_cached():
    arm = _arm(read_s=0.08, poll_s=0.1)
    try:
        t0 = time.perf_counter()
        fut = arm.gripper_move(0.04, speed=0.1)
        assert (time.perf_counter() - t0) * 1000 < 2.0, "the caller does not pay for the 80 ms handshake"
        assert isinstance(fut, R.GripperFuture) and not fut.done()
        assert fut.wait(2.0) and fut.get() is True and fut.error is None
        assert arm.gripper_last_result is True
        assert arm._gripper.cmd_threads == {"franka-gripper"} and arm._gripper.cmds[-1] == ("move", 0.04, 0.1)
        assert arm.gripper_wait(1.0) is True
        # a grasp that libfranka reports as not holding
        fut = arm.gripper_grasp(0.0, force=200.0)
        assert fut.wait(2.0) and fut.get() is False and arm.gripper_last_result is False
        # a rejected command: future resolves False with the error text, nothing raised on the caller
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            fut = arm.gripper_grasp(0.0, force=-1.0)
            assert fut.wait(2.0) and fut.get() is False and "rejected" in fut.error
        assert "gripper command failed" in buf.getvalue()
        # the width poll resumes after commands
        n = arm.gripper_read_count
        assert _wait_for(lambda: arm.gripper_read_count > n)
    finally:
        arm.close()


def test_second_command_supersedes_an_unfinished_one():
    arm = _arm(read_s=0.0, poll_s=10.0)
    try:
        f1 = arm.gripper_open()
        f2 = arm.gripper_move(0.05)
        assert f2.wait(2.0) and f2.get() is True
        assert f1.done() and f1.get() is False and "superseded" in f1.error
    finally:
        arm.close()


def test_stop_and_close_serialise_with_the_gripper_thread():
    arm = _arm(read_s=0.05, poll_s=0.05)
    _wait_for(lambda: arm.gripper_read_count >= 1)
    arm.stop()                                   # takes the io lock: waits for an in-flight read, never overlaps it
    assert arm._gripper.stopped == 1
    arm.close()
    assert not arm._gripper_stop.is_set() or arm._gripper_thread is None
    assert arm._gripper is None and arm._robot is None
    assert R.FrankaArm().gripper_width != R.FrankaArm().gripper_width or math.isnan(R.FrankaArm().gripper_width)


def test_no_gripper_connected():
    arm = R.FrankaArm()
    arm._robot = StubRobot()
    assert math.isnan(arm.gripper_width) and math.isnan(arm.get_state()["gripper_width"])
    with pytest.raises(RuntimeError):
        arm.gripper_move(0.05)
    assert arm.gripper_wait(0.1) is None and arm.gripper_last_result is None
    arm.close()


# --------------------------------------------------------------------------------------------
# tau_frac 1.5
# --------------------------------------------------------------------------------------------
def test_default_tau_frac_is_1_5_and_bounds_scale_past_one():
    assert R.DEFAULT_TAU_FRAC == 1.5 and R.TAU_FRAC_MAX == 2.0
    assert R.FrankaArm().servo_params["tau_frac"] == 1.5
    f1, m1, j1 = R.wrench_bounds_for_torque_fraction(1.0, 600.0, 30.0, 0.03, math.radians(10), R.POSTURE_TORQUE_SHARE)
    f15, m15, j15 = R.wrench_bounds_for_torque_fraction(1.5, 600.0, 30.0, 0.03, math.radians(10), R.POSTURE_TORQUE_SHARE)
    assert j1 == j15 == 4 and np.isclose(f15, 1.5 * f1) and np.isclose(m15, 1.5 * m1)
    assert 15.8 < f15 < 16.0 and 4.5 < m15 < 4.7                      # 15.9 N / 4.6 Nm
    assert abs(min(0.03, f15 / 600.0) * 1000 - 26.5) < 0.1 and abs(math.degrees(min(math.radians(10), m15 / 30.0)) - 8.8) < 0.1
    for bad in (0.0, -0.1, 2.5):
        with pytest.raises(ValueError):
            R.wrench_bounds_for_torque_fraction(bad, 600.0, 30.0, 0.03, math.radians(10))


def test_a_command_whose_future_never_resolves_does_not_freeze_the_width_readout():
    """2026-12-01 on the arm: a gripper future stayed "in flight", the width readout froze at the last value
    (59.7 mm) while the fingers were open, and the agent gave up on the Hand. After gripper_cmd_timeout_s the
    loop resolves the caller's future with an error and polls the width again."""
    arm = _arm(read_s=0.0, poll_s=0.05)
    arm.gripper_cmd_timeout_s = 0.3
    try:
        assert _wait_for(lambda: arm._gripper_width_t > 0)
        fut = arm._submit_gripper(lambda g: StubBoolFuture(after_s=1e9))     # never completes
        time.sleep(0.15)
        reads_while_pending = arm._gripper.reads
        assert not fut.done()                                 # still pending; the width is not polled meanwhile
        time.sleep(0.1)
        assert arm._gripper.reads == reads_while_pending
        assert _wait_for(lambda: fut.done(), timeout=2.0)
        assert fut.get() is False and "unfinished" in (fut.error or "")
        assert _wait_for(lambda: arm._gripper.reads > reads_while_pending + 2, timeout=2.0)   # polling resumed
    finally:
        arm._stop_gripper_thread()


def test_implausible_width_reads_are_dropped_and_busy_tracks_the_in_flight_command():
    """2026-12-04 on the arm: a grasp on empty air ran past the command timeout, the width poll resumed while
    libfranka was still inside the command, and the overlapping reads came back as 2.1 m. Such a read must not
    reach the cache (the agent would see 'fully open'); and gripper_busy tells callers the width is pre-command."""
    arm = _arm(read_s=0.0, poll_s=0.05)
    try:
        assert _wait_for(lambda: arm._gripper_width_t > 0)
        assert arm.gripper_busy is False
        good = arm.gripper_width
        junk = [2.1669999, -0.5, float("nan")]
        real_width = type(arm._gripper).width

        def junk_width(self):
            self.reads += 1
            return junk[(self.reads - 1) % len(junk)]
        type(arm._gripper).width = property(junk_width)
        try:
            n = arm._gripper.reads
            assert _wait_for(lambda: arm._gripper.reads > n + 3)
            assert arm.gripper_width == good                     # nothing implausible was cached
        finally:
            type(arm._gripper).width = real_width
        fut = arm._submit_gripper(lambda g: StubBoolFuture(after_s=0.3))
        assert _wait_for(lambda: arm.gripper_busy, timeout=1.0)   # in flight
        assert fut.wait(2.0) and arm.gripper_busy is False        # cleared on completion
        assert arm.gripper_last_error == ""
    finally:
        arm._stop_gripper_thread()
