"""Reflex auto-recovery on grip, hard faults refused, workspace floor (--z-min), pos_scale 0.75 default.
FakeRobot only (its _errors field accepts a libfranka-style error string)."""
from __future__ import annotations

import contextlib
import io
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot as R  # noqa: E402
import teleop as T  # noqa: E402
from robot import FakeRobot  # noqa: E402

REFLEX = 'current=["cartesian_reflex"] last_motion=["cartesian_reflex"]'
HARD = 'current=["tau_J_range_violation"] last_motion=["cartesian_reflex", "tau_J_range_violation"]'


class Ctrl:
    def __init__(self):
        self.pose = np.eye(4)
        self.pose[:3, 3] = [0.1, 1.2, -0.4]
        self.buttons = T._buttons()

    def get(self):
        return self.pose.copy(), dict(self.buttons)

    def close(self):
        pass


class ReflexRobot(FakeRobot):
    """FakeRobot that trips a reflex on the next servo() when told to, and counts recover() calls."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.trip_next = None          # error string to raise/enter on the next servo()
        self.recover_calls = 0
        self.servo_calls = 0

    def servo(self, pose, dynamics=None):
        if self.trip_next is not None:
            self._errors, self.trip_next = self.trip_next, None
            raise RuntimeError("libfranka: Reflex")
        if self._errors:
            raise RuntimeError("command not possible in mode Reflex")
        self.servo_calls += 1
        super().servo(pose, dynamics)

    def recover(self):
        self.recover_calls += 1
        return super().recover()


def make(**cfg):
    # servo_alpha=1.0: the fake arm reaches each command at once, so a far target (hand below the floor) does not
    # trip the tracking guard; these tests are about recovery and the floor, the guards have their own tests
    robot = ReflexRobot(verbose=False, servo_alpha=1.0).connect()
    ctrl = Ctrl()
    cfg.setdefault("alpha", 1.0)
    cfg.setdefault("controller_timeout_s", 10.0)
    cfg.setdefault("ctrl_jump_m", 0.0)
    cfg.setdefault("ctrl_jump_deg", 0.0)
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(**cfg), verbose=False)
    return robot, ctrl, tp


def grip(ctrl, tp, on=True):
    ctrl.buttons["RG"] = on
    tp._input_step(time.time())


def test_classification_rule_soft_reflexes_vs_hard_faults():
    assert R.classify_robot_errors(REFLEX) == (["cartesian_reflex"], [])
    assert R.classify_robot_errors('current=["joint_reflex", "cartesian_reflex"]') == (["joint_reflex", "cartesian_reflex"], [])
    assert R.classify_robot_errors(HARD) == ([], ["tau_J_range_violation"]), "current decides, last_motion is history"
    soft, hard = R.classify_robot_errors('current=["cartesian_reflex", "communication_constraints_violation"]')
    assert soft == ["cartesian_reflex"] and hard == ["communication_constraints_violation"]
    assert R.classify_robot_errors("fake_error") == ([], ["fake_error"])
    assert R.classify_robot_errors("has_errors=True (no detail)") == ([], ["unknown"])
    assert R.classify_robot_errors("") == ([], [])
    assert set(R.SOFT_REFLEXES) == {"cartesian_reflex", "joint_reflex"}
    assert all(not h.endswith("_reflex") for h in R.HARD_FAULTS) and "tau_J_range_violation" in R.HARD_FAULTS
    for h in R.HARD_FAULTS:
        assert R.classify_robot_errors(f'current=["{h}"]')[1] == [h]


def test_soft_reflex_then_regrip_recovers_exactly_once_and_resumes():
    robot, ctrl, tp = make()
    grip(ctrl, tp)
    assert tp._servo_step() is not None and tp.s.clutch
    robot.trip_next = REFLEX
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tp._servo_tick()                                      # reflex: servo error, clutch dropped, grip blocked
    assert "servo error" in buf.getvalue() and "soft reflex" in buf.getvalue(), buf.getvalue()
    assert not tp.s.clutch and tp.s.grip_blocked and robot.get_state()["has_errors"]
    for _ in range(3):                                        # still holding: nothing happens, no recover
        grip(ctrl, tp)
    assert robot.recover_calls == 0 and not tp.s.clutch
    with contextlib.redirect_stdout(io.StringIO()):
        grip(ctrl, tp, on=False)                              # release
    n_servo = robot.servo_calls
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        grip(ctrl, tp)                                        # re-grip -> recover once, latch
    out = buf.getvalue()
    assert robot.recover_calls == 1 and tp.s.recover_count == 1
    assert "RECOVERED: robot.recover() cleared ['cartesian_reflex']" in out and "restarts on the next command" in out
    assert tp.s.clutch and tp.s.latch_count == 2 and not robot.get_state()["has_errors"]
    assert tp.s.last_recovered == "cartesian_reflex"
    new = tp._servo_step()                                    # tracking resumes from the current pose
    assert new is not None and robot.servo_calls == n_servo + 1
    assert np.allclose(new[:3, 3], robot.get_state()["ee_pose"][:3, 3], atol=1e-9)
    # a later clean re-grip does not call recover again
    grip(ctrl, tp, on=False)
    grip(ctrl, tp)
    assert robot.recover_calls == 1 and tp.s.clutch and tp.s.latch_count == 3


def test_hard_fault_is_not_auto_recovered_until_cleared_in_desk():
    robot, ctrl, tp = make()
    grip(ctrl, tp)
    tp._servo_step()
    robot.trip_next = HARD
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tp._servo_tick()
    assert "hard fault: NOT auto-recovered" in buf.getvalue()
    with contextlib.redirect_stdout(io.StringIO()):
        grip(ctrl, tp, on=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        grip(ctrl, tp)                                        # re-grip: refused, no recover
    assert robot.recover_calls == 0 and tp.s.recover_count == 0 and tp.s.hard_fault_refusals == 1
    assert not tp.s.clutch and tp.s.grip_blocked and tp.s.latch_count == 1
    assert "GRIP REFUSED: hard fault ['tau_J_range_violation']" in buf.getvalue() and "Desk" in buf.getvalue()
    assert tp._servo_step() is None
    with contextlib.redirect_stdout(io.StringIO()):
        grip(ctrl, tp, on=False)
        grip(ctrl, tp)                                        # still faulted: refused again
    assert robot.recover_calls == 0 and not tp.s.clutch and tp.s.hard_fault_refusals == 2
    robot._errors = False                                     # cleared in Desk
    grip(ctrl, tp, on=False)
    grip(ctrl, tp)
    assert tp.s.clutch and tp.s.latch_count == 2 and robot.recover_calls == 0


def test_mixed_soft_and_hard_is_hard_and_auto_recover_can_be_disabled():
    robot, ctrl, tp = make()
    robot._errors = 'current=["cartesian_reflex", "joint_position_limits_violation"]'
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        grip(ctrl, tp)
    assert robot.recover_calls == 0 and not tp.s.clutch and "joint_position_limits_violation" in buf.getvalue()
    robot, ctrl, tp = make(auto_recover=False)
    robot._errors = REFLEX
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        grip(ctrl, tp)
    assert robot.recover_calls == 0 and not tp.s.clutch and "auto-recovery disabled" in buf.getvalue()


def test_failed_recovery_blocks_the_grip():
    robot, ctrl, tp = make()
    robot._errors = REFLEX
    robot.recover = lambda: False                             # libfranka could not clear it
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        grip(ctrl, tp)
    assert tp.s.recover_count == 1 and not tp.s.clutch and tp.s.grip_blocked and "RECOVERY FAILED" in buf.getvalue()


def test_frankaarm_recover_forgets_the_tracking_motion():
    arm = R.FrankaArm()

    class Stub:
        def recover_from_errors(self):
            return True

    arm._robot = Stub()
    arm._tracking = object()
    assert arm.recover() is True and arm._tracking is None


# --------------------------------------------------------------------------------------------
# --z-min
# --------------------------------------------------------------------------------------------
def test_hand_target_below_z_min_is_clamped_and_counted():
    robot, ctrl, tp = make(pos_scale=1.0, leash_m=0.0, max_step_m=5.0, z_min=0.01)
    grip(ctrl, tp)
    tp._servo_step()
    z0 = tp.s.ref_ee[2, 3]
    ctrl.pose[:3, 3] += [0, -(z0 + 0.02), 0]                 # hand down: raw target z = -0.02 (below the table)
    tp._input_step(time.time())
    assert np.isclose(tp.s.raw_target[2, 3], -0.02)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        new = tp._servo_step()
    assert np.isclose(new[2, 3], 0.01) and np.isclose(robot._target_pose[2, 3], 0.01), "commanded z is the floor"
    assert np.isclose(tp.s.raw_target[2, 3], -0.02), "the raw hand target keeps its value"
    assert tp.s.zmin_clamp_count == 1 and tp.s.zmin_active
    assert "Z-MIN: commanded z clamped to 0.010 m (hand asks -0.020 m" in buf.getvalue()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for _ in range(9):
            assert np.isclose(tp._servo_step()[2, 3], 0.01)
    assert tp.s.zmin_clamp_count == 10 and buf.getvalue() == "", "rate-limited: no second print within 1 s"
    ctrl.pose[:3, 3] += [0, 0.10, 0]                          # hand up 10 cm -> raw z = 0.08: works immediately
    tp._input_step(time.time())
    new = tp._servo_step()
    assert np.isclose(new[2, 3], 0.08) and not tp.s.zmin_active and tp.s.zmin_clamp_count == 10
    # disabled floor
    robot, ctrl, tp = make(pos_scale=1.0, leash_m=0.0, max_step_m=5.0, z_min=None)
    grip(ctrl, tp)
    tp._servo_step()
    ctrl.pose[:3, 3] += [0, -(tp.s.ref_ee[2, 3] + 0.02), 0]
    tp._input_step(time.time())
    assert np.isclose(tp._servo_step()[2, 3], -0.02) and tp.s.zmin_clamp_count == 0


def test_counters_are_logged_and_reported(tmp_path):
    path = str(tmp_path / "rz.csv")
    robot = ReflexRobot(verbose=False, servo_alpha=1.0).connect()
    ctrl = Ctrl()
    logger = T.TeleopLogger(path)
    tp = T.Teleop(robot, ctrl, T.TeleopConfig(alpha=1.0, pos_scale=1.0, leash_m=0.0, max_step_m=5.0,
                                              controller_timeout_s=10.0, ctrl_jump_m=0.0, ctrl_jump_deg=0.0),
                  verbose=False, logger=logger)
    now = [1000.0]
    tp.t_start = now[0]

    def tick():
        tp._input_step(now[0])
        tp._servo_tick()
        now[0] += 1 / 30

    tick()
    ctrl.buttons["RG"] = True
    tick()
    ctrl.pose[1, 3] -= tp.s.ref_ee[2, 3] + 0.02               # below the floor
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(4):
            tick()
        robot.trip_next = REFLEX
        tick()                                                # reflex
        ctrl.buttons["RG"] = False
        tick()
        ctrl.buttons["RG"] = True
        tick()                                                # recover + re-latch
        tick()
    logger.close()
    import csv
    rows = list(csv.DictReader(open(path)))
    assert [int(r["recover_count"]) for r in rows][-2:] == [1, 1] and int(rows[0]["recover_count"]) == 0
    # 4 clamped ticks + the reflex tick (the clamp is computed before servo() raises); after the re-latch the raw
    # target equals the EE pose at z = 0.01, which is not below the floor
    assert int(rows[-1]["zmin_clamp_count"]) == 5
    rep = T.TrackingReport.from_csv(path)
    assert rep.recoveries is not None and len(rep.recoveries) == 1 and rep.zmin_clamp_ticks == 5
    txt = rep.format()
    assert "reflex recoveries (robot.recover() on grip after a soft reflex): 1 at t=" in txt
    assert "z-min floor: 5 clamped servo ticks" in txt


def test_pos_scale_default_is_0_75(tmp_path):
    assert T.POS_SCALE == 0.75 and T.TeleopConfig().pos_scale == 0.75
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rc = T.main(["--dry-run", "--fake-controller", "--duration", "0.2", "--log", str(tmp_path / "p.csv")])
    assert rc == 0 and "pos_scale=0.75" in buf.getvalue() and "z-min 0.010 m; soft-reflex auto-recover on" in buf.getvalue()
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rc = T.main(["--dry-run", "--fake-controller", "--duration", "0.2", "--no-z-min", "--no-auto-recover",
                     "--log", str(tmp_path / "q.csv")])
    assert rc == 0 and "z-min off; soft-reflex auto-recover off" in buf.getvalue()
