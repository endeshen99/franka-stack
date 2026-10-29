"""--max-speed-mps / --max-rot-speed-dps: user-facing caps resolved to the per-servo-tick step the servo loop
clamps with; --max-step-m / --max-step-deg remain aliases. FakeRobot only."""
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
from robot import FakeRobot  # noqa: E402


def test_defaults_resolve_to_the_previous_per_tick_steps():
    c = T.speed_caps(30.0)
    assert np.isclose(c["step_m"], 0.02) and np.isclose(c["step_deg"], 5.0)
    assert np.isclose(c["speed_mps"], 0.6) and np.isclose(c["rot_dps"], 150.0)
    assert (T.MAX_SPEED_MPS, T.MAX_ROT_SPEED_DPS) == (0.6, 150.0)
    c60 = T.speed_caps(60.0)
    assert np.isclose(c60["step_m"], 0.01) and np.isclose(c60["step_deg"], 2.5), "same speed, half the step at 60 Hz"


def test_speed_flags_and_legacy_aliases():
    c = T.speed_caps(30.0, max_speed_mps=0.3, max_rot_speed_dps=60.0)
    assert np.isclose(c["step_m"], 0.01) and np.isclose(c["step_deg"], 2.0)
    c = T.speed_caps(30.0, max_step_m=0.015, max_step_deg=3.0)
    assert np.isclose(c["speed_mps"], 0.45) and np.isclose(c["rot_dps"], 90.0)
    c = T.speed_caps(30.0, max_speed_mps=0.3, max_step_deg=3.0)        # mixed per axis group is fine
    assert np.isclose(c["step_m"], 0.01) and np.isclose(c["step_deg"], 3.0)
    for bad in (dict(max_speed_mps=0.0), dict(max_step_deg=-1.0)):
        with pytest.raises(ValueError):
            T.speed_caps(30.0, **bad)
    with pytest.raises(ValueError):
        T.speed_caps(0.0)


def _main(args, tmp_path, name):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = T.main(["--dry-run", "--fake-controller", "--duration", "0.2", "--log", str(tmp_path / name), *args])
    return rc, buf.getvalue()


def test_cli_prints_both_forms_and_plumbs_the_step(tmp_path, monkeypatch):
    seen = {}

    class Rec(T.Teleop):
        def __init__(self, robot, ctrl, cfg, **kw):
            seen["cfg"] = cfg
            super().__init__(robot, ctrl, cfg, **kw)

    monkeypatch.setattr(T, "Teleop", Rec)
    rc, out = _main([], tmp_path, "a.csv")
    assert rc == 0
    assert "[teleop] speed caps: 0.60 m/s, 150 deg/s = 20.0 mm / 5.00 deg per servo tick at 30 Hz (applied in the servo loop" in out
    assert np.isclose(seen["cfg"].max_step_m, 0.02) and np.isclose(seen["cfg"].max_step_deg, 5.0)
    rc, out = _main(["--max-speed-mps", "0.3", "--max-rot-speed-dps", "90", "--servo-hz", "50"], tmp_path, "b.csv")
    assert rc == 0 and "0.30 m/s, 90 deg/s = 6.0 mm / 1.80 deg per servo tick at 50 Hz" in out
    assert np.isclose(seen["cfg"].max_step_m, 0.006) and np.isclose(seen["cfg"].max_step_deg, 1.8)
    rc, out = _main(["--max-step-m", "0.01", "--max-step-deg", "2"], tmp_path, "c.csv")
    assert rc == 0 and "0.30 m/s, 60 deg/s = 10.0 mm / 2.00 deg per servo tick" in out
    with pytest.raises(SystemExit):
        _main(["--max-step-m", "0.01", "--max-speed-mps", "0.3"], tmp_path, "d.csv")


def test_servo_loop_applies_the_cap_as_speed_times_tick():
    """A far target advances by exactly speed / servo_hz per servo tick, i.e. the cap is a speed in the servo loop."""
    caps = T.speed_caps(30.0, max_speed_mps=0.3, max_rot_speed_dps=60.0)
    robot = FakeRobot(verbose=False).connect()

    class Ctrl:
        def __init__(self):
            self.pose = np.eye(4)
            self.pose[:3, 3] = [0.1, 1.2, -0.4]
            self.buttons = T._buttons()

        def get(self):
            return self.pose.copy(), dict(self.buttons)

        def close(self):
            pass

    ctrl = Ctrl()
    cfg = T.TeleopConfig(alpha=1.0, pos_scale=1.0, dof=6, max_step_m=caps["step_m"], max_step_deg=caps["step_deg"],
                         leash_m=0.0, ctrl_jump_m=0.0, ctrl_jump_deg=0.0, servo_hz=30.0)
    tp = T.Teleop(robot, ctrl, cfg, verbose=False)
    ctrl.buttons["RG"] = True
    tp._input_step(time.time())
    tp._servo_step()
    ctrl.pose[:3, 3] += [0, 0, -0.5]                                   # 50 cm ahead
    ctrl.pose[:3, :3] = T.yaw_about_y(math.radians(90))
    tp._input_step(time.time())
    prev = tp.s.target.copy()
    for _ in range(10):
        new = tp._servo_step()
        assert np.isclose(np.linalg.norm(new[:3, 3] - prev[:3, 3]), 0.3 / 30.0, atol=1e-9)
        ang = np.linalg.norm(T.matrix_to_rotvec(new[:3, :3] @ prev[:3, :3].T))
        assert np.isclose(math.degrees(ang), 60.0 / 30.0, atol=1e-6)
        prev = new
    # 10 ticks = 1/3 s at 30 Hz -> 10 cm and 20 deg travelled: 0.3 m/s and 60 deg/s
    assert np.isclose(np.linalg.norm(tp.s.target[:3, 3] - tp.s.ref_ee[:3, 3]), 0.10, atol=1e-9)
