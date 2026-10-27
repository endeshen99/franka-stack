"""Offline checks for the axis-map syntax, calib file and axis-map suggestion logic."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import teleop as T  # noqa: E402


def test_axis_map_syntaxes_agree():
    assert np.allclose(T.axis_map_to_matrix("x:-z,y:-x,z:y"), T.axis_map_to_matrix("-3,-1,2"))
    assert T.matrix_to_axis_map(T.axis_map_to_matrix("-3,-1,2")) == "x:-z,y:-x,z:y"
    assert np.allclose(T.axis_map_to_matrix("x:x,y:y,z:z"), np.eye(3))
    # order of entries does not matter in the named form
    assert np.allclose(T.axis_map_to_matrix("z:y,x:-z,y:-x"), T.axis_map_to_matrix(T.DEFAULT_AXIS_MAP))
    for bad in ("x:x,y:x,z:z", "x:q,y:y,z:z", "1,2", "x:x,x:y,z:z"):
        try:
            T.axis_map_to_matrix(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad!r} should be rejected")


def test_suggestion_recovers_default_from_identity_map():
    # Operator moves forward (-z_h), left (-x_h), up (+y_h) with the identity map:
    # forward shows up as -z, left as -x, up as +y in the base frame.
    obs = {0: (2, -1.0), 1: (0, -1.0), 2: (1, +1.0)}
    assert T.suggest_axis_map("x:x,y:y,z:z", obs) == T.DEFAULT_AXIS_MAP


def test_suggestion_fixes_sign_flip_and_swap():
    # Start from a map with y and z swapped and x flipped; simulate what the operator would observe.
    wrong = "x:z,y:y,z:-x"
    R_wrong = T.axis_map_to_matrix(wrong)
    moves = {0: np.array([0, 0, -1.0]), 1: np.array([-1.0, 0, 0]), 2: np.array([0, 1.0, 0])}  # fwd, left, up (headset)
    obs = {k: T.dominant_axis(R_wrong @ v) for k, v in moves.items()}
    sug = T.suggest_axis_map(wrong, obs)
    assert sug == T.DEFAULT_AXIS_MAP, sug
    # and the suggested map really maps the moves to +x, +y, +z
    R = T.axis_map_to_matrix(sug)
    for k, v in moves.items():
        assert np.allclose(R @ v, np.eye(3)[k])


def test_suggestion_inconsistent_returns_none():
    assert T.suggest_axis_map(T.DEFAULT_AXIS_MAP, {0: (0, 1.0), 1: (0, -1.0), 2: (2, 1.0)}) is None
    assert T.suggest_axis_map(T.DEFAULT_AXIS_MAP, {0: (0, 1.0)}) is None


def test_calib_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "teleop_calib.json")
        assert T.load_calib(p) is None
        T.save_calib(p, "x:-z,y:-x,z:y", math.radians(12.5))
        c = T.load_calib(p)
        assert c["axis_map"] == "x:-z,y:-x,z:y" and np.isclose(c["yaw_rad"], math.radians(12.5))
        with open(p, "w") as f:
            json.dump({"axis_map": "garbage"}, f)
        assert T.load_calib(p) is None  # invalid file is ignored, not fatal


def test_yaw_roundtrip():
    for a in (-2.0, -0.3, 0.0, 0.7, 2.9):
        assert np.isclose(T.yaw_from_matrix(T.yaw_about_y(a)), a)



def test_logger_writes_header_and_rows():
    import csv
    import time
    from robot import FakeRobot

    class Ctrl:
        def __init__(self):
            self.pose = np.eye(4)
            self.pose[:3, 3] = [0.1, 1.2, -0.4]
            self.buttons = T._buttons(grip=True)

        def get(self):
            return self.pose.copy(), dict(self.buttons)

        def close(self):
            pass

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sub", "log.csv")
        lg = T.TeleopLogger(path)
        robot = FakeRobot(verbose=False).connect()
        ctrl = Ctrl()
        tp = T.Teleop(robot, ctrl, T.TeleopConfig(alpha=1.0, pos_scale=0.5), verbose=False, logger=lg)
        tp.step_id = "2_forward"
        tp._input_step(time.time())                 # latch
        tp._log_row(time.time())                    # clutch on, zero delta
        ctrl.pose[:3, 3] += [0.0, 0.0, -0.10]       # 10 cm forward in the headset frame
        tp._input_step(time.time())
        tp._servo_step()
        tp._log_row(time.time())
        lg.close()
        with open(path) as f:
            rows = list(csv.reader(f))
    assert rows[0] == T.TeleopLogger.COLUMNS
    assert len(rows) == 3 and all(len(r) == len(T.TeleopLogger.COLUMNS) for r in rows)
    col = {name: i for i, name in enumerate(T.TeleopLogger.COLUMNS)}
    r = rows[2]
    assert r[col["step"]] == "2_forward" and r[col["clutch"]] == "1" and r[col["btn_RG"]] == "1"
    assert math.isclose(float(r[col["ctrl_pz"]]), -0.5) and math.isclose(float(r[col["ctrl_qw"]]), 1.0)
    assert math.isclose(float(r[col["d_x"]]), 0.05, abs_tol=1e-6), "mapped delta: 10 cm fwd * 0.5 -> base +x"
    assert abs(float(r[col["d_y"]])) < 1e-9 and abs(float(r[col["d_z"]])) < 1e-9
    ee_x0 = float(rows[1][col["ee_x"]])
    assert math.isclose(float(r[col["tgt_x"]]), ee_x0 + 0.02, abs_tol=1e-6), "clamped 2 cm step toward target"
    assert ee_x0 < float(r[col["ee_x"]]) < float(r[col["tgt_x"]]), "FakeRobot EE lags the target"
    assert float(r[col["gripper_width"]]) > 0 and r[col["latch_count"]] == "1"
    assert rows[1][col["d_x"]] == "0.000000"


def test_on_rezero_callback_gets_yaw():
    import time
    from robot import FakeRobot

    class Ctrl:
        def __init__(self):
            self.pose = np.eye(4)
            self.pose[:3, :3] = T.yaw_about_y(math.radians(40))
            self.buttons = T._buttons(rj=True)

        def get(self):
            return self.pose.copy(), dict(self.buttons)

        def close(self):
            pass

    got = []
    tp = T.Teleop(FakeRobot(verbose=False).connect(), Ctrl(), T.TeleopConfig(), verbose=False, on_rezero=got.append)
    tp._input_step(time.time())
    tp._input_step(time.time())           # still held: no second re-zero
    assert len(got) == 1 and math.isclose(math.degrees(got[0]), -40.0, abs_tol=1e-6)
    assert math.isclose(T.yaw_from_matrix(tp.s.R_yaw), got[0])


def test_reset_yaw_keeps_axis_map_and_zeroes_yaw():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "calib.json")
        T.save_calib(path, "x:x,y:y,z:z", math.radians(33.0), verbose=False)
        assert T.main(["--reset-yaw", "--calib-file", path]) == 0
        c = json.load(open(path))
        assert c["axis_map"] == "x:x,y:y,z:z" and c["yaw_rad"] == 0.0 and c["yaw_deg"] == 0.0
        # no file yet: writes the default map with yaw 0
        path2 = os.path.join(d, "fresh.json")
        assert T.main(["--reset-yaw", "--calib-file", path2]) == 0
        assert json.load(open(path2)) ["axis_map"] == T.DEFAULT_AXIS_MAP
        assert T.main(["--reset-yaw", "--no-calib", "--calib-file", path2]) == 2

if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    raise SystemExit(1 if fails else 0)
