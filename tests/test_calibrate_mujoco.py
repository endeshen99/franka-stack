"""--fake --fake-renderer mujoco: the board as a textured box in the MuJoCo scene, SimRobot cameras.
Needs an OpenGL context (tests/conftest.py skips this module without one)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "real2sim"))
import calibrate as C  # noqa: E402


def test_mujoco_rig_wrist_calibration_recovers_the_true_jittered_camera(tmp_path):
    out = str(tmp_path / "calibration.json")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = C.main(["--wrist", "--fake", "--fake-renderer", "mujoco", "--n-poses", "12", "--out", out])
    log = buf.getvalue()
    assert rc == 0, log
    assert "MuJoCo" in log and "wrote" in log
    rig = C.MujocoRig(C.Board.scaled(100.0))
    try:
        truth = rig.T_ee_cam
    finally:
        rig.robot.close()
    T = np.asarray(json.load(open(out))["matrices"][f"{C.D405_SERIAL}_left"]["T"])
    assert np.linalg.norm(T[:3, 3] - truth[:3, 3]) < 0.01 and C.rot_angle_deg(T[:3, :3] @ truth[:3, :3].T) < 1.0


def test_mujoco_rig_shoulder_from_board(tmp_path):
    out = str(tmp_path / "calibration.json")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = C.main(["--shoulder-from-board", "--fake", "--fake-renderer", "mujoco", "--frames", "2", "--out", out])
    assert rc == 0, buf.getvalue()
