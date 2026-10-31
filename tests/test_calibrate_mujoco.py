"""--fake --fake-renderer mujoco: the board as a textured box in the MuJoCo scene, SimRobot cameras.
Needs an OpenGL context (tests/conftest.py skips this module without one; on headless Linux it selects EGL)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "real2sim"))
import calibrate as C  # noqa: E402


def _truth_T_ee_cam(board: C.Board) -> np.ndarray:
    rig = C.MujocoRig(board)
    try:
        return rig.T_ee_cam
    finally:
        rig.close()


@pytest.mark.parametrize("board_args, board", [
    ([], C.Board()),                                                                    # the default 4x3 / 50 / 38 board
    (["--squares", "5x4", "--square-mm", "40", "--marker-mm", "30"], C.Board.make((5, 4), 40.0, 30.0)),
])
def test_mujoco_rig_wrist_calibration_recovers_the_true_jittered_camera(tmp_path, board_args, board):
    out = str(tmp_path / "calibration.json")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = C.main(["--wrist", "--fake", "--fake-renderer", "mujoco", "--out", out, *board_args])   # default --n-poses: the real run
    log = buf.getvalue()
    assert rc == 0, log
    assert "MuJoCo" in log and "wrote" in log
    truth = _truth_T_ee_cam(board)
    T = np.asarray(json.load(open(out))["matrices"][f"{C.D405_SERIAL}_left"]["T"])
    err_mm = np.linalg.norm(T[:3, 3] - truth[:3, 3]) * 1000
    err_deg = C.rot_angle_deg(T[:3, :3] @ truth[:3, :3].T)
    assert err_mm < 10 and err_deg < 1.0, f"{err_mm:.1f} mm / {err_deg:.2f} deg\n{log}"
    # the rendered board is noise-free: every usable pose must fit to a small fraction of a pixel
    assert "reprojection RMS mean 0." in log


def test_mujoco_rig_shoulder_from_board(tmp_path):
    out = str(tmp_path / "calibration.json")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = C.main(["--shoulder-from-board", "--fake", "--fake-renderer", "mujoco", "--frames", "2", "--out", out])
    log = buf.getvalue()
    assert rc == 0, log
    rig = C.MujocoRig(C.Board())
    try:
        truth = rig.T_base_cam
    finally:
        rig.close()
    T = np.asarray(json.load(open(out))["matrices"][f"{C.ZED_SERIAL}_left"]["T"])
    err_mm = np.linalg.norm(T[:3, 3] - truth[:3, 3]) * 1000
    err_deg = C.rot_angle_deg(T[:3, :3] @ truth[:3, :3].T)
    assert err_mm < 10 and err_deg < 1.0, f"{err_mm:.1f} mm / {err_deg:.2f} deg\n{log}"
