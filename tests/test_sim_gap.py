"""The sim-vs-real frame-pair tooling (notes/sim_gap_spec.md): phase sampling, column specs, pixel shifts, FK gaps.
No rendering here; the render path is exercised by the scripts themselves."""
import importlib.util
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
twin = pytest.importorskip("sim_twin_frames")


def _load_eval_offline():
    spec = importlib.util.spec_from_file_location("eval_offline", os.path.join(REPO, "training", "openpi", "eval_offline.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase_frames_bracket_the_close_and_the_open_and_skip_after_the_release():
    cmd = np.zeros(300)
    cmd[120:220] = 1.0                                   # closed from frame 120, open again at 220
    by_phase, close, opened = twin.phase_frames(cmd, per_phase=4)
    assert (close, opened) == (120, 220)
    assert all(8 <= i < 105 for i in by_phase["approach"])
    assert all(105 <= i < 120 for i in by_phase["pregrasp"])
    assert all(128 <= i < 205 for i in by_phase["carry"])
    assert all(205 <= i < 220 for i in by_phase["prerelease"])
    assert max(i for v in by_phase.values() for i in v) < 220
    assert all(len(v) == 4 for v in by_phase.values())


def test_phase_frames_without_a_close_only_has_the_approach():
    by_phase, close, opened = twin.phase_frames(np.zeros(100), per_phase=3)
    assert close == 100 and opened == 100
    assert len(by_phase["approach"]) == 3 and not by_phase["carry"] and not by_phase["prerelease"]


def test_image_column_specs_and_pixel_shifts():
    ev = _load_eval_offline()
    assert ev.parse_images("real") == {"shoulder": ("real", (0, 0)), "wrist": ("real", (0, 0))}
    assert ev.parse_images("real@shift=-4,2+sim_base") == {"shoulder": ("real", (-4, 2)), "wrist": ("sim_base", (0, 0))}
    with pytest.raises(SystemExit):
        ev.parse_images("a+b+c")
    img = np.zeros((6, 8, 3), np.uint8)
    img[2, 3] = 255
    out = ev.shifted(img, 2, 1)                          # content moves right by 2 and down by 1, edges replicated
    assert out.shape == img.shape and out[3, 5, 0] == 255 and out[2, 3, 0] == 0
    assert ev.shifted(img, 0, 0) is img


def test_ee_displacement_of_a_zero_chunk_is_zero_and_of_a_joint_move_is_not():
    rep = pytest.importorskip("sim_gap_report")
    fk = rep.FK()
    q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
    state = np.array([np.r_[q, 0.0]])
    zero = np.zeros((1, 15, 8))
    assert np.allclose(rep.ee_displacements(fk, state, zero, 8), 0.0)
    move = zero.copy()
    move[0, :8, 1] = 0.5                                  # shoulder joint forward: 8 x 0.1 rad
    d = rep.ee_displacements(fk, state, move, 8)[0]
    assert np.linalg.norm(d) > 0.05 and d[0] > 0           # the EE goes forward (+x) by several cm
