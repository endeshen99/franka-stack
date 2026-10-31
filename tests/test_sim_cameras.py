"""Sim cameras: get_rgbd shapes/dtypes, pixel_to_base accuracy, depth-noise statistics."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import HOME_POSE  # noqa: E402
from sim import depth_noise as DN  # noqa: E402
from sim.sim_robot import SimRobot, unproject  # noqa: E402
from tasks import make_task  # noqa: E402


@pytest.fixture(scope="module")
def sim():
    r = SimRobot(verbose=False).connect(relative_dynamics_factor=1.0)
    yield r
    r.close()


def red_centroid(rgb: np.ndarray):
    rgb = rgb.astype(int)
    red = (rgb[..., 0] > 150) & (rgb[..., 1] < 90) & (rgb[..., 2] < 90)
    vs, us = np.nonzero(red)
    assert len(us) > 20, "cup not visible"
    return float(us.mean()), float(vs.mean()), int(len(us))


@pytest.mark.parametrize("cam,shape", [("shoulder", (720, 1280)), ("wrist", (720, 1280))])
def test_get_rgbd_shapes_and_dtypes(sim, cam, shape):
    f = sim.get_rgbd(cam)
    assert f["rgb"].shape == shape + (3,) and f["rgb"].dtype == np.uint8
    assert f["depth"].shape == shape and f["depth"].dtype == np.float32
    assert f["K"].shape == (3, 3) and f["T_cam_base"].shape == (4, 4)
    assert np.isfinite(f["depth"]).mean() > 0.5
    assert np.allclose(f["T_cam_base"][3], [0, 0, 0, 1])
    R = f["T_cam_base"][:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)
    assert f["K"][0, 0] == f["K"][1, 1] > 0 and f["K"][0, 2] == shape[1] / 2


def test_pixel_to_base_shoulder_lands_on_cup_surface(sim):
    task = make_task("cup_on_scale", sim)
    task.reset(np.random.default_rng(3))
    cup = sim.body_pos("cup")
    f = sim.get_rgbd("shoulder")
    u, v, _ = red_centroid(f["rgb"])
    p = unproject(f["K"], f["T_cam_base"], u, v, f["depth"][int(round(v)), int(round(u))])
    radial = np.linalg.norm(p[:2] - cup[:2])
    assert 0.02 <= radial <= 0.04, f"centroid ray should hit the cup's side wall (r=0.03): {radial:.3f}"
    assert -0.005 <= p[2] <= 0.095, p


def test_pixel_to_base_wrist_centroid_within_1cm_of_cup(sim):
    task = make_task("cup_on_scale", sim)
    task.reset(np.random.default_rng(5))
    cup = sim.body_pos("cup")
    T = HOME_POSE.copy()
    T[:3, 3] = [cup[0], cup[1], 0.30]            # straight above the cup, looking down
    sim.move_ee(T)
    f = sim.get_rgbd("wrist")
    u, v, n = red_centroid(f["rgb"])
    d = f["depth"][int(round(v)), int(round(u))]
    p = unproject(f["K"], f["T_cam_base"], u, v, d)
    assert np.linalg.norm(p[:2] - cup[:2]) < 0.01, f"xy {p[:2]} vs cup {cup[:2]}"
    assert abs(p[2] - 0.09) < 0.01, f"the top disc of the cup is at z=0.09, got {p[2]:.3f}"
    # camera = EE + 0.1034 (flange) + 0.05 (behind it) = 0.453 m up; cup top at 0.09 -> ~0.36 m
    assert 0.33 < d < 0.40


def test_depth_noise_statistics():
    rng = np.random.default_rng(0)
    clean = np.full((200, 300), 0.5, dtype=np.float32)
    noisy = DN.add_depth_noise(clean, "shoulder", rng)
    valid = np.isfinite(noisy)
    assert abs(valid.mean() - 0.98) < 0.01, "about 2 % holes"
    sigma = 0.002 + 0.005 * 0.25
    assert abs(np.std(noisy[valid] - 0.5) - sigma) < 0.15 * sigma
    assert abs(np.mean(noisy[valid] - 0.5)) < 0.2 * sigma
    # wrist: sigma ~2 mm at 0.30 m, NaN outside 0.07-0.50
    clean = np.full((200, 300), 0.30, dtype=np.float32)
    noisy = DN.add_depth_noise(clean, "wrist", rng)
    valid = np.isfinite(noisy)
    assert abs(np.std(noisy[valid] - 0.30) - 0.002) < 0.0004
    far = DN.add_depth_noise(np.full((50, 50), 0.6, dtype=np.float32), "wrist", rng)
    assert np.isnan(far).all()
    near = DN.add_depth_noise(np.full((50, 50), 0.05, dtype=np.float32), "wrist", rng)
    assert np.isnan(near).all()


def test_edge_bleed_only_touches_discontinuities():
    rng = np.random.default_rng(1)
    d = np.full((40, 40), 1.0, dtype=np.float32)
    d[10:30, 10:30] = 0.5                       # a box 50 cm closer
    out = DN.edge_bleed(d, rng)
    changed = out != d
    assert changed.any()
    # only pixels adjacent to the box boundary may change
    ys, xs = np.nonzero(changed)
    assert all((9 <= y <= 30) and (9 <= x <= 30) for y, x in zip(ys, xs))
    assert not changed[15:25, 15:25].any() and not changed[:5].any()
    assert set(np.unique(out[changed])) <= {0.5, 1.0}, "bleed copies a neighbour's depth, nothing else"


def test_get_rgbd_noise_is_seeded(sim):
    sim.noise_rng = np.random.default_rng(42)
    a = sim.get_rgbd("shoulder", noise=True)["depth"]
    sim.noise_rng = np.random.default_rng(42)
    b = sim.get_rgbd("shoulder", noise=True)["depth"]
    assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[np.isfinite(a)], b[np.isfinite(b)])
    c = sim.get_rgbd("shoulder")["depth"]
    m = np.isfinite(a) & np.isfinite(c)
    assert np.isnan(a).mean() > np.isnan(c).mean() and np.abs(a[m] - c[m]).max() > 0.002
