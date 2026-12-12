"""Push-T stack: geometry, standalone twin, teacher, collection, tracker, force tools, and (if torch) the student."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pusht import geometry as G  # noqa: E402
from pusht import force as F  # noqa: E402
from pusht.collect import block_points_T, collect, load_episodes  # noqa: E402
from pusht.sim import PUSHER_Z, TRAVEL_Z, PushTSim, run_teacher_trials  # noqa: E402
from pusht.teacher import Teacher, TeacherConfig  # noqa: E402
from pusht.tracker import GroundTruthTracker, NoisyTracker  # noqa: E402


def test_geometry_outline_and_iou():
    P, N = G.outline(step=0.005)
    assert len(P) > 80 and np.allclose(np.linalg.norm(N, axis=1), 1)
    inward = P + 0.002 * N
    outward = P - 0.002 * N
    assert G.inside(inward[:, 0], inward[:, 1]).all(), "inward normals point into the footprint"
    assert not G.inside(outward[:, 0], outward[:, 1]).any()
    assert G.footprint_iou((0, 0, 0), (0, 0, 0)) == pytest.approx(1.0)
    assert 0.3 < G.footprint_iou((0.01, 0, 0), (0, 0, 0)) < 0.9
    assert G.footprint_iou((0, 0, math.pi / 2), (0, 0, 0)) < 0.5
    # centroid of the footprint is the origin by construction
    xs = np.linspace(-0.08, 0.08, 321); X, Y = np.meshgrid(xs, xs)
    m = G.inside(X.ravel(), Y.ravel())
    assert abs(X.ravel()[m].mean()) < 1e-3 and abs(Y.ravel()[m].mean()) < 1e-3


def test_twin_builds_and_pusher_tracks_commands():
    sim = PushTSim()
    sim.reset(seed=0)
    assert sim.block_tilt_deg() < 0.5 and abs(sim.block_pose()[1] - (-0.10)) < 0.07
    sim.move_ee([0.1, -0.2, TRAVEL_Z], dyn=0.3)
    assert np.linalg.norm(sim.pusher_pos() - [0.1, -0.2, TRAVEL_Z]) < 0.003
    sim.move_ee([0.1, -0.2, PUSHER_Z], dyn=0.3)
    assert abs(sim.pusher_pos()[2] - PUSHER_Z) < 0.003
    assert np.linalg.norm(sim.contact_force()) < 0.05, "free air: no contact force"
    ok, reason = sim.success()
    assert not ok and reason.startswith("pose_error")
    sim.set_block_pose(sim.goal); sim.step(0.3)
    assert sim.success()[0]


def test_teacher_solves_push_t():
    res = run_teacher_trials(6, seed0=0, verbose=False)
    assert res["successes"] >= 5, res
    assert all(6 <= r["pushes"] <= 40 for r in res["trials"])


def test_push_produces_contact_force_and_motion():
    sim = PushTSim(); sim.reset(seed=3)
    cfg = TeacherConfig(pusher_z=PUSHER_Z, reach_xy=((-0.32, 0.32), (-0.32, 0.32)))
    t = Teacher(sim, sim.block_pose, sim.goal, cfg=cfg)
    plan = t.plan(sim.block_pose(), sim.pusher_pos()[:2])
    before = np.array(sim.block_pose())
    peak = {"f": 0.0}
    sim.step_callback = lambda s: peak.__setitem__("f", max(peak["f"], float(np.linalg.norm(s.contact_force()))))
    t.execute(plan)
    after = np.array(sim.block_pose())
    assert np.linalg.norm(after[:2] - before[:2]) > 0.005, "the block moved"
    assert 0.2 < peak["f"] < 5.0, f"plausible push force for a 95 g block: {peak['f']:.2f} N"
    e0 = G.pose_error(tuple(before), sim.goal); e1 = G.pose_error(tuple(after), sim.goal)
    assert e1[0] < e0[0] or e1[1] < e0[1], "one push reduces position or yaw error"


def test_noisy_tracker_statistics_and_latency():
    pose = {"p": (0.0, 0.0, 0.0)}
    tr = NoisyTracker(lambda: pose["p"], sigma_pos=0.003, sigma_yaw_deg=1.0, latency_ticks=3, dropout=0.0, seed=1)
    xs = []
    for _ in range(2000):
        tr.tick(); xs.append(tr.pose()[0])
    assert abs(np.std(xs) - 0.003) < 0.0006
    pose["p"] = (0.1, 0.0, 0.0)
    seen = []
    for _ in range(6):
        tr.tick(); seen.append(tr.pose()[0])
    assert seen[0] < 0.05 and seen[-1] > 0.05, "the new pose arrives after the latency, not immediately"
    gt = GroundTruthTracker(lambda: (1.0, 2.0, 0.5)); assert gt.pose() == (1.0, 2.0, 0.5)


def test_collect_writes_episodes_and_force_summary(tmp_path):
    meta = collect(3, str(tmp_path / "eps"), seed0=0, hz=10.0, tracker_kind="gt", args=None, verbose=False)
    assert meta["successes"] >= 2 and len(meta["index"]) == 3
    eps = load_episodes(str(tmp_path / "eps"))
    ep = eps[0]
    T = len(ep["t"])
    assert ep["points"].shape == (T, 256, 3) and ep["ee"].shape == (T, 3) and ep["force"].shape == (T, 3)
    assert ep["pose"].shape == (T, 3) and np.allclose(ep["pose"], ep["pose_true"])
    # points sit on the block: their xy footprint centroid tracks the pose and z within the block height
    assert np.allclose(ep["points"][0, :, :2].mean(0), ep["pose"][0, :2], atol=0.01)
    assert ep["points"][..., 2].min() >= -1e-6 and ep["points"][..., 2].max() <= G.T_HEIGHT + 1e-6
    assert abs(np.median(np.diff(ep["t"])) - 0.1) < 0.02, "10 Hz"
    pushes = F.push_stats(ep["t"], ep["force"], ep["ee"])
    assert len(pushes) >= 4 and all(0.1 < p["peak_N"] < 5 for p in pushes)
    s = F.dataset_summary(str(tmp_path / "eps"))
    assert s["pushes"] >= 10 and 0.2 < s["mean_N"]["median"] < 2.0
    pts = block_points_T(); assert pts.shape == (256, 3)


def test_force_compare_on_synthetic_traces(tmp_path):
    t = np.arange(0, 3, 0.02)
    sim_f = np.zeros((len(t), 3)); real_f = np.zeros((len(t), 3))
    win = (t > 1.0) & (t < 1.6)
    sim_f[win, 0] = 0.6; real_f[win, 0] = 0.9; real_f[:, 1] += 0.05            # real: 1.5x stiffer, with a bias
    res = F.compare(t, sim_f, t + 0.4, real_f)                                 # misaligned clocks
    assert abs(res["peak_ratio_real_over_sim"] - 1.5) < 0.1 and abs(res["mean_ratio_real_over_sim"] - 1.5) < 0.15
    csv = tmp_path / "real.csv"
    np.savetxt(csv, np.column_stack([t, real_f]), delimiter=",", header="t,fx,fy,fz", comments="")
    rt, rf = F.load_real_csv(str(csv)); assert rf.shape == (len(t), 3)
    png = F.plot_png(str(tmp_path / "f.png"), {"a": (t, np.linalg.norm(sim_f[:, :2], axis=1))})
    assert os.path.exists(png)


def test_student_trains_and_runs_closed_loop(tmp_path):
    torch = pytest.importorskip("torch")
    from pusht import student as S
    collect(6, str(tmp_path / "eps"), seed0=0, verbose=False)
    out = S.train(str(tmp_path / "eps"), str(tmp_path / "student"), steps=60, batch=32, device=torch.device("cpu"), verbose=False)
    assert os.path.exists(out["ckpt"]) and out["samples"] > 100
    pol = S.StudentPolicy(out["ckpt"])
    pts = G.points_in_world(block_points_T(), (0.0, -0.1, 0.3))
    chunk = pol.act(pts, np.array([0.0, -0.3, TRAVEL_Z]), np.array([0.0, 0.1, 0.0]))
    assert chunk.shape == (S.H, 3) and np.isfinite(chunk).all()
    assert np.all((chunk[:, 2] == PUSHER_Z) | (chunk[:, 2] == TRAVEL_Z))
    res = S.evaluate(out["ckpt"], trials=1, seed0=5, max_time=4.0, verbose=False)
    assert res["n"] == 1 and "success" in res["trials"][0]
    res2 = S.evaluate(out["ckpt"], trials=1, seed0=5, max_time=6.0, verbose=False, shadow="teacher", takeover_stall=1)
    assert res2["takeovers"] >= 1, "an untrained student stalls and the teacher takes over"
