"""Stage 1 -> 3: run the teacher and record demonstrations the student can learn from.

Each episode is an .npz with per-tick arrays sampled at ``--hz`` (default 10) from the twin's 60 Hz control
ticks:

    t            (T,)       sim time since reset
    pose         (T, 3)     block (x, y, yaw) from the TRACKER the run used (ground truth or noisy)
    pose_true    (T, 3)     block ground truth (for evaluation only)
    goal         (3,)       goal pose
    ee           (T, 3)     pusher position
    force        (T, 3)     external force on the pusher [N] (Stage 4 trace)
    points       (T, N, 3)  point cloud of the block in the base frame, sampled on its 3D model and placed
                            with the tracked pose (what a tracked twin would give a point-cloud policy)
    success, seed, pushes

The student's observation is derived at training time (points + pusher, expressed in the goal frame) and its
action is the pusher's future positions, so a different student design needs no re-collection.

    .venv/bin/python -m pusht.collect --episodes 200 --out data/pusht/teacher_gt
    .venv/bin/python -m pusht.collect --episodes 200 --tracker noisy --sigma-pos 0.003 --sigma-yaw 1 --latency 3
"""
from __future__ import annotations

import argparse
import math
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pusht import geometry as G  # noqa: E402
from pusht.sim import GOAL_DEFAULT, CONTROL_DT, MESH_PATH, PUSHER_Z, PushTSim  # noqa: E402
from pusht.teacher import Teacher, TeacherConfig  # noqa: E402
from pusht.tracker import GroundTruthTracker, NoisyTracker, Tracker  # noqa: E402

N_POINTS = 256


def block_points_T(n: int = N_POINTS, seed: int = 0) -> np.ndarray:
    """Points on the block's 3D model (T frame). From the mesh when present, else from the two boxes."""
    if os.path.exists(MESH_PATH):
        import trimesh
        mesh = trimesh.load(MESH_PATH, force="mesh", process=False)
        return G.sample_surface_points(mesh, n, seed=seed).astype(np.float32)
    rng = np.random.default_rng(seed)
    pts = []
    for r in (G.BAR, G.STEM):
        k = n // 2
        xy = np.column_stack([rng.uniform(r.cx - r.w / 2, r.cx + r.w / 2, k), rng.uniform(r.cy - r.h / 2, r.cy + r.h / 2, k)])
        pts.append(np.column_stack([xy, rng.choice([0.0, G.T_HEIGHT], k)]))
    return np.vstack(pts).astype(np.float32)


def make_tracker(kind: str, pose_fn, args, seed: int) -> Tracker:
    if kind == "gt":
        return GroundTruthTracker(pose_fn)
    return NoisyTracker(pose_fn, sigma_pos=args.sigma_pos, sigma_yaw_deg=args.sigma_yaw, latency_ticks=args.latency,
                        dropout=args.dropout, seed=seed)


class Recorder:
    """Samples the twin every ``every`` control ticks and keeps the arrays of one episode."""

    def __init__(self, sim: PushTSim, tracker: Tracker, points_T: np.ndarray, every: int) -> None:
        self.sim, self.tracker, self.points_T, self.every = sim, tracker, points_T, every
        self.rows: List[Dict[str, Any]] = []
        self._n = 0
        self.t0 = sim.sim_time
        self.expert = True          # who is driving right now; DAgger sets it False while the student acts

    def __call__(self, sim: PushTSim) -> None:
        self.tracker.tick()
        self._n += 1
        if self._n % self.every:
            return
        pose = self.tracker.pose()
        self.rows.append({"t": sim.sim_time - self.t0, "pose": pose, "pose_true": sim.block_pose(),
                          "ee": sim.pusher_pos(), "force": sim.contact_force(), "expert": self.expert})

    def arrays(self) -> Dict[str, np.ndarray]:
        if not self.rows:
            return {}
        pose = np.array([r["pose"] for r in self.rows], dtype=np.float32)
        pts = np.stack([G.points_in_world(self.points_T, p).astype(np.float32) for p in pose])
        return {"t": np.array([r["t"] for r in self.rows], dtype=np.float32), "pose": pose,
                "pose_true": np.array([r["pose_true"] for r in self.rows], dtype=np.float32),
                "ee": np.array([r["ee"] for r in self.rows], dtype=np.float32),
                "force": np.array([r["force"] for r in self.rows], dtype=np.float32), "points": pts,
                "expert": np.array([r["expert"] for r in self.rows], dtype=bool)}


def collect(episodes: int, out: str, seed0: int = 0, hz: float = 10.0, tracker_kind: str = "gt", args=None,
            verbose: bool = True, near_goal: float = 0.0, yaw_min_deg: float = 0.0) -> Dict[str, Any]:
    """``near_goal`` is the fraction of episodes that start with the block already near the goal centre (within
    4 cm) at a random yaw: recovery data for the states a student reaches on its own (centred but rotated).
    ``yaw_min_deg`` restricts those starts to |yaw error| >= that (e.g. 140 for the nearly-flipped cases)."""
    os.makedirs(out, exist_ok=True)
    sim = PushTSim()
    points_T = block_points_T()
    every = max(1, int(round(1.0 / hz / CONTROL_DT)))
    cfg = TeacherConfig(pusher_z=PUSHER_Z, reach_xy=((-0.32, 0.32), (-0.32, 0.32)))
    index: List[Dict[str, Any]] = []
    t_wall = time.time()
    for i in range(episodes):
        seed = seed0 + i
        rng = np.random.default_rng(seed + 7_000_003)
        if rng.uniform() < near_goal:
            g = GOAL_DEFAULT
            yaw = float(rng.uniform(math.radians(yaw_min_deg), math.pi)) * (1 if rng.uniform() < 0.5 else -1)
            sim.reset(seed=seed, start=(g[0] + rng.uniform(-0.04, 0.04), g[1] + rng.uniform(-0.04, 0.04), g[2] + yaw))
        else:
            sim.reset(seed=seed)
        tracker = make_tracker(tracker_kind, sim.block_pose, args, seed)
        rec = Recorder(sim, tracker, points_T, every)
        sim.step_callback = rec
        teacher = Teacher(sim, tracker.pose, sim.goal, cfg=cfg)
        log = teacher.run(time_left=lambda: 60.0 - (sim.sim_time - rec.t0))
        sim.step(0.5)
        sim.step_callback = None
        ok, reason = sim.success()
        arrs = rec.arrays()
        path = os.path.join(out, f"ep_{seed:05d}.npz")
        np.savez_compressed(path, goal=np.array(sim.goal, dtype=np.float32), success=np.array(ok), seed=np.array(seed),
                            pushes=np.array(len(log.pushes)), points_T=points_T, **arrs)
        index.append({"file": os.path.basename(path), "seed": seed, "success": bool(ok), "reason": reason,
                      "pushes": len(log.pushes), "ticks": int(len(arrs.get("t", []))), **{k: round(v, 4) for k, v in sim.metrics().items()}})
        if verbose and (i < 5 or (i + 1) % 25 == 0):
            print(f"  ep {i + 1:4d}/{episodes} seed {seed} {'OK  ' if ok else 'FAIL'} pushes={len(log.pushes):2d} ticks={index[-1]['ticks']}")
    meta = {"episodes": episodes, "seed0": seed0, "hz": hz, "n_points": int(points_T.shape[0]), "tracker": tracker_kind,
            "tracker_args": None if tracker_kind == "gt" else {k: getattr(args, k) for k in ("sigma_pos", "sigma_yaw", "latency", "dropout")},
            "successes": sum(e["success"] for e in index), "wall_s": round(time.time() - t_wall, 1), "index": index}
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if verbose:
        print(f"{meta['successes']}/{episodes} teacher successes; {sum(e['ticks'] for e in index)} ticks -> {out} ({meta['wall_s']} s)")
    return meta


def load_episodes(root: str, successes_only: bool = True) -> List[Dict[str, np.ndarray]]:
    idx = json.load(open(os.path.join(root, "index.json")))["index"]
    eps = []
    for e in idx:
        if successes_only and not e["success"] and not e.get("dagger"):
            continue                                   # DAgger episodes are expert-labelled whatever the outcome
        with np.load(os.path.join(root, e["file"])) as z:
            eps.append({k: z[k] for k in z.files})
    return eps


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "data", "pusht", "teacher_gt"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--tracker", choices=["gt", "noisy"], default="gt")
    ap.add_argument("--sigma-pos", type=float, default=0.003)
    ap.add_argument("--sigma-yaw", type=float, default=1.0)
    ap.add_argument("--latency", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--near-goal", type=float, default=0.0, help="fraction of episodes starting near the goal (recovery data)")
    ap.add_argument("--yaw-min-deg", type=float, default=0.0, help="near-goal starts: minimum |yaw error| in degrees")
    a = ap.parse_args(argv)
    collect(a.episodes, a.out, a.seed, a.hz, a.tracker, a, near_goal=a.near_goal, yaw_min_deg=a.yaw_min_deg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
