"""Teacher episodes for the gripper twin, in the Push-T collector's format plus the wider tool state.

Per episode (.npz): goal (x, y, yaw), success, seed, stages, points_T (256 surface points of the cube, cube frame),
and per 10 Hz tick: t, cube_pose (x y z qw qx qy qz, tracked), cube_pose_true, tool (x y z yaw pitch roll), width (measured),
width_cmd and force_cmd (the gripper command in effect), pads (two pad normal forces, sim-only), expert.

    .venv/bin/python -m grasp.collect --episodes 1000 --out data/grasp/teacher_gt
"""
from __future__ import annotations

import argparse
import glob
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

from grasp.sim import CONTROL_DT, CUBE, GraspSim  # noqa: E402
from grasp.teacher import GraspTeacher, TeacherConfig  # noqa: E402


def cube_points(n: int = 256, seed: int = 0) -> np.ndarray:
    """Deterministic surface sample of the cube (cube frame, centre at the origin)."""
    rng = np.random.default_rng(seed)
    h = CUBE / 2
    face = rng.integers(0, 6, n)
    u = rng.uniform(-h, h, (n, 2))
    pts = np.zeros((n, 3))
    for i, (f, (a, b)) in enumerate(zip(face, u)):
        axis, sign = f // 2, 1.0 if f % 2 == 0 else -1.0
        others = [k for k in range(3) if k != axis]
        pts[i, axis] = sign * h
        pts[i, others[0]], pts[i, others[1]] = a, b
    return pts.astype(np.float32)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def points_in_world(points_C: np.ndarray, pose7: np.ndarray) -> np.ndarray:
    R = quat_to_mat(pose7[3:7])
    return points_C @ R.T + pose7[:3]


class CubeTracker:
    """Pose source for the cube: exact ('gt') or with Gaussian noise, latency and dropout ('noisy'), ticked every
    sim step.  Noise is applied to position and to yaw only (the cube stays upright in these episodes)."""

    def __init__(self, sim: GraspSim, kind: str = "gt", sigma_pos: float = 0.003, sigma_yaw_deg: float = 1.0,
                 latency_ticks: int = 3, dropout: float = 0.05, seed: int = 0) -> None:
        import collections
        import math
        self.sim, self.kind = sim, kind
        self.sigma_pos, self.sigma_yaw = sigma_pos, math.radians(sigma_yaw_deg)
        self.latency, self.dropout = int(latency_ticks), float(dropout)
        self.rng = np.random.default_rng(seed)
        self._buf = collections.deque(maxlen=max(1, self.latency + 1))
        self._last: Optional[np.ndarray] = None
        self.tick()

    def _true(self) -> np.ndarray:
        return np.concatenate([self.sim.cube_pos(), self.sim.cube_quat_wxyz()]).astype(np.float64)

    def tick(self) -> None:
        p = self._true()
        if self.kind == "noisy":
            import math
            p = p.copy()
            p[:3] += self.rng.normal(0, self.sigma_pos, 3)
            dy = self.rng.normal(0, self.sigma_yaw)
            c, s_ = math.cos(dy / 2), math.sin(dy / 2)
            w, x, y, z = p[3:7]
            p[3:7] = [c * w - s_ * z, c * x - s_ * y, c * y + s_ * x, c * z + s_ * w]      # q_dyaw * q
        self._buf.append(p)

    def pose(self) -> np.ndarray:
        p = self._buf[0]
        if self.kind == "noisy" and self._last is not None and self.rng.uniform() < self.dropout:
            return self._last
        self._last = p
        return p


def make_tracker(kind: str, sim: GraspSim, args, seed: int) -> CubeTracker:
    if kind == "gt" or args is None:
        return CubeTracker(sim, "gt")
    return CubeTracker(sim, "noisy", sigma_pos=args.sigma_pos, sigma_yaw_deg=args.sigma_yaw, latency_ticks=args.latency,
                       dropout=args.dropout, seed=seed)


class Recorder:
    def __init__(self, sim: GraspSim, tracker: CubeTracker, points_C: np.ndarray, every: int) -> None:
        self.sim, self.tracker, self.points_C, self.every = sim, tracker, points_C, every
        self.rows: List[Dict[str, Any]] = []
        self._n = 0
        self.t0 = sim.sim_time
        self.expert = True

    def __call__(self, sim: GraspSim) -> None:
        self.tracker.tick()
        self._n += 1
        if self._n % self.every:
            return
        self.rows.append({"t": sim.sim_time - self.t0, "cube_pose": self.tracker.pose().copy(),
                          "cube_pose_true": np.concatenate([sim.cube_pos(), sim.cube_quat_wxyz()]),
                          "tool": sim.tool_pose(), "width": sim.width(), "width_cmd": sim.width_cmd, "force_cmd": sim.force_cmd,
                          "pads": np.array(sim.pad_forces()), "expert": self.expert})

    def arrays(self) -> Dict[str, np.ndarray]:
        if not self.rows:
            return {}
        f32 = lambda k: np.array([r[k] for r in self.rows], dtype=np.float32)  # noqa: E731
        return {"t": f32("t"), "cube_pose": f32("cube_pose"), "cube_pose_true": f32("cube_pose_true"), "tool": f32("tool"),
                "width": f32("width"), "width_cmd": f32("width_cmd"), "force_cmd": f32("force_cmd"), "pads": f32("pads"),
                "expert": np.array([r["expert"] for r in self.rows], dtype=bool)}


def collect(episodes: int, out: str, seed0: int = 0, hz: float = 10.0, tracker_kind: str = "gt", args=None,
            verbose: bool = True) -> Dict[str, Any]:
    os.makedirs(out, exist_ok=True)
    sim = GraspSim()
    points_C = cube_points()
    every = max(1, int(round(1.0 / hz / CONTROL_DT)))
    index: List[Dict[str, Any]] = []
    t_wall = time.time()
    for i in range(episodes):
        seed = seed0 + i
        sim.reset(seed=seed)
        tracker = make_tracker(tracker_kind, sim, args, seed)
        rec = Recorder(sim, tracker, points_C, every)
        sim.step_callback = rec
        teacher = GraspTeacher(sim, pose_fn=lambda tr=tracker: _xyyaw(tr.pose()), cfg=TeacherConfig())
        log = teacher.run()
        sim.step(0.3)
        sim.step_callback = None
        ok, reason = sim.success()
        arrs = rec.arrays()
        path = os.path.join(out, f"ep_{seed:05d}.npz")
        np.savez_compressed(path, goal=np.array(sim.goal, dtype=np.float32), success=np.array(ok), seed=np.array(seed),
                            stages=np.array(",".join(log.stages)), attempts=np.array(log.attempts), points_T=points_C,
                            cube_mass=np.array(sim.cube_mass), cube_friction=np.array(sim.cube_friction), **arrs)
        index.append({"file": os.path.basename(path), "seed": seed, "success": bool(ok), "reason": reason,
                      "stages": log.stages, "attempts": log.attempts, "ticks": int(len(arrs.get("t", []))),
                      **{k: round(float(v), 4) for k, v in sim.metrics().items()}})
        if verbose and (i < 3 or (i + 1) % 100 == 0):
            print(f"  ep {i + 1:4d}/{episodes} seed {seed} {'OK  ' if ok else 'FAIL'} {reason:20s} stages={len(log.stages)} ticks={index[-1]['ticks']}")
    meta = {"episodes": episodes, "seed0": seed0, "hz": hz, "n_points": int(points_C.shape[0]), "tracker": tracker_kind,
            "successes": sum(e["success"] for e in index), "wall_s": round(time.time() - t_wall, 1), "index": index}
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if verbose:
        print(f"{meta['successes']}/{episodes} teacher successes; {sum(e['ticks'] for e in index)} ticks -> {out} ({meta['wall_s']} s)")
    return meta


def _xyyaw(pose7: np.ndarray):
    import math
    R = quat_to_mat(pose7[3:7])
    return float(pose7[0]), float(pose7[1]), float(math.atan2(R[1, 0], R[0, 0]))


def load_index(root: str) -> List[Dict]:
    """All index entries of a dataset directory: ``index.json`` plus any per-worker ``index_*.json`` (parallel
    shadow workers each write their own; a shared file was overwritten and kept only the last worker's episodes)."""
    idx: List[Dict] = []
    seen = set()
    for f in sorted(glob.glob(os.path.join(root, "index*.json"))):
        for e in json.load(open(f))["index"]:
            if e["file"] not in seen:
                seen.add(e["file"])
                idx.append(e)
    return idx


def reindex(root: str) -> Dict:
    """Rebuild ``index.json`` from the episode files (recovers sets whose index was overwritten)."""
    idx = []
    for f in sorted(glob.glob(os.path.join(root, "ep_*.npz"))):
        with np.load(f) as z:
            expert = int(z["expert"].sum()) if "expert" in z.files else 0
            idx.append({"file": os.path.basename(f), "seed": int(z["seed"]), "success": bool(z["success"]),
                        "reason": "", "dagger": "expert" in z.files, "stages": str(z["stages"]).split(","),
                        "attempts": int(z["attempts"]) if "attempts" in z.files else 0,
                        "ticks": int(len(z["t"])) if "t" in z.files else 0, "expert_ticks": expert})
    meta = {"episodes": len(idx), "dagger": any(e["dagger"] for e in idx), "successes": sum(e["success"] for e in idx),
            "expert_ticks": sum(e["expert_ticks"] for e in idx), "rebuilt": True, "index": idx}
    for f in glob.glob(os.path.join(root, "index_*.json")):
        os.remove(f)
    with open(os.path.join(root, "index.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def load_episodes(root: str, successes_only: bool = True) -> List[Dict[str, np.ndarray]]:
    idx = load_index(root)
    eps = []
    for e in idx:
        if successes_only and not e["success"] and not e.get("dagger"):
            continue
        with np.load(os.path.join(root, e["file"])) as z:
            eps.append({k: z[k] for k in z.files})
    return eps


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "data", "grasp", "teacher_gt"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--tracker", choices=["gt", "noisy"], default="gt")
    ap.add_argument("--sigma-pos", type=float, default=0.003)
    ap.add_argument("--sigma-yaw", type=float, default=1.0)
    ap.add_argument("--latency", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.05)
    a = ap.parse_args(argv)
    collect(a.episodes, a.out, a.seed, a.hz, a.tracker, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
