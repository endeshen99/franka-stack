"""Point-cloud diffusion student for cube pick-and-place: the Push-T recipe with a wider action.

Observation (goal frame = target pose on the table, yaw removed): the cube's 256-point cloud placed at the tracked
pose, and the tool state [position / 0.3, 6D rotation, width / 0.08, force setting / 35].
Action chunk (horizon H, 10 Hz): per step [position delta / 0.10, absolute 6D tool rotation, width COMMAND in [-1, 1]
(the teacher commands 0 = closed and lets the force limit set the squeeze), force setting in [-1, 1]].  Executes the first H/2 steps, then re-plans.  Network, diffusion and training loop are
the Push-T ones (``pusht.student``): 1D U-Net, x0 prediction, EMA, DAgger-ready expert flags.

    .venv/bin/python -m grasp.student train --data data/grasp/teacher_gt --out data/grasp/student --steps 40000
    .venv/bin/python -m grasp.student eval --ckpt data/grasp/student/student.pt --trials 20
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from grasp.collect import CubeTracker, Recorder, cube_points, load_episodes, make_tracker, quat_to_mat  # noqa: E402
from grasp.sim import CONTROL_DT, CUBE, MAX_FORCE, MAX_WIDTH, GraspSim, VideoRecorder  # noqa: E402
from grasp.teacher import GraspTeacher, TeacherConfig  # noqa: E402
from pusht.student import Diffusion, _torch, device_auto, make_model  # noqa: E402

H = 16
POS_SCALE = 0.10          # m per unit of position delta (a 1.6 s chunk spans up to ~25 cm of carry)
STATE_POS_SCALE = 0.3
ACT_DIM = 3 + 6 + 1 + 1
STATE_DIM = 3 + 6 + 1 + 1


# --------------------------------------------------------------------------------------
# frames and rotations
# --------------------------------------------------------------------------------------
def goal_R(goal) -> np.ndarray:
    c, s = math.cos(goal[2]), math.sin(goal[2])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def to_goal(goal, p: np.ndarray) -> np.ndarray:
    """World positions (..., 3) -> goal frame (goal at the origin on the table, yaw removed)."""
    Rg = goal_R(goal)
    return (p - np.array([goal[0], goal[1], 0.0])) @ Rg          # R^T applied on the right


def from_goal(goal, p: np.ndarray) -> np.ndarray:
    return p @ goal_R(goal).T + np.array([goal[0], goal[1], 0.0])


def ypr_to_R(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def R_to_ypr(R: np.ndarray) -> Tuple[float, float, float]:
    pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    yaw = math.atan2(R[1, 0], R[0, 0])
    roll = math.atan2(R[2, 1], R[2, 2])
    return yaw, pitch, roll


def R_to_6d(R: np.ndarray) -> np.ndarray:
    return np.concatenate([R[:, 0], R[:, 1]])


def sixd_to_R(v: np.ndarray) -> np.ndarray:
    a, b = v[:3], v[3:6]
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b - a * (a @ b)
    b = b / (np.linalg.norm(b) + 1e-8)
    return np.column_stack([a, b, np.cross(a, b)])


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def make_samples(ep: Dict[str, np.ndarray], horizon: int = H):
    """-> cube pose in the goal frame (T, 7), state (T, STATE_DIM), actions (T, H, ACT_DIM); expert-only rows."""
    goal = ep["goal"].astype(np.float64)
    Rg = goal_R(goal)
    cube = ep["cube_pose"].astype(np.float64)                 # tracked (x y z qw qx qy qz)
    tool = ep["tool"].astype(np.float64)                     # (x y z yaw pitch roll)
    width = ep["width"].astype(np.float64)                   # measured (what the hand reports)
    width_cmd = ep["width_cmd"].astype(np.float64) if "width_cmd" in ep else width
    force = ep["force_cmd"].astype(np.float64) if "force_cmd" in ep else np.full(len(width), 12.0)
    T = len(tool)
    cube_g = cube.copy()
    cube_g[:, :3] = to_goal(goal, cube[:, :3])
    # cube quaternion in the goal frame: R_g^T R_cube
    for t in range(T):
        Rc = Rg.T @ quat_to_mat(cube[t, 3:7])
        cube_g[t, 3:7] = _mat_to_quat(Rc)
    pos_g = to_goal(goal, tool[:, :3])
    R6 = np.zeros((T, 6))
    for t in range(T):
        R6[t] = R_to_6d(Rg.T @ ypr_to_R(*tool[t, 3:6]))
    state = np.column_stack([pos_g / STATE_POS_SCALE, R6, width / MAX_WIDTH, force / 35.0]).astype(np.float32)
    acts = np.zeros((T, horizon, ACT_DIM), np.float32)
    for t in range(T):
        for h in range(horizon):
            j = min(T - 1, t + h + 1)
            acts[t, h, 0:3] = (pos_g[j] - pos_g[t]) / POS_SCALE
            acts[t, h, 3:9] = R6[j]
            acts[t, h, 9] = width_cmd[j] / MAX_WIDTH * 2 - 1       # the command: 0 = close until the force limit
            acts[t, h, 10] = force[j] / 35.0 * 2 - 1
    expert = ep["expert"].astype(bool) if "expert" in ep else np.ones(T, bool)
    keep = np.array([expert[t: min(T, t + horizon + 1)].all() for t in range(T)])
    return cube_g[keep].astype(np.float32), state[keep], acts[keep]


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def build_dataset(root: str, horizon: int = H):
    eps = []
    for r in str(root).split(","):
        eps += load_episodes(r.strip(), True)
    C, S, A = [], [], []
    points_C = None
    for ep in eps:
        if len(ep["tool"]) < 3:
            continue
        c, s, a = make_samples(ep, horizon)
        if len(c):
            C.append(c); S.append(s); A.append(a)
        if points_C is None:
            points_C = ep["points_T"].astype(np.float32)
    return np.concatenate(C), np.concatenate(S), np.concatenate(A), len(eps), points_C


def clouds_from_poses7(points_C, pose7):
    """torch: (N, 3) cube points + (B, 7) poses (pos, quat wxyz) -> (B, N, 3)."""
    torch = _torch()
    w, x, y, z = pose7[:, 3], pose7[:, 4], pose7[:, 5], pose7[:, 6]
    R = torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)   # (B, 3, 3)
    return torch.einsum("nj,bij->bni", points_C, R) + pose7[:, None, :3]


# --------------------------------------------------------------------------------------
# training (mirror of pusht.student.train with the 7-dof pose clouds)
# --------------------------------------------------------------------------------------
def train(data_root: str, out_dir: str, steps: int = 40000, batch: int = 128, lr: float = 3e-4, seed: int = 0,
          device=None, verbose: bool = True, arch: str = "unet", ema: float = 0.9995, horizon: int = H) -> Dict[str, Any]:
    torch = _torch()
    torch.manual_seed(seed)
    C, S, A, n_eps, points_C = build_dataset(data_root, horizon)
    dev = device or device_auto()
    pts_C = torch.tensor(points_C, device=dev)
    model = make_model(arch, n_points=len(points_C), horizon=horizon, act_dim=ACT_DIM, state_dim=STATE_DIM).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    ema_model = None
    if ema > 0:
        import copy
        ema_model = copy.deepcopy(model).eval()
        for q in ema_model.parameters():
            q.requires_grad_(False)
    diff = Diffusion()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Ct, St, At = (torch.tensor(x) for x in (C, S, A.reshape(len(A), -1)))
    rng = np.random.default_rng(seed)
    t0 = time.time()
    losses = []
    for it in range(1, steps + 1):
        idx = torch.tensor(rng.integers(0, len(Ct), batch))
        cg, st, a0 = Ct[idx].to(dev), St[idx].to(dev), At[idx].to(dev)
        pts = clouds_from_poses7(pts_C, cg)
        pts = pts + 0.002 * torch.randn_like(pts)
        t = torch.randint(0, diff.steps, (batch,), device=dev)
        noise = torch.randn_like(a0)
        xt = diff.q_sample(a0, t, noise)
        loss = ((model(xt, t, model.cond(pts, st)) - a0) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema_model is not None:
            with torch.no_grad():
                d = min(ema, (1 + it) / (10 + it))
                for q_ema, q in zip(ema_model.parameters(), model.parameters()):
                    q_ema.mul_(d).add_(q.detach(), alpha=1 - d)
        losses.append(loss.item())
        if verbose and (it % max(1, steps // 10) == 0 or it == 1):
            print(f"  step {it:6d}/{steps} loss {np.mean(losses[-100:]):.4f}  ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, "student.pt")
    info = {"data": data_root, "episodes": n_eps, "samples": int(len(C)), "steps": steps, "batch": batch, "lr": lr,
            "arch": arch, "params": int(n_params), "ema": ema, "horizon": horizon, "task": "grasp",
            "final_loss": float(np.mean(losses[-100:])), "wall_s": round(time.time() - t0, 1), "device": str(dev)}
    torch.save({"model": (ema_model or model).state_dict(), "n_points": int(len(points_C)), "H": horizon, "arch": arch,
                "act_dim": ACT_DIM, "state_dim": STATE_DIM, "task": "grasp", "train": info}, ckpt)
    with open(os.path.join(out_dir, "train.json"), "w") as f:
        json.dump(info, f, indent=1)
    if verbose:
        print(f"saved {ckpt}  ({arch}, {n_params/1e6:.2f} M params, {n_eps} episodes, {len(C)} samples, {time.time() - t0:.0f} s on {dev})")
    return {"ckpt": ckpt, **info}


# --------------------------------------------------------------------------------------
# policy and closed loop
# --------------------------------------------------------------------------------------
class GraspPolicy:
    def __init__(self, ckpt: str, device=None, ddim_steps: int = 10, seed: int = 0) -> None:
        torch = _torch()
        if os.environ.get("TORCH_NUM_THREADS"):
            torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
        self.dev = device or torch.device("cpu")
        ck = torch.load(ckpt, map_location="cpu")
        self.H = int(ck["H"])
        self.model = make_model(ck["arch"], n_points=ck["n_points"], horizon=self.H, act_dim=ck["act_dim"],
                                state_dim=ck["state_dim"]).to(self.dev)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.diff = Diffusion()
        self.ddim_steps = ddim_steps
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)

    def act(self, points_world: np.ndarray, tool: np.ndarray, width: float, force: float, goal) -> List[Dict[str, Any]]:
        """-> list of H targets: {'pos': world xyz, 'ypr': (yaw, pitch, roll), 'width': m, 'force': N}."""
        torch = _torch()
        Rg = goal_R(goal)
        pts = to_goal(goal, points_world.astype(np.float64))
        pos_g = to_goal(goal, tool[:3][None])[0]
        R6 = R_to_6d(Rg.T @ ypr_to_R(*tool[3:6]))
        state = np.concatenate([pos_g / STATE_POS_SCALE, R6, [width / MAX_WIDTH, force / 35.0]]).astype(np.float32)
        with torch.no_grad():
            p = torch.tensor(pts, dtype=torch.float32, device=self.dev)[None]
            s = torch.tensor(state, device=self.dev)[None]
            cond = self.model.cond(p, s)
            x = self.diff.ddim(self.model, cond, self.ddim_steps, shape=(self.H * ACT_DIM,),
                               generator=self.gen)[0].cpu().numpy().reshape(self.H, ACT_DIM)
        out = []
        for h in range(self.H):
            pos = from_goal(goal, (pos_g + x[h, 0:3] * POS_SCALE)[None])[0]
            R = Rg @ sixd_to_R(x[h, 3:9])
            ypr = R_to_ypr(R)
            w = float(np.clip((x[h, 9] + 1) / 2 * MAX_WIDTH, 0.0, MAX_WIDTH))
            f = float(np.clip((x[h, 10] + 1) / 2 * 35.0, 1.0, MAX_FORCE))
            out.append({"pos": pos, "ypr": ypr, "width": w, "force": f})
        return out


class StageMonitor:
    """Tracks the stage ladder from the twin's state every control step."""
    ORDER = ["reached", "touched", "grasped", "lifted", "carried", "placed", "released"]

    def __init__(self, sim: GraspSim) -> None:
        self.sim = sim
        self.stages: List[str] = []
        self.z0 = sim.cube_pos()[2]

    def update(self) -> None:
        s = self.sim
        tool = s.tool_pos()
        cube = s.cube_pos()
        def add(name):
            if name not in self.stages:
                self.stages.append(name)
        if np.linalg.norm(tool[:2] - cube[:2]) < 0.02 and tool[2] < cube[2] + 0.12:
            add("reached")
        if any(s.pad_contacts()):
            add("touched")
        if s.held():
            add("grasped")
            if cube[2] > self.z0 + 0.025:
                add("lifted")
                if np.linalg.norm(cube[:2] - np.array(s.goal[:2])) < 0.03:
                    add("carried")
        if "carried" in self.stages and s.cube_on_table() and np.linalg.norm(cube[:2] - np.array(s.goal[:2])) < 0.03:
            add("placed")
            if s.width() > CUBE + 0.01:
                add("released")


def evaluate(ckpt: str, trials: int = 20, seed0: int = 1000, tracker_kind: str = "gt", tracker_args=None,
             video: Optional[str] = None, max_time: float = 25.0, verbose: bool = True, shadow: Optional[str] = None,
             takeover_stall: int = 8, camera: str = "side", dagger_out: Optional[str] = None,
             json_out: Optional[str] = None, hz: float = 10.0, exec_steps: Optional[int] = None,
             ddim_steps: int = 10) -> Dict[str, Any]:
    """Closed loop.  ``shadow='teacher'``: if the stage ladder has not advanced for ``takeover_stall`` decisions the
    teacher finishes the episode from the current state (recorded as expert rows when ``dagger_out`` is set)."""
    sim = GraspSim()
    points_C = cube_points()
    policy = GraspPolicy(ckpt, ddim_steps=ddim_steps)
    n_exec = exec_steps or max(1, policy.H // 2)
    rec = None
    if video:
        rec = VideoRecorder(video, camera=camera, overlay=lambda s: f"student  t={s.sim_time:5.1f}s  w={s.width()*1000:4.1f} mm  m={s.cube_mass*1000:3.0f} g")
    if dagger_out:
        os.makedirs(dagger_out, exist_ok=True)
    dagger_index: List[Dict[str, Any]] = []
    results = []
    every = max(1, int(round(1.0 / hz / CONTROL_DT)))
    for i in range(trials):
        seed = seed0 + i
        sim.reset(seed=seed)
        tracker = make_tracker(tracker_kind, sim, tracker_args, seed)
        drec = None
        if dagger_out and shadow:
            drec = Recorder(sim, tracker, points_C, every)
            drec.expert = False
            ticker = drec
        else:
            ticker = (lambda s, tr=tracker: tr.tick())
        mon = StageMonitor(sim)
        cbs = [c for c in (rec, ticker, lambda s, m=mon: m.update()) if c is not None]   # the ladder is watched every step
        sim.step_callback = (lambda s, cbs=cbs: [cb(s) for cb in cbs])
        t0 = sim.sim_time
        decisions, stall, last_n, takeovers = 0, 0, 0, 0
        force = sim.force_cmd
        while sim.sim_time - t0 < max_time and not sim.blew_up:
            mon.update()
            if "released" in mon.stages:
                break
            if len(mon.stages) > last_n:
                last_n, stall = len(mon.stages), 0
            else:
                stall += 1
            if shadow and stall >= takeover_stall:
                if drec is not None:
                    drec.expert = True
                teacher = GraspTeacher(sim, pose_fn=lambda tr=tracker: _xyyaw7(tr.pose()), cfg=TeacherConfig())
                teacher.run()
                takeovers += 1
                mon.update()
                break
            pose7 = tracker.pose()
            pts = points_in_world7(points_C, pose7)
            chunk = policy.act(pts, sim.tool_pose(), sim.width(), force, sim.goal)
            for k in range(n_exec):
                tg = chunk[k]
                sim.move_tool(tg["pos"], tg["ypr"], dyn=0.2, settle=0.05)
                if abs(tg["width"] - sim.width_cmd) > 0.003 or abs(tg["force"] - force) > 2.0:
                    force = tg["force"]
                    sim.grip(tg["width"], force=force, timeout=0.0)
                mon.update()
                if sim.blew_up:                                   # the episode is void; stop stepping it
                    break
            decisions += 1
        sim.step(0.3)
        mon.update()
        ok, reason = sim.success()
        m = sim.metrics()
        results.append({"seed": seed, "success": ok, "reason": reason, "stages": mon.stages, "decisions": decisions,
                        "takeovers": takeovers, "sim_time": round(sim.sim_time - t0, 1), **{k: round(float(v), 4) for k, v in m.items()}})
        if verbose:
            print(f"  seed {seed} {'OK  ' if ok else 'FAIL'} {reason:22s} stages={','.join(mon.stages):62s} dec={decisions:3d} "
                  f"to={takeovers} t={sim.sim_time - t0:5.1f}s m={m['cube_mass_kg']*1000:3.0f}g", flush=True)
        if drec is not None:
            arrs = drec.arrays()
            fname = f"ep_{seed:05d}.npz"
            np.savez_compressed(os.path.join(dagger_out, fname), goal=np.array(sim.goal, dtype=np.float32), success=np.array(ok),
                                seed=np.array(seed), stages=np.array(",".join(mon.stages)), attempts=np.array(takeovers),
                                points_T=points_C, cube_mass=np.array(sim.cube_mass), cube_friction=np.array(sim.cube_friction), **arrs)
            dagger_index.append({"file": fname, "seed": seed, "success": bool(ok), "reason": reason, "dagger": True,
                                 "stages": mon.stages, "attempts": takeovers, "ticks": int(len(arrs.get("t", []))),
                                 "expert_ticks": int(arrs["expert"].sum()) if "expert" in arrs else 0})
        sim.step_callback = rec
        if rec is not None:
            for _ in range(15):
                rec(sim)
    stage_counts = {s: sum(s in r["stages"] for r in results) for s in StageMonitor.ORDER}
    out = {"n": trials, "successes": sum(r["success"] for r in results), "tracker": tracker_kind, "shadow": shadow,
           "takeovers": sum(r["takeovers"] for r in results), "stage_counts": stage_counts, "trials": results}
    if rec is not None:
        out["video"] = rec.close()
    if dagger_index:
        meta = {"episodes": len(dagger_index), "seed0": seed0, "hz": hz, "n_points": int(points_C.shape[0]), "tracker": tracker_kind,
                "dagger": True, "ckpt": ckpt, "successes": sum(e["success"] for e in dagger_index),
                "expert_ticks": sum(e["expert_ticks"] for e in dagger_index), "index": dagger_index}
        with open(os.path.join(dagger_out, f"index_{seed0:05d}.json"), "w") as f:     # per worker: parallel workers
            json.dump(meta, f, indent=1)                                              # share the directory
        out["dagger"] = {k: meta[k] for k in ("episodes", "expert_ticks")}
    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)) or ".", exist_ok=True)
        with open(json_out, "w") as f:
            json.dump(out, f, indent=1)
    if verbose:
        print(f"{out['successes']}/{trials} succeeded; stages reached: " + " ".join(f"{k}={v}" for k, v in stage_counts.items())
              + (f"; {out['takeovers']} takeovers" if shadow else ""))
    return out


def points_in_world7(points_C: np.ndarray, pose7: np.ndarray) -> np.ndarray:
    return points_C @ quat_to_mat(pose7[3:7]).T + pose7[:3]


def _xyyaw7(pose7: np.ndarray):
    R = quat_to_mat(pose7[3:7])
    return float(pose7[0]), float(pose7[1]), float(math.atan2(R[1, 0], R[0, 0]))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--data", default=os.path.join(REPO_ROOT, "data", "grasp", "teacher_gt"))
    tr.add_argument("--out", default=os.path.join(REPO_ROOT, "data", "grasp", "student"))
    tr.add_argument("--steps", type=int, default=40000)
    tr.add_argument("--batch", type=int, default=128)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--arch", choices=["mlp", "unet"], default="unet")
    tr.add_argument("--ema", type=float, default=0.9995)
    tr.add_argument("--horizon", type=int, default=H)
    tr.add_argument("--cpu", action="store_true")
    ri = sub.add_parser("reindex", help="rebuild index.json of a dataset directory from its episode files")
    ri.add_argument("--dir", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--ckpt", default=os.path.join(REPO_ROOT, "data", "grasp", "student", "student.pt"))
    ev.add_argument("--trials", type=int, default=20)
    ev.add_argument("--seed", type=int, default=1000)
    ev.add_argument("--tracker", choices=["gt", "noisy"], default="gt")
    ev.add_argument("--sigma-pos", type=float, default=0.003)
    ev.add_argument("--sigma-yaw", type=float, default=1.0)
    ev.add_argument("--latency", type=int, default=3)
    ev.add_argument("--dropout", type=float, default=0.05)
    ev.add_argument("--shadow", choices=["teacher"], default=None)
    ev.add_argument("--video", default=None)
    ev.add_argument("--camera", choices=["top", "side"], default="side")
    ev.add_argument("--max-time", type=float, default=25.0)
    ev.add_argument("--dagger-out", default=None)
    ev.add_argument("--json", default=None)
    ev.add_argument("--exec", type=int, default=None)
    ev.add_argument("--ddim", type=int, default=10)
    ev.add_argument("--takeover-stall", type=int, default=8, help="shadow mode: decisions without a new stage before the teacher takes over")
    a = ap.parse_args(argv)
    if a.cmd == "reindex":
        from grasp.collect import reindex
        m = reindex(a.dir)
        print(f"{a.dir}: {m['episodes']} episodes, {m['successes']} successes, {m['expert_ticks']} expert ticks")
    elif a.cmd == "train":
        import torch
        train(a.data, a.out, a.steps, a.batch, a.lr, device=torch.device("cpu") if a.cpu else None, arch=a.arch, ema=a.ema,
              horizon=a.horizon)
    else:
        evaluate(a.ckpt, a.trials, a.seed, a.tracker, a, a.video, max_time=a.max_time, shadow=a.shadow, camera=a.camera,
                 dagger_out=a.dagger_out, json_out=a.json, exec_steps=a.exec, ddim_steps=a.ddim, takeover_stall=a.takeover_stall)
    return 0


if __name__ == "__main__":
    sys.exit(main())
