"""Stage 3: a point-cloud diffusion policy (DP3-style, small) trained on the teacher's episodes.

Observation (all in the GOAL frame, so the policy is invariant to where the goal is on the table):
    points  (N, 3)   the block's point cloud from the tracked pose
    state   (3,)     pusher xy and pusher height
Action: the pusher's next H positions (xy, goal frame) relative to its current xy, at the episode's rate, and a
"height" bit per step (travel vs pushing height) so the policy can hop over the block like the teacher.

Model: PointNet encoder (shared MLP + max pool) + state MLP -> conditioning; an MLP denoiser over the
flattened action chunk with a sinusoidal timestep embedding; DDPM training (100 steps, cosine schedule, the network
predicts the clean chunk x0 rather than the noise: epsilon-prediction did not train on this low-dimensional target),
DDIM sampling (10 steps).
Everything is small enough for CPU / MPS in minutes.

    .venv/bin/python -m pusht.student train --data data/pusht/teacher_gt --out data/pusht/student_gt --steps 12000
    .venv/bin/python -m pusht.student eval  --ckpt data/pusht/student_gt/student.pt --trials 20 [--tracker noisy]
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

from pusht import geometry as G  # noqa: E402

H = 8                   # default action horizon (steps at the data rate); --horizon overrides, stored in the checkpoint
EXEC = 4                # default steps executed before re-planning (horizon / 2)
ACT_SCALE = 0.04        # m, normalisation of xy deltas
TRAVEL_THRESH = 0.03    # height bit: z above this = travel


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def to_goal_frame(goal: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Base-frame xy (..., 2) -> goal frame (goal at origin, goal yaw = 0)."""
    c, s = math.cos(goal[2]), math.sin(goal[2])
    R = np.array([[c, s], [-s, c]])                       # inverse rotation
    d = xy - goal[:2]
    return d @ R.T


def from_goal_frame(goal: np.ndarray, xy: np.ndarray) -> np.ndarray:
    c, s = math.cos(goal[2]), math.sin(goal[2])
    R = np.array([[c, -s], [s, c]])
    return xy @ R.T + goal[:2]


def make_samples(ep: Dict[str, np.ndarray], horizon: int = H) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One episode -> (points (T,N,3), state (T,3), actions (T,H,3)) in the goal frame; last H rows are padded."""
    goal = ep["goal"].astype(np.float64)
    pts = ep["points"].astype(np.float64)                 # (T, N, 3) base frame
    ee = ep["ee"].astype(np.float64)                      # (T, 3)
    T = len(ee)
    pts_g = pts.copy()
    pts_g[..., :2] = to_goal_frame(goal, pts[..., :2].reshape(-1, 2)).reshape(T, -1, 2)
    ee_g = np.column_stack([to_goal_frame(goal, ee[:, :2]), ee[:, 2]])
    acts = np.zeros((T, horizon, 3))
    for t in range(T):
        for h in range(horizon):
            j = min(T - 1, t + h + 1)
            acts[t, h, :2] = (ee_g[j, :2] - ee_g[t, :2]) / ACT_SCALE
            acts[t, h, 2] = 1.0 if ee_g[j, 2] > TRAVEL_THRESH else -1.0
    state = np.column_stack([ee_g[:, :2] / 0.3, (ee_g[:, 2] > TRAVEL_THRESH).astype(float)])
    # keep only rows whose whole future chunk was driven by the expert (DAgger episodes mix student and teacher)
    expert = ep["expert"].astype(bool) if "expert" in ep else np.ones(T, bool)
    keep = np.ones(T, bool)
    for t in range(T):
        keep[t] = expert[t: min(T, t + horizon + 1)].all()
    return pts_g[keep].astype(np.float32), state[keep].astype(np.float32), acts[keep].astype(np.float32)


def make_samples_lazy(ep: Dict[str, np.ndarray], horizon: int = H) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Like ``make_samples`` but returns the tracked block pose in the goal frame (T, 3) instead of the point
    cloud; ``clouds_from_poses`` rebuilds the clouds per batch.  Same rows, same order."""
    goal = ep["goal"].astype(np.float64)
    pose = ep["pose"].astype(np.float64)
    pose_g = np.column_stack([to_goal_frame(goal, pose[:, :2]), pose[:, 2] - goal[2]])
    ep2 = dict(ep)
    ep2["points"] = np.zeros((len(pose), 1, 3), np.float32)           # placeholder, dropped below
    _, state, acts = make_samples(ep2, horizon)
    expert = ep["expert"].astype(bool) if "expert" in ep else np.ones(len(pose), bool)
    keep = np.array([expert[t: min(len(pose), t + horizon + 1)].all() for t in range(len(pose))])
    return pose_g[keep].astype(np.float32), state, acts


def clouds_from_poses(points_T, pose_g):
    """torch: block points in the T frame (N, 3) + poses in the goal frame (B, 3) -> clouds (B, N, 3) in the goal frame."""
    torch = _torch()
    c, s_ = torch.cos(pose_g[:, 2]), torch.sin(pose_g[:, 2])
    x = points_T[None, :, 0] * c[:, None] - points_T[None, :, 1] * s_[:, None] + pose_g[:, 0:1]
    y = points_T[None, :, 0] * s_[:, None] + points_T[None, :, 1] * c[:, None] + pose_g[:, 1:2]
    z = points_T[None, :, 2].expand(len(pose_g), -1)
    return torch.stack([x, y, z], dim=-1)


def build_dataset_lazy(root: str, successes_only: bool = True, horizon: int = H):
    """Memory-light dataset: (poses_g (N,3), state (N,3), actions (N,H,3), n_episodes, points_T (n,3))."""
    from pusht.collect import load_episodes
    eps = []
    for r in str(root).split(","):
        eps += load_episodes(r.strip(), successes_only)
    Pg, S, A = [], [], []
    points_T = None
    for ep in eps:
        if len(ep["ee"]) < 3:
            continue
        pg, st, a = make_samples_lazy(ep, horizon)
        if len(pg):
            Pg.append(pg); S.append(st); A.append(a)
        if points_T is None:
            points_T = ep["points_T"].astype(np.float32)
    return np.concatenate(Pg), np.concatenate(S), np.concatenate(A), len(eps), points_T


def build_dataset(root: str, successes_only: bool = True, horizon: int = H):
    """``root`` may be several dataset directories separated by commas."""
    from pusht.collect import load_episodes
    eps = []
    for r in str(root).split(","):
        eps += load_episodes(r.strip(), successes_only)
    P, S, A = [], [], []
    for ep in eps:
        if len(ep["ee"]) < 3:
            continue
        p, s, a = make_samples(ep, horizon)
        if len(p):
            P.append(p); S.append(s); A.append(a)
    return np.concatenate(P), np.concatenate(S), np.concatenate(A), len(eps)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
def _torch():
    import torch
    return torch


def device_auto():
    torch = _torch()
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(n_points: int = 256, hidden: int = 256, cond_dim: int = 128, horizon: int = H, act_dim: int = 3,
                state_dim: int = 3):
    torch = _torch()
    nn = torch.nn

    class PointNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, cond_dim))
            self.post = nn.Sequential(nn.LayerNorm(cond_dim), nn.Linear(cond_dim, cond_dim), nn.GELU())

        def forward(self, pts):                      # (B, N, 3) -> (B, cond_dim)
            return self.post(self.mlp(pts).max(dim=1).values)

    class Denoiser(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = PointNet()
            self.state = nn.Sequential(nn.Linear(state_dim, 64), nn.GELU(), nn.Linear(64, 64))
            self.temb = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 64))
            d_in = horizon * act_dim + cond_dim + 64 + 64
            self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, horizon * act_dim))

        def cond(self, pts, state):
            return torch.cat([self.enc(pts), self.state(state)], dim=-1)

        def forward(self, x, t, cond):                # x (B, H*3), t (B,), cond (B, cond_dim+64)
            half = 16
            freqs = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / half)
            ang = t.float()[:, None] * freqs[None]
            te = self.temb(torch.cat([ang.sin(), ang.cos()], dim=-1))
            return self.net(torch.cat([x, cond, te], dim=-1))

    return Denoiser()


def build_unet(n_points: int = 256, cond_dim: int = 128, dims=(128, 256), kernel: int = 3, n_groups: int = 8,
               horizon: int = H, act_dim: int = 3, state_dim: int = 3):
    """DP3 / Diffusion-Policy style ConditionalUnet1D over the (3, H) action chunk, scaled down for H = 8.

    Conv1d residual blocks with GroupNorm and FiLM conditioning on [point features, state features, timestep];
    one downsample (H -> H/2), a mid block, one upsample with a skip connection."""
    torch = _torch()
    nn = torch.nn

    class PointNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, cond_dim))
            self.post = nn.Sequential(nn.LayerNorm(cond_dim), nn.Linear(cond_dim, cond_dim), nn.GELU())

        def forward(self, pts):
            return self.post(self.mlp(pts).max(dim=1).values)

    class ResBlock(nn.Module):
        def __init__(self, cin, cout, cdim):
            super().__init__()
            self.c1 = nn.Sequential(nn.Conv1d(cin, cout, kernel, padding=kernel // 2), nn.GroupNorm(n_groups, cout), nn.Mish())
            self.c2 = nn.Sequential(nn.Conv1d(cout, cout, kernel, padding=kernel // 2), nn.GroupNorm(n_groups, cout), nn.Mish())
            self.film = nn.Sequential(nn.Mish(), nn.Linear(cdim, 2 * cout))
            self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

        def forward(self, x, c):
            h = self.c1(x)
            scale, bias = self.film(c)[:, :, None].chunk(2, dim=1)
            h = h * (1 + scale) + bias
            return self.c2(h) + self.skip(x)

    class Unet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = PointNet()
            self.state = nn.Sequential(nn.Linear(state_dim, 64), nn.GELU(), nn.Linear(64, 64))
            self.temb = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 64))
            cdim = cond_dim + 64 + 64
            d0, d1 = dims
            self.down1 = nn.ModuleList([ResBlock(act_dim, d0, cdim), ResBlock(d0, d0, cdim)])
            self.pool = nn.Conv1d(d0, d0, 3, stride=2, padding=1)
            self.down2 = nn.ModuleList([ResBlock(d0, d1, cdim), ResBlock(d1, d1, cdim)])
            self.mid = nn.ModuleList([ResBlock(d1, d1, cdim), ResBlock(d1, d1, cdim)])
            self.unpool = nn.ConvTranspose1d(d1, d0, 4, stride=2, padding=1)
            self.up = nn.ModuleList([ResBlock(2 * d0, d0, cdim), ResBlock(d0, d0, cdim)])
            self.out = nn.Sequential(nn.Conv1d(d0, d0, kernel, padding=kernel // 2), nn.GroupNorm(n_groups, d0), nn.Mish(),
                                     nn.Conv1d(d0, act_dim, 1))

        def cond(self, pts, state):
            return torch.cat([self.enc(pts), self.state(state)], dim=-1)

        def forward(self, x, t, cond):                # x (B, H*3) flattened as in the MLP; returns the same layout
            B = x.shape[0]
            half = 16
            freqs = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / half)
            ang = t.float()[:, None] * freqs[None]
            c = torch.cat([cond, self.temb(torch.cat([ang.sin(), ang.cos()], dim=-1))], dim=-1)
            h = x.view(B, horizon, act_dim).transpose(1, 2)  # (B, act_dim, horizon)
            for blk in self.down1:
                h = blk(h, c)
            skip = h
            h = self.pool(h)
            for blk in self.down2:
                h = blk(h, c)
            for blk in self.mid:
                h = blk(h, c)
            h = self.unpool(h)
            h = torch.cat([h, skip], dim=1)
            for blk in self.up:
                h = blk(h, c)
            return self.out(h).transpose(1, 2).reshape(B, horizon * act_dim)

    return Unet()


def make_model(arch: str, n_points: int, horizon: int = H, act_dim: int = 3, state_dim: int = 3):
    if arch == "unet":
        return build_unet(n_points=n_points, horizon=horizon, act_dim=act_dim, state_dim=state_dim)
    if arch == "mlp":
        return build_model(n_points=n_points, horizon=horizon, act_dim=act_dim, state_dim=state_dim)
    raise ValueError(f"unknown arch {arch!r}")


class Diffusion:
    """DDPM with a cosine schedule; x0 (sample) prediction; DDIM sampling."""

    def __init__(self, steps: int = 100):
        torch = _torch()
        self.steps = steps
        s = 0.008
        x = torch.linspace(0, steps, steps + 1) / steps
        ac = torch.cos((x + s) / (1 + s) * math.pi / 2) ** 2
        ac = ac / ac[0]
        self.alphas_cum = ac[1:].clamp(1e-5, 0.9999)

    def q_sample(self, x0, t, noise):
        a = self.alphas_cum.to(x0.device)[t][:, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def ddim(self, model, cond, n_steps: int = 10, shape=(H * 3,), generator=None):
        torch = _torch()
        B = cond.shape[0]
        x = torch.randn((B,) + shape, generator=generator, device=cond.device)
        ts = torch.linspace(self.steps - 1, 0, n_steps).long().tolist()
        ac = self.alphas_cum.to(cond.device)
        for i, t in enumerate(ts):
            tt = torch.full((B,), t, device=cond.device, dtype=torch.long)
            a_t = ac[t]
            x0 = model(x, tt, cond).clamp(-3, 3)
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()
            if i + 1 < len(ts):
                a_prev = ac[ts[i + 1]]
                x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
            else:
                x = x0
        return x


def train(data_root: str, out_dir: str, steps: int = 12000, batch: int = 128, lr: float = 3e-4, seed: int = 0,
          device=None, verbose: bool = True, arch: str = "mlp", ema: float = 0.0, horizon: int = H) -> Dict[str, Any]:
    """``ema`` > 0 keeps an exponential moving average of the weights (decay ``ema``, e.g. 0.9995) and saves that as
    the policy, as Diffusion Policy / DP3 do; the raw weights are kept under ``model_raw``."""
    torch = _torch()
    torch.manual_seed(seed)
    P, S, A, n_eps, points_T = build_dataset_lazy(data_root, horizon=horizon)      # P = poses; clouds built per batch
    dev = device or device_auto()
    pts_T = torch.tensor(points_T, device=dev)
    model = make_model(arch, n_points=len(points_T), horizon=horizon).to(dev)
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
    Pt, St, At = (torch.tensor(x) for x in (P, S, A.reshape(len(A), -1)))
    rng = np.random.default_rng(seed)
    t0 = time.time()
    losses = []
    for it in range(1, steps + 1):
        idx = torch.tensor(rng.integers(0, len(Pt), batch))
        pg, st, a0 = Pt[idx].to(dev), St[idx].to(dev), At[idx].to(dev)
        pts = clouds_from_poses(pts_T, pg)
        pts = pts + 0.002 * torch.randn_like(pts)                     # point jitter (2 mm): tracker-like noise
        t = torch.randint(0, diff.steps, (batch,), device=dev)
        noise = torch.randn_like(a0)
        xt = diff.q_sample(a0, t, noise)
        loss = ((model(xt, t, model.cond(pts, st)) - a0) ** 2).mean()          # x0 prediction
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema_model is not None:
            with torch.no_grad():
                d = min(ema, (1 + it) / (10 + it))                   # warm-up: short memory early on
                for q_ema, q in zip(ema_model.parameters(), model.parameters()):
                    q_ema.mul_(d).add_(q.detach(), alpha=1 - d)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b)
        losses.append(loss.item())
        if verbose and (it % max(1, steps // 10) == 0 or it == 1):
            print(f"  step {it:5d}/{steps} loss {np.mean(losses[-100:]):.4f}  ({time.time() - t0:.0f} s)")
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, "student.pt")
    torch.save({"model": (ema_model or model).state_dict(), "model_raw": model.state_dict() if ema_model is not None else None,
                "n_points": int(len(points_T)), "H": horizon, "act_scale": ACT_SCALE, "arch": arch,
                "train": {"data": data_root, "episodes": n_eps, "samples": int(len(P)), "steps": steps, "batch": batch,
                          "arch": arch, "params": int(n_params), "ema": ema, "horizon": horizon,
                          "lr": lr, "final_loss": float(np.mean(losses[-100:])), "wall_s": round(time.time() - t0, 1),
                          "device": str(dev)}}, ckpt)
    with open(os.path.join(out_dir, "train.json"), "w") as f:
        json.dump(torch.load(ckpt, map_location="cpu")["train"], f, indent=1)
    if verbose:
        print(f"saved {ckpt}  ({arch}, {n_params/1e6:.2f} M params, {n_eps} episodes, {len(P)} samples, {time.time() - t0:.0f} s on {dev})")
    return {"ckpt": ckpt, "final_loss": float(np.mean(losses[-100:])), "samples": int(len(P)), "episodes": n_eps}


# --------------------------------------------------------------------------------------
# Policy (inference) and closed-loop evaluation
# --------------------------------------------------------------------------------------
class StudentPolicy:
    def __init__(self, ckpt: str, device=None, ddim_steps: int = 10, seed: int = 0) -> None:
        torch = _torch()
        if os.environ.get("TORCH_NUM_THREADS"):
            torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
        self.dev = device or torch.device("cpu")
        ck = torch.load(ckpt, map_location="cpu")
        self.H = int(ck.get("H", H))
        self.model = make_model(ck.get("arch", "mlp"), n_points=ck["n_points"], horizon=self.H).to(self.dev)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.diff = Diffusion()
        self.ddim_steps = ddim_steps
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)

    def act(self, points_base: np.ndarray, ee: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """-> (H, 3): future pusher positions in the BASE frame (x, y, z)."""
        torch = _torch()
        pts = points_base.astype(np.float64).copy()
        pts[:, :2] = to_goal_frame(goal, pts[:, :2])
        ee_g = to_goal_frame(goal, ee[None, :2])[0]
        state = np.array([ee_g[0] / 0.3, ee_g[1] / 0.3, 1.0 if ee[2] > TRAVEL_THRESH else 0.0], dtype=np.float32)
        with torch.no_grad():
            p = torch.tensor(pts, dtype=torch.float32, device=self.dev)[None]
            s = torch.tensor(state, device=self.dev)[None]
            cond = self.model.cond(p, s)
            x = self.diff.ddim(self.model, cond, self.ddim_steps, shape=(self.H * 3,),
                               generator=self.gen)[0].cpu().numpy().reshape(self.H, 3)
        from pusht.sim import PUSHER_Z, TRAVEL_Z
        out = np.zeros((self.H, 3))
        out[:, :2] = from_goal_frame(goal, ee_g[None, :2] + x[:, :2] * ACT_SCALE)
        out[:, 2] = np.where(x[:, 2] > 0, TRAVEL_Z, PUSHER_Z)
        return out


def evaluate(ckpt: str, trials: int = 20, seed0: int = 1000, tracker_kind: str = "gt", tracker_args=None,
             video: Optional[str] = None, max_time: float = 60.0, verbose: bool = True,
             shadow: Optional[str] = None, takeover_stall: int = 6, camera: str = "top",
             pointcloud: bool = False, dagger_out: Optional[str] = None, json_out: Optional[str] = None,
             hz: float = 10.0, exec_steps: Optional[int] = None, ddim_steps: int = 10) -> Dict[str, Any]:
    """Closed loop in the twin. ``shadow='teacher'`` runs the Stage 2 shadow/takeover: the teacher plans alongside,
    and if the block's pose error has not improved for ``takeover_stall`` decisions it executes one push, then hands back.

    ``dagger_out``: with shadow mode, record every trial as an episode in the collector's format, with an ``expert``
    flag per row that is True only while the teacher drives; ``student.train`` then uses just the teacher-labelled
    chunks from the states the student got itself into (DAgger).  ``json_out``: write the results dict."""
    from pusht.collect import Recorder, block_points_T, make_tracker
    from pusht.sim import CONTROL_DT, PUSHER_Z, TRAVEL_Z, PushTSim, VideoRecorder, draw_point_cloud
    from pusht.teacher import Teacher, TeacherConfig

    sim = PushTSim()
    points_T = block_points_T()
    policy = StudentPolicy(ckpt, ddim_steps=ddim_steps)
    n_exec = exec_steps or max(1, policy.H // 2)           # steps executed per decision (default half the horizon)
    rec = None
    latest: Dict[str, Any] = {"pts": None}                 # the cloud the policy last saw (for the video panel)
    if dagger_out:
        os.makedirs(dagger_out, exist_ok=True)
    dagger_index: List[Dict[str, Any]] = []
    if video:
        panel = None
        if pointcloud:
            def panel(s):
                pts = latest["pts"] if latest["pts"] is not None else G.points_in_world(points_T, s.block_pose())
                return draw_point_cloud(pts, s.goal, s.pusher_pos())
        rec = VideoRecorder(video, camera=camera, side_panel=panel,
                            overlay=lambda s: f"student  t={s.sim_time:5.1f}s  pos err {s.metrics()['pos_err_m']*100:4.1f} cm  yaw err {s.metrics()['yaw_err_deg']:4.0f} deg")
        sim.step_callback = rec
    cfg = TeacherConfig(pusher_z=PUSHER_Z, reach_xy=((-0.32, 0.32), (-0.32, 0.32)))
    results = []
    for i in range(trials):
        seed = seed0 + i
        sim.reset(seed=seed)
        tracker = make_tracker(tracker_kind, sim.block_pose, tracker_args, seed)
        teacher = Teacher(sim, tracker.pose, sim.goal, cfg=cfg) if shadow else None
        drec = None
        if dagger_out and shadow:
            drec = Recorder(sim, tracker, points_T, every=max(1, int(round(1.0 / hz / CONTROL_DT))))
            drec.expert = False
            ticker = drec                                  # the recorder ticks the tracker every sim step
        else:
            ticker = (lambda s, tr=tracker: tr.tick())     # tick per sim step, as the collector does (latency in ticks)
        callbacks = [c for c in (rec, ticker) if c is not None]
        sim.step_callback = (lambda s, cbs=callbacks: [cb(s) for cb in cbs])
        t0 = sim.sim_time
        best_err, stall, takeovers, decisions = float("inf"), 0, 0, 0
        while sim.sim_time - t0 < max_time:
            pose = tracker.pose()
            d, dy = G.pose_error(pose, sim.goal)
            if d <= 0.012 and math.degrees(dy) <= 6.0:
                break
            err = d / 0.02 + dy / math.radians(10)
            if err < best_err - 0.02:
                best_err, stall = err, 0
            else:
                stall += 1
            if teacher is not None and stall >= takeover_stall:
                plan = teacher.plan(pose, sim.pusher_pos()[:2])
                if plan is not None:
                    if drec is not None:
                        drec.expert = True
                    teacher.execute(plan)
                    if drec is not None:
                        drec.expert = False
                    takeovers += 1
                stall = 0
                continue
            pts = G.points_in_world(points_T, pose)
            latest["pts"] = pts
            chunk = policy.act(pts, sim.pusher_pos(), np.array(sim.goal))
            for k in range(n_exec):
                target = chunk[k]
                cur = sim.pusher_pos()
                if abs(target[2] - cur[2]) > 0.02:                   # change height first, then translate
                    sim.move_ee([cur[0], cur[1], target[2]], dyn=0.3)
                sim.move_ee(target, dyn=0.08)
            decisions += 1
        sim.step(0.5)
        ok, reason = sim.success()
        m = sim.metrics()
        results.append({"seed": seed, "success": ok, "reason": reason, "decisions": decisions, "takeovers": takeovers,
                        "sim_time": round(sim.sim_time - t0, 1), **{k: round(v, 4) for k, v in m.items()}})
        if drec is not None:
            arrs = drec.arrays()
            fname = f"ep_{seed:05d}.npz"
            np.savez_compressed(os.path.join(dagger_out, fname), goal=np.array(sim.goal, dtype=np.float32),
                                success=np.array(ok), seed=np.array(seed), pushes=np.array(takeovers), points_T=points_T, **arrs)
            dagger_index.append({"file": fname, "seed": seed, "success": bool(ok), "reason": reason, "dagger": True,
                                 "pushes": takeovers, "ticks": int(len(arrs.get("t", []))),
                                 "expert_ticks": int(arrs["expert"].sum()) if "expert" in arrs else 0})
        sim.step_callback = rec
        if verbose:
            print(f"  seed {seed} {'OK  ' if ok else 'FAIL'} {reason:26s} decisions={decisions:3d} takeovers={takeovers} "
                  f"t={sim.sim_time - t0:5.1f}s pos {m['pos_err_m']*100:4.1f} cm yaw {m['yaw_err_deg']:4.1f} deg")
        if rec is not None:
            for _ in range(15):
                rec(sim)
    out = {"n": trials, "successes": sum(r["success"] for r in results), "tracker": tracker_kind, "shadow": shadow,
           "takeovers": sum(r["takeovers"] for r in results), "trials": results}
    if rec is not None:
        out["video"] = rec.close()
    if dagger_index:
        meta = {"episodes": len(dagger_index), "seed0": seed0, "hz": hz, "n_points": int(points_T.shape[0]),
                "tracker": tracker_kind, "dagger": True, "ckpt": ckpt, "successes": sum(e["success"] for e in dagger_index),
                "expert_ticks": sum(e["expert_ticks"] for e in dagger_index), "index": dagger_index}
        with open(os.path.join(dagger_out, "index.json"), "w") as f:
            json.dump(meta, f, indent=1)
        out["dagger"] = {k: meta[k] for k in ("episodes", "expert_ticks")}
    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)) or ".", exist_ok=True)
        with open(json_out, "w") as f:
            json.dump(out, f, indent=1)
    if verbose:
        print(f"{out['successes']}/{trials} succeeded" + (f", {out['takeovers']} teacher takeovers" if shadow else "")
              + (f", DAgger: {out['dagger']['expert_ticks']} expert ticks -> {dagger_out}" if dagger_index else ""))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--data", default=os.path.join(REPO_ROOT, "data", "pusht", "teacher_gt"))
    tr.add_argument("--out", default=os.path.join(REPO_ROOT, "data", "pusht", "student_gt"))
    tr.add_argument("--steps", type=int, default=12000)
    tr.add_argument("--batch", type=int, default=128)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--cpu", action="store_true")
    tr.add_argument("--arch", choices=["mlp", "unet"], default="mlp", help="denoiser: MLP (default) or DP3-style 1D U-Net")
    tr.add_argument("--ema", type=float, default=0.0, help="EMA decay for the saved weights (0 = off; 0.9995 typical)")
    tr.add_argument("--horizon", type=int, default=H, help="action chunk length in data steps (default 8 = 0.8 s)")
    ev = sub.add_parser("eval")
    ev.add_argument("--ckpt", default=os.path.join(REPO_ROOT, "data", "pusht", "student_gt", "student.pt"))
    ev.add_argument("--trials", type=int, default=20)
    ev.add_argument("--seed", type=int, default=1000)
    ev.add_argument("--tracker", choices=["gt", "noisy"], default="gt")
    ev.add_argument("--sigma-pos", type=float, default=0.003)
    ev.add_argument("--sigma-yaw", type=float, default=1.0)
    ev.add_argument("--latency", type=int, default=3)
    ev.add_argument("--dropout", type=float, default=0.05)
    ev.add_argument("--shadow", choices=["teacher"], default=None, help="Stage 2 shadow/takeover with the teacher")
    ev.add_argument("--video", default=None)
    ev.add_argument("--max-time", type=float, default=60.0, help="sim seconds per trial")
    ev.add_argument("--camera", choices=["top", "side"], default="top")
    ev.add_argument("--pointcloud", action="store_true", help="draw the policy's input point cloud beside the video")
    ev.add_argument("--dagger-out", default=None, help="with --shadow: record teacher-labelled takeovers as a dataset")
    ev.add_argument("--json", default=None, help="write the results to this JSON file")
    ev.add_argument("--exec", type=int, default=None, help="steps executed per decision (default horizon / 2)")
    ev.add_argument("--ddim", type=int, default=10, help="DDIM sampling steps")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        import torch
        train(a.data, a.out, a.steps, a.batch, a.lr, device=torch.device("cpu") if a.cpu else None, arch=a.arch, ema=a.ema,
              horizon=a.horizon)
    else:
        evaluate(a.ckpt, a.trials, a.seed, a.tracker, a, a.video, max_time=a.max_time, shadow=a.shadow,
                 camera=a.camera, pointcloud=a.pointcloud, dagger_out=a.dagger_out, json_out=a.json, exec_steps=a.exec,
                 ddim_steps=a.ddim)
    return 0


if __name__ == "__main__":
    sys.exit(main())
