"""Stage 1 teacher: a scripted Push-T controller that reads the block's pose and shape, nothing else.

Quasi-static planar pushing, greedy over short strokes:

1. From the current and goal poses compute the desired centroid translation ``d`` and yaw change ``dtheta``.
2. Candidate pushes are the outline samples of the block's footprint (pusht.geometry.outline, from the 3D
   model) with their inward normals ``n``.  Pushing through outline point ``p`` along ``n`` moves the block
   along ``n`` and rotates it with the sign of the torque ``cross(p - centroid, n)``.
3. Score each candidate by how well ``n`` aligns with ``d`` and how well the torque sign matches ``dtheta``
   (weights depend on which error dominates), penalise pushes whose stand-off point is inside the footprint
   or unreachable, and execute the best one as: lift, move to the stand-off behind ``p``, descend to the
   pushing height, push a stroke of at most ``max_stroke`` along ``n``, lift.
4. Re-measure the pose and repeat until both errors are inside the tolerances or the budget runs out.

It works through a small "motion" interface (get_ee_pose / move_ee) so the same code runs on the privileged
SkillAPI, on a tracked twin (pose from a tracker instead of the simulator) and later on the real arm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pusht import geometry as G

TOP_DOWN = (1.0, 0.0, 0.0, 0.0)     # quat xyzw: fingers down, EE x along base x
TRAVEL_Z = 0.09                     # clearance height between pushes


@dataclass
class PushPlan:
    contact: np.ndarray             # base-frame xy of the outline point touched
    normal: np.ndarray              # base-frame inward unit normal (push direction)
    standoff: np.ndarray            # where the pusher centre starts (behind the contact)
    end: np.ndarray                 # where the pusher centre stops
    score: float
    translation_weight: float


@dataclass
class TeacherConfig:
    pos_tol: float = 0.015          # stop when inside (a little tighter than the task's 2 cm / 10 deg)
    yaw_tol_deg: float = 7.0
    max_stroke: float = 0.035       # m per push
    min_stroke: float = 0.006
    standoff: float = 0.02          # pusher centre starts this far outside the contact point (plus the radius)
    max_pushes: int = 40
    push_dyn: float = 0.05          # move_ee dyn while in contact (0.05 x limits = 0.15 m/s)
    travel_dyn: float = 0.3
    pusher_z: float = G.PUSHER_Z
    rot_gain: float = 0.6           # strokes for pure rotation: stroke = rot_gain * |dtheta| * lever
    reach_xy: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.15, 0.62), (-0.35, 0.45))   # pusher xy limits (base)


@dataclass
class TeacherLog:
    pushes: List[Dict[str, Any]] = field(default_factory=list)
    final_pos_err: float = float("nan")
    final_yaw_err_deg: float = float("nan")
    converged: bool = False


class Teacher:
    """``motion`` needs: get_ee_pose() -> (pos, quat), move_ee(pos, quat=None, dyn=...). ``pose_fn()`` -> (x, y, yaw)."""

    def __init__(self, motion, pose_fn: Callable[[], Tuple[float, float, float]], goal: Tuple[float, float, float],
                 cfg: Optional[TeacherConfig] = None, on_push: Optional[Callable[[PushPlan, Dict[str, Any]], None]] = None) -> None:
        self.m, self.pose_fn, self.goal = motion, pose_fn, goal
        self.cfg = cfg or TeacherConfig()
        self.on_push = on_push
        self.P_T, self.N_T = G.outline(step=0.006)
        self.log = TeacherLog()

    # ----- planning (pure geometry; also used by the shadow/takeover logic) -----------------
    def plan(self, pose: Tuple[float, float, float], ee_xy: Optional[np.ndarray] = None) -> Optional[PushPlan]:
        cfg = self.cfg
        d_pos, d_yaw = self.desired(pose)
        dist, dth = float(np.linalg.norm(d_pos)), float(d_yaw)
        if dist <= cfg.pos_tol and abs(math.degrees(dth)) <= cfg.yaw_tol_deg:
            return None
        T = G.pose_matrix(*pose)
        P = G.transform_xy(T, self.P_T)                 # outline in base frame
        N = G.rotate_xy(T, self.N_T)
        c = np.array(pose[:2])
        # weights: translation error in units of tol vs rotation error in units of tol
        wt = dist / cfg.pos_tol
        wr = abs(dth) / math.radians(cfg.yaw_tol_deg)
        a_t = wt / (wt + wr + 1e-9)
        a_r = 1.0 - a_t
        d_hat = d_pos / (dist + 1e-9)
        lever = P - c
        torque = lever[:, 0] * N[:, 1] - lever[:, 1] * N[:, 0]        # z-torque of a unit push along n at p
        tmax = float(np.abs(torque).max()) + 1e-9
        s_trans = N @ d_hat                                           # 1 = pushes exactly toward the goal
        s_rot = np.sign(dth) * torque / tmax                          # 1 = full lever in the right sense
        # a pure-translation push should have little torque; a pure-rotation push little translation error
        score = a_t * (s_trans - 0.5 * np.abs(torque) / tmax * (1 - a_r)) + a_r * (s_rot - 0.3 * np.maximum(0.0, -s_trans))
        back = P - N * (cfg.standoff + G.PUSHER_RADIUS)              # stand-off points
        ok = ~G.inside(*G.transform_xy(np.linalg.inv(T), back).T, shrink=-G.PUSHER_RADIUS)   # stand-off outside the footprint (+radius)
        (x0, x1), (y0, y1) = cfg.reach_xy
        ok &= (back[:, 0] > x0) & (back[:, 0] < x1) & (back[:, 1] > y0) & (back[:, 1] < y1)
        if ee_xy is not None:                                        # mild preference for nearby contacts
            score = score - 0.15 * np.linalg.norm(back - ee_xy, axis=1) / 0.3
        score = np.where(ok, score, -np.inf)
        i = int(np.argmax(score))
        if not np.isfinite(score[i]):
            return None
        # stroke length: enough to remove the error this push can address, capped
        stroke_t = dist * max(0.0, s_trans[i])
        stroke_r = cfg.rot_gain * abs(dth) * float(np.linalg.norm(lever[i])) * (abs(torque[i]) / tmax)
        stroke = min(cfg.max_stroke, max(cfg.min_stroke, a_t * stroke_t + a_r * stroke_r + 0.004))
        # the pusher centre ends 'stroke' past the contact point minus its own radius (its edge pushes)
        end = P[i] + N[i] * stroke - N[i] * G.PUSHER_RADIUS
        return PushPlan(P[i].copy(), N[i].copy(), back[i].copy(), end, float(score[i]), a_t)

    def desired(self, pose: Tuple[float, float, float]) -> Tuple[np.ndarray, float]:
        g = self.goal
        return np.array([g[0] - pose[0], g[1] - pose[1]]), G.wrap(g[2] - pose[2])

    # ----- execution ---------------------------------------------------------------------
    def _ee_xy(self) -> np.ndarray:
        return np.asarray(self.m.get_ee_pose()[0], dtype=float)[:2]

    def execute(self, plan: PushPlan) -> None:
        cfg = self.cfg
        ee = np.asarray(self.m.get_ee_pose()[0], dtype=float)
        if ee[2] < TRAVEL_Z - 0.01:
            self.m.move_ee([ee[0], ee[1], TRAVEL_Z], TOP_DOWN, dyn=cfg.travel_dyn)
        self.m.move_ee([plan.standoff[0], plan.standoff[1], TRAVEL_Z], TOP_DOWN, dyn=cfg.travel_dyn)
        self.m.move_ee([plan.standoff[0], plan.standoff[1], cfg.pusher_z], TOP_DOWN, dyn=cfg.travel_dyn)
        self.m.move_ee([plan.end[0], plan.end[1], cfg.pusher_z], TOP_DOWN, dyn=cfg.push_dyn)
        self.m.move_ee([plan.end[0], plan.end[1], TRAVEL_Z], TOP_DOWN, dyn=cfg.travel_dyn)

    def run(self, max_pushes: Optional[int] = None, time_left: Optional[Callable[[], float]] = None) -> TeacherLog:
        n = max_pushes if max_pushes is not None else self.cfg.max_pushes
        for k in range(n):
            if time_left is not None and time_left() < 6.0:
                break
            pose = self.pose_fn()
            plan = self.plan(pose, self._ee_xy())
            if plan is None:
                self.log.converged = True
                break
            before = pose
            self.execute(plan)
            after = self.pose_fn()
            rec = {"k": k, "before": [round(v, 4) for v in before], "after": [round(v, 4) for v in after],
                   "contact": plan.contact.round(4).tolist(), "normal": plan.normal.round(3).tolist(),
                   "stroke_m": round(float(np.linalg.norm(plan.end - plan.standoff)), 4), "score": round(plan.score, 3),
                   "a_t": round(plan.translation_weight, 2)}
            self.log.pushes.append(rec)
            if self.on_push is not None:
                self.on_push(plan, rec)
        pose = self.pose_fn()
        d, dy = G.pose_error(pose, self.goal)
        self.log.final_pos_err, self.log.final_yaw_err_deg = d, math.degrees(dy)
        if d <= self.cfg.pos_tol and math.degrees(dy) <= self.cfg.yaw_tol_deg:
            self.log.converged = True
        # park above the block, out of the way of a final check
        ee = np.asarray(self.m.get_ee_pose()[0], dtype=float)
        if ee[2] < TRAVEL_Z - 0.01:
            self.m.move_ee([ee[0], ee[1], TRAVEL_Z], TOP_DOWN, dyn=self.cfg.travel_dyn)
        return self.log
