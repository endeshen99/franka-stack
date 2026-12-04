"""Scripted expert for simulated corrections: ``robot_server.py --backend sim --takeover script``.

The policy drives. This watches the arm against the privileged scene (cube, mark, table plane) and, when it recognises
one of the policy's failure modes, takes the arm over exactly as the Quest grip does (GuardedRobot.takeover_begin),
performs ONE sub-task the way the 13 demonstrations of 2026-12-03 did it, and hands back (takeover_end). The policy
resumes from the state the expert left; a later failure in the same episode fires another correction. The recorder
labels the expert's frames ``control = expert`` (code 3); ``episodes_to_lerobot.py --frames human`` cuts human and
expert segments out as training episodes and drops segments whose correction failed (``expert`` events, ok=False).

Shaped on the demos (measured 2026-12-04 from data/episodes/ep_20261203_*, n = 13):
  approach   hand stays at home height while travelling, peak 0.14-0.18 m/s, starts dropping 4-8 cm (horizontal)
             from the grasp point; descent 0.06-0.11 m/s with a creep to ~0 over the last 2 cm (fine alignment)
  grasp      z = table + 0.021 (0.041 abs), tilt < 5 deg, yaw = home, fingers stop on the cube (width 0.033),
             ~0.1-0.3 s still, then lift 6-9 cm at 0.17 m/s
  carry      peak z 0.11-0.20 (median 0.145), 0.20 m/s, an arc: z 0.14 at 10 cm from the place point, 0.10 at 5 cm,
             0.08 at 3 cm, 0.05 at 1 cm; lowering 0.09-0.19 m/s with the same creep
  place      z = table + 0.028 (0.048 abs), open to 0.079, retreat 9 cm up at 0.18 m/s
Each takeover samples its own numbers from those ranges so no two corrections are identical.

Triggers (while an episode is recording, after a grace period following a hand-back):
  hover        over the cube (< 5 cm horizontal), > 6 cm above it, not descending for 3 s   -> descend, grasp, lift
  hover_mark   cube in hand over the mark, not descending for 3 s                           -> lower, release, retreat
  stall        no motion for 6 s anywhere (e.g. frozen at home)                             -> pick from here
  tilt         hand tilt > 25 deg or joint 6 within 8 deg of its 180 deg singularity        -> upright first, then the sub-task
  out_of_box   outside the demos' envelope                                                  -> back toward the task
  finish       the episode has run ``finish_after`` seconds, or ``max_takeovers`` were used -> complete the task
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import HOME_POSE, matrix_to_quat, rotvec_to_matrix  # noqa: E402

CUBE_BODY = "red_cube/red_cube"
MARK_BODY = "target_marker/target"
GRIPPER_OPEN_WIDTH = 0.079   # what the demos opened to
R_HOME = HOME_POSE[:3, :3].copy()


# --------------------------------------------------------------------------------------
# the demos' numbers
# --------------------------------------------------------------------------------------
@dataclass
class Profile:
    """One correction's parameters; ``sample`` draws them from the demonstrations' spread."""
    cruise_speed: float = 0.16       # m/s, horizontal travel at the current height
    approach_min_z: float = 0.15     # rise to at least this before travelling when far from the cube
    descend_radius: float = 0.06     # m horizontal to the grasp point where the descent begins
    descend_speed: float = 0.09
    creep_zone: float = 0.02         # the last 2 cm of a descent / lowering are taken at creep_speed
    creep_speed: float = 0.025
    grasp_above_table: float = 0.021
    grasp_xy_noise: float = 0.005    # the demos' grasp scatter (sd 6-7 mm)
    hold_close_s: float = 0.15
    lift_height: float = 0.07
    lift_speed: float = 0.17
    carry_peak_z: float = 0.145      # absolute
    carry_speed: float = 0.20
    carry_slope: float = 0.9         # m of height per m of remaining horizontal distance, in the arc down to the mark
    lower_speed: float = 0.13
    place_above_table: float = 0.028
    retreat_height: float = 0.09
    retreat_speed: float = 0.18
    accel: float = 0.6               # m/s^2 ramps (the demos' speed profile is a ramp, not a step)
    rot_speed: float = math.radians(40.0)

    @staticmethod
    def sample(rng: np.random.Generator) -> "Profile":
        n = lambda mu, sd, lo, hi: float(np.clip(rng.normal(mu, sd), lo, hi))  # noqa: E731
        return Profile(cruise_speed=n(0.16, 0.02, 0.12, 0.20), descend_radius=n(0.06, 0.015, 0.035, 0.09),
                       descend_speed=n(0.09, 0.02, 0.06, 0.12), grasp_above_table=n(0.021, 0.004, 0.015, 0.030),
                       hold_close_s=n(0.15, 0.08, 0.05, 0.40), lift_height=n(0.07, 0.012, 0.055, 0.095),
                       lift_speed=n(0.17, 0.02, 0.12, 0.20), carry_peak_z=n(0.145, 0.025, 0.11, 0.20),
                       carry_speed=n(0.20, 0.02, 0.16, 0.23), lower_speed=n(0.13, 0.03, 0.09, 0.19),
                       place_above_table=n(0.028, 0.004, 0.020, 0.036), retreat_height=n(0.09, 0.005, 0.08, 0.10))


@dataclass
class Trigger:
    hover_radius: float = 0.05
    hover_height: float = 0.06          # above the cube centre
    hover_window_s: float = 3.0
    hover_descent_m: float = 0.015      # a descent of less than this over the window = hovering
    stall_window_s: float = 6.0
    stall_motion_m: float = 0.01
    tilt_max: float = math.radians(25.0)
    j6_singularity_margin: float = math.radians(8.0)
    box_x: Tuple[float, float] = (0.22, 0.60)
    box_y: Tuple[float, float] = (-0.32, 0.34)
    box_z_max: float = 0.56
    grace_s: float = 3.0                # after a hand-back (and after record_start)
    finish_after: float = 75.0          # episode seconds, then the expert completes the task
    max_takeovers: int = 6


@dataclass
class Obs:
    t: float
    T: np.ndarray                       # ee pose 4x4
    q: np.ndarray
    width: float
    cube: np.ndarray                    # centre, world
    cube_R: np.ndarray
    mark: np.ndarray
    table_cube: float                   # table top z under the cube / the mark
    table_mark: float

    @property
    def p(self) -> np.ndarray:
        return self.T[:3, 3]

    @property
    def tilt(self) -> float:
        return float(math.acos(max(-1.0, min(1.0, -self.T[2, 2]))))


def _hdist(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def _rot_between(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Rotation vector taking Ra to Rb (world frame)."""
    R = Rb @ Ra.T
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(a))
    return v * a


def cube_yaw_for_grasp(cube_R: np.ndarray) -> float:
    """Yaw (rad, in (-45, 45] deg) by which the cube's faces are turned from the base axes: the fingers close along
    the gripper's y, so the hand turns by this much from home to meet the faces square."""
    yaw = math.atan2(cube_R[1, 0], cube_R[0, 0])
    yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
    return float(yaw)


# --------------------------------------------------------------------------------------
# motion: a commanded point that ramps toward goals, as the demos' hand did
# --------------------------------------------------------------------------------------
class Mover:
    def __init__(self, T0: np.ndarray, prof: Profile) -> None:
        self.p = T0[:3, 3].astype(float).copy()
        self.R = T0[:3, :3].astype(float).copy()
        self.v = 0.0
        self.prof = prof

    def step(self, goal_p: np.ndarray, goal_R: np.ndarray, speed: float, dt: float, creep: bool = False) -> None:
        d = np.asarray(goal_p, dtype=float) - self.p
        dist = float(np.linalg.norm(d))
        v_max = float(speed)
        if creep and dist < self.prof.creep_zone:
            v_max = min(v_max, max(self.prof.creep_speed, speed * dist / self.prof.creep_zone))
        v_stop = math.sqrt(2.0 * self.prof.accel * dist) + 0.01   # decelerate into the goal
        self.v = min(self.v + self.prof.accel * dt, v_max, v_stop)
        if dist > 1e-6:
            self.p = self.p + d / dist * min(self.v * dt, dist)
        rv = _rot_between(self.R, goal_R)
        a = float(np.linalg.norm(rv))
        if a > 1e-9:
            self.R = rotvec_to_matrix(rv / a * min(a, self.prof.rot_speed * dt)) @ self.R

    @property
    def T(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R, self.p
        return T


# --------------------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------------------
class Stage:
    name = "stage"
    timeout_s = 15.0

    def enter(self, ex: "Expert", obs: Obs) -> None:
        self.t0 = obs.t

    def tick(self, ex: "Expert", obs: Obs, dt: float) -> bool:
        """Advance; True when done."""
        raise NotImplementedError

    def timed_out(self, obs: Obs) -> bool:
        return obs.t - self.t0 > self.timeout_s


class MoveTo(Stage):
    """Drive the commanded point to ``goal(obs)`` at ``speed``; done when the ARM is within ``tol`` of it."""

    def __init__(self, name: str, goal: Callable[["Expert", Obs], Tuple[np.ndarray, np.ndarray]], speed: Callable[[Profile], float],
                 tol: float = 0.008, creep: bool = False, done: Optional[Callable[["Expert", Obs], bool]] = None, timeout_s: float = 15.0) -> None:
        self.name, self.goal, self.speed, self.tol, self.creep, self.done_fn, self.timeout_s = name, goal, speed, tol, creep, done, timeout_s

    def tick(self, ex: "Expert", obs: Obs, dt: float) -> bool:
        gp, gR = self.goal(ex, obs)
        ex.mover.step(gp, gR, self.speed(ex.prof), dt, creep=self.creep)
        if self.done_fn is not None:
            return self.done_fn(ex, obs)
        return float(np.linalg.norm(obs.p - gp)) < self.tol and float(np.linalg.norm(ex.mover.p - gp)) < 1e-4 \
            and float(np.linalg.norm(_rot_between(obs.T[:3, :3], gR))) < math.radians(4.0)


class Grip(Stage):
    """Close on the cube (grasp with force: the fingers stop on it) or open to the demos' width."""
    timeout_s = 6.0

    def __init__(self, close: bool) -> None:
        self.close = close
        self.name = "close" if close else "open"

    def enter(self, ex: "Expert", obs: Obs) -> None:
        super().enter(ex, obs)
        ex.gripper(0.0 if self.close else GRIPPER_OPEN_WIDTH, grasp=self.close)
        self.t_done: Optional[float] = None

    def tick(self, ex: "Expert", obs: Obs, dt: float) -> bool:
        ex.mover.step(ex.mover.p, ex.mover.R, 0.0, dt)       # hold still
        settled = (obs.width < 0.06) if self.close else (obs.width > 0.07)
        if settled and ex.gripper_done():
            if self.t_done is None:
                self.t_done = obs.t
            return obs.t - self.t_done >= (ex.prof.hold_close_s if self.close else 0.05)
        return False


class Verify(Stage):
    """A privileged check after a sub-task; on failure the recovery stages are spliced in (once)."""
    timeout_s = 1.0

    def __init__(self, name: str, ok: Callable[["Expert", Obs], bool], recover: Callable[["Expert", Obs], List[Stage]], retries: int = 1) -> None:
        self.name, self.ok, self.recover, self.retries = name, ok, recover, retries

    def tick(self, ex: "Expert", obs: Obs, dt: float) -> bool:
        ex.mover.step(ex.mover.p, ex.mover.R, 0.0, dt)
        if obs.t - self.t0 < 0.3:            # let the physics settle after the move
            return False
        if self.ok(ex, obs):
            return True
        if self.retries > 0:
            ex.note(f"{self.name}: failed, retrying")
            ex.splice(self.recover(ex, obs) + [Verify(self.name, self.ok, self.recover, self.retries - 1)])
            return True
        ex.fail(f"{self.name} failed")
        return True


# --------------------------------------------------------------------------------------
# the expert: plans a correction from the situation and ticks it
# --------------------------------------------------------------------------------------
class Expert:
    """Pure logic: ``plan`` picks the stages for the situation, ``tick`` advances them. Side effects go through the
    callables the owner provides (servo a pose, command the gripper, log)."""

    def __init__(self, servo: Callable[[np.ndarray], None], gripper: Callable[[float, bool], None], gripper_done: Callable[[], bool],
                 log: Callable[[str], None] = print, rng: Optional[np.random.Generator] = None) -> None:
        self._servo, self._gripper, self._gripper_done, self._log = servo, gripper, gripper_done, log
        self.rng = rng or np.random.default_rng()
        self.prof = Profile()
        self.mover: Optional[Mover] = None
        self.stages: List[Stage] = []
        self.stage: Optional[Stage] = None
        self.failed: Optional[str] = None
        self.done = False
        self.notes: List[str] = []
        self.grasp_xy_offset = np.zeros(2)
        self.grasp_yaw = 0.0
        self._t_last: Optional[float] = None

    # ----- owner-facing -----
    def gripper(self, width: float, grasp: bool) -> None:
        self._gripper(width, grasp)

    def gripper_done(self) -> bool:
        return self._gripper_done()

    def note(self, s: str) -> None:
        self.notes.append(s)
        self._log(f"[expert] {s}")

    def fail(self, why: str) -> None:
        self.failed = why
        self.note(why)
        self.stages = []

    def splice(self, stages: List[Stage]) -> None:
        self.stages = list(stages) + self.stages

    # ----- situation -----
    @staticmethod
    def grasped(obs: Obs) -> bool:
        return obs.width < 0.05 and obs.cube[2] - obs.table_cube > 0.03 and float(np.linalg.norm(obs.cube - obs.p)) < 0.035

    @staticmethod
    def between_fingers(obs: Obs, prof: Profile) -> bool:
        return (obs.width > 0.06 and _hdist(obs.p, obs.cube) < 0.012
                and abs(obs.p[2] - (obs.table_cube + prof.grasp_above_table)) < 0.02 and obs.tilt < math.radians(10.0))

    # ----- goals -----
    def R_grasp(self) -> np.ndarray:
        return rotvec_to_matrix([0.0, 0.0, self.grasp_yaw]) @ R_HOME

    def p_grasp(self, obs: Obs) -> np.ndarray:
        return np.array([obs.cube[0] + self.grasp_xy_offset[0], obs.cube[1] + self.grasp_xy_offset[1],
                         obs.table_cube + self.prof.grasp_above_table])

    def p_place(self, obs: Obs) -> np.ndarray:
        return np.array([obs.mark[0], obs.mark[1], obs.table_mark + self.prof.place_above_table])

    def plan(self, obs: Obs, trigger: str, finish: bool) -> List[Stage]:
        self.prof = Profile.sample(self.rng)
        self.grasp_xy_offset = self.rng.normal(0.0, self.prof.grasp_xy_noise, size=2)
        self.grasp_yaw = cube_yaw_for_grasp(obs.cube_R)
        self.mover = Mover(obs.T, self.prof)
        self.failed, self.done, self.notes = None, False, []
        P = self.prof
        st: List[Stage] = []
        upright = lambda ex, o: (ex.mover.p.copy(), ex.R_grasp())  # noqa: E731
        if obs.tilt > math.radians(10.0) or abs(cube_yaw_for_grasp(obs.T[:3, :3]) - self.grasp_yaw) > math.radians(10.0):
            st.append(MoveTo("upright", upright, lambda p: 0.0, done=lambda ex, o: float(np.linalg.norm(_rot_between(o.T[:3, :3], ex.R_grasp()))) < math.radians(4.0), timeout_s=8.0))
        carrying = self.grasped(obs)
        if not carrying and not cube_reachable(obs, getattr(self, "trigger_box", None) or Trigger()):
            self.fail(f"cube unreachable at ({obs.cube[0]:.2f}, {obs.cube[1]:.2f})")
            return []
        if not carrying and obs.width < 0.06:
            st.append(Grip(close=False))                 # the policy left the fingers closed: open before going in
        if not carrying:
            if not self.between_fingers(obs, P):
                far = _hdist(obs.p, obs.cube) > P.descend_radius
                if far and obs.p[2] < P.approach_min_z:
                    st.append(MoveTo("rise", lambda ex, o: (np.array([ex.mover.p[0], ex.mover.p[1], P.approach_min_z]), ex.R_grasp()), lambda p: p.lift_speed, tol=0.015))
                if far:
                    st.append(MoveTo("approach", lambda ex, o: (np.array([ex.p_grasp(o)[0], ex.p_grasp(o)[1], ex.mover.p[2]]), ex.R_grasp()), lambda p: p.cruise_speed,
                                     done=lambda ex, o: _hdist(ex.mover.p, ex.p_grasp(o)) < ex.prof.descend_radius))
                st.append(MoveTo("descend", lambda ex, o: (ex.p_grasp(o), ex.R_grasp()), lambda p: p.descend_speed, tol=0.006, creep=True))
            st.append(Grip(close=True))
            st.append(MoveTo("lift", lambda ex, o: (np.array([ex.mover.p[0], ex.mover.p[1], o.table_cube + ex.prof.grasp_above_table + ex.prof.lift_height]), ex.R_grasp()),
                             lambda p: p.lift_speed, tol=0.012))
            st.append(Verify("lifted", lambda ex, o: ex.grasped(o),
                             lambda ex, o: [Grip(close=False),
                                            MoveTo("descend", lambda ex2, o2: (ex2.p_grasp(o2), ex2.R_grasp()), lambda p: p.descend_speed, tol=0.006, creep=True),
                                            Grip(close=True),
                                            MoveTo("lift", lambda ex2, o2: (np.array([ex2.mover.p[0], ex2.mover.p[1], o2.table_cube + ex2.prof.grasp_above_table + ex2.prof.lift_height]), ex2.R_grasp()),
                                                   lambda p: p.lift_speed, tol=0.012)]))
            if not finish:
                return st
        # carry to the mark along the demos' arc, lower, release, retreat
        def carry_goal(ex: "Expert", o: Obs) -> Tuple[np.ndarray, np.ndarray]:
            pp = ex.p_place(o)
            d = _hdist(ex.mover.p, pp)
            z = min(ex.prof.carry_peak_z, pp[2] + 0.02 + ex.prof.carry_slope * d)
            return np.array([pp[0], pp[1], max(z, pp[2] + 0.02)]), R_HOME
        st.append(MoveTo("carry", carry_goal, lambda p: p.carry_speed, done=lambda ex, o: _hdist(o.p, ex.p_place(o)) < 0.012 and abs(o.p[2] - carry_goal(ex, o)[0][2]) < 0.02))
        st.append(MoveTo("lower", lambda ex, o: (ex.p_place(o), R_HOME), lambda p: p.lower_speed, tol=0.006, creep=True))
        st.append(Grip(close=False))
        st.append(MoveTo("retreat", lambda ex, o: (np.array([ex.mover.p[0], ex.mover.p[1], ex.p_place(o)[2] + ex.prof.retreat_height]), R_HOME), lambda p: p.retreat_speed, tol=0.012))
        st.append(Verify("placed", lambda ex, o: _hdist(o.cube, o.mark) < 0.02 and o.width > 0.06, lambda ex, o: [], retries=0))
        return st

    def start(self, obs: Obs, trigger: str, finish: bool) -> None:
        self.stages = self.plan(obs, trigger, finish)
        self.stage = None
        self._t_last = obs.t
        self.note(f"correction for '{trigger}'" + (" (finish)" if finish else "") + ": " + " > ".join(s.name for s in self.stages))

    def tick(self, obs: Obs) -> bool:
        """Advance one tick; True when the correction is over (``failed`` says how, None = ok)."""
        dt = 0.0 if self._t_last is None else max(0.0, min(0.1, obs.t - self._t_last))
        self._t_last = obs.t
        if self.stage is None:
            if not self.stages:
                self.done = True
                return True
            self.stage = self.stages.pop(0)
            self.stage.enter(self, obs)
        st = self.stage
        finished = st.tick(self, obs, dt)
        self._servo(self.mover.T)
        if not finished and st.timed_out(obs):
            self.fail(f"{st.name} timed out after {st.timeout_s:.0f} s")
            finished = True
        if finished:
            self.stage = None
            if not self.stages:
                self.done = True
                return True
        return False


# --------------------------------------------------------------------------------------
# trigger detection on the policy's behaviour
# --------------------------------------------------------------------------------------
REACH_MARGIN = 0.04       # m inside the trigger box: a cube pushed closer to an edge than this cannot be grasped top-down


def cube_reachable(obs: Obs, box: "Trigger") -> bool:
    x, y = float(obs.cube[0]), float(obs.cube[1])
    return (box.box_x[0] + REACH_MARGIN <= x <= box.box_x[1] - REACH_MARGIN
            and box.box_y[0] + REACH_MARGIN <= y <= box.box_y[1] - REACH_MARGIN)


class Detector:
    def __init__(self, cfg: Trigger) -> None:
        self.cfg = cfg
        self.unreachable_said = False
        self.hist: Deque[Tuple[float, np.ndarray]] = deque()
        self.t_ep0: Optional[float] = None
        self.grace_until = -1.0
        self.takeovers = 0

    def reset(self, t: float) -> None:
        self.hist.clear()
        self.unreachable_said = False
        self.t_ep0 = t
        self.grace_until = t + self.cfg.grace_s
        self.takeovers = 0

    def _window(self, obs: Obs, seconds: float) -> Optional[np.ndarray]:
        pts = [p for (t, p) in self.hist if obs.t - t <= seconds]
        if not pts or obs.t - self.hist[0][0] < seconds:
            return None
        return np.asarray(pts)

    def update(self, obs: Obs) -> Optional[str]:
        c = self.cfg
        self.hist.append((obs.t, obs.p.copy()))
        while self.hist and obs.t - self.hist[0][0] > max(c.stall_window_s, c.hover_window_s) + 0.5:
            self.hist.popleft()
        if self.t_ep0 is None or obs.t < self.grace_until:
            return None
        if not cube_reachable(obs, c):                  # the policy knocked the cube out of reach: nothing to correct
            if not self.unreachable_said:
                self.unreachable_said = True
                return "unreachable"
            return None
        if self.takeovers >= c.max_takeovers or obs.t - self.t_ep0 > c.finish_after:
            return "finish"
        if obs.tilt > c.tilt_max or abs(abs(obs.q[5]) - math.pi) < c.j6_singularity_margin:
            return "tilt"
        p = obs.p
        if not (c.box_x[0] <= p[0] <= c.box_x[1] and c.box_y[0] <= p[1] <= c.box_y[1] and p[2] <= c.box_z_max):
            return "out_of_box"
        w = self._window(obs, c.hover_window_s)
        if w is not None:
            descent = float(w[0, 2] - w[-1, 2])
            carrying = Expert.grasped(obs)
            if (not carrying and _hdist(p, obs.cube) < c.hover_radius and p[2] - obs.cube[2] > c.hover_height
                    and descent < c.hover_descent_m and obs.width > 0.06):
                return "hover"
            if carrying and _hdist(p, obs.mark) < c.hover_radius + 0.01 and p[2] - obs.table_mark > c.hover_height and descent < c.hover_descent_m:
                return "hover_mark"
        w = self._window(obs, c.stall_window_s)
        if w is not None and float(np.max(np.linalg.norm(w - w[0], axis=1))) < c.stall_motion_m:
            return "stall"
        return None


# --------------------------------------------------------------------------------------
# the server-side takeover (duck-types robot_server.Takeover)
# --------------------------------------------------------------------------------------
class ScriptedTakeover:
    """``--takeover script``: the expert above, ticked by its own thread on the GuardedRobot's sim backend."""

    def __init__(self, guarded, hz: float = 30.0, trigger: Optional[Trigger] = None, seed: Optional[int] = None,
                 cube_body: str = CUBE_BODY, mark_body: str = MARK_BODY, log: Callable[[str], None] = print) -> None:
        if not guarded.sim:
            raise ValueError("the scripted expert needs the sim backend (it reads the cube and mark from the simulator)")
        self.guarded, self.hz, self.cfg, self.log = guarded, float(hz), trigger or Trigger(), log
        self.cube_body, self.mark_body = cube_body, mark_body
        self.rng = np.random.default_rng(seed)
        self.expert = Expert(self._servo, self._gripper, self._gripper_done, log=log, rng=self.rng)
        self.detector = Detector(self.cfg)
        self.expert.trigger_box = self.cfg
        self._active = False
        self._recording_seen = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="scripted-takeover", daemon=True)
        self.corrections: List[Dict[str, Any]] = []
        self._current: Optional[Dict[str, Any]] = None
        self._grip_future = None
        guarded.takeover = self

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> None:
        self._thread.start()

    def run_checks(self, timeout: float = 30.0, attempts: int = 3) -> bool:
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._active:
            self._end(ok=False, why="server stopping")

    # ----- robot access (under the GuardedRobot's lock) -----
    def _observe(self) -> Obs:
        g = self.guarded
        with g._lock:
            st = g._state_raw()
            r = g.robot
            m, d = r.model, r.data
            cid, mid = m.body(self.cube_body).id, m.body(self.mark_body).id
            cube = d.xpos[cid].copy()
            q4 = d.xquat[cid]
            mark = d.xpos[mid].copy()
            t = float(r.sim_time)
        w, x, y, z = (float(v) for v in q4)
        cube_R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                           [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                           [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        plane = g.plane
        tz = (lambda x_, y_: float(plane.top_z(x_, y_))) if plane is not None else (lambda x_, y_: 0.0)
        return Obs(t=t, T=np.asarray(st["ee_pose"], dtype=float), q=np.asarray(st["q"], dtype=float), width=float(st["gripper_width"]),
                   cube=cube, cube_R=cube_R, mark=mark, table_cube=tz(cube[0], cube[1]), table_mark=tz(mark[0], mark[1]))

    def _servo(self, T: np.ndarray) -> None:
        g = self.guarded
        with g._lock:
            g.robot.servo(T)
            if g.recorder is not None:
                g.recorder.set_command(ee_pose=T)

    def _gripper(self, width: float, grasp: bool) -> None:
        g = self.guarded
        with g._lock:
            if grasp:
                self._grip_future = g.robot.gripper_grasp(width, force=g.gripper_force, speed=g.gripper_speed)
            else:
                self._grip_future = g.robot.gripper_move(width, speed=g.gripper_speed)
            g._grip_cmd = float(width)
            if g.recorder is not None:
                g.recorder.set_command(gripper=float(width), grasp=bool(grasp))

    def _gripper_done(self) -> bool:
        fut = self._grip_future
        if fut is None:
            return True
        done = getattr(fut, "done", None)
        return bool(done()) if callable(done) else True

    # ----- takeover bookkeeping -----
    def _begin(self, obs: Obs, trigger: str) -> None:
        finish = trigger == "finish"
        self.guarded.takeover_begin(who="expert")
        self._active = True
        self.detector.takeovers += 1
        self._current = {"trigger": trigger, "finish": finish, "t0": obs.t, "n": self.detector.takeovers}
        if self.guarded.recorder is not None:
            self.guarded.recorder.event("expert", phase="begin", trigger=trigger, finish=finish, n=self.detector.takeovers, t_sim=obs.t)
        self.expert.start(obs, trigger, finish)

    def _end(self, ok: bool, why: Optional[str] = None) -> None:
        cur = self._current or {}
        cur.update(ok=ok, why=why, notes=list(self.expert.notes))
        self.corrections.append(cur)
        if self.guarded.recorder is not None:
            self.guarded.recorder.event("expert", phase="end", ok=ok, why=why, trigger=cur.get("trigger"), n=cur.get("n"))
        self._active = False
        self._current = None
        self.guarded.takeover_end()
        self.detector.grace_until = self._observe().t + self.cfg.grace_s
        self.log(f"[expert] correction {cur.get('n')} ({cur.get('trigger')}) {'ok' if ok else 'FAILED: ' + str(why)}")

    def _run(self) -> None:
        g = self.guarded
        period = 1.0 / self.hz
        while not self._stop.is_set():
            t_wall = time.perf_counter()
            try:
                recording = g.recorder is not None and g.recorder.recording
                if recording != self._recording_seen:
                    self._recording_seen = recording
                    if recording:
                        self.detector.reset(self._observe().t)
                    elif self._active:
                        self._end(ok=False, why="episode ended")
                if recording:
                    obs = self._observe()
                    if not self._active:
                        trig = self.detector.update(obs)
                        if trig is not None:
                            self._begin(obs, trig)
                    else:
                        if self.expert.tick(obs):
                            self._end(ok=self.expert.failed is None, why=self.expert.failed)
            except Exception as exc:  # noqa: BLE001
                self.log(f"[expert] error: {exc!r}")
                if self._active:
                    try:
                        self._end(ok=False, why=f"error: {exc!r}")
                    except Exception:  # noqa: BLE001
                        self._active = False
            if g.realtime:
                time.sleep(max(0.0, period - (time.perf_counter() - t_wall)))
            elif not self._active:
                time.sleep(0.001)            # non-realtime sim: the arm only moves when someone steps it
