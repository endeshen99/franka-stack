"""Motion primitives over the robot server's ops: the same signatures against a sim server and the arm.

``move_to`` (free space, via a clearance height when the straight line would be low), ``move_straight`` (Cartesian
line at a speed), ``move_until_contact`` (slow line that stops on external force or a tracking stall), ``grasp``
and ``release``.  Streaming goes through ``servo_pose`` at the server's rate; the server clamps and paces.  In a
non-realtime sim server time advances only inside commands, so every wait here is a command (a re-sent target or a
``settle``), never a sleep."""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .state import Call, RobotState, robot_state

GRIPPER_OPEN_WIDTH = 0.079        # what the demonstrations opened to


def _rotvec_between(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    R = Rb @ Ra.T
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(a))
    return v * a


def _rotvec_to_matrix(v: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _quat_xyzw(R: np.ndarray) -> List[float]:
    from robot import matrix_to_quat
    return [float(v) for v in matrix_to_quat(R)]


class Primitives:
    def __init__(self, call: Call, log: Optional[Callable[[str], None]] = None, clearance_z: float = 0.15) -> None:
        self.call = call
        self.log = log or (lambda s: None)
        info = call("info")
        self.sim, self.realtime, self.hz = bool(info["sim"]), bool(info["realtime"]), float(info["hz"])
        self.max_step_m = float(info.get("max_step_m", 0.05))
        self.gripper_max = float(info.get("gripper_max_width", 0.08))
        self.box = info.get("box", {})
        self.clearance_z = clearance_z
        self.commands = 0
        self._cmd: Optional[np.ndarray] = None       # last commanded pose (continuity between primitives)

    # ----- time and state --------------------------------------------------------------------------------------
    def state(self) -> RobotState:
        return robot_state(self.call)

    def tick(self, seconds: float) -> None:
        """Let time pass with the arm holding: sim advances physics, the arm waits."""
        if self.sim and not self.realtime:
            self.call("settle", seconds=float(seconds))
        else:
            time.sleep(float(seconds))

    def now(self) -> float:
        if self.sim and not self.realtime:
            return float(self.call("state")["time"])
        return time.time()

    def _ref(self) -> np.ndarray:
        if self._cmd is not None:
            return self._cmd
        s = self.call("state")
        T = self.state().T.copy()
        if s.get("cmd_pos") is not None:
            from robot import quat_to_matrix
            T[:3, :3] = quat_to_matrix(np.asarray(s["cmd_quat"], dtype=float))
            T[:3, 3] = np.asarray(s["cmd_pos"], dtype=float)
        return T

    def _send(self, T: np.ndarray) -> Dict[str, Any]:
        r = self.call("servo_pose", pos=[float(v) for v in T[:3, 3]], quat_xyzw=_quat_xyzw(T[:3, :3]))
        self.commands += 1
        if r.get("takeover"):
            raise RuntimeError("the human holds the arm (takeover): primitive aborted")
        self._cmd = T.copy()
        return r

    def forget(self) -> None:
        """After a home or a stop the server's command reference is gone: start the next move from the measured pose."""
        self._cmd = None

    # ----- motion ------------------------------------------------------------------------------------------------
    @staticmethod
    def _profile(t: float, tr: float) -> float:
        """Trapezoidal position profile: fraction of the distance covered at time fraction ``t`` with ramps of ``tr``."""
        if tr <= 0:
            return t
        if t < tr:
            return 0.5 * t * t / (tr * (1 - tr))
        if t > 1 - tr:
            return 1 - 0.5 * (1 - t) ** 2 / (tr * (1 - tr))
        return (t - tr / 2) / (1 - tr)

    def _stream(self, T_goal: np.ndarray, speed: float, rot_speed: float = math.radians(60.0), accel: float = 0.6) -> None:
        """Straight line from the last command to ``T_goal`` with a trapezoidal speed profile, one command a period."""
        T0 = self._ref()
        dp = T_goal[:3, 3] - T0[:3, 3]
        rv = _rotvec_between(T0[:3, :3], T_goal[:3, :3])
        dist, ang = float(np.linalg.norm(dp)), float(np.linalg.norm(rv))
        dur = max(dist / max(speed, 1e-6), ang / max(rot_speed, 1e-6))
        ramp = min(speed / max(accel, 1e-6), dur / 2) if dist > 1e-6 else 0.0
        dur += ramp                                  # the ramps cost the time of one full ramp
        n = max(1, int(math.ceil(dur * self.hz)))
        tr = ramp / dur if (ramp > 0 and dur > 0) else 0.0
        for k in range(1, n + 1):
            s = self._profile(k / n, tr)
            T = np.eye(4)
            T[:3, 3] = T0[:3, 3] + dp * s
            T[:3, :3] = _rotvec_to_matrix(rv * s) @ T0[:3, :3]
            self._send(T)

    def follow(self, path: Sequence[np.ndarray], speed: float = 0.08, tol_m: float = 0.01, tol_deg: float = 5.0, accel: float = 0.6,
               settle_s: float = 3.0) -> Dict[str, Any]:
        """Run through the waypoints as one polyline at constant speed (ramps only at the ends; orientation
        interpolated along each segment), then settle at the last.  A spiral, an arc or a scoop: shape in, no stops."""
        pts = [self._ref()] + [np.asarray(T, dtype=float) for T in path]
        seg = np.array([float(np.linalg.norm(pts[i + 1][:3, 3] - pts[i][:3, 3])) for i in range(len(pts) - 1)])
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        length = float(cum[-1])
        dur = length / max(speed, 1e-6)
        ramp = min(speed / max(accel, 1e-6), dur / 2) if length > 1e-6 else 0.0
        dur += ramp
        n = max(1, int(math.ceil(dur * self.hz)))
        tr = ramp / dur if (ramp > 0 and dur > 0) else 0.0
        rvs = [_rotvec_between(pts[i][:3, :3], pts[i + 1][:3, :3]) for i in range(len(pts) - 1)]
        for k in range(1, n + 1):
            s_len = self._profile(k / n, tr) * length
            i = min(int(np.searchsorted(cum, s_len, side="right")) - 1, len(seg) - 1)
            f = (s_len - cum[i]) / seg[i] if seg[i] > 1e-9 else 1.0
            T = np.eye(4)
            T[:3, 3] = pts[i][:3, 3] + (pts[i + 1][:3, 3] - pts[i][:3, 3]) * f
            T[:3, :3] = _rotvec_to_matrix(rvs[i] * f) @ pts[i][:3, :3]
            self._send(T)
        r = self.settle(pts[-1], tol_m, math.radians(tol_deg), timeout_s=settle_s)
        r["length_m"] = length
        self.log(f"follow {len(path)} waypoints, {1000 * length:.0f} mm -> {np.round(pts[-1][:3, 3], 3).tolist()} "
                 f"{'ok' if r['reached'] else 'NOT reached'} (err {1000 * r['pos_err_m']:.1f} mm)")
        return r

    def settle(self, T_goal: np.ndarray, tol_m: float, tol_rad: float, timeout_s: float = 3.0, still: float = 0.01) -> Dict[str, Any]:
        """Hold the goal until the measured pose is within tolerance and the joints are still (or time runs out)."""
        t0 = self.now()
        best = None
        while True:
            self._send(T_goal)
            st = self.state()
            pe = float(np.linalg.norm(st.p - T_goal[:3, 3]))
            ae = float(np.linalg.norm(_rotvec_between(st.T[:3, :3], T_goal[:3, :3])))
            dq = float(np.max(np.abs(st.q - getattr(self, "_q_prev", st.q)))) if hasattr(self, "_q_prev") else 1.0
            self._q_prev = st.q
            best = {"pos_err_m": pe, "ang_err_deg": math.degrees(ae)}
            if pe < tol_m and ae < tol_rad and dq < still:
                return {"reached": True, **best}
            if self.now() - t0 > timeout_s:
                return {"reached": False, **best}

    def move_straight(self, T_goal: np.ndarray, speed: float = 0.10, tol_m: float = 0.005, tol_deg: float = 3.0,
                      settle_s: float = 3.0) -> Dict[str, Any]:
        """Cartesian straight line to ``T_goal`` at ``speed`` m/s, then settle.  Returns reached + errors."""
        self._stream(T_goal, speed)
        r = self.settle(T_goal, tol_m, math.radians(tol_deg), timeout_s=settle_s)
        self.log(f"move_straight -> {np.round(T_goal[:3, 3], 3).tolist()} {'ok' if r['reached'] else 'NOT reached'} "
                 f"(err {1000 * r['pos_err_m']:.1f} mm, {r['ang_err_deg']:.1f} deg)")
        return r

    def move_to(self, T_goal: np.ndarray, speed: float = 0.16, tol_m: float = 0.01, tol_deg: float = 5.0) -> Dict[str, Any]:
        """Free-space move: when the line would travel low over the table, rise to the clearance height first and
        come down over the goal (straight segments; no obstacle planning).  Then settle."""
        T0 = self._ref()
        p0, p1 = T0[:3, 3], T_goal[:3, 3]
        hdist = float(np.hypot(*(p1[:2] - p0[:2])))
        z_clear = self.clearance_z
        legs: List[np.ndarray] = []
        if hdist > 0.03 and min(p0[2], p1[2]) < z_clear - 0.02:
            zc = max(z_clear, p0[2], p1[2])
            up = T0.copy(); up[:3, 3] = [p0[0], p0[1], zc]
            up[:3, :3] = T_goal[:3, :3]                     # turn while rising
            across = T_goal.copy(); across[:3, 3] = [p1[0], p1[1], zc]
            legs = [up, across, T_goal]
        else:
            legs = [T_goal]
        for i, T in enumerate(legs):
            self._stream(T, speed if i < len(legs) - 1 else min(speed, 0.12))
        r = self.settle(T_goal, tol_m, math.radians(tol_deg))
        self.log(f"move_to -> {np.round(p1, 3).tolist()} via {len(legs)} leg(s) {'ok' if r['reached'] else 'NOT reached'} "
                 f"(err {1000 * r['pos_err_m']:.1f} mm)")
        return r

    def move_until_contact(self, direction: Sequence[float], force_limit: float = 4.0, max_distance: float = 0.05,
                           speed: float = 0.02, stall_m: float = 0.008) -> Dict[str, Any]:
        """Creep along ``direction`` (base frame) until the external force rises by ``force_limit`` N against the
        motion, or the arm stalls (commanded ahead of measured by ``stall_m``: the impedance tracker is pressing on
        something), or ``max_distance`` is used up.  Holds at the measured pose afterwards so nothing keeps pushing."""
        d = np.asarray(direction, dtype=float); d /= max(np.linalg.norm(d), 1e-9)
        T = self._ref().copy()
        f0 = self._force_baseline()
        step = speed / self.hz
        travelled, contact, why = 0.0, False, "max_distance"
        n = int(math.ceil(max_distance / step))
        force_seen = 0.0
        for _ in range(n):
            T[:3, 3] = T[:3, 3] + d * step
            travelled += step
            self._send(T)
            st = self.state()
            if st.f_ext is not None and f0 is not None:
                df = st.f_ext - f0
                along = float(-df @ d)              # reaction against the motion
                force_seen = max(force_seen, along, float(np.linalg.norm(df)) * 0.5)
                if along > force_limit or float(np.linalg.norm(df)) > 2.0 * force_limit:
                    contact, why = True, "force"
                    break
            lag = float((T[:3, 3] - st.p) @ d)
            if lag > stall_m:
                contact, why = True, "stall"
                break
        st = self.state()
        hold = T.copy(); hold[:3, 3] = st.p + d * 0.0        # relax to where the arm actually is
        for _ in range(3):
            self._send(hold)
        r = {"contact": contact, "why": why, "travel_m": travelled, "force_n": force_seen, "pos": st.p.tolist()}
        self.log(f"move_until_contact {np.round(d, 2).tolist()}: {'contact' if contact else 'no contact'} ({why}) after {1000 * travelled:.0f} mm, "
                 f"force {force_seen:.1f} N, z {st.p[2]:.4f}")
        return r

    def _force_baseline(self, n: int = 3) -> Optional[np.ndarray]:
        fs = []
        for _ in range(n):
            self._send(self._ref())
            f = self.state().f_ext
            if f is None:
                return None
            fs.append(f)
        return np.median(np.asarray(fs), axis=0)

    # ----- gripper -------------------------------------------------------------------------------------------------
    def _wait_width(self, done: Callable[[float], bool], timeout_s: float = 3.0, stable_s: float = 0.2) -> float:
        """Hold the arm while the fingers move; return the width once it stops changing (or on timeout)."""
        t0 = self.now()
        last, t_same = None, None
        while True:
            self._send(self._ref())
            w = self.state().width
            now = self.now()
            if last is not None and abs(w - last) < 0.0005:
                t_same = t_same if t_same is not None else now
                if now - t_same >= stable_s and (done(w) or now - t0 > 1.0):
                    return w
            else:
                t_same = None
            last = w
            if now - t0 > timeout_s:
                return w

    def grasp(self, force: float = 20.0, width: float = 0.0) -> float:
        """Close with force until the fingers stall on the object; returns the held width."""
        self.call("gripper", width=float(width), grasp=True)
        w = self._wait_width(lambda w: w < 0.06, timeout_s=4.0)
        self.log(f"grasp -> width {1000 * w:.1f} mm")
        return w

    def release(self, width: float = GRIPPER_OPEN_WIDTH) -> float:
        r = self.call("gripper", width=float(width), grasp=False)
        if r.get("held"):
            raise RuntimeError("the server's hold guard refused the release")
        w = self._wait_width(lambda w: w > width - 0.01, timeout_s=4.0)
        self.log(f"release -> width {1000 * w:.1f} mm")
        return w

    def home(self) -> RobotState:
        self.call("home")
        self.forget()
        return self.state()

    def stop(self) -> None:
        self.call("stop")
        self.forget()
