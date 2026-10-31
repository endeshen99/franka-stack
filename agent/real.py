"""Real-robot mode for agent skills: bind the skill API to FrankaArm, typed object poses, prompts,
workspace guard, 10 Hz state log and manual scoring.  Entry point: ``agent/runner.py --real``.

Nothing here imports franky, mujoco or the sim; ``robot.FrankaArm`` imports franky inside connect().
"""
from __future__ import annotations

import csv
import datetime as dt
import math
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from agent.runner import TRACE_KEEP, failure_mode  # noqa: E402
from agent.skills_api import (MoveNotReached, OperatorStop, RobotError, SkillAPI, SkillSourceError,  # noqa: E402
                              SkillTimeout, load_skill)
from robot import DEFAULT_COLLISION_FORCE_N, DEFAULT_COLLISION_TORQUE_NM, ROBOT_IP  # noqa: E402
from robot import TABLE_X, TABLE_Y, TABLE_Z  # noqa: E402  (the real tabletop rectangle; the sim is built to it)
from tasks import TASKS  # noqa: E402
from tasks.base import Task  # noqa: E402

MAX_REACH_M = 0.8      # beyond this the sim IK would have failed anyway
TABLE_MARGIN_M = 0.05  # targets may overhang the table edge by this much (a hand reaching past the edge)
MAX_Z_M = 1.0
STATE_LOG_HZ = 10.0
DEFAULT_LOG_DIR = os.path.join(REPO_ROOT, "logs")


# --------------------------------------------------------------------------------------
# Object poses and workspace
# --------------------------------------------------------------------------------------
def parse_object_pose(name: str, spec: str) -> Tuple[str, np.ndarray, np.ndarray]:
    """'x,y,z' or 'x,y,z,qx,qy,qz,qw' -> (name, pos, quat_xyzw); quaternion defaults to identity (upright)."""
    try:
        vals = [float(v) for v in spec.replace(" ", "").split(",") if v != ""]
    except ValueError as exc:
        raise ValueError(f"--object-pose {name}: cannot parse {spec!r}: {exc}") from exc
    if len(vals) == 3:
        pos, quat = np.array(vals), np.array([0.0, 0.0, 0.0, 1.0])
    elif len(vals) == 7:
        pos, quat = np.array(vals[:3]), np.array(vals[3:])
        n = float(np.linalg.norm(quat))
        if n < 1e-6:
            raise ValueError(f"--object-pose {name}: zero quaternion")
        quat = quat / n
    else:
        raise ValueError(f"--object-pose {name}: expected x,y,z or x,y,z,qx,qy,qz,qw, got {len(vals)} values")
    return name, pos, quat


def check_workspace(pos: np.ndarray) -> None:
    """Last line of defense before a target goes to the real arm (the sim predicate does not exist there)."""
    pos = np.asarray(pos, dtype=float).reshape(3)
    if not np.all(np.isfinite(pos)):
        raise ValueError(f"workspace: target {pos.tolist()} is not finite")
    if pos[2] < TABLE_Z:
        raise ValueError(f"workspace: target z={pos[2]:.3f} m is below the table top (z={TABLE_Z})")
    if pos[2] > MAX_Z_M:
        raise ValueError(f"workspace: target z={pos[2]:.3f} m is above {MAX_Z_M} m")
    r = float(np.linalg.norm(pos))
    if r > MAX_REACH_M:
        raise ValueError(f"workspace: target {np.round(pos, 3).tolist()} is {r:.2f} m from the base (> {MAX_REACH_M} m)")
    if not (TABLE_X[0] - TABLE_MARGIN_M <= pos[0] <= TABLE_X[1] + TABLE_MARGIN_M
            and TABLE_Y[0] - TABLE_MARGIN_M <= pos[1] <= TABLE_Y[1] + TABLE_MARGIN_M):
        raise ValueError(f"workspace: target {np.round(pos, 3).tolist()} is off the table (x {TABLE_X}, y {TABLE_Y}, "
                         f"+-{TABLE_MARGIN_M} m)")


class ManualTask(Task):
    """Task stand-in for the real robot: typed object poses, wall-clock time, no predicate.

    ``get_object_pose`` returns the same typed pose on every call, also after a grasp: there is no
    in-hand tracking, and we do not fake one.
    """

    def __init__(self, task_cls, robot, poses: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
        super().__init__(robot)
        self.name = task_cls.name
        self.description = task_cls.description
        self.object_names = list(task_cls.object_names)
        self.time_limit_s = float(task_cls.time_limit_s)
        self.poses = {k: (np.array(p, dtype=float), np.array(q, dtype=float)) for k, (p, q) in poses.items()}
        self._t0 = time.time()

    def reset(self, rng=None) -> None:
        self._t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self._t0

    def success(self) -> Tuple[bool, str]:
        raise RuntimeError("real mode: success is scored manually")

    def get_object_pose(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        if name not in self.poses:
            raise KeyError(f"no --object-pose given for {name!r}; provided: {sorted(self.poses) or 'none'}")
        pos, quat = self.poses[name]
        return pos.copy(), quat.copy()

    def snapshot(self) -> Dict[str, Any]:
        st = self.robot.get_state()
        out: Dict[str, Any] = {"t": round(self.elapsed(), 3), "ee_pos": np.round(st["ee_pos"], 4).tolist(),
                               "ee_quat_xyzw": np.round(st["ee_quat"], 3).tolist(),
                               "gripper_width": round(float(st["gripper_width"]), 4), "errors": st.get("errors", "")}
        for n, (p, q) in self.poses.items():
            out[n] = {"pos": np.round(p, 4).tolist(), "quat_xyzw": np.round(q, 3).tolist(), "typed": True}
        return out


# --------------------------------------------------------------------------------------
# Prompts, logging
# --------------------------------------------------------------------------------------
class Prompter:
    """Console prompts; ``auto_score`` ('s' or 'f') answers everything without a terminal."""

    def __init__(self, auto_score: Optional[str] = None, inp: Callable[[str], str] = input) -> None:
        self.auto = auto_score
        self._input = inp

    def enter(self, msg: str) -> bool:
        """Print ``msg`` and wait for Enter. Returns False if the operator typed q."""
        if self.auto:
            print(f"{msg} [auto]")
            return True
        ans = self._input(f"{msg} ").strip().lower()
        return ans != "q"

    def score(self, n: int) -> Tuple[bool, str]:
        if self.auto:
            return self.auto == "s", "auto"
        while True:
            ans = self._input(f"Trial {n} result - [s]uccess / [f]ailure, then a short reason: ").strip()
            if ans[:1].lower() in ("s", "f"):
                return ans[0].lower() == "s", ans[1:].strip(" -:,") or ("ok" if ans[0].lower() == "s" else "unspecified")
            print("  answer with s or f, optionally followed by a reason")


class StateLogger:
    """EE pose + gripper width at ~10 Hz for one trial (same CSV style as teleop's TeleopLogger)."""

    COLUMNS = ["t", "t_rel", "trial", "ee_x", "ee_y", "ee_z", "ee_qx", "ee_qy", "ee_qz", "ee_qw",
               "gripper_width", "has_errors", "errors"]

    def __init__(self, path: str, robot, trial: int, hz: float = STATE_LOG_HZ) -> None:
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._f = open(path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(self.COLUMNS)
        self.rows = 0
        self.robot, self.trial, self.dt = robot, trial, 1.0 / hz
        self._stop = threading.Event()
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="real-state-log")

    @staticmethod
    def _fmt(v) -> str:
        if v is None:
            return ""
        if isinstance(v, (bool, np.bool_)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return "" if math.isnan(v) else f"{v:.6f}"
        return str(v)

    def start(self) -> "StateLogger":
        self._thread.start()
        return self

    def _loop(self) -> None:
        next_t = time.perf_counter()
        while not self._stop.is_set():
            try:
                st = self.robot.get_state()
                now = time.time()
                p, q = st["ee_pos"], st["ee_quat"]
                self._w.writerow([self._fmt(v) for v in (
                    now, now - self._t0, self.trial, p[0], p[1], p[2], q[0], q[1], q[2], q[3],
                    float(st["gripper_width"]), bool(st.get("has_errors", False)), st.get("errors", ""))])
                self.rows += 1
            except Exception as exc:  # noqa: BLE001 - logging must never kill a trial
                self._w.writerow(["", "", self.trial] + [""] * 9 + [f"log_error: {exc}"])
            next_t += self.dt
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                self._stop.wait(sleep)
            else:
                next_t = time.perf_counter()

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if not self._f.closed:
            self._f.close()


# --------------------------------------------------------------------------------------
# Trials
# --------------------------------------------------------------------------------------
def make_robot(args):
    """FakeRobot with --fake, else an unconnected FrankaArm (franky imported only in connect())."""
    if args.fake:
        from robot import FakeRobot
        return FakeRobot(verbose=False)
    from robot import FrankaArm
    return FrankaArm()


def run_real(args, robot=None, prompter: Optional[Prompter] = None) -> int:
    """The --real trial loop. Returns the process exit code."""
    poses = dict((n, (p, q)) for n, p, q in (parse_object_pose(n, s) for n, s in (args.object_pose or [])))
    task_cls = TASKS[args.task]
    with open(args.skill) as f:
        skill_src = f.read()
    robot = robot if robot is not None else make_robot(args)
    prompter = prompter or Prompter(args.auto_score)
    task = ManualTask(task_cls, robot, poses)

    print(f"[real] task={task.name} skill={args.skill} trials={args.trials} global_dyn={args.global_dyn} "
          f"collision={args.collision_nm:g} Nm / {args.collision_n:g} N robot={'FakeRobot' if args.fake else 'FrankaArm'}")
    print("[real] object poses the skill will see (fixed for the whole run, also after a grasp):")
    for n in task.object_names:
        if n in poses:
            p, q = poses[n]
            print(f"    {n:8s} pos={np.round(p, 4).tolist()} quat_xyzw={np.round(q, 4).tolist()}")
        else:
            print(f"    {n:8s} NOT PROVIDED -> get_object_pose({n!r}) will raise and fail the trial")
    if not args.robot_run and not args.fake:
        print("[real] --robot-run not given: refusing to connect to the arm. Everything else is set up; "
              "re-run with --robot-run (hand on the E-stop) to execute.")
        return 2
    try:
        load_skill(skill_src, SkillAPI(robot, task))   # validate the source before touching the robot
    except SkillSourceError as exc:
        print(f"[real] skill rejected: {exc}")
        return 2

    if not args.fake:
        print(f"*** REAL ROBOT at {args.ip}: brakes released, FCI active, hand on the E-stop. ***")
    robot.connect(args.ip, relative_dynamics_factor=args.global_dyn,
                  collision_torque_nm=args.collision_nm, collision_force_n=args.collision_n)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.log_dir, f"real_{stamp}_{task.name}")
    os.makedirs(run_dir, exist_ok=True)
    results: List[Dict[str, Any]] = []
    rf = open(os.path.join(run_dir, "results.csv"), "w", newline="")
    rw = csv.writer(rf)
    rw.writerow(["trial", "success", "reason", "duration_s", "errors"])
    print(f"[real] logging -> {run_dir}")

    aborted = False
    try:
        for n in range(1, args.trials + 1):
            print(f"\n=== Trial {n}/{args.trials} ===")
            for name, (p, q) in poses.items():
                print(f"    {name:8s} pos={np.round(p, 4).tolist()} quat_xyzw={np.round(q, 4).tolist()}")
            if not prompter.enter("Arm will move to HOME - Enter to continue, q to quit"):
                print("[real] quit before homing")
                break
            robot.home(blocking=True)
            errors = robot.get_state().get("errors", "")
            if errors:
                print(f"[real] robot errors after home(): {errors} -> recover in Desk / robot.recover(); stopping")
                break
            cup_hint = ", ".join(f"the {k} at {np.round(v[0], 3).tolist()}" for k, v in poses.items())
            if not prompter.enter(f"Place {cup_hint or 'the objects'} and press Enter to start trial {n} "
                                  f"(during the trial: Enter = software stop, E-stop = hardware stop)"):
                print("[real] quit before trial")
                break
            r = _run_one(robot, task, skill_src, n, run_dir, honest_grasp=getattr(args, "honest_grasp", False),
                         safety={k: getattr(args, k) for k in ("max_move_m", "reach_tol_m", "reach_tol_deg") if hasattr(args, k)})
            if r["reason"] == "aborted":
                aborted = True
            if r["success"] is None:          # the skill returned: ask the operator
                ok, reason = prompter.score(n)
                r["success"], r["reason"] = ok, reason
            print(f"  trial {n:2d}/{args.trials} {'OK  ' if r['success'] else 'FAIL'} {r['reason'] or ''}  "
                  f"(wall {r['duration_s']:.1f}s, {r['n_calls']} API calls)")
            results.append(r)
            rw.writerow([n, int(bool(r["success"])), r["reason"], f"{r['duration_s']:.2f}", r["errors"]])
            rf.flush()
            if aborted:
                break
    except KeyboardInterrupt:
        print("\n[real] Ctrl-C -> stop()")
        aborted = True
    finally:
        try:
            robot.stop()
        except Exception as exc:  # noqa: BLE001
            print(f"[real] stop() failed: {exc}")
        rf.close()
        try:
            robot.close()
        except Exception:  # noqa: BLE001
            pass

    successes = sum(1 for r in results if r["success"])
    tally: Dict[str, int] = {}
    for r in results:
        if not r["success"]:
            k = failure_mode(r["reason"]) if r["reason"].startswith(("exception", "timeout")) else r["reason"]
            tally[k] = tally.get(k, 0) + 1
    n_done = len(results)
    print(f"\n[real] {successes}/{n_done} succeeded" + (f" ({100 * successes / n_done:.0f}%)" if n_done else "")
          + f"  failure modes: {tally or '-'}" + ("  [aborted]" if aborted else ""))
    print(f"[real] results -> {os.path.join(run_dir, 'results.csv')}")
    return 0 if n_done and successes == n_done and not aborted else 1


class KeyWatcher:
    """Software stop: any line typed on stdin during a trial sets api.stop_requested and calls robot.stop().

    Polls stdin with select() so it never consumes input outside a trial (the prompts between trials
    use input()). Inactive when stdin is not a terminal."""

    def __init__(self, robot, api: SkillAPI) -> None:
        self.robot, self.api = robot, api
        self._stop = threading.Event()
        self.fired = False
        self._thread = threading.Thread(target=self._loop, daemon=True, name="real-keywatch")

    def start(self) -> "KeyWatcher":
        if sys.stdin is not None and hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
            self._thread.start()
        return self

    def _loop(self) -> None:
        import select
        while not self._stop.is_set():
            try:
                r, _, _ = select.select([sys.stdin], [], [], 0.1)
            except (ValueError, OSError):
                return
            if r:
                sys.stdin.readline()
                self.fired = True
                self.api.stop_requested = True
                print("\n[real] key pressed -> robot.stop()")
                try:
                    self.robot.stop()
                except Exception as exc:  # noqa: BLE001
                    print(f"[real] stop() failed: {exc}")
                return

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)


def _run_one(robot, task: ManualTask, skill_src: str, n: int, run_dir: str,
             honest_grasp: bool = False, safety: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    trace: List[Dict[str, Any]] = []
    api = SkillAPI(robot, task, trace, workspace=check_workspace, check_errors=True, honest_grasp=honest_grasp,
                   **(safety or {}))
    logger = StateLogger(os.path.join(run_dir, f"trial_{n:02d}_state.csv"), robot, n).start()
    watcher = KeyWatcher(robot, api).start()
    task.reset()
    t0 = time.time()
    reason: Optional[str] = None
    success: Optional[bool] = None
    try:
        run = load_skill(skill_src, api)
        run()
    except SkillTimeout:
        reason, success = "timeout", False
    except OperatorStop:
        reason, success = "operator_stop", False
    except MoveNotReached as exc:
        reason, success = str(exc), False
    except RobotError as exc:
        reason, success = str(exc), False
    except KeyboardInterrupt:
        reason, success = "aborted", False
        print("\n[real] Ctrl-C during the trial -> stop()")
    except Exception as exc:  # noqa: BLE001
        reason, success = f"exception: {type(exc).__name__}: {str(exc)[:200]}", False
    finally:
        watcher.close()
        try:
            robot.stop()
        except Exception as exc:  # noqa: BLE001
            print(f"[real] stop() failed: {exc}")
        logger.close()
    if watcher.fired and success is None:
        reason, success = "operator_stop", False
    duration = time.time() - t0
    try:
        errors = robot.get_state().get("errors", "")
    except Exception as exc:  # noqa: BLE001
        errors = f"<get_state failed: {exc}>"
    if errors and success is None:
        reason, success = errors, False
    return {"trial": n, "success": success, "reason": reason or "", "duration_s": duration, "errors": errors,
            "n_calls": len(trace), "trace": trace[-TRACE_KEEP:], "state_log": logger.path}
