"""Run a skill across randomized resets and score it against the task predicate."""
from __future__ import annotations

import collections
import json
import os
import re
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from agent.skills_api import SkillAPI, SkillSourceError, SkillTimeout, load_skill  # noqa: E402
from tasks.base import Task  # noqa: E402

WALL_TIMEOUT_S = 120.0     # guard against skills that spin without calling the API
TRACE_KEEP = 12            # API calls kept per failed trial for the LLM feedback


class WallTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise WallTimeout()


def run_trial(task: Task, skill_src: str, seed: int, wall_timeout: float = WALL_TIMEOUT_S) -> Dict[str, Any]:
    """One trial: reset with ``seed``, run the skill, stop, settle 1 s, judge."""
    robot = task.robot
    rng = np.random.default_rng(seed)
    task.reset(rng)
    trace: List[Dict[str, Any]] = []
    api = SkillAPI(robot, task, trace)
    reason: Optional[str] = None
    t_wall = time.time()
    use_alarm = threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer")
    try:
        run = load_skill(skill_src, api)
        if use_alarm:
            signal.signal(signal.SIGALRM, _alarm)
            signal.setitimer(signal.ITIMER_REAL, wall_timeout)
        try:
            run()
        finally:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
    except SkillTimeout:
        reason = "timeout"
    except WallTimeout:
        reason = f"timeout (wall clock {wall_timeout:.0f} s)"
    except SkillSourceError as exc:
        reason = f"exception: rejected source: {exc}"
    except Exception as exc:  # noqa: BLE001 - anything the skill raises is a failed trial
        reason = f"exception: {type(exc).__name__}: {str(exc)[:160]}"
    try:
        robot.stop()
    except Exception as exc:  # noqa: BLE001
        reason = reason or f"exception: stop failed: {exc}"
    if reason is None and task.elapsed() > task.time_limit_s:
        reason = "timeout"
    if hasattr(robot, "step") and not getattr(robot, "_realtime", False):
        robot.step(1.0)
    else:
        time.sleep(1.0)
    ok, pred_reason = task.success()
    if reason is None:
        reason = "" if ok else pred_reason
        ok = ok
    else:
        ok = False
    return {
        "seed": int(seed),
        "success": bool(ok),
        "reason": reason,
        "sim_time": round(task.elapsed(), 2),
        "wall_time": round(time.time() - t_wall, 2),
        "final": task.snapshot(),
        "trace": trace[-TRACE_KEEP:],
        "n_calls": len(trace),
    }


def failure_mode(reason: str) -> str:
    """Bucket a reason string: strip measured numbers ('cup_off_target_0.07m' -> 'cup_off_target')."""
    if not reason:
        return "success"
    if reason.startswith("exception"):
        m = re.match(r"exception: (\w+)", reason)
        return f"exception_{m.group(1)}" if m else "exception"
    if reason.startswith("timeout"):
        return "timeout"
    return re.sub(r"_[-+]?\d.*$", "", reason)


def run_trials(task: Task, skill_src: str, n: int, seed0: int = 0, verbose: bool = True) -> Dict[str, Any]:
    trials = []
    for i in range(n):
        r = run_trial(task, skill_src, seed0 + i)
        trials.append(r)
        if verbose:
            print(f"  trial {i + 1:2d}/{n} seed={r['seed']:<4d} {'OK  ' if r['success'] else 'FAIL'} "
                  f"{r['reason'] or ''}  (sim {r['sim_time']:.1f}s)")
    successes = sum(t["success"] for t in trials)
    modes = collections.Counter(failure_mode(t["reason"]) for t in trials if not t["success"])
    return {
        "task": task.name,
        "n": n,
        "successes": successes,
        "success_rate": successes / n if n else 0.0,
        "failure_modes": dict(modes.most_common()),
        "trials": trials,
    }


def save_results(path: str, results: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
