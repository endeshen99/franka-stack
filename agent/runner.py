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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from agent.skills_api import (MAX_MOVE_M, REACH_TOL_DEG, REACH_TOL_M, MoveNotReached, SkillAPI,  # noqa: E402
                              SkillSourceError, SkillTimeout, load_skill)
from robot import DEFAULT_COLLISION_FORCE_N, DEFAULT_COLLISION_TORQUE_NM, ROBOT_IP  # noqa: E402
from tasks.base import Task  # noqa: E402

WALL_TIMEOUT_S = 120.0     # guard against skills that spin without calling the API
TRACE_KEEP = 12            # API calls kept per failed trial for the LLM feedback


class WallTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise WallTimeout()


def run_trial(task: Task, skill_src: str, seed: int, wall_timeout: float = WALL_TIMEOUT_S,
              honest_grasp: bool = False, mode: str = "privileged", depth_noise: bool = False,
              camera_jitter: Optional[Tuple[float, float]] = None, full_trace: bool = False,
              asset_positions: Optional[Sequence[Tuple[str, str]]] = None,
              frame_sink=None, safety: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """One trial: reset with ``seed``, run the skill, stop, settle 1 s, judge.

    camera_jitter=(dpos_m, ddeg): perturb the true camera poses at reset (SimRobot.set_camera_jitter);
    full_trace: keep every API call in the result (else the last TRACE_KEEP);
    asset_positions: [(asset_name, "x,y,z" | "<body>+dx,dy,dz")] applied after the reset (relative specs
    resolve against that body's post-reset position, e.g. "cup+0,0.12,0");
    frame_sink: callback(cam, frame, t) for every get_rgbd (replay --save-frames)."""
    robot = task.robot
    rng = np.random.default_rng(seed)
    task.reset(rng)
    for name, spec in asset_positions or []:
        robot.place_asset(name, resolve_position(robot, spec))
    if asset_positions:
        robot.step(0.2)       # let placed objects settle before the skill starts
        task._t0 = robot.sim_time
    jitter = None
    if hasattr(robot, "get_rgbd"):
        robot.noise_rng = np.random.default_rng(10_000 + seed)     # reproducible sensor noise per trial
        if camera_jitter is not None and hasattr(robot, "set_camera_jitter"):
            jitter = robot.set_camera_jitter(camera_jitter[0], camera_jitter[1], np.random.default_rng(20_000 + seed))
    trace: List[Dict[str, Any]] = []
    api = SkillAPI(robot, task, trace, honest_grasp=honest_grasp, mode=mode, depth_noise=depth_noise, **(safety or {}))
    api.frame_sink = frame_sink
    reason: Optional[str] = None
    t_wall = time.time()
    use_alarm = threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer")
    prev_cb = getattr(robot, "step_callback", None)
    observe = getattr(task, "observe", None)
    if observe is not None and hasattr(robot, "step_callback"):
        def _cb(r, _prev=prev_cb):
            observe(r)
            if _prev is not None:
                _prev(r)
        robot.step_callback = _cb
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
    except MoveNotReached as exc:
        reason = str(exc)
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
    if hasattr(robot, "step_callback"):
        robot.step_callback = prev_cb
    ok, pred_reason = task.success()
    if reason is None:
        reason = "" if ok else pred_reason
    else:
        ok = False
    out = {
        "seed": int(seed),
        "success": bool(ok),
        "reason": reason,
        "sim_time": round(task.elapsed(), 2),
        "wall_time": round(time.time() - t_wall, 2),
        "final": task.snapshot(),
        "trace": list(trace) if full_trace else trace[-TRACE_KEEP:],
        "n_calls": len(trace),
    }
    if jitter is not None:
        out["camera_jitter"] = jitter
    if not ok and api.captures:
        out["captures"] = api.captures       # implementor feedback images (kept for failed trials only)
    return out


def resolve_position(robot, spec: str) -> np.ndarray:
    """'x,y,z' absolute, or '<body>+dx,dy,dz' relative to that body's current position."""
    if "+" in spec and not spec.lstrip().startswith(("-", "+")) and spec.split("+", 1)[0].strip()[:1].isalpha():
        body, rest = spec.split("+", 1)
        base = np.asarray(robot.body_pos(body.strip()), dtype=float)
        return base + np.array([float(x) for x in rest.split(",")])
    return np.array([float(x) for x in spec.split(",")])


def asset_name(xml_path: str) -> str:
    import mujoco
    return mujoco.MjSpec.from_file(os.path.abspath(xml_path)).modelname


def pair_assets(assets: Optional[Sequence[str]], positions: Optional[Sequence[str]]) -> List[Tuple[str, str]]:
    """Pair --asset files with --asset-pos specs by order; unspecified positions keep the fragment's body pos."""
    out = []
    for i, a in enumerate(assets or []):
        if positions and i < len(positions):
            out.append((asset_name(a), positions[i]))
    return out


def add_safety_args(ap) -> None:
    ap.add_argument("--max-move-m", type=float, default=MAX_MOVE_M,
                    help="reject move_ee targets farther than this from the current EE (agent must step)")
    ap.add_argument("--reach-tol-m", type=float, default=REACH_TOL_M,
                    help="after a blocking move the EE must be within this of the target, else move_not_reached")
    ap.add_argument("--reach-tol-deg", type=float, default=REACH_TOL_DEG)


def safety_from_args(args) -> Dict[str, float]:
    return {"max_move_m": args.max_move_m, "reach_tol_m": args.reach_tol_m, "reach_tol_deg": args.reach_tol_deg}


def parse_jitter(spec: str) -> Tuple[float, float]:
    """'0.01,1' -> (0.01 m, 1 deg)."""
    parts = [float(x) for x in spec.split(",")]
    if len(parts) != 2 or parts[0] < 0 or parts[1] < 0:
        raise ValueError("--camera-jitter expects DPOS_M,DDEG with non-negative values")
    return parts[0], parts[1]


def failure_mode(reason: str) -> str:
    """Bucket a reason string: strip measured numbers ('cup_off_target_0.07m' -> 'cup_off_target')."""
    if not reason:
        return "success"
    if reason.startswith("exception"):
        m = re.match(r"exception: (\w+)", reason)
        return f"exception_{m.group(1)}" if m else "exception"
    if reason.startswith("timeout"):
        return "timeout"
    if reason.startswith("move_not_reached"):
        return "move_not_reached"
    return re.sub(r"_[-+]?\d.*$", "", reason)


def run_trials(task: Task, skill_src: str, n: int, seed0: int = 0, verbose: bool = True,
               honest_grasp: bool = False, mode: str = "privileged", depth_noise: bool = False,
               camera_jitter: Optional[Tuple[float, float]] = None, full_trace: bool = False,
               asset_positions: Optional[Sequence[Tuple[str, str]]] = None,
               safety: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    trials = []
    for i in range(n):
        r = run_trial(task, skill_src, seed0 + i, honest_grasp=honest_grasp, mode=mode, depth_noise=depth_noise,
                      camera_jitter=camera_jitter, full_trace=full_trace, asset_positions=asset_positions,
                      safety=safety)
        trials.append(r)
        if verbose:
            print(f"  trial {i + 1:2d}/{n} seed={r['seed']:<4d} {'OK  ' if r['success'] else 'FAIL'} "
                  f"{r['reason'] or ''}  (sim {r['sim_time']:.1f}s)")
    successes = sum(t["success"] for t in trials)
    modes = collections.Counter(failure_mode(t["reason"]) for t in trials if not t["success"])
    return {
        "task": task.name,
        "honest_grasp": honest_grasp,
        "mode": mode,
        "depth_noise": depth_noise,
        "camera_jitter": None if camera_jitter is None else {"dpos_m": camera_jitter[0], "ddeg": camera_jitter[1]},
        "asset_positions": [list(a) for a in asset_positions] if asset_positions else None,
        "safety": safety or {"max_move_m": MAX_MOVE_M, "reach_tol_m": REACH_TOL_M, "reach_tol_deg": REACH_TOL_DEG},
        "n": n,
        "successes": successes,
        "success_rate": successes / n if n else 0.0,
        "failure_modes": dict(modes.most_common()),
        "trials": trials,
    }


def save_results(path: str, results: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    slim = dict(results)
    slim["trials"] = [{k: v for k, v in t.items() if k != "captures"} for t in results["trials"]]
    with open(path, "w") as f:
        json.dump(slim, f, indent=1)


# --------------------------------------------------------------------------------------
# CLI: run a saved skill in the sim (default) or on the real robot (--real)
# --------------------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Run a saved skill.py across trials: in the MuJoCo sim (default/--sim) or on the FR3 (--real).\n"
                    "Real mode binds the same 8 API functions to FrankaArm, takes object poses from --object-pose,\n"
                    "prompts before every motion and asks you to score each trial (logs/real_<ts>_<task>/).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skill", required=True, help="path to the skill.py to run")
    ap.add_argument("--task", default="cup_on_scale")
    ap.add_argument("--trials", type=int, default=10)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sim", action="store_true", help="MuJoCo SimRobot + task predicate (default)")
    mode.add_argument("--real", action="store_true", help="FrankaArm; needs --robot-run to actually connect")
    ap.add_argument("--seed", type=int, default=0, help="--sim: first reset seed")
    ap.add_argument("--robot-run", action="store_true", help="--real: REQUIRED to connect to the arm")
    ap.add_argument("--fake", action="store_true", help="--real code path on FakeRobot (tests, dry runs; no network)")
    ap.add_argument("--ip", default=ROBOT_IP)
    ap.add_argument("--global-dyn", type=float, default=0.1,
                    help="--real: FrankaArm global relative dynamics factor (teleop default); the skill's dyn multiplies it")
    ap.add_argument("--collision-nm", type=float, default=DEFAULT_COLLISION_TORQUE_NM)
    ap.add_argument("--collision-n", type=float, default=DEFAULT_COLLISION_FORCE_N)
    ap.add_argument("--object-pose", nargs=2, action="append", metavar=("NAME", "x,y,z[,qx,qy,qz,qw]"),
                    help="--real: pose get_object_pose(NAME) returns (repeatable; quaternion defaults to upright)")
    ap.add_argument("--auto-score", choices=["s", "f"], default=None,
                    help="--real: answer every prompt automatically and score all trials s/f (non-interactive)")
    ap.add_argument("--log-dir", default=os.path.join(REPO_ROOT, "logs"))
    ap.add_argument("--honest-grasp", action="store_true",
                    help="object poses freeze between grasp() and release() (what a camera could have seen)")
    ap.add_argument("--mode", choices=["privileged", "implementor"], default="privileged",
                    help="implementor: no get_object_pose; the skill perceives with get_rgbd/pixel_to_base (+cv2)")
    ap.add_argument("--depth-noise", action="store_true", help="--sim: apply the depth sensor noise model")
    ap.add_argument("--camera-jitter", type=parse_jitter, default=None, metavar="DPOS_M,DDEG",
                    help="--sim: perturb the true camera poses per trial by up to these bounds; reported calibration stays nominal")
    ap.add_argument("--trace-api", action="store_true",
                    help="--sim: write every API call of every trial to logs/run_<ts>_<task>/trace_seedNN.json + audit.md")
    add_safety_args(ap)
    ap.add_argument("--asset", action="append", default=None, metavar="XML",
                    help="--sim: attach sim/assets/<name>/<name>.xml (repeatable)")
    ap.add_argument("--asset-pos", action="append", default=None, metavar="x,y,z|BODY+dx,dy,dz",
                    help="--sim: where to put the matching --asset at every reset (e.g. cup+0,0.12,0)")
    args = ap.parse_args(argv)

    if args.real:
        from agent.real import run_real
        return run_real(args)

    from sim.sim_robot import SimRobot
    from tasks import make_task, task_assets
    with open(args.skill) as f:
        src = f.read()
    robot = SimRobot(verbose=False, extra_assets=list(args.asset or []) + task_assets(args.task)).connect(relative_dynamics_factor=1.0)
    task = make_task(args.task, robot)
    placements = pair_assets(args.asset, args.asset_pos)
    res = run_trials(task, src, args.trials, args.seed, verbose=True, honest_grasp=args.honest_grasp,
                     mode=args.mode, depth_noise=args.depth_noise, camera_jitter=args.camera_jitter,
                     full_trace=args.trace_api, asset_positions=placements, safety=safety_from_args(args))
    print(f"{res['successes']}/{res['n']} succeeded ({100 * res['success_rate']:.0f}%)  "
          f"failure modes: {res['failure_modes'] or '-'}")
    if args.trace_api:
        import datetime as _dt
        from agent.audit import write_run_artifacts
        run_dir = os.path.join(args.log_dir, f"run_{_dt.datetime.now():%Y%m%d_%H%M%S}_{args.task}")
        write_run_artifacts(run_dir, res, src, task, args.mode)
        save_results(os.path.join(run_dir, "results.json"), res)
        print(f"traces + audit -> {run_dir}")
    robot.close()
    return 0 if res["successes"] == res["n"] else 1


if __name__ == "__main__":
    sys.exit(main())
