"""Execute a plan over start states: stage scoring, one log row per trial, episode recording through the server,
and the next grasp candidate after a failed grasp."""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from . import checks as C
from .grasps import Grasp, Reachability, filter_reachable, generate
from .plan import STAGES, expected_contact_z, resolve
from .primitives import Primitives
from .state import ObjectState, StateQuery, WorldState

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_sha() -> Optional[str]:
    try:
        import subprocess
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


@dataclass
class Trial:
    index: int
    start: Dict[str, Any]
    success: Optional[bool] = None
    stage: Optional[str] = None
    stage_index: int = 0
    failure: Optional[str] = None
    grasp: Optional[Dict[str, Any]] = None
    attempts: int = 0
    steps: List[Dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0
    object_start: Optional[Dict[str, Any]] = None
    object_end: Optional[Dict[str, Any]] = None
    final: Dict[str, Any] = field(default_factory=dict)
    episode: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def row(self) -> Dict[str, Any]:
        d = self.__dict__.copy()
        return d


class Runner:
    def __init__(self, prims: Primitives, query: StateQuery, plan: Dict[str, Any], object_name: Optional[str] = None,
                 log: Optional[Callable[[str], None]] = None, reach: Optional[Reachability] = None, max_grasp_attempts: int = 3,
                 record: Optional[str] = None, controller: str = "keypose", tag: Optional[str] = None) -> None:
        self.p, self.q, self.plan, self.object_name = prims, query, plan, object_name
        self.log = log or (lambda s: print(s, flush=True))
        self.reach = reach
        self.max_attempts = max_grasp_attempts
        self.record = record
        self.meta = {"controller": controller, "plan": plan.get("name"), "code": git_sha(), "tag": tag, "backend": "sim" if prims.sim else "real"}

    # ----- one trial -------------------------------------------------------------------------------------------------
    def run_trial(self, index: int = 0, start: Optional[Dict[str, Any]] = None) -> Trial:
        tr = Trial(index=index, start=start or {})
        t0 = time.time()
        try:
            self._run(tr)
        except Exception as exc:  # noqa: BLE001
            tr.error = f"{type(exc).__name__}: {exc}"
            tr.failure = tr.failure or f"exception: {exc}"
            self.log("  " + traceback.format_exc().strip().splitlines()[-1])
            try:
                self.p.stop()
            except Exception:  # noqa: BLE001
                pass
        tr.seconds = time.time() - t0
        if self.record:
            try:
                tr.episode = self.p.call("record_stop", success=tr.success, note=f"stage {tr.stage} {tr.failure or ''}".strip())
            except Exception as exc:  # noqa: BLE001
                tr.episode = {"error": str(exc)}
        return tr

    def _step_check(self, step: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        name = step.get("check", "none")
        ok, info = C.CHECKS[name](step.get("params", {}), ctx)
        rec = {"step": step["name"], "check": name, "ok": ok, **info}
        if "result" in ctx and isinstance(ctx["result"], dict):
            rec["result"] = {k: v for k, v in ctx["result"].items() if k not in ("pos",)}
        self.log(f"  {step['name']:<11} {name:<16} {'ok ' if ok else 'FAIL'} " + ", ".join(
            f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items() if v is not None))
        return rec

    def _execute(self, step: Dict[str, Any], world: WorldState, obj: ObjectState, grasp: Grasp, ctx: Dict[str, Any]) -> Dict[str, Any]:
        motion = step.get("motion")
        T_cur = self.p._ref()
        result: Dict[str, Any] = {}
        if motion == "contact":
            T_pre = resolve(dict(step, frame="target", offset=[0, 0, 0]), world, obj, grasp, T_cur)
            ctx["expected"] = expected_contact_z(world, obj, grasp)
            result = self.p.move_until_contact(step.get("direction", [0, 0, -1]), float(step.get("force_limit", 4.0)),
                                               float(step.get("max_distance", 0.12)), float(step.get("speed", 0.03)))
        elif motion in ("free", "straight"):
            T = resolve(step, world, obj, grasp, T_cur)
            tol = float(step.get("tolerance_m", 0.01))
            if motion == "free":
                result = self.p.move_to(T, speed=float(step.get("speed", 0.16)), tol_m=tol)
            else:
                result = self.p.move_straight(T, speed=float(step.get("speed", 0.10)), tol_m=tol)
        g = step.get("gripper", "keep")
        if g == "open":
            if self.p.state().width < grasp.width_open - 0.005:
                self.p.release(grasp.width_open)
        elif g == "close":
            ctx["held_width"] = self.p.grasp()
            self.p.tick(0.2)
        elif g == "release":
            self.p.release()
            self.p.tick(0.3)
        return result

    def _run(self, tr: Trial) -> None:
        if self.record:
            self.p.call("record_start", task=self.plan.get("instruction", "cube_pick"), subtask="cube_pick", source=self.meta["controller"], start_state="reset",
                        note=f"keypose trial {tr.index} start {json.dumps(tr.start)}", extra={"keypose": self.meta, "trial": tr.index, "start": tr.start})
        self.q.refresh()
        world = self.q.query()
        obj = world.obj(self.object_name)
        tr.object_start = obj.as_dict()
        if obj.source == "sim" and float(obj.extra.get("tilt_deg", 0.0)) > 20.0:
            tr.failure = f"object tilted {obj.extra['tilt_deg']:.0f} deg at the start"
            return
        cands = generate(obj, world.robot.yaw)
        if self.reach is not None:
            cands = filter_reachable(cands, obj, self.reach)
        if not cands:
            tr.failure = "no grasp candidate fits (opening / reachability)"
            self.log(f"  {tr.failure}: object {obj.shape} size {np.round(obj.size, 3).tolist()} at {np.round(obj.pos, 3).tolist()}")
            return
        steps = self.plan["steps"]
        i_lift = next((i for i, s in enumerate(steps) if s.get("stage") == "lifted"), 3)
        ctx: Dict[str, Any] = {"world": world, "obj": obj}
        stage_i = 0
        grasp = None
        # the grasp attempts: steps up to and including the lift, with the next candidate after a failed grasp
        for attempt, grasp in enumerate(cands[: self.max_attempts], 1):
            tr.attempts = attempt
            tr.grasp = grasp.as_dict(obj)
            ctx["grasp"] = grasp
            self.log(f"  grasp {grasp.name} yaw {math.degrees(grasp.yaw_base(obj)):.0f} deg, expect {1000 * grasp.width_expected:.0f} mm"
                     + (f" (attempt {attempt})" if attempt > 1 else ""))
            failed_at = None
            for step in steps[: i_lift + 1]:
                ctx["result"] = self._execute(step, world, obj, grasp, ctx)
                ctx["robot"] = self.p.state()
                rec = self._step_check(step, ctx)
                tr.steps.append(rec)
                if not rec["ok"]:
                    failed_at = step
                    break
                if step.get("stage"):
                    stage_i = max(stage_i, STAGES.index(step["stage"]) + 1)
            if failed_at is None:
                break
            tr.failure = f"{failed_at['name']}: {failed_at.get('check')} failed"
            # recover for the next candidate: open, back up to the pre-grasp height, re-read the object
            self.log(f"  {tr.failure}; releasing and retrying" if attempt < min(len(cands), self.max_attempts) else f"  {tr.failure}")
            self.p.release(grasp.width_open)
            T_up = self.p._ref().copy(); T_up[2, 3] = grasp.T_base(obj)[2, 3] + 0.10
            self.p.move_straight(T_up, speed=0.12, tol_m=0.02)
            if attempt < min(len(cands), self.max_attempts):
                self.q.refresh()
                world = self.q.query()
                obj = world.obj(self.object_name)
                ctx["world"], ctx["obj"] = world, obj
                stage_i = min(stage_i, 1)
        else:
            tr.stage_index, tr.stage = stage_i, (STAGES[stage_i - 1] if stage_i else None)
            return
        tr.failure = None
        # the rest: carry, lower, release, retreat
        for step in steps[i_lift + 1:]:
            ctx["result"] = self._execute(step, world, obj, grasp, ctx)
            ctx["robot"] = self.p.state()
            rec = self._step_check(step, ctx)
            tr.steps.append(rec)
            if step.get("stage") and rec["ok"]:
                stage_i = max(stage_i, STAGES.index(step["stage"]) + 1)
            if not rec["ok"]:
                tr.failure = f"{step['name']}: {step.get('check')} failed"
                if step.get("stage") in ("placed", "released"):
                    continue                     # finish the retreat anyway; success is judged from the object
                break
        tr.stage_index, tr.stage = stage_i, (STAGES[stage_i - 1] if stage_i else None)
        self.p.tick(0.5)
        world_end = self.q.query()
        obj_end = world_end.obj(self.object_name)
        tr.object_end = obj_end.as_dict() | {"extra": obj_end.extra}
        ok, info = C.object_on_target(world_end, obj_end, tol_m=float(self.plan.get("goal", {}).get("tol_m", 0.02)))
        tr.final = info
        tr.success = ok
        if ok:
            tr.stage_index, tr.stage = len(STAGES), STAGES[-1]
        elif ok is False and tr.failure is None:
            tr.failure = "object not on target at the end: " + ", ".join(f"{k}={v:.0f}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items())

    # ----- many trials ---------------------------------------------------------------------------------------------
    def run_trials(self, starts: Sequence[Dict[str, Any]], out_dir: str, place: Optional[Callable[[Dict[str, Any]], None]] = None,
                   home_between: bool = True) -> Dict[str, Any]:
        os.makedirs(out_dir, exist_ok=True)
        rows_path = os.path.join(out_dir, "trials.jsonl")
        results: List[Trial] = []
        with open(rows_path, "a") as f:
            for i, start in enumerate(starts):
                self.log(f"trial {i + 1}/{len(starts)} start {start}")
                if home_between:
                    self.p.home()
                if place is not None:
                    place(start)
                tr = self.run_trial(i, start)
                results.append(tr)
                self.log(f"  -> {'SUCCESS' if tr.success else 'fail'} stage {tr.stage_index}/{len(STAGES)} ({tr.stage}) in {tr.seconds:.1f} s"
                         + (f": {tr.failure}" if tr.failure else ""))
                f.write(json.dumps({**self.meta, **tr.row()}, default=_jsonable) + "\n")
                f.flush()
        summary = summarise(results)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump({**self.meta, **summary}, f, indent=1, default=_jsonable)
        return summary


def summarise(results: Sequence[Trial]) -> Dict[str, Any]:
    n = len(results)
    succ = sum(1 for t in results if t.success)
    stages = {s: sum(1 for t in results if t.stage_index > i) for i, s in enumerate(STAGES)}
    fails: Dict[str, int] = {}
    for t in results:
        if not t.success:
            key = (t.failure or "unknown").split(":")[0]
            fails[key] = fails.get(key, 0) + 1
    return {"trials": n, "successes": succ, "rate": succ / n if n else None, "stages_reached": stages, "failures": fails,
            "attempts_mean": float(np.mean([t.attempts for t in results])) if n else None,
            "seconds_mean": float(np.mean([t.seconds for t in results])) if n else None}


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)
