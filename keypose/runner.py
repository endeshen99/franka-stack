"""Execute a plan over start states: stage scoring, one log row per trial, episode recording through the server,
the next grasp candidate after a failed grasp, and chains of plans (one stage after another, a check between)."""
from __future__ import annotations

import json
import math
import os
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from . import checks as C
from .grasps import Grasp, Reachability, filter_reachable, generate
from .plan import STAGES, needs_grasp, plan_stages, resolve, resolve_path
from .primitives import GRIPPER_OPEN_WIDTH, Primitives
from .state import ObjectState, StateQuery, WorldState

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEARANCE_MARGIN = 0.05        # free moves keep the hand (or what it holds) at least this far above the tallest object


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
    plan: Optional[str] = None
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
    clearance_m: Optional[float] = None
    episode: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def row(self) -> Dict[str, Any]:
        return self.__dict__.copy()


class Runner:
    def __init__(self, prims: Primitives, query: StateQuery, plan: Dict[str, Any], object_name: Optional[str] = None,
                 log: Optional[Callable[[str], None]] = None, reach: Optional[Reachability] = None, max_grasp_attempts: Optional[int] = None,
                 record: Optional[str] = None, controller: str = "keypose", tag: Optional[str] = None, start_state: str = "reset") -> None:
        self.p, self.q, self.plan = prims, query, plan
        self.object_name = object_name or plan.get("object")
        self.log = log or (lambda s: print(s, flush=True))
        self.reach = reach
        self.stages = plan_stages(plan)
        self.retry = plan.get("retry") or {}
        self.max_attempts = int(max_grasp_attempts if max_grasp_attempts is not None else self.retry.get("max_attempts", 3))
        self.record = record
        self.start_state = start_state
        self.meta = {"controller": controller, "plan": plan.get("name"), "code": git_sha(), "tag": tag, "backend": "sim" if prims.sim else "real"}

    # ----- one trial -------------------------------------------------------------------------------------------------
    def run_trial(self, index: int = 0, start: Optional[Dict[str, Any]] = None) -> Trial:
        tr = Trial(index=index, start=start or {}, plan=self.plan.get("name"))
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

    def _execute(self, step: Dict[str, Any], world: WorldState, obj: ObjectState, grasp: Optional[Grasp], ctx: Dict[str, Any]) -> Dict[str, Any]:
        motion = step.get("motion")
        T_cur = self.p._ref()
        result: Dict[str, Any] = {}
        if motion == "contact":
            T_exp = resolve(step, world, obj, grasp, T_cur)
            ctx["expected"] = float(T_exp[2, 3])          # where the creep should stop (the contact_height check)
            result = self.p.move_until_contact(step.get("direction", [0, 0, -1]), float(step.get("force_limit", 4.0)),
                                               float(step.get("max_distance", 0.12)), float(step.get("speed", 0.03)))
        elif motion in ("free", "straight"):
            T = resolve(step, world, obj, grasp, T_cur)
            tol = float(step.get("tolerance_m", 0.01))
            if motion == "free":
                result = self.p.move_to(T, speed=float(step.get("speed", 0.16)), tol_m=tol)
            else:
                result = self.p.move_straight(T, speed=float(step.get("speed", 0.10)), tol_m=tol)
        elif motion == "path":
            path = resolve_path(step, world, obj, grasp, T_cur)
            result = self.p.follow(path, speed=float(step.get("speed", 0.08)), tol_m=float(step.get("tolerance_m", 0.01)))
        elif motion is not None:
            raise ValueError(f"unknown motion {motion!r} in step {step['name']!r}")
        g = step.get("gripper", "keep")
        if g == "open":
            w_open = grasp.width_open if grasp is not None else GRIPPER_OPEN_WIDTH
            if self.p.state().width < w_open - 0.005:
                self.p.release(w_open)
        elif g == "close":
            ctx["held_width"] = self.p.grasp()
            self.p.tick(0.2)
        elif g == "release":
            self.p.release()
            self.p.tick(0.3)
        return result

    def _set_clearance(self, world: WorldState, hold_below: float) -> float:
        """The plan's clearance height, raised so the hand (and what hangs ``hold_below`` under it) passes the
        tallest object; capped under the server's workspace box."""
        z = float(self.plan.get("clearance_m", 0.15))
        tops = [o.top_z for o in world.objects.values()]
        if tops:
            z = max(z, max(tops) + hold_below + CLEARANCE_MARGIN)
        hi = (self.p.box or {}).get("hi")
        if hi is not None and z > float(hi[2]) - 0.02:
            self.log(f"  clearance {z:.3f} m exceeds the workspace box: capped at {float(hi[2]) - 0.02:.3f}")
            z = float(hi[2]) - 0.02
        self.p.clearance_z = z
        return z

    def _stage_done(self, step: Dict[str, Any], stage_i: int) -> int:
        st = step.get("stage")
        return max(stage_i, self.stages.index(st) + 1) if st in self.stages else stage_i

    def _run(self, tr: Trial) -> None:
        if self.record:
            self.p.call("record_start", task=self.plan.get("instruction", self.plan.get("name", "keypose")), subtask=self.plan.get("subtask", self.plan.get("name")),
                        source=self.meta["controller"], start_state=self.start_state,
                        note=f"keypose trial {tr.index} start {json.dumps(tr.start)}", extra={"keypose": self.meta, "trial": tr.index, "start": tr.start})
        self.q.refresh()
        world = self.q.query()
        obj = world.obj(self.object_name)
        tr.object_start = obj.as_dict()
        if obj.source == "sim" and float(obj.extra.get("tilt_deg", 0.0)) > 20.0:
            tr.failure = f"object tilted {obj.extra['tilt_deg']:.0f} deg at the start"
            return
        cands: List[Optional[Grasp]] = [None]
        if needs_grasp(self.plan):
            cands = list(generate(obj, world.robot.yaw))
            if self.reach is not None:
                cands = filter_reachable(cands, obj, self.reach)
            if not cands:
                tr.failure = "no grasp candidate fits (opening / reachability / obstruction)"
                self.log(f"  {tr.failure}: object {obj.shape} size {np.round(obj.size, 3).tolist()} at {np.round(obj.pos, 3).tolist()}")
                return
        tr.clearance_m = self._set_clearance(world, max([g.z_obj for g in cands if g is not None] or [0.02]))
        steps = self.plan["steps"]
        through = self.retry.get("through_stage") if cands[0] is not None else None
        i_end = next((i for i, s in enumerate(steps) if s.get("stage") == through), -1) if through else -1
        first, rest = steps[: i_end + 1], steps[i_end + 1:]
        n_att = min(len(cands), self.max_attempts) if i_end >= 0 else 1
        ctx: Dict[str, Any] = {"world": world, "obj": obj}
        stage_i = 0
        grasp = cands[0]
        # the grasp attempts: steps through the retry stage, with the next candidate after a failed check
        for attempt, grasp in enumerate(cands[:n_att], 1):
            tr.attempts = attempt
            ctx["grasp"] = grasp
            if grasp is not None:
                tr.grasp = grasp.as_dict(obj)
                self.log(f"  grasp {grasp.name} yaw {math.degrees(grasp.yaw_base(obj)):.0f} deg, expect {1000 * grasp.width_expected:.0f} mm"
                         + (f" (attempt {attempt})" if attempt > 1 else ""))
            failed_at = None
            for step in first:
                ctx["result"] = self._execute(step, world, obj, grasp, ctx)
                ctx["robot"] = self.p.state()
                rec = self._step_check(step, ctx)
                tr.steps.append(rec)
                if not rec["ok"]:
                    failed_at = step
                    break
                stage_i = self._stage_done(step, stage_i)
            if failed_at is None:
                break
            tr.failure = f"{failed_at['name']}: {failed_at.get('check')} failed"
            more = attempt < n_att
            self.log(f"  {tr.failure}; releasing and retrying" if more else f"  {tr.failure}")
            # recover for the next candidate: open, back up above the grasp, re-read the object
            self.p.release(grasp.width_open)
            T_up = self.p._ref().copy(); T_up[2, 3] = grasp.T_base(obj)[2, 3] + float(self.retry.get("backoff_m", 0.10))
            self.p.move_straight(T_up, speed=0.12, tol_m=0.02)
            if more:
                self.q.refresh()
                world = self.q.query()
                obj = world.obj(self.object_name)
                ctx["world"], ctx["obj"] = world, obj
                stage_i = min(stage_i, 1)
        else:
            tr.stage_index, tr.stage = stage_i, (self.stages[stage_i - 1] if stage_i else None)
            return
        tr.failure = None
        # the rest: carry, lower, release, retreat (or the whole plan when nothing is grasped)
        for step in rest:
            ctx["result"] = self._execute(step, world, obj, grasp, ctx)
            ctx["robot"] = self.p.state()
            rec = self._step_check(step, ctx)
            tr.steps.append(rec)
            if rec["ok"]:
                stage_i = self._stage_done(step, stage_i)
            else:
                tr.failure = f"{step['name']}: {step.get('check')} failed"
                if step.get("stage") in ("placed", "released"):
                    continue                     # finish the retreat anyway; success is judged from the object
                break
        tr.stage_index, tr.stage = stage_i, (self.stages[stage_i - 1] if stage_i else None)
        self.p.tick(0.5)
        world_end = self.q.query()
        obj_end = world_end.obj(self.object_name)
        tr.object_end = obj_end.as_dict() | {"extra": obj_end.extra}
        ok, info = C.goal(self.plan, world_end, obj_end, tr.steps)
        tr.final = info
        tr.success = ok
        if ok:
            tr.stage_index, tr.stage = len(self.stages), self.stages[-1]
        elif ok is False and tr.failure is None:
            tr.failure = "goal not met at the end: " + ", ".join(f"{k}={v:.0f}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items())

    # ----- many trials ---------------------------------------------------------------------------------------------
    def run_trials(self, starts: Sequence[Dict[str, Any]], out_dir: str, place: Optional[Callable[[Dict[str, Any]], None]] = None,
                   home_between: bool = True) -> Dict[str, Any]:
        return _run_many(self, starts, out_dir, place, home_between)


class Chain:
    """Plans in sequence (the pour-over's stages): each starts only after the previous one's goal passed.  One row
    per chain with the per-plan trials; recording brackets each plan as its own episode, the first ``reset`` and
    the rest ``continued`` (the recorder's convention for chained subtasks)."""

    def __init__(self, prims: Primitives, query: StateQuery, plans: Sequence[Dict[str, Any]], log: Optional[Callable[[str], None]] = None,
                 reach: Optional[Reachability] = None, record: Optional[str] = None, controller: str = "keypose", tag: Optional[str] = None) -> None:
        self.p, self.q = prims, query
        self.log = log or (lambda s: print(s, flush=True))
        self.runners = [Runner(prims, query, pl, log=self.log, reach=reach, record=record, controller=controller, tag=tag,
                               start_state="reset" if i == 0 else "continued") for i, pl in enumerate(plans)]
        self.stages = [f"{r.plan.get('name')}:{s}" for r in self.runners for s in r.stages]
        self.meta = {**self.runners[0].meta, "plan": "+".join(r.plan.get("name", "?") for r in self.runners), "chain": [r.plan.get("name") for r in self.runners]}

    def run_trial(self, index: int = 0, start: Optional[Dict[str, Any]] = None) -> Trial:
        tr = Trial(index=index, start=start or {}, plan=self.meta["plan"])
        t0 = time.time()
        parts: List[Dict[str, Any]] = []
        offset = 0
        for k, r in enumerate(self.runners):
            self.log(f"  [{k + 1}/{len(self.runners)}] {r.plan.get('name')}")
            sub = r.run_trial(index, start)
            parts.append(sub.row())
            tr.stage_index = offset + sub.stage_index
            tr.stage = self.stages[tr.stage_index - 1] if tr.stage_index else None
            tr.attempts += sub.attempts
            if sub.success is False or sub.error or (sub.success is None and sub.failure):
                tr.failure = f"{r.plan.get('name')}: {sub.failure or sub.error}"
                tr.success = False
                break
            offset += len(r.stages)
        else:
            tr.success = all(p["success"] for p in parts) if all(p["success"] is not None for p in parts) else None
        tr.final = {"plans": parts}
        tr.steps = [s for p in parts for s in p["steps"]]
        tr.seconds = time.time() - t0
        return tr

    def run_trials(self, starts: Sequence[Dict[str, Any]], out_dir: str, place: Optional[Callable[[Dict[str, Any]], None]] = None,
                   home_between: bool = True) -> Dict[str, Any]:
        return _run_many(self, starts, out_dir, place, home_between)


def _run_many(runner, starts: Sequence[Dict[str, Any]], out_dir: str, place, home_between: bool) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    rows_path = os.path.join(out_dir, "trials.jsonl")
    results: List[Trial] = []
    with open(rows_path, "a") as f:
        for i, start in enumerate(starts):
            runner.log(f"trial {i + 1}/{len(starts)} start {start}")
            if home_between:
                runner.p.home()
            if place is not None:
                place(start)
            tr = runner.run_trial(i, start)
            results.append(tr)
            runner.log(f"  -> {'SUCCESS' if tr.success else 'fail' if tr.success is False else 'done (operator judges)'} "
                       f"stage {tr.stage_index}/{len(runner.stages)} ({tr.stage}) in {tr.seconds:.1f} s" + (f": {tr.failure}" if tr.failure else ""))
            f.write(json.dumps({**runner.meta, **tr.row()}, default=_jsonable) + "\n")
            f.flush()
    summary = summarise(results, runner.stages)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({**runner.meta, **summary}, f, indent=1, default=_jsonable)
    return summary


def summarise(results: Sequence[Trial], stages: Sequence[str] = STAGES) -> Dict[str, Any]:
    n = len(results)
    succ = sum(1 for t in results if t.success)
    st = {s: sum(1 for t in results if t.stage_index > i) for i, s in enumerate(stages)}
    fails: Dict[str, int] = {}
    for t in results:
        if not t.success:
            key = (t.failure or "unknown").split(":")[0]
            fails[key] = fails.get(key, 0) + 1
    return {"trials": n, "successes": succ, "rate": succ / n if n else None, "stages_reached": st, "failures": fails,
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
