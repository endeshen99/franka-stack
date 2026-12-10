"""Per-step checks and the task success rule, computed from state (and the primitive's own report)."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .state import ObjectState, WorldState

Check = Callable[[Dict[str, Any], Dict[str, Any]], Tuple[bool, Dict[str, Any]]]
# a check gets the step's params merged with the runner's context: world, robot (RobotState after the step), result
# (the primitive's report), held_width (after the grasp), expected (contact z), obj, grasp


def pose_reached(p: Dict[str, Any], c: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    r = c["result"]
    return bool(r.get("reached")), {"pos_err_mm": 1000 * r.get("pos_err_m", float("nan")), "ang_err_deg": r.get("ang_err_deg")}


def width_matches(p: Dict[str, Any], c: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    w, exp = float(c["robot"].width), float(c["grasp"].width_expected)
    tol = float(p.get("tol_m", 0.008))
    ok = w > 0.004 and abs(w - exp) <= tol
    return ok, {"width_mm": 1000 * w, "expected_mm": 1000 * exp, "closed_on_nothing": w <= 0.004}


def width_unchanged(p: Dict[str, Any], c: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    w, held = float(c["robot"].width), c.get("held_width")
    tol = float(p.get("tol_m", 0.005))
    ok = held is not None and abs(w - held) <= tol and w > 0.004
    return ok, {"width_mm": 1000 * w, "held_mm": None if held is None else 1000 * held}


def contact_height(p: Dict[str, Any], c: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    r = c["result"]
    z, exp = float(c["robot"].p[2]), float(c["expected"])
    tol = float(p.get("tol_m", 0.015))
    ok = bool(r.get("contact")) and abs(z - exp) <= tol
    return ok, {"contact": r.get("contact"), "why": r.get("why"), "z_mm": 1000 * z, "expected_mm": 1000 * exp, "dz_mm": 1000 * (z - exp)}


def width_open(p: Dict[str, Any], c: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    w = float(c["robot"].width)
    return w >= float(p.get("min_m", 0.06)), {"width_mm": 1000 * w}


def contact(p: Dict[str, Any], c: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Something was met before the travel ran out (a press whose stop height is not known in advance)."""
    r = c["result"]
    return bool(r.get("contact")), {"contact": r.get("contact"), "why": r.get("why"), "travel_mm": 1000 * r.get("travel_m", 0.0), "force_n": r.get("force_n")}


CHECKS: Dict[str, Check] = {"pose_reached": pose_reached, "width_matches": width_matches, "width_unchanged": width_unchanged,
                            "contact_height": contact_height, "contact": contact, "width_open": width_open, "none": lambda p, c: (True, {})}


def object_on_target(world: WorldState, obj: ObjectState, tol_m: float = 0.02, z_tol: float = 0.02) -> Tuple[Optional[bool], Dict[str, Any]]:
    """The bench's rule (bench/franka_bench/embodiment.py): the object's centre within ``tol_m`` of the target per
    axis, resting on the table (not lifted, not fallen), fingers open.  None when the object pose is not live
    (the arm without a live source: the operator judges)."""
    if obj.source != "sim" and obj.source != "live":
        return None, {"reason": "object pose not observed after the place"}
    d = np.abs(obj.pos[:2] - world.target[:2])
    lift = float(obj.extra.get("lift", 0.0))
    tilt = float(obj.extra.get("tilt_deg", 0.0))
    released = world.robot.width >= 0.05
    ok = bool(np.all(d <= tol_m) and -0.005 <= lift <= z_tol and tilt < 20.0 and released)
    return ok, {"dx_mm": 1000 * float(d[0]), "dy_mm": 1000 * float(d[1]), "lift_mm": 1000 * lift, "tilt_deg": tilt, "released": released}


def object_on_object(world: WorldState, obj: ObjectState, on: str, tol_m: float = 0.02, z_tol: float = 0.02) -> Tuple[Optional[bool], Dict[str, Any]]:
    """The object rests on top of object ``on``: centres within ``tol_m`` per axis, its bottom at the other's top
    (within ``z_tol``), upright, fingers open.  None when the object pose is not observed."""
    if obj.source not in ("sim", "live"):
        return None, {"reason": "object pose not observed after the place"}
    base = world.obj(on)
    d = np.abs(obj.pos[:2] - base.pos[:2])
    lift = float(obj.extra.get("lift", 0.0))                     # bottom above the table under it
    dz = lift - (base.top_z - obj.pos[2])
    tilt = float(obj.extra.get("tilt_deg", 0.0))
    released = world.robot.width >= 0.05
    ok = bool(np.all(d <= tol_m) and abs(dz) <= z_tol and tilt < 20.0 and released)
    return ok, {"dx_mm": 1000 * float(d[0]), "dy_mm": 1000 * float(d[1]), "dz_mm": 1000 * dz, "tilt_deg": tilt, "released": released, "on": on}


def goal(plan: Dict[str, Any], world: WorldState, obj: ObjectState, steps: Sequence[Dict[str, Any]]) -> Tuple[Optional[bool], Dict[str, Any]]:
    """The plan's success rule.  ``object_on_target`` (the bench rule), ``object_on_object`` (``on``: the supporting
    object), ``steps_ok`` (every step's check passed: a press has no object to observe), ``none`` (the operator judges)."""
    g = plan.get("goal") or {"check": "none"}
    kind = g.get("check", "none")
    if kind == "object_on_target":
        return object_on_target(world, obj, tol_m=float(g.get("tol_m", 0.02)), z_tol=float(g.get("z_tol", 0.02)))
    if kind == "object_on_object":
        return object_on_object(world, obj, g["on"], tol_m=float(g.get("tol_m", 0.02)), z_tol=float(g.get("z_tol", 0.02)))
    if kind == "steps_ok":
        bad = [s["step"] for s in steps if not s["ok"]]
        return not bad, {"failed_steps": bad}
    return None, {"reason": "no success rule in the plan: the operator judges"}
