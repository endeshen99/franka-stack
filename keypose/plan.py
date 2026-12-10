"""Plans as data: a list of key-pose records plus a goal, a stage ladder, a retry rule and a clearance height.

Frames: ``grasp`` (the chosen grasp pose in the base frame, offsets in base axes), ``target`` (the place point with
the grasp's orientation; ``"object": NAME`` makes the place point that object's top centre), ``object`` (an EE pose
in the named object's yaw-only frame, offsets in object axes, ``"anchor": "top"`` to measure from its top surface),
``current``, ``base``.  Motions: ``free`` (via the clearance height), ``straight``, ``contact`` (creep along
``direction`` until force or stall), ``path`` (a waypoint path round the resolved pose: ``spiral`` or ``waypoints``).
Distances, speeds and tolerances are starting values shaped on the demonstrations of 2026-12-03 (travel 16-20 cm/s,
descent 9 cm/s, lift 17 cm/s; scripts/sim_expert.py has the measurements); tune them.  ``keypose/plans/`` holds the
JSON forms (the cube plan, a press, a place-on-object, a spiral path)."""
from __future__ import annotations

import copy
import json
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np

from .grasps import Grasp, R_TOP_DOWN
from .state import ObjectState, WorldState, rot_z

PLANS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plans")
STAGES = ["reached", "grasped", "lifted", "carried", "placed", "released"]      # the pick-and-place ladder

# the top-down pick-and-place (brief table, 2026-12-09); ``stage`` is the ladder rung the step completes
CUBE_PICK_PLACE: Dict[str, Any] = {
    "name": "pick_place_top_down",
    "instruction": "Pick up the small orange cube and place it on the black tape mark.",
    "goal": {"check": "object_on_target", "tol_m": 0.02},
    "stages": STAGES,
    "retry": {"through_stage": "lifted", "max_attempts": 3, "backoff_m": 0.10},   # grasp attempts: steps up to this stage, next candidate after a failed check
    "clearance_m": 0.15,                                                             # free moves travel at least this high (raised above the tallest object)
    "steps": [
        {"name": "pre_grasp", "frame": "grasp", "offset": [0, 0, 0.10], "gripper": "open", "motion": "free", "speed": 0.18,
         "tolerance_m": 0.008, "check": "pose_reached", "stage": "reached"},
        {"name": "grasp_pose", "frame": "grasp", "offset": [0, 0, 0], "gripper": "keep", "motion": "straight", "speed": 0.09,
         "tolerance_m": 0.005, "check": "pose_reached"},
        {"name": "close", "frame": None, "gripper": "close", "motion": None, "check": "width_matches", "stage": "grasped",
         "params": {"tol_m": 0.010}},
        {"name": "lift", "frame": "grasp", "offset": [0, 0, 0.10], "gripper": "keep", "motion": "straight", "speed": 0.17,
         "tolerance_m": 0.010, "check": "width_unchanged", "stage": "lifted", "params": {"tol_m": 0.006}},
        {"name": "pre_place", "frame": "target", "offset": [0, 0, 0.10], "gripper": "keep", "motion": "free", "speed": 0.20,
         "tolerance_m": 0.010, "check": "pose_reached", "stage": "carried"},
        {"name": "lower", "frame": "target", "motion": "contact", "direction": [0, 0, -1], "force_limit": 4.0, "max_distance": 0.12,
         "speed": 0.03, "gripper": "keep", "check": "contact_height", "stage": "placed", "params": {"tol_m": 0.02}},
        {"name": "release", "frame": None, "gripper": "release", "motion": None, "check": "width_open", "stage": "released",
         "params": {"min_m": 0.06}},
        {"name": "retreat", "frame": "current", "offset": [0, 0, 0.10], "gripper": "keep", "motion": "straight", "speed": 0.18,
         "tolerance_m": 0.015, "check": "pose_reached"},
    ],
}


def load_plan(path: Optional[str]) -> Dict[str, Any]:
    """None -> the built-in cube plan; a name -> keypose/plans/<name>.json; else a path."""
    if not path:
        return copy.deepcopy(CUBE_PICK_PLACE)
    if not os.path.exists(path) and os.path.exists(os.path.join(PLANS_DIR, path + ".json")):
        path = os.path.join(PLANS_DIR, path + ".json")
    with open(path) as f:
        plan = json.load(f)
    plan.setdefault("stages", STAGES)
    for s in plan["steps"]:
        s.setdefault("frame", None)
        s.setdefault("motion", None)
    return plan


def plan_stages(plan: Dict[str, Any]) -> List[str]:
    return list(plan.get("stages") or STAGES)


def needs_grasp(plan: Dict[str, Any]) -> bool:
    return any(s.get("frame") == "grasp" or s.get("gripper") == "close" and s.get("check") in ("width_matches",) for s in plan["steps"])


def _orientation(step: Dict[str, Any], obj: ObjectState, grasp: Optional[Grasp], o: ObjectState) -> np.ndarray:
    """Holding something: keep the grasp orientation (no twist with the load) unless the step says otherwise;
    otherwise top-down aligned with the frame object's yaw plus the step's ``yaw_deg``."""
    if grasp is not None and step.get("orientation", "grasp") == "grasp":
        return grasp.T_base(obj)[:3, :3]
    return rot_z(o.yaw + math.radians(float(step.get("yaw_deg", 0.0)))) @ R_TOP_DOWN


def resolve(step: Dict[str, Any], world: WorldState, obj: ObjectState, grasp: Optional[Grasp], T_current: np.ndarray) -> Optional[np.ndarray]:
    """The step's base-frame EE target (None for gripper-only steps)."""
    frame = step.get("frame")
    if frame is None:
        return None
    off = np.asarray(step.get("offset", [0, 0, 0]), dtype=float)
    T = np.eye(4)
    if frame == "grasp":
        if grasp is None:
            raise ValueError(f"step {step['name']!r} uses the grasp frame but the plan holds nothing")
        T = grasp.T_base(obj)
        T[:3, 3] += off
        return T
    if frame == "target":
        if step.get("object"):
            o = world.obj(step["object"])
            place = np.array([o.pos[0], o.pos[1], o.top_z])          # the held object's bottom lands on that object's top
        else:
            o, place = obj, world.target
        T[:3, :3] = _orientation(step, obj, grasp, o)
        T[:3, 3] = place + np.array([0.0, 0.0, grasp.z_obj if grasp is not None else 0.0]) + off
        return T
    if frame == "object":
        o = world.obj(step["object"]) if step.get("object") else obj
        T[:3, :3] = _orientation(step, obj, grasp, o)
        anchor = np.array([0.0, 0.0, o.height]) if step.get("anchor", "base") == "top" else np.zeros(3)
        T[:3, 3] = o.T[:3, 3] + anchor + rot_z(o.yaw) @ off          # from the object's bottom (wherever it rests)
        return T
    if frame == "current":
        T = T_current.copy()
        T[:3, 3] += off
        return T
    if frame == "base":
        T[:3, :3] = grasp.T_base(obj)[:3, :3] if grasp is not None else R_TOP_DOWN
        T[:3, 3] = off
        return T
    raise ValueError(f"unknown frame {frame!r}")


def path_offsets(spec: Dict[str, Any]) -> List[np.ndarray]:
    """Base-axis offsets of a path round the step's resolved pose.  ``spiral``: r0 -> r1 over ``turns`` from
    ``start_deg`` (r0 == r1 is an arc), climbing ``dz`` in all; ``waypoints``: the listed offsets."""
    kind = spec.get("type", "waypoints")
    if kind == "waypoints":
        return [np.asarray(p, dtype=float) for p in spec["points"]]
    if kind == "spiral":
        turns, r0, r1 = float(spec.get("turns", 1.0)), float(spec.get("r0", 0.0)), float(spec.get("r1", 0.03))
        n = max(2, int(round(float(spec.get("points_per_turn", 24)) * max(turns, 1e-6))))
        a0, dz = math.radians(float(spec.get("start_deg", 0.0))), float(spec.get("dz", 0.0))
        out = []
        for k in range(n + 1):
            s = k / n
            r, a = r0 + (r1 - r0) * s, a0 + 2 * math.pi * turns * s
            out.append(np.array([r * math.cos(a), r * math.sin(a), dz * s]))
        return out
    raise ValueError(f"unknown path type {kind!r}")


def resolve_path(step: Dict[str, Any], world: WorldState, obj: ObjectState, grasp: Optional[Grasp], T_current: np.ndarray) -> List[np.ndarray]:
    T0 = resolve(step, world, obj, grasp, T_current)
    out = []
    for off in path_offsets(step["path"]):
        T = T0.copy()
        T[:3, 3] += off
        out.append(T)
    return out


def expected_contact_z(world: WorldState, obj: ObjectState, grasp: Grasp) -> float:
    """Where the lowering onto the target should stop: the held object's bottom meets the table, so the EE sits
    grasp.z_obj above the table at the target (the general form is ``resolve(step)[2, 3]``)."""
    return float(world.target[2] + grasp.z_obj)


def describe(plan: Dict[str, Any]) -> str:
    rows = []
    for i, s in enumerate(plan["steps"], 1):
        frame = (s.get("frame") or "-") + (f"[{s['object']}]" if s.get("object") else "")
        rows.append(f"{i:2d} {s['name']:<11} frame={frame:<14} offset={s.get('offset', '-')!s:<16} gripper={s.get('gripper', 'keep'):<7} "
                    f"motion={s.get('motion') or '-':<9} check={s.get('check', '-'):<16} stage={s.get('stage', '-')}")
    return "\n".join(rows)
