"""Plans as data: a list of key-pose records plus a goal.  Frames: ``grasp`` (the chosen grasp pose in the base
frame, offsets in base axes), ``target`` (the place point on the table with the grasp's orientation), ``base``.
Distances, speeds and tolerances are starting values shaped on the demonstrations of 2026-12-03 (travel 16-20 cm/s,
descent 9 cm/s, lift 17 cm/s; scripts/sim_expert.py has the measurements); tune them."""
from __future__ import annotations

import copy
import json
import math
from typing import Any, Dict, List, Optional

import numpy as np

from .grasps import Grasp
from .state import ObjectState, WorldState

STAGES = ["reached", "grasped", "lifted", "carried", "placed", "released"]

# the top-down pick-and-place (brief table, 2026-12-09); ``stage`` is the ladder rung the step completes
CUBE_PICK_PLACE: Dict[str, Any] = {
    "name": "pick_place_top_down",
    "instruction": "Pick up the small orange cube and place it on the black tape mark.",
    "goal": {"check": "object_on_target", "tol_m": 0.02},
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
    if not path:
        return copy.deepcopy(CUBE_PICK_PLACE)
    with open(path) as f:
        return json.load(f)


def resolve(step: Dict[str, Any], world: WorldState, obj: ObjectState, grasp: Grasp, T_current: np.ndarray) -> Optional[np.ndarray]:
    """The step's base-frame EE target (None for gripper-only steps)."""
    frame = step.get("frame")
    if frame is None:
        return None
    off = np.asarray(step.get("offset", [0, 0, 0]), dtype=float)
    if frame == "grasp":
        T = grasp.T_base(obj)
        T[:3, 3] += off
        return T
    if frame == "target":
        T = grasp.T_base(obj)                     # keep the grasp orientation while carrying (no twist with the load)
        T[:3, 3] = world.target + np.array([0.0, 0.0, grasp.z_obj]) + off
        return T
    if frame == "current":
        T = T_current.copy()
        T[:3, 3] += off
        return T
    if frame == "base":
        T = np.eye(4)
        T[:3, :3] = grasp.T_base(obj)[:3, :3]
        T[:3, 3] = off
        return T
    raise ValueError(f"unknown frame {frame!r}")


def expected_contact_z(world: WorldState, obj: ObjectState, grasp: Grasp) -> float:
    """Where the lowering should stop: the held object's bottom meets the table, so the EE sits grasp.z_obj
    above the table at the target."""
    return float(world.target[2] + grasp.z_obj)


def describe(plan: Dict[str, Any]) -> str:
    rows = []
    for i, s in enumerate(plan["steps"], 1):
        rows.append(f"{i:2d} {s['name']:<11} frame={s.get('frame') or '-':<8} offset={s.get('offset', '-')!s:<16} gripper={s.get('gripper', 'keep'):<7} "
                    f"motion={s.get('motion') or '-':<9} check={s.get('check', '-'):<16} stage={s.get('stage', '-')}")
    return "\n".join(rows)
