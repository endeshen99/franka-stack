"""Grasp generation: candidate gripper poses in the object's frame from its shape, filtered by the gripper opening,
the table and reachability; ranked narrow side first, then by the wrist turn from where the hand is."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .state import ObjectState, rot_z

OPENING_MAX = 0.075            # usable finger opening [m] (hand max 0.080; the demos opened to 0.079)
OPENING_MARGIN = 0.006         # each fingertip needs this much clearance to go down past the object
GRASP_Z_MIN = 0.015            # fingertip pad centre at least this far above the table
R_TOP_DOWN = np.diag([1.0, -1.0, -1.0])   # EE x along base x, fingers down (the yaw-0 home orientation)


@dataclass
class Grasp:
    name: str
    yaw_obj: float                      # EE yaw in the object frame [rad]
    z_obj: float                        # EE z above the object's origin (the table under it) [m]
    width_open: float                   # opening before closing [m]
    width_expected: float               # object width across the fingers [m]
    across: str                         # which object extent the fingers close across
    score: float = 0.0
    reachable: Optional[bool] = None
    info: Dict[str, Any] = field(default_factory=dict)

    def T_obj(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = rot_z(self.yaw_obj) @ R_TOP_DOWN
        T[:3, 3] = [0.0, 0.0, self.z_obj]
        return T

    def T_base(self, obj: ObjectState, dz: float = 0.0) -> np.ndarray:
        T = obj.T @ self.T_obj()
        T[2, 3] += dz
        return T

    def yaw_base(self, obj: ObjectState) -> float:
        return float(obj.yaw + self.yaw_obj)

    def as_dict(self, obj: Optional[ObjectState] = None) -> Dict[str, Any]:
        d = {"name": self.name, "yaw_obj_deg": math.degrees(self.yaw_obj), "z_obj": self.z_obj, "width_open": self.width_open,
             "width_expected": self.width_expected, "across": self.across, "score": self.score, "reachable": self.reachable, **self.info}
        if obj is not None:
            d["yaw_base_deg"] = math.degrees(self.yaw_base(obj))
            d["pos_base"] = [float(v) for v in self.T_base(obj)[:3, 3]]
        return d


def _wrap(a: float, period: float) -> float:
    return (a + period / 2) % period - period / 2


def grasp_height(height: float) -> float:
    """Fingertips straddling the object's middle, never closer than GRASP_Z_MIN to the table (the cube: 21 mm, as
    the demonstrations did)."""
    return max(height / 2 + 0.002, GRASP_Z_MIN)


def generate(obj: ObjectState, wrist_yaw: float, opening_max: float = OPENING_MAX) -> List[Grasp]:
    """Top-down candidates.  Box: across the narrower horizontal side first, both sides if they fit, each at the
    equivalent rotation nearest the current wrist yaw.  Upright cylinder / sphere: across the diameter at the
    current wrist yaw.  Nothing fits -> empty list (the caller flags the object)."""
    out: List[Grasp] = []
    z = grasp_height(obj.height)
    rel = wrist_yaw - obj.yaw                    # current wrist yaw in the object frame
    if obj.shape == "box":
        sx, sy = float(obj.size[0]), float(obj.size[1])
        # fingers close along the EE y axis; EE y || object y when yaw_obj = 0 -> closes across the y extent
        sides = [("y", 2 * sy, 0.0), ("x", 2 * sx, math.pi / 2)]
        sides.sort(key=lambda s: s[1])
        for axis, width, yaw0 in sides:
            if width + 2 * OPENING_MARGIN > opening_max:
                continue
            yaw = yaw0 + math.pi * round((rel - yaw0) / math.pi)      # the 180-degree equivalent nearest the wrist
            w_open = min(opening_max, width + 2 * OPENING_MARGIN + 0.008)
            g = Grasp(f"top_across_{axis}", yaw, z, w_open, width, axis,
                      info={"turn_deg": abs(math.degrees(_wrap(yaw - rel, 2 * math.pi)))})
            out.append(g)
    elif obj.shape in ("cylinder", "sphere"):
        width = 2 * float(obj.size[0])
        if width + 2 * OPENING_MARGIN <= opening_max:
            out.append(Grasp("top_across_diameter", rel, z, min(opening_max, width + 2 * OPENING_MARGIN + 0.008), width, "diameter",
                             info={"turn_deg": 0.0}))
    for i, g in enumerate(out):
        g.score = -(i * 10.0 + g.info.get("turn_deg", 0.0) / 90.0)     # order preserved, small turns preferred
    return out


class Reachability:
    """IK on the sim model (the twin's kinematics are the arm's) for a candidate's grasp and pre-grasp poses, plus
    the server's workspace box.  Built lazily: the model takes a second to load."""

    def __init__(self, box: Optional[Dict[str, Any]] = None) -> None:
        self.box = box
        self._sim = None

    def _model(self):
        if self._sim is None:
            from sim.sim_robot import SimRobot
            self._sim = SimRobot(verbose=False)
        return self._sim

    def in_box(self, p: np.ndarray) -> bool:
        b = self.box
        if not b:
            return True
        lo, hi = b.get("lo"), b.get("hi")
        if lo is None or hi is None:
            return True
        return bool(np.all(p[:2] >= np.asarray(lo[:2]) - 1e-9) and np.all(p[:2] <= np.asarray(hi[:2]) + 1e-9) and p[2] <= hi[2] + 1e-9)

    def ok(self, T: np.ndarray) -> bool:
        if not self.in_box(T[:3, 3]):
            return False
        try:
            self._model().solve_ik(T, iters=300)
            return True
        except ValueError:
            return False


def filter_reachable(grasps: Sequence[Grasp], obj: ObjectState, reach: Reachability, pre_dz: float = 0.10) -> List[Grasp]:
    keep = []
    for g in grasps:
        g.reachable = reach.ok(g.T_base(obj)) and reach.ok(g.T_base(obj, pre_dz))
        if g.reachable:
            keep.append(g)
    return keep
