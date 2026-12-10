"""Grasp generation: candidate gripper poses in the object's frame from its shape (or its parts), filtered by the
gripper opening, the table, what the hand would hit, and reachability; ranked part order, narrow side first, then
the wrist turn from where the hand is.  All candidates are top-down (fingers pointing down); a part lets a grasp sit
off the object's centre (a handle tab, a kettle's handle arch)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .state import ObjectState, quat_wxyz_to_matrix, rot_z, yaw_of

OPENING_MAX = 0.075            # usable finger opening [m] (hand max 0.080; the demos opened to 0.079)
OPENING_MARGIN = 0.006         # each fingertip needs this much clearance to go down past the object
GRASP_Z_MIN = 0.015            # fingertip pad centre at least this far above the table
FINGER_LEN = 0.045             # fingertip pad centre to the hand body [m], approximate: a taller neighbour within reach hits the hand
HAND_REACH = 0.06              # the hand body extends about this far from the grasp point horizontally [m]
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
    xy_obj: Tuple[float, float] = (0.0, 0.0)   # grasp point in the object frame (off-centre for a part)
    part: Optional[str] = None
    info: Dict[str, Any] = field(default_factory=dict)

    def T_obj(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = rot_z(self.yaw_obj) @ R_TOP_DOWN
        T[:3, 3] = [self.xy_obj[0], self.xy_obj[1], self.z_obj]
        return T

    def T_base(self, obj: ObjectState, dz: float = 0.0) -> np.ndarray:
        T = obj.T @ self.T_obj()
        T[2, 3] += dz
        return T

    def yaw_base(self, obj: ObjectState) -> float:
        return float(obj.yaw + self.yaw_obj)

    def as_dict(self, obj: Optional[ObjectState] = None) -> Dict[str, Any]:
        d = {"name": self.name, "yaw_obj_deg": math.degrees(self.yaw_obj), "z_obj": self.z_obj, "xy_obj": list(self.xy_obj), "part": self.part,
             "width_open": self.width_open, "width_expected": self.width_expected, "across": self.across, "score": self.score,
             "reachable": self.reachable, **self.info}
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


def part_top(part: Dict[str, Any]) -> float:
    """Top of a part above the object origin (yaw-only parts; a tilted part is approximated by its centre + half height)."""
    size, z = part["size"], float(part["pos"][2])
    if part["type"] == "box":
        return z + float(size[2])
    if part["type"] == "cylinder":
        return z + float(size[1])
    return z + float(size[0])


def _footprint_radius(part: Dict[str, Any]) -> float:
    size = part["size"]
    return float(np.hypot(size[0], size[1])) if part["type"] == "box" else float(size[0])


def _obstructed(part_i: int, parts: Sequence[Dict[str, Any]], xy: np.ndarray, z: float) -> Optional[str]:
    """Another part whose top rises above the hand body's bottom and whose wall comes within the hand's reach of the
    grasp point (a handle low on a tall body): the hand would hit it on the way down."""
    for j, p in enumerate(parts):
        if j == part_i:
            continue
        gap = float(np.hypot(*(np.asarray(p["pos"][:2], dtype=float) - xy))) - _footprint_radius(p)
        if part_top(p) > z + FINGER_LEN and gap < HAND_REACH:
            return p.get("name", f"part{j}")
    return None


def generate(obj: ObjectState, wrist_yaw: float, opening_max: float = OPENING_MAX) -> List[Grasp]:
    """Top-down candidates over the object's parts (the whole object when it has none).  Box part: across the
    narrower horizontal side first, both sides if they fit, each at the equivalent rotation nearest the current wrist
    yaw.  Upright cylinder / sphere part: across the diameter at the current wrist yaw.  A part the hand cannot
    reach down to (a taller neighbour under the hand body) is skipped.  Nothing fits -> empty list (the caller flags
    the object)."""
    out: List[Grasp] = []
    rel = wrist_yaw - obj.yaw                    # current wrist yaw in the object frame
    parts = obj.part_list()
    for i, part in enumerate(parts):
        pname = part.get("name", f"part{i}") if len(parts) > 1 else None
        prefix = f"{pname}:" if pname else ""
        xy = np.asarray(part["pos"][:2], dtype=float)
        z = max(float(part["pos"][2]) + 0.002, GRASP_Z_MIN)
        blocker = _obstructed(i, parts, xy, z)
        if blocker is not None:
            continue
        pyaw = yaw_of(quat_wxyz_to_matrix(part.get("quat", [1, 0, 0, 0])))
        if part["type"] == "box":
            sx, sy = float(part["size"][0]), float(part["size"][1])
            # fingers close along the EE y axis; EE y || part y when yaw_obj = pyaw -> closes across the y extent
            sides = [("y", 2 * sy, pyaw), ("x", 2 * sx, pyaw + math.pi / 2)]
            sides.sort(key=lambda s: s[1])
            for axis, width, yaw0 in sides:
                if width + 2 * OPENING_MARGIN > opening_max:
                    continue
                yaw = yaw0 + math.pi * round((rel - yaw0) / math.pi)      # the 180-degree equivalent nearest the wrist
                w_open = min(opening_max, width + 2 * OPENING_MARGIN + 0.008)
                out.append(Grasp(f"{prefix}top_across_{axis}", yaw, z, w_open, width, axis, xy_obj=(float(xy[0]), float(xy[1])), part=pname,
                                 info={"turn_deg": abs(math.degrees(_wrap(yaw - rel, 2 * math.pi)))}))
        elif part["type"] in ("cylinder", "sphere"):
            width = 2 * float(part["size"][0])
            if width + 2 * OPENING_MARGIN <= opening_max:
                out.append(Grasp(f"{prefix}top_across_diameter", rel, z, min(opening_max, width + 2 * OPENING_MARGIN + 0.008), width, "diameter",
                                 xy_obj=(float(xy[0]), float(xy[1])), part=pname, info={"turn_deg": 0.0}))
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
