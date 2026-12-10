"""The state query: object poses, shapes and sizes, the gripper, the target and the table, in one record.

Sim returns exact values from the server's privileged ``poses`` op; the real side returns estimates (a known pose,
the scan stack's primitives.json, or a live single-view pose through the shoulder camera).  Same return shape."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

Call = Callable[..., Any]       # call(op, **args) -> the server's result (RobotLink.call or GuardedRobot.dispatch)

# the station's taped marks (bench/franka_bench/tasks.py; scripts/touch_points.py 2026-11-30), base frame
CUBE_MARK = (0.4717, -0.084)
TARGET_MARK = (0.4188, 0.1914)
CUBE_HALF = 0.019               # the orange cube is 3.8 cm (1.5 in)


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_wxyz_to_matrix(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(R: np.ndarray) -> float:
    return float(math.atan2(R[1, 0], R[0, 0]))


@dataclass
class ObjectState:
    """One object: pose in the base frame, shape type and MuJoCo half-sizes (box: x y z; cylinder/sphere: r [h/2])."""
    name: str
    pos: np.ndarray                      # body origin in the base frame (the scan's: on the table under the centre)
    yaw: float                           # rad about base z
    shape: str                           # box | cylinder | sphere
    size: List[float]
    height: float                        # table to top surface [m]
    symmetry_deg: float = 0.0            # 90 for a square box, 180 for a rectangle, 0 for a round object
    source: str = "sim"
    quat_wxyz: Optional[List[float]] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    parts: List[Dict[str, Any]] = field(default_factory=list)   # scan-stack parts (type, size, pos, quat) in the object frame

    @property
    def lift(self) -> float:
        """How far the object's bottom is above the table under it (0 on the table; the mug's height when stacked on it)."""
        return float(self.extra.get("lift", 0.0))

    @property
    def bottom_z(self) -> float:
        return float(self.pos[2] + self.lift)

    @property
    def top_z(self) -> float:
        """Base-frame z of the object's top surface."""
        return float(self.pos[2] + self.lift + self.height)

    def part_list(self) -> List[Dict[str, Any]]:
        """The parts, or the whole object as one part (centre at half height) when none were given."""
        if self.parts:
            return self.parts
        if self.shape == "box":
            return [{"type": "box", "size": [float(v) for v in self.size], "pos": [0.0, 0.0, float(self.size[2])], "quat": [1, 0, 0, 0]}]
        if self.shape == "cylinder":
            return [{"type": "cylinder", "size": [float(v) for v in self.size], "pos": [0.0, 0.0, float(self.size[1])], "quat": [1, 0, 0, 0]}]
        return [{"type": "sphere", "size": [float(self.size[0])], "pos": [0.0, 0.0, float(self.size[0])], "quat": [1, 0, 0, 0]}]

    @property
    def R(self) -> np.ndarray:
        return rot_z(self.yaw) if self.quat_wxyz is None else quat_wxyz_to_matrix(self.quat_wxyz)

    @property
    def T(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = rot_z(self.yaw)      # the key poses use the yaw-only frame (a tilted object is a failure, not a frame)
        T[:3, 3] = [self.pos[0], self.pos[1], self.bottom_z]      # origin at the object's bottom (on whatever it rests on)
        return T

    def footprint_half(self) -> List[float]:
        if self.shape == "box":
            return [float(self.size[0]), float(self.size[1])]
        return [float(self.size[0]), float(self.size[0])]

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "pos": [float(v) for v in self.pos], "yaw_deg": math.degrees(self.yaw), "shape": self.shape,
                "size": [float(v) for v in self.size], "height": float(self.height), "symmetry_deg": self.symmetry_deg,
                "source": self.source, "quat_wxyz": self.quat_wxyz, "n_parts": len(self.parts)}


@dataclass
class RobotState:
    T: np.ndarray
    q: np.ndarray
    width: float
    f_ext: Optional[np.ndarray]
    moving: bool
    raw: Dict[str, Any]

    @property
    def p(self) -> np.ndarray:
        return self.T[:3, 3]

    @property
    def yaw(self) -> float:
        return yaw_of(self.T[:3, :3])

    @property
    def tilt(self) -> float:
        """Angle between the gripper's pointing axis and straight down [rad]."""
        return float(math.acos(max(-1.0, min(1.0, -self.T[2, 2]))))


@dataclass
class WorldState:
    t: float
    robot: RobotState
    objects: Dict[str, ObjectState]
    target: np.ndarray                    # where the object goes (base frame, on the table)
    table: Callable[[float, float], float]  # z of the table top at (x, y)

    def obj(self, name: Optional[str] = None) -> ObjectState:
        if name is None:
            return next(iter(self.objects.values()))
        return self.objects[name]


def robot_state(call: Call) -> RobotState:
    from robot import quat_to_matrix
    s = call("state")
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(np.asarray(s["ee_quat"], dtype=float))
    T[:3, 3] = np.asarray(s["ee_pos"], dtype=float)
    f = s.get("f_ext")
    return RobotState(T=T, q=np.asarray(s["q"], dtype=float), width=float(s["gripper_width"]),
                      f_ext=None if f is None else np.asarray(f, dtype=float), moving=bool(s.get("moving", False)), raw=s)


# ----- object sources -----------------------------------------------------------------------------------------
class ObjectSource:
    """Where an object's pose comes from.  ``refresh`` re-reads it (the start of a trial); ``get`` returns the
    latest.  Sim sources read live every time."""
    live = False

    def refresh(self) -> ObjectState:
        raise NotImplementedError

    def get(self) -> ObjectState:
        raise NotImplementedError


class SimBody(ObjectSource):
    """Privileged: the body's pose from the server (``poses``); shape and size given (what the asset is)."""
    live = True

    def __init__(self, call: Call, name: str, body: str, shape: str = "box", size: Sequence[float] = (CUBE_HALF,) * 3,
                 symmetry_deg: float = 90.0, table: Optional[Callable[[float, float], float]] = None, origin_above_bottom: float = 0.0) -> None:
        """``origin_above_bottom``: where the body origin sits in the object (0 = at the bottom, the scan assets' and
        the red cube's convention; height/2 for a centred primitive)."""
        self.call, self.name, self.body, self.shape, self.size, self.symmetry_deg, self.table = call, name, body, shape, list(size), symmetry_deg, table
        self.origin_above_bottom = float(origin_above_bottom)

    def refresh(self) -> ObjectState:
        return self.get()

    def get(self) -> ObjectState:
        p = self.call("poses", names=[self.body])[self.body]
        R = quat_wxyz_to_matrix(p["quat_wxyz"])
        yaw = yaw_of(R)
        if self.symmetry_deg:
            s = math.radians(self.symmetry_deg)
            yaw = (yaw + s / 2) % s - s / 2
        origin = np.asarray(p["pos"], dtype=float)
        height = 2 * float(self.size[2] if self.shape == "box" else (self.size[1] if self.shape == "cylinder" else self.size[0]))
        bottom_z = origin[2] - self.origin_above_bottom
        # the key-pose frame's origin is on the table under the centre (the scan's convention)
        z_table = self.table(origin[0], origin[1]) if self.table else bottom_z
        pos = np.array([origin[0], origin[1], z_table])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))
        return ObjectState(self.name, pos, yaw, self.shape, self.size, height, self.symmetry_deg, "sim", list(map(float, p["quat_wxyz"])),
                           extra={"origin": origin.tolist(), "tilt_deg": tilt, "lift": float(bottom_z - z_table)})


class KnownPose(ObjectSource):
    """The object is on its mark: a hard-coded pose (the first real run: primitives and tool offset, no perception).
    ``prims`` (a scan-stack primitives record) gives the shape and parts instead of ``shape``/``size``."""

    def __init__(self, name: str, pos_xy: Sequence[float], yaw_deg: float, shape: str = "box", size: Sequence[float] = (CUBE_HALF,) * 3,
                 symmetry_deg: float = 90.0, table: Optional[Callable[[float, float], float]] = None, prims: Optional[Dict[str, Any]] = None) -> None:
        z = table(pos_xy[0], pos_xy[1]) if table else 0.0
        if prims is not None:
            st = object_from_prims(dict(prims, pose={"pos": [pos_xy[0], pos_xy[1], z], "yaw_deg": yaw_deg,
                                                    "symmetry_deg": prims.get("pose", {}).get("symmetry_deg", symmetry_deg)}), name, source="known")
            self.state = st
            return
        height = 2 * float(size[2] if shape == "box" else (size[1] if shape == "cylinder" else size[0]))
        self.state = ObjectState(name, np.array([pos_xy[0], pos_xy[1], z]), math.radians(yaw_deg), shape, list(size), height, symmetry_deg, "known")

    def refresh(self) -> ObjectState:
        return self.state

    def get(self) -> ObjectState:
        return self.state


def object_from_prims(prims: Dict[str, Any], name: Optional[str] = None, source: str = "scan") -> ObjectState:
    """An ObjectState from a scan-stack primitives record (real2sim/scan_pipeline.py): pose + parts[0]."""
    part = prims["parts"][0]
    pose = prims["pose"]
    return ObjectState(name or prims.get("name", "object"), np.asarray(pose["pos"], dtype=float), math.radians(float(pose.get("yaw_deg", 0.0))),
                       part["type"], [float(v) for v in part["size"]], float(prims.get("height_m", 2 * part["size"][-1])),
                       float(pose.get("symmetry_deg", 0.0)), source, extra={k: prims[k] for k in ("fit", "mean_dist_m") if k in prims},
                       parts=[dict(p) for p in prims["parts"]] if len(prims["parts"]) > 1 else [])


class ScanFilePose(ObjectSource):
    """The pose and shape the scan stack wrote (``scan_object.py fit`` or ``pose``) in a primitives.json."""

    def __init__(self, path: str, name: Optional[str] = None) -> None:
        self.path, self.name = path, name
        self.state = self.refresh()

    def refresh(self) -> ObjectState:
        with open(self.path) as f:
            self.state = object_from_prims(json.load(f), self.name, source=f"scan:{os.path.basename(self.path)}")
        return self.state

    def get(self) -> ObjectState:
        return self.state


class LivePose(ObjectSource):
    """Shape known (a primitives.json from a scan), pose measured now from one shoulder RGB-D frame through the
    scan stack's pose-only mode (``refresh`` takes the picture; the arm should be out of the view)."""

    def __init__(self, call: Call, prims_path: str, centre_xy: Sequence[float], camera: str = "shoulder", radius: float = 0.15,
                 name: Optional[str] = None, noise: bool = False) -> None:
        self.call, self.camera, self.centre, self.radius, self.noise = call, camera, list(centre_xy), radius, noise
        with open(prims_path) as f:
            self.known = json.load(f)
        self.name = name or self.known.get("name", "object")
        self.state: Optional[ObjectState] = None
        self.last: Dict[str, Any] = {}

    def refresh(self) -> ObjectState:
        sys.path.insert(0, os.path.join(REPO, "scripts"))
        from real2sim import scan_pipeline as sp
        from scan_object import decode_rgbd
        view = decode_rgbd(self.call("rgbd", camera=self.camera, noise=self.noise))
        view["camera"] = self.camera
        r = sp.pose_from_views([view], self.known, sp.table_plane_from_station(), self.centre, radius=self.radius)
        if not r.get("ok"):
            raise RuntimeError(f"live pose failed: {r.get('reason')}")
        prims = dict(self.known, pose=r["pose"])
        self.last = {k: v for k, v in r.items() if k != "segmentation"}
        self.state = object_from_prims(prims, self.name, source="live")
        self.state.extra.update(mean_dist_m=r.get("mean_dist_m"), n_points=r.get("n_points"))
        return self.state

    def get(self) -> ObjectState:
        return self.state if self.state is not None else self.refresh()


# ----- the query -------------------------------------------------------------------------------------------------
class StateQuery:
    """``query()`` -> WorldState.  ``refresh()`` re-reads the estimated object poses (trial start)."""

    def __init__(self, call: Call, objects: Dict[str, ObjectSource], target: Sequence[float],
                 table: Callable[[float, float], float], target_body: Optional[str] = None) -> None:
        self.call, self.objects, self.table, self.target_body = call, objects, table, target_body
        self._target = np.asarray(target, dtype=float)

    def target(self) -> np.ndarray:
        if self.target_body:
            p = np.asarray(self.call("bodies", names=[self.target_body])[self.target_body], dtype=float)
            return np.array([p[0], p[1], self.table(p[0], p[1])])
        t = self._target
        return np.array([t[0], t[1], self.table(t[0], t[1]) if len(t) < 3 else t[2]])

    def refresh(self) -> None:
        for src in self.objects.values():
            src.refresh()

    def query(self) -> WorldState:
        return WorldState(t=time.time(), robot=robot_state(self.call), objects={k: v.get() for k, v in self.objects.items()},
                          target=self.target(), table=self.table)

    __call__ = query


def station_table() -> Callable[[float, float], float]:
    """Table-top z from the station's fingertip touches (what the server's floor and the scan stack use)."""
    from real2sim.scan_pipeline import table_plane_from_station
    plane = table_plane_from_station()
    return lambda x, y: float(plane.z(x, y))
