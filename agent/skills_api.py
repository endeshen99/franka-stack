"""The skill API: the only functions generated code may call, plus the sandbox that runs it.

Every function is a thin wrapper over the robot interface (robot.py / sim/sim_robot.py) and the
task's privileged state, so a skill written here runs unchanged on the real arm once
``get_object_pose`` is backed by perception instead of MuJoCo.

Sandbox: ``check_source`` rejects any import outside math/numpy, dunder attribute access and the
dangerous builtins; ``load_skill`` executes the source in a namespace that exposes only the API
functions, ``math``, ``numpy`` (as ``np``) and a small set of safe builtins, then returns ``run``.
"""
from __future__ import annotations

import ast
import builtins
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from robot import ee_delta_to_pose, pos_quat_to_pose, pose_to_pos_quat

ALLOWED_IMPORTS = {"math", "numpy"}
MODES = ("privileged", "implementor")
EXTRA_IMPORTS = {"privileged": set(), "implementor": {"cv2"}}    # implementor may write classical perception
FORBIDDEN_NAMES = {"exec", "eval", "compile", "open", "getattr", "setattr", "delattr", "globals", "locals",
                   "vars", "__import__", "breakpoint", "input", "memoryview", "type", "super", "object",
                   "classmethod", "staticmethod", "property"}
SAFE_BUILTINS = {n: getattr(builtins, n) for n in (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "int", "isinstance",
    "len", "list", "map", "max", "min", "pow", "print", "range", "repr", "reversed", "round", "set",
    "sorted", "str", "sum", "tuple", "zip", "True", "False", "None",
    "Exception", "ValueError", "RuntimeError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError",
    "AssertionError", "StopIteration",
)}
GRASP_WAIT_S = 3.0
OPEN_WIDTH = 0.08
MAX_MOVE_M = 0.45          # per-move cap: guards against a runaway single command (a typo'd metre, a bad
                           # unit), not against a normal home-to-workspace reach (~0.33-0.41 m)
REACH_TOL_M = 0.01         # after a blocking move the EE must be within this of the target ...
REACH_TOL_DEG = 5.0        # ... and this in orientation, else the trial ends with move_not_reached_<dist>
CONTACT_STEP_M = 0.005     # move_down_until_contact increment


class SkillTimeout(Exception):
    """Raised inside a skill when the task's sim-time limit is exceeded."""


class SkillSourceError(ValueError):
    """Raised by check_source for forbidden constructs."""


class RobotError(Exception):
    """Raised inside a skill when the robot reports errors (get_state()['errors']); real mode only."""


class MoveNotReached(Exception):
    """A blocking move ended farther than the reach tolerance from its target (blocked, or the arm stopped)."""


class OperatorStop(Exception):
    """The operator pressed a key during a real trial: robot.stop() was called, the trial ends."""


# --------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------
class SkillAPI:
    """Bound API functions for one trial. Records every call in ``trace``."""

    def __init__(self, robot, task, trace: Optional[List[Dict[str, Any]]] = None,
                 workspace: Optional[Callable[[np.ndarray], None]] = None, check_errors: bool = False,
                 honest_grasp: bool = False, mode: str = "privileged", depth_noise: bool = False,
                 max_move_m: float = MAX_MOVE_M, reach_tol_m: float = REACH_TOL_M,
                 reach_tol_deg: float = REACH_TOL_DEG) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.max_move_m, self.reach_tol_m, self.reach_tol_deg = float(max_move_m), float(reach_tol_m), float(reach_tol_deg)
        self.stop_requested = False        # set by the real-mode keypress watcher
        self.mode, self.depth_noise = mode, depth_noise
        self.frame_sink: Optional[Callable[[str, Dict[str, Any], float], None]] = None   # replay --save-frames
        self._frames: Dict[str, Dict[str, Any]] = {}       # implementor: last frame per camera
        self.captures: List[Dict[str, Any]] = []            # implementor: frames at first move_ee and first grasp
        self._n_moves = 0
        self.robot, self.task = robot, task
        self.trace: List[Dict[str, Any]] = trace if trace is not None else []
        self._realtime = bool(getattr(robot, "_realtime", True))   # FrankaArm/FakeRobot: wall-clock
        self.workspace = workspace          # real mode: raises ValueError for targets outside the allowed workspace
        self.check_errors = check_errors    # real mode: raise RobotError when get_state()['errors'] is non-empty
        # honest_grasp: from grasp() until release(), get_object_pose() returns the poses captured at the
        # moment grasp() was called (the last thing a camera could have seen), not the live sim pose.
        self.honest_grasp = honest_grasp
        self._frozen: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None
        self._last_grasp = False

    # ---- helpers -----------------------------------------------------------------
    def _record(self, name: str, args: Dict[str, Any], result: Any = None) -> None:
        self.trace.append({"t": round(self.task.elapsed(), 2), "call": name,
                           "args": {k: _short(v) for k, v in args.items()}, "result": _short(result)})
        observe = getattr(self.task, "observe", None)
        if observe is not None:
            observe(self.robot)

    def _check_time(self) -> None:
        if self.stop_requested:
            raise OperatorStop("operator_stop")
        if self.task.elapsed() > self.task.time_limit_s:
            raise SkillTimeout(f"exceeded {self.task.time_limit_s:.0f} s of sim time")
        if self.check_errors:
            errors = self.robot.get_state().get("errors", "")
            if errors:
                raise RobotError(errors)

    def _check_workspace(self, pos: np.ndarray) -> None:
        if self.workspace is not None:
            self.workspace(pos)

    def _check_move_cap(self, target_pos: np.ndarray) -> None:
        cur = self.robot.get_state()["ee_pos"]
        dist = float(np.linalg.norm(np.asarray(target_pos, dtype=float) - cur))
        if dist > self.max_move_m:
            raise ValueError(f"move of {dist:.3f} m exceeds the per-move cap of {self.max_move_m:.2f} m: break the "
                             f"path into steps (e.g. lift first, then translate, then descend)")

    def _check_reached(self, T_target: np.ndarray, what: str) -> None:
        st = self.robot.get_state()
        dp = float(np.linalg.norm(st["ee_pos"] - T_target[:3, 3]))
        R_rel = T_target[:3, :3] @ st["ee_pose"][:3, :3].T
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R_rel)) - 1.0) / 2.0))))
        if dp > self.reach_tol_m or ang > self.reach_tol_deg:
            raise MoveNotReached(f"move_not_reached_{dp:.3f}m" + (f"_{ang:.1f}deg" if ang > self.reach_tol_deg else ""))

    def functions(self) -> Dict[str, Callable]:
        return {n: getattr(self, n) for n in API_NAMES_BY_MODE[self.mode]}

    def _capture(self, moment: str) -> None:
        """Implementor feedback: store both cameras' frames at a key moment (first move_ee, first grasp)."""
        if self.mode != "implementor" or not hasattr(self.robot, "get_rgbd"):
            return
        if any(c["moment"] == moment for c in self.captures):
            return
        frames = {}
        for cam in ("shoulder", "wrist"):
            try:
                frames[cam] = self.robot.get_rgbd(cam, noise=self.depth_noise)
            except Exception as exc:  # noqa: BLE001
                frames[cam] = {"error": str(exc)}
        st = self.robot.get_state()
        self.captures.append({"moment": moment, "t": round(self.task.elapsed(), 2), "frames": frames,
                              "ee_pos": np.round(st["ee_pos"], 4).tolist(),
                              "gripper_width": round(float(st["gripper_width"]), 4)})

    # ---- the API (docstrings are shown to the LLM verbatim) ------------------------
    def get_object_pose(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        """get_object_pose(name) -> (pos, quat_xyzw): pose of an object ('cup', 'scale') in the robot base
        frame. pos is the object's CENTER as a length-3 array; quat_xyzw a unit quaternion (x, y, z, w)."""
        name = str(name)
        if self._frozen is not None and name in self._frozen:
            pos, quat = self._frozen[name]
            pos, quat = pos.copy(), quat.copy()
        else:
            pos, quat = self.task.get_object_pose(name)
        self._record("get_object_pose", {"name": name}, pos)
        return pos, quat

    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """get_ee_pose() -> (pos, quat_xyzw): current end-effector pose (point between the finger pads)."""
        st = self.robot.get_state()
        self._record("get_ee_pose", {}, st["ee_pos"])
        return st["ee_pos"], st["ee_quat"]

    def move_ee(self, pos: Sequence[float], quat: Optional[Sequence[float]] = None, dyn: float = 0.2) -> None:
        """move_ee(pos, quat=None, dyn=0.2): move the end-effector in a straight line to pos (length 3, base
        frame) with orientation quat_xyzw, blocking until it arrives. quat=None keeps the current
        orientation. dyn in (0, 1] scales speed (fraction of the robot's velocity limits). Raises if the
        target is unreachable or farther than 0.45 m from the current position: that cap catches a runaway
        single command (wrong units, a typo), not a normal reach from home into the workspace, which is
        0.33-0.41 m; break genuinely long paths into steps. If the arm ends more than 1 cm / 5 deg from the
        target (blocked by an object), the trial ends with move_not_reached."""
        self._check_time()
        pos = np.asarray(pos, dtype=float).reshape(3)
        if quat is None:
            quat = self.robot.get_state()["ee_quat"]
        T = pos_quat_to_pose(pos, np.asarray(quat, dtype=float).reshape(4))
        self._check_workspace(pos)
        self._check_move_cap(pos)
        if self._n_moves == 0:
            self._capture("first_move")
        self._n_moves += 1
        self.robot.move_ee(T, blocking=True, dynamics=float(dyn))
        self._record("move_ee", {"pos": pos, "quat": quat, "dyn": dyn}, self.robot.get_state()["ee_pos"])
        self._check_time()
        self._check_reached(T, "move_ee")

    def move_ee_relative(self, dpos: Sequence[float], dyaw_deg: float = 0.0, dyn: float = 0.2) -> None:
        """move_ee_relative(dpos, dyaw_deg=0, dyn=0.2): move the end-effector by dpos (length 3, base frame,
        e.g. [0, 0, 0.1] = 10 cm up) and rotate it by dyaw_deg about the base z axis, blocking. Same
        0.45 m per-move cap and 1 cm / 5 deg reach check as move_ee."""
        self._check_time()
        cur = self.robot.get_state()["ee_pose"]
        T = ee_delta_to_pose(cur, np.asarray(dpos, dtype=float).reshape(3), [0.0, 0.0, math.radians(float(dyaw_deg))])
        self._check_workspace(T[:3, 3])
        self._check_move_cap(T[:3, 3])
        self.robot.move_ee(T, blocking=True, dynamics=float(dyn))
        self._record("move_ee_relative", {"dpos": dpos, "dyaw_deg": dyaw_deg}, self.robot.get_state()["ee_pos"])
        self._check_time()
        self._check_reached(T, "move_ee_relative")

    def move_down_until_contact(self, max_dist_m: float, force_n: float = 5.0, dyn: float = 0.05) -> Dict[str, Any]:
        """move_down_until_contact(max_dist_m, force_n=5.0, dyn=0.05) -> {'contact': bool, 'travelled_m': float}:
        descend straight down in <= 5 mm steps until the external vertical force on the hand (zeroed at the
        start of the call, so a held object's weight does not count) exceeds force_n newtons, the descent is
        blocked, or max_dist_m has been travelled. The recommended way to set an object down: stop a few cm
        above where you think the surface is, call this, then release(). Returns contact=False if nothing
        was touched within max_dist_m."""
        self._check_time()
        max_dist_m = max(0.0, float(max_dist_m))
        force_n = float(force_n)
        f0 = np.asarray(self.robot.ext_force(), dtype=float).reshape(3)
        start = self.robot.get_state()["ee_pos"].copy()
        travelled, contact = 0.0, False
        max_steps = int(math.ceil(max_dist_m / CONTACT_STEP_M)) + 2
        df = np.zeros(3)
        for _ in range(max_steps):                      # bounded: no-progress steps count as blocked
            if travelled >= max_dist_m - 1e-9:
                break
            step = min(CONTACT_STEP_M, max_dist_m - travelled)
            cur = self.robot.get_state()["ee_pose"]
            T = ee_delta_to_pose(cur, [0.0, 0.0, -step], [0.0, 0.0, 0.0])
            self._check_workspace(T[:3, 3])
            self.robot.move_ee(T, blocking=True, dynamics=float(dyn))
            self._check_time()
            now = self.robot.get_state()["ee_pos"]
            travelled = float(start[2] - now[2])
            df = np.asarray(self.robot.ext_force(), dtype=float).reshape(3) - f0
            blocked = (T[:3, 3][2] - now[2]) < -0.0025          # the arm could not get down to its target
            if abs(df[2]) > force_n or blocked:
                contact = True
                break
        result = {"contact": contact, "travelled_m": round(travelled, 4)}
        self._record("move_down_until_contact", {"max_dist_m": max_dist_m, "force_n": force_n, "dyn": dyn},
                     dict(result, dforce_z=round(float(df[2]), 2)))
        self._check_time()
        return result

    def grasp(self, force: float = 20.0) -> bool:
        """grasp(force=20.0) -> bool: close the gripper until the fingers stall on an object (force in N) and
        wait for it to finish. Returns True if an object was gripped, False if the fingers closed on
        nothing (or the object slipped)."""
        self._check_time()
        self._capture("grasp")
        if self.honest_grasp and self._frozen is None:
            frozen = {}
            for n in getattr(self.task, "object_names", []):
                try:
                    p, q = self.task.get_object_pose(n)
                    frozen[n] = (np.array(p, dtype=float), np.array(q, dtype=float))
                except Exception:  # noqa: BLE001 - an object without a pose simply stays unfrozen
                    pass
            self._frozen = frozen
        fut = self.robot.gripper_grasp(width=0.0, force=float(force))
        ok = bool(fut.wait(GRASP_WAIT_S)) and bool(fut.get())
        self._last_grasp = ok
        self._record("grasp", {"force": force}, {"gripped": ok, "width": round(float(self.robot.gripper_width), 4)})
        self._check_time()
        return ok

    def release(self) -> None:
        """release(): open the gripper fully and wait for it to finish."""
        self._check_time()
        on_release = getattr(self.task, "on_release", None)
        if on_release is not None:
            on_release()
        self.robot.gripper_move(OPEN_WIDTH).wait(GRASP_WAIT_S)
        self._frozen = None
        self._last_grasp = False
        self._record("release", {}, round(float(self.robot.gripper_width), 4))
        self._check_time()

    def get_gripper_width(self) -> float:
        """get_gripper_width() -> float: current finger opening in meters (0.0 closed .. 0.08 fully open).
        After a grasp this is the width of whatever is between the fingers."""
        w = float(self.robot.gripper_width)
        self._record("get_gripper_width", {}, round(w, 4))
        return w

    def is_grasped(self) -> bool:
        """is_grasped() -> bool: result of the last grasp() (True = the fingers closed on an object), reset to
        False by release(). Does not re-check the gripper; combine with get_gripper_width() to detect a drop."""
        self._record("is_grasped", {}, self._last_grasp)
        return self._last_grasp

    def get_rgbd(self, cam: str) -> Dict[str, Any]:
        """get_rgbd(cam) -> dict: capture one RGB-D frame from camera 'shoulder' or 'wrist'. Keys: 'rgb'
        (HxWx3 uint8, RGB order), 'depth' (HxW float32, metres along the optical axis, NaN where invalid),
        'K' (3x3 pinhole intrinsics), 'T_cam_base' (4x4 camera->base transform, OpenCV convention: camera
        +z forward, +x right, +y down). Pixel coordinates are (u right, v down), i.e. rgb[v, u]."""
        self._check_time()
        if not hasattr(self.robot, "get_rgbd"):
            raise RuntimeError("this robot backend has no cameras")
        frame = self.robot.get_rgbd(str(cam), noise=self.depth_noise)
        self._frames[str(cam)] = frame
        if self.frame_sink is not None:
            self.frame_sink(str(cam), frame, self.task.elapsed())
        d = frame["depth"]
        valid = np.isfinite(d)
        self._record("get_rgbd", {"cam": cam}, {"shape": list(frame["rgb"].shape[:2]),
                                                 "valid_depth": round(float(valid.mean()), 3),
                                                 "depth_range_m": [round(float(np.nanmin(d)), 3), round(float(np.nanmax(d)), 3)]
                                                 if valid.any() else None})
        return {"rgb": frame["rgb"], "depth": frame["depth"], "K": frame["K"].copy(),
                "T_cam_base": frame["T_cam_base"].copy()}

    def pixel_to_base(self, cam: str, u: float, v: float, depth: Optional[float] = None) -> np.ndarray:
        """pixel_to_base(cam, u, v, depth=None) -> xyz (length-3 array) in the robot base frame for pixel
        (u, v) of the LAST get_rgbd(cam) frame. depth=None reads the depth at that pixel from that frame
        (raises ValueError if it is NaN); pass your own depth (metres) to override, e.g. a median over a
        patch. Uses that frame's K and T_cam_base (camera calibration is assumed known)."""
        cam = str(cam)
        frame = self._frames.get(cam)
        if frame is None:
            raise RuntimeError(f"pixel_to_base({cam!r}): call get_rgbd({cam!r}) first")
        if depth is None:
            h, w = frame["depth"].shape
            ui, vi = int(round(float(u))), int(round(float(v)))
            if not (0 <= ui < w and 0 <= vi < h):
                raise ValueError(f"pixel ({u}, {v}) outside the {w}x{h} image")
            depth = float(frame["depth"][vi, ui])
        from sim.sim_robot import unproject   # pure numpy helper; the math is the same on the real cameras
        p = unproject(frame["K"], frame["T_cam_base"], float(u), float(v), float(depth))
        self._record("pixel_to_base", {"cam": cam, "u": round(float(u), 1), "v": round(float(v), 1),
                                       "depth": round(float(depth), 4)}, p)
        return p

    def home(self) -> None:
        """home(): move the arm back to its home configuration (blocking). Does not change the gripper."""
        self._check_time()
        self.robot.home(blocking=True)
        self._record("home", {}, self.robot.get_state()["ee_pos"])
        self._check_time()

    def sleep(self, seconds: float) -> None:
        """sleep(seconds): wait for the given time (simulated time in sim, wall-clock on the real robot)."""
        self._check_time()
        seconds = max(0.0, float(seconds))
        if self._realtime or not hasattr(self.robot, "step"):
            time.sleep(seconds)
        else:
            self.robot.step(seconds)
        self._record("sleep", {"seconds": seconds})
        self._check_time()


API_NAMES = ["get_object_pose", "get_ee_pose", "move_ee", "move_ee_relative", "move_down_until_contact", "grasp",
             "release", "get_gripper_width", "is_grasped", "home", "sleep"]
API_NAMES_BY_MODE = {
    "privileged": API_NAMES,
    "implementor": ["get_rgbd", "pixel_to_base", "get_ee_pose", "move_ee", "move_ee_relative", "move_down_until_contact",
                    "grasp", "release", "get_gripper_width", "is_grasped", "home", "sleep"],
}


def api_docs(mode: str = "privileged") -> str:
    """The API docstrings, as shown to the LLM."""
    return "\n\n".join(" ".join(getattr(SkillAPI, n).__doc__.split()) for n in API_NAMES_BY_MODE[mode])


def _short(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return np.round(v, 3).tolist()
    if isinstance(v, (list, tuple)):
        return [_short(x) for x in v]
    if isinstance(v, dict):
        return {k: _short(x) for k, x in v.items()}
    if isinstance(v, (np.floating, float)):
        return round(float(v), 4)
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v


# --------------------------------------------------------------------------------------
# Sandbox
# --------------------------------------------------------------------------------------
def allowed_imports(mode: str = "privileged") -> set:
    return ALLOWED_IMPORTS | EXTRA_IMPORTS.get(mode, set())


def check_source(src: str, mode: str = "privileged") -> ast.Module:
    """Parse the skill and reject forbidden constructs. Returns the AST."""
    allowed = allowed_imports(mode)
    hidden = set(API_NAMES) - set(API_NAMES_BY_MODE[mode])     # e.g. get_object_pose in implementor mode
    try:
        tree = ast.parse(src, filename="skill.py")
    except SyntaxError as exc:
        raise SkillSourceError(f"syntax error: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    raise SkillSourceError(f"forbidden import {alias.name!r} (only {sorted(allowed)})")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in allowed or node.level:
                raise SkillSourceError(f"forbidden import from {node.module!r} (only {sorted(allowed)})")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SkillSourceError(f"forbidden attribute {node.attr!r}")
        elif isinstance(node, ast.Name) and node.id in hidden:
            raise SkillSourceError(f"{node.id}() is not available in {mode} mode (no privileged object poses)")
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise SkillSourceError(f"forbidden name {node.id!r}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise SkillSourceError("global/nonlocal statements are not allowed")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        raise SkillSourceError("skill must define a top-level function run()")
    return tree


def _make_safe_import(allowed: set):
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split(".")[0] not in allowed:
            raise SkillSourceError(f"forbidden import {name!r}")
        return __import__(name, globals, locals, fromlist, level)
    return _safe_import


_safe_import = _make_safe_import(ALLOWED_IMPORTS)   # privileged default (tests reference it)


def make_namespace(api: SkillAPI) -> Dict[str, Any]:
    ns: Dict[str, Any] = dict(api.functions())
    ns.update({"math": math, "np": np, "numpy": np})
    if api.mode == "implementor":
        try:
            import cv2
            ns["cv2"] = cv2
        except ImportError:
            pass
    ns["__builtins__"] = dict(SAFE_BUILTINS, __import__=_make_safe_import(allowed_imports(api.mode)))
    ns["__name__"] = "skill"
    return ns


def load_skill(src: str, api: SkillAPI) -> Callable[[], Any]:
    """Validate and execute the skill source; return its run() callable."""
    tree = check_source(src, api.mode)
    ns = make_namespace(api)
    exec(compile(tree, "skill.py", "exec"), ns)  # noqa: S102 - restricted namespace, validated AST
    run = ns.get("run")
    if not callable(run):
        raise SkillSourceError("run is not callable")
    return run
