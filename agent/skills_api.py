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


class SkillTimeout(Exception):
    """Raised inside a skill when the task's sim-time limit is exceeded."""


class SkillSourceError(ValueError):
    """Raised by check_source for forbidden constructs."""


class RobotError(Exception):
    """Raised inside a skill when the robot reports errors (get_state()['errors']); real mode only."""


# --------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------
class SkillAPI:
    """Bound API functions for one trial. Records every call in ``trace``."""

    def __init__(self, robot, task, trace: Optional[List[Dict[str, Any]]] = None,
                 workspace: Optional[Callable[[np.ndarray], None]] = None, check_errors: bool = False,
                 honest_grasp: bool = False) -> None:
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
        if self.task.elapsed() > self.task.time_limit_s:
            raise SkillTimeout(f"exceeded {self.task.time_limit_s:.0f} s of sim time")
        if self.check_errors:
            errors = self.robot.get_state().get("errors", "")
            if errors:
                raise RobotError(errors)

    def _check_workspace(self, pos: np.ndarray) -> None:
        if self.workspace is not None:
            self.workspace(pos)

    def functions(self) -> Dict[str, Callable]:
        return {n: getattr(self, n) for n in API_NAMES}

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
        target is unreachable."""
        self._check_time()
        pos = np.asarray(pos, dtype=float).reshape(3)
        if quat is None:
            quat = self.robot.get_state()["ee_quat"]
        T = pos_quat_to_pose(pos, np.asarray(quat, dtype=float).reshape(4))
        self._check_workspace(pos)
        self.robot.move_ee(T, blocking=True, dynamics=float(dyn))
        self._record("move_ee", {"pos": pos, "quat": quat, "dyn": dyn}, self.robot.get_state()["ee_pos"])
        self._check_time()

    def move_ee_relative(self, dpos: Sequence[float], dyaw_deg: float = 0.0, dyn: float = 0.2) -> None:
        """move_ee_relative(dpos, dyaw_deg=0, dyn=0.2): move the end-effector by dpos (length 3, base frame,
        e.g. [0, 0, 0.1] = 10 cm up) and rotate it by dyaw_deg about the base z axis, blocking."""
        self._check_time()
        cur = self.robot.get_state()["ee_pose"]
        T = ee_delta_to_pose(cur, np.asarray(dpos, dtype=float).reshape(3), [0.0, 0.0, math.radians(float(dyaw_deg))])
        self._check_workspace(T[:3, 3])
        self.robot.move_ee(T, blocking=True, dynamics=float(dyn))
        self._record("move_ee_relative", {"dpos": dpos, "dyaw_deg": dyaw_deg}, self.robot.get_state()["ee_pos"])
        self._check_time()

    def grasp(self, force: float = 20.0) -> bool:
        """grasp(force=20.0) -> bool: close the gripper until the fingers stall on an object (force in N) and
        wait for it to finish. Returns True if an object was gripped, False if the fingers closed on
        nothing (or the object slipped)."""
        self._check_time()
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


API_NAMES = ["get_object_pose", "get_ee_pose", "move_ee", "move_ee_relative", "grasp", "release",
             "get_gripper_width", "is_grasped", "home", "sleep"]


def api_docs() -> str:
    """The API docstrings, as shown to the LLM."""
    return "\n\n".join(" ".join(getattr(SkillAPI, n).__doc__.split()) for n in API_NAMES)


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
def check_source(src: str) -> ast.Module:
    """Parse the skill and reject forbidden constructs. Returns the AST."""
    try:
        tree = ast.parse(src, filename="skill.py")
    except SyntaxError as exc:
        raise SkillSourceError(f"syntax error: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise SkillSourceError(f"forbidden import {alias.name!r} (only {sorted(ALLOWED_IMPORTS)})")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS or node.level:
                raise SkillSourceError(f"forbidden import from {node.module!r} (only {sorted(ALLOWED_IMPORTS)})")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SkillSourceError(f"forbidden attribute {node.attr!r}")
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise SkillSourceError(f"forbidden name {node.id!r}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise SkillSourceError("global/nonlocal statements are not allowed")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        raise SkillSourceError("skill must define a top-level function run()")
    return tree


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED_IMPORTS:
        raise SkillSourceError(f"forbidden import {name!r}")
    return __import__(name, globals, locals, fromlist, level)


def make_namespace(api: SkillAPI) -> Dict[str, Any]:
    ns: Dict[str, Any] = dict(api.functions())
    ns.update({"math": math, "np": np, "numpy": np})
    ns["__builtins__"] = dict(SAFE_BUILTINS, __import__=_safe_import)
    ns["__name__"] = "skill"
    return ns


def load_skill(src: str, api: SkillAPI) -> Callable[[], Any]:
    """Validate and execute the skill source; return its run() callable."""
    tree = check_source(src)
    ns = make_namespace(api)
    exec(compile(tree, "skill.py", "exec"), ns)  # noqa: S102 - restricted namespace, validated AST
    run = ns.get("run")
    if not callable(run):
        raise SkillSourceError("run is not callable")
    return run
