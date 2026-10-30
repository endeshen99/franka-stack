"""Task interface for the practice loop.

A Task owns the *privileged* side of an episode: it resets the scene, exposes exact object
poses (sim only; perception on the real robot), and judges success.  Skills never touch a
Task directly; they go through agent/skills_api.py, whose functions are the contract that
must also be implementable on the real arm.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


class Task:
    name: str = ""
    description: str = ""          # natural-language goal shown to the LLM
    object_names: List[str] = []
    time_limit_s: float = 60.0     # sim time per trial, from reset to skill return
    assets: List[str] = []         # MJCF fragments the sim must attach for this task (absolute paths)
    reference_skill: str = ""      # privileged skill shown as the reference in implementor mode ("" = loop default)
    failure_reasons: str = ""      # one line naming this task's failure strings, for the feedback prompt

    def __init__(self, robot) -> None:
        self.robot = robot
        self._t0 = 0.0

    # ----- episode -------------------------------------------------------------------
    def reset(self, rng: np.random.Generator) -> None:
        """Sample a new initial state (robot at HOME_Q, gripper open) without rebuilding the model."""
        raise NotImplementedError

    def success(self) -> Tuple[bool, str]:
        """(ok, reason). ``reason`` is "" on success, else a short failure-mode string."""
        raise NotImplementedError

    def elapsed(self) -> float:
        return float(self.robot.sim_time - self._t0)

    # ----- trajectory hooks (called by the runner / skill API during a trial) -----------
    def observe(self, sim) -> None:
        """Called every control tick of the simulation (~60 Hz sim time: after every step() of a
        blocking move, servo tick, gripper wait or sleep) and after every skill-API call, so a task can
        judge the whole trajectory, not only the end state.  Default: no-op."""

    def on_release(self) -> None:
        """Called by the skill API at the moment release() is commanded (before the fingers open)."""

    # ----- privileged state ----------------------------------------------------------
    def get_object_pose(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        """(pos, quat_xyzw) of a named object in the robot base frame (sim: exact; real: perception)."""
        raise NotImplementedError

    def scene_facts(self) -> str:
        """Static facts the LLM needs (table height, object sizes, gripper geometry...)."""
        return ""

    def implementor_facts(self) -> Dict[str, Any]:
        """Scene facts for implementor mode (no object poses; what the cameras see). Default: none."""
        return {}

    def snapshot(self) -> Dict[str, Any]:
        """Object + EE poses for failure traces."""
        st = self.robot.get_state()
        out: Dict[str, Any] = {
            "sim_time": round(self.elapsed(), 3),
            "ee_pos": np.round(st["ee_pos"], 4).tolist(),
            "ee_quat_xyzw": np.round(st["ee_quat"], 3).tolist(),
            "gripper_width": round(float(st["gripper_width"]), 4),
        }
        for n in self.object_names:
            p, q = self.get_object_pose(n)
            out[n] = {"pos": np.round(p, 4).tolist(), "quat_xyzw": np.round(q, 3).tolist()}
        return out
