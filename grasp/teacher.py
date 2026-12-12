"""Scripted pick-and-place from object state for the floating gripper (the key-pose sequence, re-wired).

Stages (the metric ladder): reached (pre-grasp above the cube) -> touched (a pad contacts) -> grasped (width matches
the cube, both pads loaded) -> lifted (test lift, cube came along; else re-squeeze harder and retry) -> carried (above
the target) -> placed (lowered until the cube touches the table, width still matching) -> released (opened, retreated).
The grasp force starts low and rises on slip; the crush limit is the twin's CRUSH_FORCE.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from grasp.sim import CUBE, MAX_WIDTH, TRAVEL_Z, GraspSim
from pusht import geometry as G

PRE_GRASP_DZ = 0.08          # pre-grasp height above the cube centre
GRASP_Z = CUBE / 2           # TCP at the cube centre height
PLACE_CLEAR = 0.003          # release with the cube this far above the table (it drops the last millimetres)
LIFT_TEST = 0.03


@dataclass
class TeacherConfig:
    force_initial: float = 12.0        # N per pad for the first attempt
    force_step: float = 10.0           # added after a slip
    force_max: float = 35.0
    max_attempts: int = 3
    travel_dyn: float = 0.15           # 15 cm/s, 1.5 rad/s: faster whips heavy cubes out of the pads
    approach_dyn: float = 0.10
    grasp_width: float = 0.0           # command fully closed: the force limit, not the position, sets the squeeze
    slip_tol: float = 0.012            # cube must rise within this of the hand during the test lift


@dataclass
class TeacherLog:
    stages: List[str] = field(default_factory=list)
    attempts: int = 0
    forces: List[float] = field(default_factory=list)
    slips: int = 0


class GraspTeacher:
    """Plans from a pose source (default: the simulator's exact cube pose; a tracker in Stage 2)."""

    def __init__(self, sim: GraspSim, pose_fn: Optional[Callable[[], Tuple[float, float, float]]] = None,
                 goal: Optional[Tuple[float, float, float]] = None, cfg: Optional[TeacherConfig] = None) -> None:
        self.sim = sim
        self.pose_fn = pose_fn or sim.cube_pose
        self.goal = tuple(goal) if goal is not None else tuple(sim.goal)
        self.cfg = cfg or TeacherConfig()
        self.log = TeacherLog()

    # ----- helpers -------------------------------------------------------------------
    @staticmethod
    def grasp_yaw(cube_yaw: float, current_yaw: float) -> float:
        """The cube is 4-fold symmetric: pick the grasp yaw closest to where the hand already points."""
        best, best_d = cube_yaw, float("inf")
        for k in range(-2, 3):
            y = cube_yaw + k * math.pi / 2
            d = abs(G.wrap(y - current_yaw))
            if d < best_d:
                best, best_d = y, d
        return best

    def _stage(self, name: str) -> None:
        if not self.log.stages or self.log.stages[-1] != name:
            self.log.stages.append(name)

    # ----- the script -------------------------------------------------------------------
    def pick(self) -> bool:
        sim, cfg = self.sim, self.cfg
        force = cfg.force_initial
        for attempt in range(1, cfg.max_attempts + 1):
            self.log.attempts = attempt
            x, y, yaw = self.pose_fn()
            gyaw = self.grasp_yaw(yaw, sim.tool_pose()[3])
            sim.grip(MAX_WIDTH, force=force, timeout=0.3)
            sim.move_tool([x, y, GRASP_Z + PRE_GRASP_DZ], [gyaw, 0.0, 0.0], dyn=cfg.travel_dyn)
            self._stage("reached")
            x, y, yaw = self.pose_fn()                                  # re-read: the cube may have been nudged
            sim.move_tool([x, y, GRASP_Z], [self.grasp_yaw(yaw, gyaw), 0.0, 0.0], dyn=cfg.approach_dyn)
            w = sim.grip(cfg.grasp_width, force=force, timeout=1.0)
            self.log.forces.append(force)
            if any(sim.pad_contacts()):
                self._stage("touched")
            if not sim.held():
                sim.grip(MAX_WIDTH, timeout=0.3)
                sim.move_tool([x, y, GRASP_Z + PRE_GRASP_DZ], dyn=cfg.travel_dyn)
                continue
            self._stage("grasped")
            # test lift: did the cube come along?
            z_before = sim.cube_pos()[2]
            sim.move_tool([x, y, GRASP_Z + LIFT_TEST], dyn=cfg.approach_dyn)
            sim.step(0.3)
            rise = sim.cube_pos()[2] - z_before
            if rise > LIFT_TEST - cfg.slip_tol and sim.held():
                self._stage("lifted")
                return True
            self.log.slips += 1
            sim.move_tool([x, y, GRASP_Z], dyn=cfg.approach_dyn)       # put it down, open, squeeze harder next time
            sim.grip(MAX_WIDTH, timeout=0.3)
            sim.move_tool([x, y, GRASP_Z + PRE_GRASP_DZ], dyn=cfg.travel_dyn)
            force = min(cfg.force_max, force + cfg.force_step)
        return False

    def place(self) -> bool:
        sim, cfg = self.sim, self.cfg
        gx, gy, gyaw = self.goal
        pose = sim.tool_pose()
        sim.move_tool([pose[0], pose[1], TRAVEL_Z], dyn=cfg.travel_dyn)
        target_yaw = self.grasp_yaw(gyaw, pose[3])
        sim.move_tool([gx, gy, TRAVEL_Z], [target_yaw, 0.0, 0.0], dyn=cfg.travel_dyn)
        if not sim.held():
            return False
        self._stage("carried")
        # lower until the cube meets the table (the cube may sit lower in the grasp than where it was picked)
        sim.move_tool([gx, gy, GRASP_Z + 0.02], dyn=cfg.approach_dyn)
        touched = sim.lower_until_contact(z_min=GRASP_Z - 0.006, dyn=cfg.approach_dyn)
        if sim.held() or touched:
            self._stage("placed")
        sim.grip(0.0, force=1.0, timeout=0.2)             # relax the squeeze before opening (a 12 N release transient
        sim.grip(MAX_WIDTH, timeout=0.4)                   # on a heavy cube pressed to the table blows the solver up)
        sim.move_tool([gx, gy, GRASP_Z + PRE_GRASP_DZ], dyn=cfg.travel_dyn)
        self._stage("released")
        return True

    def run(self) -> TeacherLog:
        if self.pick():
            self.place()
        return self.log
