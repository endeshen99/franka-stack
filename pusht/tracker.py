"""Stage 2: where the block pose comes from.  Policies read a tracker, never the simulator directly.

- ``GroundTruthTracker``: the twin's exact pose (what a perfect tracker would give).
- ``NoisyTracker``: ground truth plus Gaussian position/yaw noise, a fixed latency in ticks and random dropouts
  (last pose held), to train and test against what a real tracker delivers.
- ``FoundationPoseTracker``: the interface for the real pipeline (mesh + RGB-D frames -> pose).  Not runnable
  here: it documents what the station-side implementation must provide (``update(frames) -> pose``) so the
  teacher, the student and the shadow loop need no change when it lands.
"""
from __future__ import annotations

import collections
import math
from typing import Callable, Deque, Optional, Tuple

import numpy as np

Pose = Tuple[float, float, float]


class Tracker:
    def pose(self) -> Pose:
        raise NotImplementedError

    def tick(self) -> None:
        """Advance the tracker's internal clock (called once per control tick by the loop)."""


class GroundTruthTracker(Tracker):
    def __init__(self, pose_fn: Callable[[], Pose]) -> None:
        self._fn = pose_fn

    def pose(self) -> Pose:
        return self._fn()


class NoisyTracker(Tracker):
    def __init__(self, pose_fn: Callable[[], Pose], sigma_pos: float = 0.003, sigma_yaw_deg: float = 1.0,
                 latency_ticks: int = 0, dropout: float = 0.0, seed: int = 0) -> None:
        self._fn = pose_fn
        self.sigma_pos, self.sigma_yaw = float(sigma_pos), math.radians(float(sigma_yaw_deg))
        self.latency, self.dropout = int(latency_ticks), float(dropout)
        self.rng = np.random.default_rng(seed)
        self._buf: Deque[Pose] = collections.deque(maxlen=max(1, self.latency + 1))
        self._last: Optional[Pose] = None

    def _noisy(self, p: Pose) -> Pose:
        return (p[0] + self.rng.normal(0, self.sigma_pos), p[1] + self.rng.normal(0, self.sigma_pos),
                p[2] + self.rng.normal(0, self.sigma_yaw))

    def tick(self) -> None:
        self._buf.append(self._noisy(self._fn()))

    def pose(self) -> Pose:
        if not self._buf:
            self.tick()
        delayed = self._buf[0] if len(self._buf) > self.latency else self._buf[0]
        if self._last is not None and self.rng.random() < self.dropout:
            return self._last
        self._last = delayed
        return delayed


class FoundationPoseTracker(Tracker):
    """Interface for the station tracker. ``update(frames)`` takes {'shoulder': rgbd, 'wrist': rgbd} as returned
    by cameras / SimRobot.get_rgbd and refreshes the pose; ``pose()`` returns the latest (x, y, yaw) in the base
    frame.  Implementation lands on nt-box (FoundationPose with sim/assets/tblock/visual.obj as the model)."""

    def __init__(self, mesh_path: str) -> None:
        self.mesh_path = mesh_path
        self._pose: Optional[Pose] = None

    def update(self, frames) -> Pose:  # pragma: no cover - station only
        raise NotImplementedError("FoundationPose tracking runs on nt-box with the real cameras")

    def pose(self) -> Pose:
        if self._pose is None:
            raise RuntimeError("no pose yet: call update(frames) first")
        return self._pose
