"""Task definitions for the practice loop (spec: tasks/TASKS.md)."""
from __future__ import annotations

from typing import Dict, Type

from typing import List

from tasks.base import Task
from tasks.cube_on_target import CubeOnTarget
from tasks.cup_on_scale import CupOnScale

TASKS: Dict[str, Type[Task]] = {CupOnScale.name: CupOnScale, CubeOnTarget.name: CubeOnTarget}


def task_class(name: str) -> Type[Task]:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; known: {sorted(TASKS)}")
    return TASKS[name]


def task_assets(name: str) -> List[str]:
    """MJCF fragments the simulator must attach before the task can be built (SimRobot(extra_assets=...))."""
    return list(task_class(name).assets)


def make_task(name: str, robot) -> Task:
    return task_class(name)(robot)
