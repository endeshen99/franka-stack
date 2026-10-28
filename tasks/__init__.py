"""Task definitions for the practice loop (spec: tasks/TASKS.md)."""
from __future__ import annotations

from typing import Dict, Type

from tasks.base import Task
from tasks.cup_on_scale import CupOnScale

TASKS: Dict[str, Type[Task]] = {CupOnScale.name: CupOnScale}


def make_task(name: str, robot) -> Task:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; known: {sorted(TASKS)}")
    return TASKS[name](robot)
