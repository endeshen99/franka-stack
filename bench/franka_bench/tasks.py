"""Benchmark tasks for the FR3 cell. ``cube_pick`` is the development task; the six pour-over subtasks follow.

The stage ladder is the only partial credit (notes/baselines_plan.md): the operator answers y when the last stage
is reached, partial when any earlier stage was, n otherwise, and writes the stage number in the note.
"""
from __future__ import annotations

from inspect_robots.registry import task
from inspect_robots.rubric import Rubric
from inspect_robots.scene import Scene, Target
from inspect_robots.scorer import operator_scorer, success_at_end
from inspect_robots.task import Epochs, Task

CUBE_LADDER = ("Stage ladder: 1 reached (fingers over the cube), 2 grasped (cube lifted off the table), "
               "3 placed (cube set down inside the blue square), 4 released (gripper open, cube at rest, arm clear). "
               "Answer y when stage 4 is reached, partial when an earlier stage was reached, n otherwise; "
               "write the stage number reached in the note.")


@task("cube_pick")
def cube_pick(trials: int = 5, seconds: float = 300.0, scorer: str = "operator", cube: str = "red cube",
              cube_x: float = 0.55, cube_y: float = 0.10, target_x: float = 0.55, target_y: float = -0.10,
              jitter_m: float = 0.0) -> Task:
    """Pick the cube up and place it on the blue square target.

    ``scorer="operator"`` (the real robot): one rubric judged by the operator with the stage ladder.
    ``scorer="auto"`` (simulation): success is the embodiment's privileged check, no prompt.
    ``trials`` repeats the single scene (epochs); the layout is the station's taped marks, in the base frame,
    with ``jitter_m`` of uniform xy noise per seed in simulation.
    """
    instruction = f"Pick up the small {cube} and place it on the blue square target."
    scene = Scene(
        id="cube",
        instruction=instruction,
        target=Target(kind="cube_on_target", spec={"cube": "red_cube/red_cube", "target": "target_marker/target",
                                                   "xy_tol": 0.03, "z_tol": 0.02, "release_width": 0.05}),
        init_seed=0,
        metadata={"layout": {"red_cube": [cube_x, cube_y, 0.001], "target_marker": [target_x, target_y, 0.0]},
                  "jitter_m": jitter_m, "rubric": CUBE_LADDER},
    )
    common = dict(name="cube_pick", scenes=[scene], max_seconds=float(seconds),
                  epochs=Epochs(count=int(trials), reducer="mean"),
                  metadata={"ladder": CUBE_LADDER, "layout_frame": "robot base, metres"})
    if scorer == "auto":
        return Task(scorer=success_at_end(), **common)
    if scorer == "operator":
        return Task(rubrics=[Rubric("placed", operator_scorer(), text=CUBE_LADDER)], **common)
    raise ValueError(f"scorer must be 'operator' or 'auto', got {scorer!r}")
