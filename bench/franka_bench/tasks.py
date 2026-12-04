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
               "3 placed (cube set down covering the tape mark), 4 released (gripper open, cube at rest, arm clear). "
               "Answer y when stage 4 is reached, partial when an earlier stage was reached, n otherwise; "
               "write the stage number reached in the note.")


# the station's taped marks (scripts/touch_points.py, 2026-11-30), base frame; z: on the table
CUBE_MARK = (0.4717, -0.084)
TARGET_MARK = (0.4188, 0.1914)


@task("cube_pick")
def cube_pick(trials: int = 5, seconds: float = 300.0, scorer: str = "operator", cube: str = "orange cube",
              target: str = "black tape mark", cube_x: float = CUBE_MARK[0], cube_y: float = CUBE_MARK[1],
              target_x: float = TARGET_MARK[0], target_y: float = TARGET_MARK[1], jitter_m: float = 0.0) -> Task:
    """Pick the cube up and set it down on the target mark.

    ``scorer="operator"`` (the real robot): one rubric judged by the operator with the stage ladder.
    ``scorer="auto"`` (simulation): success is the embodiment's privileged check, no prompt.
    ``trials`` repeats the single scene (epochs); the layout defaults to the station's taped marks (base frame,
    objects on the table), with ``jitter_m`` of uniform xy noise per seed in simulation. ``cube`` / ``target``
    name the objects in the instruction (``-T target="blue square"``). The station target is a black tape
    mark; "placed" means the cube covers it, so the sim check is the cube centre within 2 cm of the mark per axis
    (``marker_half_m`` 0.039 - ``cube_half_m`` 0.019; the cube is 3.8 cm, 1.5 in).
    """
    instruction = f"Pick up the small {cube} and place it on the {target}."
    scene = Scene(
        id="cube",
        instruction=instruction,
        target=Target(kind="cube_on_target", spec={"cube": "red_cube/red_cube", "target": "target_marker/target",
                                                   "marker_half_m": 0.039, "cube_half_m": 0.019, "z_tol": 0.02,
                                                   "release_width": 0.05}),
        init_seed=0,
        metadata={"layout": {"red_cube": [cube_x, cube_y, None], "target_marker": [target_x, target_y, None],
                             "v60_dripper": PARKED["v60_dripper"], "ycb_mug": PARKED["ycb_mug"]},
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


# ----- the pour-over benchmark (six subtasks; notes/baselines_plan.md) -------------------------------------------
# Each entry: instruction (what the policy is told), the stage ladder (the operator's partial credit; the last stage
# is success), the cap in seconds. Objects sit on taped marks placed by the operator; no layout is encoded here
# until the station session measures the marks. The kettle is UNPLUGGED for every autonomous policy and holds
# cold water; "switch on" is judged by the switch position alone.
POUR_OVER = {
    "place_dripper": dict(
        instruction="Pick up the coffee dripper and set it on top of the mug.",
        ladder=("1 grasped: the dripper is lifted off the table", "2 carried: the dripper is above the mug",
                "3 placed: the dripper rests on the mug rim and stays there", "4 released: gripper open, arm clear, dripper still seated"),
        seconds=300.0),
    "filter_paper": dict(
        instruction="Take one paper filter and put it inside the dripper.",
        ladder=("1 grasped: one filter is lifted off the stack", "2 carried: the filter is above the dripper",
                "3 inserted: the filter sits inside the dripper cone", "4 released: gripper open, filter stays in, arm clear"),
        seconds=300.0),
    "scoop_grounds": dict(
        instruction="Use the scoop to put coffee grounds from the container into the filter in the dripper.",
        ladder=("1 grasped: the scoop is lifted", "2 loaded: the scoop comes out of the container carrying grounds",
                "3 delivered: grounds visibly land inside the filter", "4 done: scoop set down, gripper open, arm clear"),
        seconds=300.0),
    "kettle_switch": dict(
        instruction="Switch the kettle on.",
        ladder=("1 reached: the fingertips are within 5 cm of the switch", "2 touched: the fingers contact the switch",
                "3 switched: the switch is in the ON position (kettle is unplugged; judge the switch only)"),
        seconds=300.0),
    "pour": dict(
        instruction="Pick up the kettle and pour water onto the coffee in the dripper: a small first pour to wet the grounds, "
                    "a short pause, then the main pour until the dripper is about two thirds full, then put the kettle back where it was.",
        ladder=("1 lifted: the kettle is off its base and upright", "2 bloom: water visibly enters the dripper, then the pouring stops",
                "3 main pour: water enters again and reaches about two thirds of the dripper, nothing lands outside the dripper or mug",
                "4 returned: kettle set down upright on its mark and released"),
        seconds=480.0),
    "remove_dripper": dict(
        instruction="Lift the dripper off the mug and set it down on the tray.",
        ladder=("1 grasped: the dripper is held", "2 lifted: the dripper is clear of the mug", "3 placed: the dripper stands on the tray",
                "4 released: gripper open, dripper upright, arm clear"),
        seconds=300.0),
}

_LADDER_RULE = ("Answer y when the last stage is reached, partial when an earlier stage was reached, n otherwise; write the "
                "highest stage number reached in the note. Anything knocked over or liquid outside the mug, dripper or "
                "tray is n regardless of stage.")


def ladder_text(name: str) -> str:
    spec = POUR_OVER[name]
    return "Stage ladder: " + "; ".join(spec["ladder"]) + ". " + _LADDER_RULE


# Parking spots below the table's far corner for the sim assets a task does not use: an asset that a layout does
# not list keeps its last pose across trials (a mug left on the mark after place_dripper sat in cube_pick's camera
# scan), and two bodies dropped on the same point interpenetrate and get thrown, so each asset has its own spot.
PARKED = {"red_cube": [0.85, 0.55, -0.6], "target_marker": [0.85, 0.75, -0.6],
          "v60_dripper": [1.05, 0.55, -0.6], "ycb_mug": [1.05, 0.85, -0.6]}

# sim layout of place_dripper: the dripper on the cube's mark, the mug on the target mark (28 cm apart), the cube
# task's objects parked. The sim mug is YCB 025 (93 mm rim, 81.3 mm tall, sim/assets/ycb_mug);
# the dripper is the parametric V60-02 (sim/assets/v60_dripper, 100 mm foot ring).
PLACE_DRIPPER_LAYOUT = {"v60_dripper": [CUBE_MARK[0], CUBE_MARK[1], None], "ycb_mug": [TARGET_MARK[0], TARGET_MARK[1], None],
                        "red_cube": PARKED["red_cube"], "target_marker": PARKED["target_marker"]}
PLACE_DRIPPER_TARGET = Target(kind="dripper_on_mug",
                              spec={"dripper": "v60_dripper/v60_dripper", "mug": "ycb_mug/ycb_mug", "mug_height_m": 0.0813,
                                    "xy_tol_m": 0.02, "z_tol_m": 0.012, "tilt_max_deg": 10.0, "release_width": 0.05,
                                    "hold_steps": 15})


@task("pour_over")
def pour_over(subtask: str = "place_dripper", trials: int = 5, seconds: float | None = None, scorer: str = "operator",
              jitter_m: float = 0.0, hint: str = "") -> Task:
    """One pour-over subtask (``-T subtask=NAME``); ``trials`` epochs. ``hint`` is appended to the instruction
    (e.g. ``-T hint="Grasp the dripper by its handle tab."``) and recorded in the task metadata, so a run with a
    grasp hint is distinguishable from the bare benchmark.

    ``scorer="operator"`` (the arm): the operator judges with the stage ladder. ``scorer="auto"`` (simulation,
    ``place_dripper`` only so far): the sim places the dripper and the mug on the station marks (``jitter_m`` of
    xy noise per seed) and the embodiment's privileged check scores "rests on the mug rim and stays there":
    foot within 2 cm of the mug axis, base within 12 mm of the rim height, tilt under 10 deg, released, for 1 s."""
    if subtask not in POUR_OVER:
        raise ValueError(f"subtask must be one of {sorted(POUR_OVER)}, got {subtask!r}")
    spec = POUR_OVER[subtask]
    text = ladder_text(subtask)
    metadata = {"rubric": text, "kettle": "unplugged, cold water" if subtask in ("kettle_switch", "pour") else None}
    target = None
    if scorer == "auto":
        if subtask != "place_dripper":
            raise ValueError(f"scorer='auto' has a sim scene for place_dripper only, not {subtask!r}")
        metadata.update(layout=dict(PLACE_DRIPPER_LAYOUT), jitter_m=jitter_m)
        target = PLACE_DRIPPER_TARGET
    elif scorer != "operator":
        raise ValueError(f"scorer must be 'operator' or 'auto', got {scorer!r}")
    instruction = spec["instruction"] + (f" {hint.strip()}" if hint and hint.strip() else "")
    scene = Scene(id=subtask, instruction=instruction, init_seed=0, target=target, metadata=metadata)
    common = dict(name=f"pour_over_{subtask}", scenes=[scene],
                  max_seconds=float(seconds if seconds is not None else spec["seconds"]),
                  epochs=Epochs(count=int(trials), reducer="mean"),
                  metadata={"benchmark": "pour_over", "subtask": subtask, "ladder": list(spec["ladder"]),
                            "layout_frame": "robot base, metres", "hint": hint.strip() or None})
    if scorer == "auto":
        return Task(scorer=success_at_end(), **common)
    return Task(rubrics=[Rubric("stage", operator_scorer(), text=text)], **common)
