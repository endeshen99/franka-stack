# Task: {task_name} (implementor mode: perceive, then act)

{description}

# What changed

A privileged version of this skill exists. It was written against `get_object_pose(name)`, which returned exact object poses from the simulator. That function is gone: on the real robot there is no ground truth, only two cameras. Your job is the Implementor's: keep the manipulation strategy of the reference skill, but obtain the object poses it needs (what `get_object_pose` used to return) from the camera images yourself (colour and/or depth segmentation, `pixel_to_base`, geometry).

# Reference skill (privileged; `get_object_pose` is NOT available to you)

```python
{reference_skill}
```

# Scene facts

{scene_facts}

# Skill API (the only functions you may call)

{api_docs}

You may `import cv2`, `import numpy as np` and `import math`. Nothing else.

{grasp_note}

{previous_skill_section}

{failure_section}

# Your job

Write the complete `skill.py` (with `def run():`). Perceive from the cameras, compute the object poses in the base frame, then execute the pick-and-place. Verify the grasp with `is_grasped()` / `get_gripper_width()`. Prefer robust perception: use the shoulder camera for the global layout, the wrist camera from above the object for a precise position before descending, take medians over pixel patches instead of single pixels, ignore NaN depth, and sanity-check results against the known object sizes and the table height. Iteration {iteration} of {max_iters}; the target is {target_pct} % success over {trials} trials.
