"""Key-pose controller: scripted pick-and-place from object state, the same code in the twin and on the arm.

Key poses live in the object's frame and are turned into base-frame targets at run time from the object's pose
(``state``); motion goes through the robot server's ops (``primitives``), so a sim server and the real server run
the same plan.  ``grasps`` proposes gripper poses from the object's shape, ``plan`` holds the key-pose records,
``checks`` the per-step checks and the success rule, ``runner`` executes plans over start states with stage
scoring.  CLI: ``scripts/keypose_run.py``.  Spec: notes/keypose_spec.md.
"""
