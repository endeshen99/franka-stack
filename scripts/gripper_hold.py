#!/usr/bin/env python3
"""Hold a grasp at the given force(s) until Enter, for feel tests ("can I pull a paper plate out at 5 N vs 30 N?").
Hand only, no arm motion. Keep fingers out of the jaws; pull the object along its own plane, not toward the hand.
    FRANKA_AT_STATION=1 .venv/bin/python scripts/gripper_hold.py 5 30
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import ROBOT_IP, check_at_station  # noqa: E402


def main() -> int:
    check_at_station()
    forces = [float(a) for a in sys.argv[1:] if not a.startswith("-")] or [5.0, 30.0]
    import franky
    g = franky.Gripper(ROBOT_IP)
    g.move(0.08, 0.1)
    for f in forces:
        input(f"[hold] fingers open. Put the object between the pads, hand clear, then Enter to grasp at {f:.0f} N... ")
        ok = g.grasp(0.0, 0.05, f, 0.01, 0.1)
        time.sleep(0.8)
        print(f"       grasped={ok}, width {g.width * 1000:.1f} mm, holding at {f:.0f} N. Try to pull it out.")
        input("       Enter to release... ")
        g.move(0.08, 0.1)
        time.sleep(0.5)
    print("[hold] done, fingers open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
