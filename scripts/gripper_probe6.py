#!/usr/bin/env python3
"""Hand probe, part 6: with franky.Robot connected (FCI, no motion), which interruption still works?
(a) stop()  (b) a superseding move to the estimated current width  (c) a superseding grasp  (d) a fresh
franky.Gripper created AFTER the robot, stop()  (e) robot object deleted again, stop(). 15 mm/s close, interrupt 1.5 s
in, three each. Run at the station with teleop closed:
    FRANKA_AT_STATION=1 .venv/bin/python scripts/gripper_probe6.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import ROBOT_IP, check_at_station  # noqa: E402

FULL, SPEED, K, T_START, T = 0.08, 0.015, 1.05, 0.43, 1.5


def trial(g, how: str) -> str:
    fut = g.move_async(0.0, SPEED)
    time.sleep(T)
    w_est = FULL - (T - T_START) * K * SPEED
    t0 = time.monotonic()
    second = None
    if how == "stop":
        g.stop()
    elif how == "move":
        second = g.move_async(w_est, 0.05)
    elif how == "grasp":
        second = g.grasp_async(w_est, 0.05, 20.0, 0.01, 0.01)
    t_cmd = time.monotonic() - t0
    try:
        fut.get()
    except Exception:  # noqa: BLE001
        pass
    t_first_done = time.monotonic() - t0
    if second is not None:
        try:
            second.get()
        except Exception as exc:  # noqa: BLE001
            print(f"      (second command raised {type(exc).__name__}: {str(exc)[:60]})")
    time.sleep(0.6)
    w = float(g.width)
    tr = FULL - w
    lat = tr / (K * SPEED) + T_START - T
    g.move(FULL, 0.1)
    time.sleep(0.4)
    note = "   LOST (ran to the end)" if w < 0.003 else ""
    return (f"{how:5s}: command returned {t_cmd:.2f} s, first move ended {t_first_done:.2f} s after it, width {w:.4f} "
            f"(target {w_est:.4f}), kept moving {lat:.2f} s{note}")


def main() -> int:
    check_at_station()
    import franky
    g = franky.Gripper(ROBOT_IP)
    g.move(FULL, 0.1)
    robot = franky.Robot(ROBOT_IP)
    _ = robot.state
    print("[probe6] robot connected (FCI, no motion); gripper created before it")
    for how in ("stop", "move", "grasp"):
        for _ in range(3):
            print("   " + trial(g, how))
    print("[probe6] d: a fresh franky.Gripper created AFTER the robot")
    g2 = franky.Gripper(ROBOT_IP)
    for _ in range(2):
        print("   " + trial(g2, "stop"))
    print("[probe6] e: robot object deleted")
    del robot
    time.sleep(1.0)
    for _ in range(2):
        print("   " + trial(g2, "stop"))
    print("[probe6] done, fingers open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
