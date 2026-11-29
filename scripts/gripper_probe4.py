#!/usr/bin/env python3
"""Hand-only probe, part 4 (no arm motion): stop latency as a function of WHEN the stop is sent into a slow move,
directly on franky.Gripper and through FrankaArm's gripper thread (the path teleop uses). Run at the station with
teleop closed:
    FRANKA_AT_STATION=1 .venv/bin/python scripts/gripper_probe4.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import ROBOT_IP, FrankaArm, check_at_station  # noqa: E402

FULL, SPEED, K, T_START = 0.08, 0.015, 1.05, 0.43     # effective-speed model from probe3


def latency(travelled: float, T: float) -> float:
    return travelled / (K * SPEED) + T_START - T


def main() -> int:
    check_at_station()
    import franky
    g = franky.Gripper(ROBOT_IP)
    g.move(FULL, 0.1)
    print(f"[probe4] width {g.width:.4f}; close at {SPEED} m/s takes ~{FULL / (K * SPEED) + T_START:.1f} s")
    print("[probe4] A: direct franky.Gripper: move_async(0, 0.015), stop() after T")
    for T in (0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 3.0):
        fut = g.move_async(0.0, SPEED)
        time.sleep(T)
        t0 = time.monotonic()
        g.stop()
        t_ret = time.monotonic() - t0
        try:
            fut.get()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.3)
        w = g.width
        tr = FULL - w
        print(f"   T={T:.1f}: stop() returned in {t_ret:.2f} s, width {w:.4f} -> kept moving {latency(tr, T):.2f} s, "
              f"coast {max(tr - (T - T_START) * K * SPEED, 0) * 1000:.0f} mm{'   (ran to the end)' if w < 0.003 else ''}")
        g.move(FULL, 0.1)
    del g
    time.sleep(1.0)

    print("[probe4] B: through FrankaArm's gripper thread (teleop's path): gripper_move(0, 0.015), gripper_stop() after T")
    arm = FrankaArm()
    arm.connect()
    try:
        arm.gripper_move(FULL, 0.1).wait(5.0)
        for T in (0.6, 1.0, 1.5, 2.5):
            arm.gripper_move(0.0, SPEED)
            time.sleep(T)
            t0 = time.monotonic()
            fut = arm.gripper_stop()
            fut.wait(6.0)
            t_ret = time.monotonic() - t0
            time.sleep(0.6)
            w = float(arm.gripper_width)
            tr = FULL - w
            print(f"   T={T:.1f}: gripper_stop() future done in {t_ret:.2f} s, width {w:.4f} -> kept moving {latency(tr, T):.2f} s, "
                  f"coast {max(tr - (T - T_START) * K * SPEED, 0) * 1000:.0f} mm{'   (ran to the end)' if w < 0.003 else ''}")
            arm.gripper_move(FULL, 0.1).wait(5.0)
    finally:
        arm.close()
    print("[probe4] done, fingers open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
