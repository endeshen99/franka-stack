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
    for T in ((0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 3.0) if "--part-a" in sys.argv else ()):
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

    print("[probe4] B: through FrankaArm's gripper thread (teleop's path) vs direct on the same connection, "
          "close at 0.015 m/s, stop after 1.5 s, three of each")
    arm = FrankaArm()
    arm.connect()
    try:
        arm.gripper_move(FULL, 0.1).wait(5.0)
        g2 = arm._gripper
        for i in range(6):
            via_thread = i % 2 == 0
            T = 1.5
            if via_thread:
                arm.gripper_move(0.0, SPEED)
                time.sleep(T)
                t0 = time.monotonic()
                fut = arm.gripper_stop()
                fut.wait(12.0)
                t_ret = time.monotonic() - t0
            else:
                mf = g2.move_async(0.0, SPEED)
                time.sleep(T)
                t0 = time.monotonic()
                g2.stop()
                t_ret = time.monotonic() - t0
                try:
                    mf.get()
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.8)
            w = float(g2.width)
            tr = FULL - w
            print(f"   {'thread' if via_thread else 'direct'}: stop done in {t_ret:.2f} s, width {w:.4f} -> kept moving "
                  f"{latency(tr, T):.2f} s, coast {max(tr - (T - T_START) * K * SPEED, 0) * 1000:.0f} mm"
                  f"{'   (ran to the end)' if w < 0.003 else ''}")
            if via_thread:
                arm.gripper_move(FULL, 0.1).wait(5.0)
            else:
                g2.move(FULL, 0.1)
            time.sleep(0.5)
    finally:
        arm.close()
    print("[probe4] done, fingers open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
