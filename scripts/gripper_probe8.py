#!/usr/bin/env python3
"""Hand probe, part 8: does the Hand apply less than 30 N when asked? Two ways, Hand only, no arm motion:
  sponge (default): grasp a kitchen sponge / foam block at 5, 10, 20, 30, 50 N and compare the finger width the Hand
                    reports after each grasp. Equal widths = equal force = the 30 N floor is real. No reading needed.
  --scale:          pinch a kitchen scale across its thickness (platform against one pad), read the grams at 5, 10,
                    20, 30 N (a 3 kg coffee scale is at its limit at 30 N; answer q on an overload).
Run at the station with teleop closed:  FRANKA_AT_STATION=1 .venv/bin/python scripts/gripper_probe8.py [--scale]
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import ROBOT_IP, check_at_station  # noqa: E402

FORCES_SPONGE = (5.0, 10.0, 20.0, 30.0, 50.0)
FORCES_SCALE = (5.0, 10.0, 20.0, 30.0)     # a 3 kg coffee scale reads up to 29 N; do not go higher on it


def main() -> int:
    check_at_station()
    import franky
    g = franky.Gripper(ROBOT_IP)
    g.move(0.08, 0.1)
    use_scale = "--scale" in sys.argv
    widths = []
    if use_scale:
        print("[probe8] fingers open. Put the scale between the pads, platform toward one finger, tared, hold it by the edges.")
        print("         A 3 kg scale is at its limit at 30 N: if a reading is >= 3000 g or shows an overload code, answer 'q'.")
    else:
        print("[probe8] fingers open. Put a sponge / foam block between the pads and hold it by the far end, fingers clear of the pads.")
    input("         Enter when ready... ")
    for f in (FORCES_SCALE if use_scale else FORCES_SPONGE):
        print(f"[probe8] grasp at {f:.0f} N ...")
        ok = g.grasp(0.0, 0.05, f, 0.01, 0.1)
        time.sleep(1.5)
        w = float(g.width)
        widths.append((f, w))
        if not use_scale:
            print(f"         grasped={ok}, sponge compressed to {w * 1000:.1f} mm")
            time.sleep(1.0)
            g.move(0.08, 0.1)
            time.sleep(0.5)
            continue
        print(f"         grasped={ok}, width {w:.4f} m. READ THE SCALE now (grams; N = grams x 9.81 / 1000).")
        reading = input("         scale reads [g] (Enter to skip, q to stop): ").strip()
        if reading.lower() == "q":
            g.move(0.08, 0.1)
            print("[probe8] stopped; fingers open")
            return 0
        if reading:
            try:
                print(f"         -> {float(reading) * 9.81 / 1000:.1f} N applied for {f:.0f} N commanded")
            except ValueError:
                pass
        g.move(0.08, 0.1)
        time.sleep(0.5)
    if not use_scale:
        print("[probe8] sponge width after each commanded force:")
        for f, w in widths:
            print(f"   {f:4.0f} N -> {w * 1000:5.1f} mm")
        spread = (max(w for _, w in widths) - min(w for _, w in widths)) * 1000
        print(f"   spread {spread:.1f} mm: " + ("the same at every force -> the Hand's 30 N floor is real" if spread < 1.5 else
                                                "different -> the Hand does apply less than 30 N"))
    print("[probe8] done, fingers open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
