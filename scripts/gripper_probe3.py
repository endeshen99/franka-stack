#!/usr/bin/env python3
"""Hand-only probe, part 3 (no arm motion): the true stop latency = how long the fingers keep moving after stop().
The Hand does not report its width while a command runs, so: calibrate the effective speed and start-up delay with
a full close, then for several speeds and stop times measure the distance travelled when stopped and back out the
latency. Run at the station with teleop closed:
    FRANKA_AT_STATION=1 .venv/bin/python scripts/gripper_probe3.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import ROBOT_IP, check_at_station  # noqa: E402

FULL = 0.08


def main() -> int:
    check_at_station()
    import franky
    g = franky.Gripper(ROBOT_IP)
    g.move(FULL, 0.1)
    print(f"[probe3] width {g.width:.4f}")
    cal = {}
    for speed in (0.01, 0.02, 0.04):
        t0 = time.monotonic()
        g.move(0.0, speed)
        t_full = time.monotonic() - t0
        g.move(FULL, 0.1)
        cal[speed] = t_full
        print(f"[probe3] full close at {speed:.2f} m/s: {t_full:.2f} s")
    # model: t_full = t_start + FULL / v_eff with the same start-up delay at every speed -> solve from the two
    # fastest, then report every stop as the time the fingers kept moving after stop() was CALLED
    (s1, t1), (s2, t2) = sorted(cal.items())[-2:]
    v1, v2 = s1, s2
    # v_eff = k * speed (the Hand ran at ~0.95 of the commanded speed in probe 1); t_start from the two equations
    k = (FULL / v1 - FULL / v2) / (t1 - t2)
    t_start = t1 - FULL / (k * v1)
    print(f"[probe3] model: fingers run at {k:.2f} x commanded speed, start-up delay {t_start:.2f} s")
    print("[probe3] stop latency: move_async(0, speed), sleep T, stop(); latency = (travelled / v_eff + t_start) - T")
    lats = []
    for speed in (0.01, 0.02, 0.04):
        for T in (0.6, 1.2):
            fut = g.move_async(0.0, speed)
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
            travelled = FULL - w
            lat = travelled / (k * speed) + t_start - T
            lats.append(lat)
            print(f"   speed {speed:.2f} T={T:.1f}: stop() returned in {t_ret:.2f} s, fingers at {w:.4f} (travelled {travelled * 1000:.0f} mm) "
                  f"-> kept moving {lat:.2f} s after stop() was called, {travelled * 1000 - (T - t_start) * k * speed * 1000:.0f} mm of coast")
            g.move(FULL, 0.1)
    lats.sort()
    print(f"[probe3] stop latency over {len(lats)} trials: min {lats[0]:.2f} s, median {lats[len(lats) // 2]:.2f} s, max {lats[-1]:.2f} s")
    print("[probe3] done, fingers open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
