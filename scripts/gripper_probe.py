#!/usr/bin/env python3
"""Probe the Franka Hand alone (no arm motion): does it honour slow speeds, and does stop() land mid-move?

Run at the station only, with teleop closed (the Hand takes one client):
    FRANKA_AT_STATION=1 .venv/bin/python scripts/gripper_probe.py
Prints the time a full close takes at 0.02 / 0.05 / 0.10 m/s (a speed floor shows up as equal times), then starts
a slow close, calls stop() after 1 s and reports where the fingers ended up (a working stop leaves them partly open).
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import ROBOT_IP, check_at_station  # noqa: E402


def main() -> int:
    check_at_station()
    import franky
    g = franky.Gripper(ROBOT_IP)
    print(f"[probe] Hand connected, width {g.width:.4f} m, max {g.max_width:.4f} m")
    g.move(0.08, 0.1)
    print("[probe] speed test: full close from 0.08 m, then re-open")
    for speed in (0.02, 0.05, 0.10):
        t0 = time.monotonic()
        ok = g.move(0.0, speed)
        dt = time.monotonic() - t0
        print(f"   speed {speed:.2f} m/s -> {dt:.2f} s for 0.08 m = {0.08 / dt:.3f} m/s effective (ok={ok})")
        g.move(0.08, 0.1)
    for stopper in ("stop", "stop_async"):
        print(f"[probe] stop test ({stopper}): close at 0.02 m/s, {stopper}() after 1.0 s")
        fut = g.move_async(0.0, 0.02)
        time.sleep(1.0)
        t0 = time.monotonic()
        if stopper == "stop":
            r = g.stop()
        else:
            r = g.stop_async().get()
        t_stop = time.monotonic() - t0
        try:
            mv = fut.get()
        except Exception as exc:  # noqa: BLE001
            mv = f"raised {type(exc).__name__}: {str(exc)[:80]}"
        time.sleep(0.5)
        w = g.width
        print(f"   {stopper}() returned {r} after {t_stop:.2f} s; move future -> {mv}; width 0.5 s later {w:.4f} m "
              f"({'STOPPED mid-move' if w > 0.01 else 'did NOT stop: fingers closed'})")
        g.move(0.08, 0.1)
    print("[probe] done, fingers open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
