#!/usr/bin/env python3
"""Hand probe, part 7 (arm connected over FCI, no motion): do QUEUED moves run back to back without the 0.25 s idle
gap? Six 10 mm segments at 15 mm/s (0.67 s of travel each): (1) sequential blocking moves, (2) all six queued at once
with move_async, (3) each queued when the previous one is 0.3 s old, (4) a queued chain with a 1 s gap in the
middle (the operator let go, then held again). Run at the station with teleop closed:
    FRANKA_AT_STATION=1 .venv/bin/python scripts/gripper_probe7.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import ROBOT_IP, check_at_station  # noqa: E402

FULL, SPEED, SEG, N = 0.08, 0.015, 0.010, 6
TRAVEL = SEG / SPEED


def targets():
    return [round(FULL - SEG * (i + 1), 4) for i in range(N)]


def main() -> int:
    check_at_station()
    import franky
    g = franky.Gripper(ROBOT_IP)
    robot = franky.Robot(ROBOT_IP)
    _ = robot.state
    g.move(FULL, 0.1)
    print(f"[probe7] arm connected; {N} segments of {SEG * 1000:.0f} mm at {SPEED * 1000:.0f} mm/s = {TRAVEL:.2f} s of travel each, "
          f"{N * TRAVEL:.1f} s if gapless")

    print("[probe7] 1: sequential blocking moves")
    t0 = time.monotonic()
    ts = []
    for w in targets():
        t1 = time.monotonic()
        g.move(w, SPEED)
        ts.append(time.monotonic() - t1)
    total = time.monotonic() - t0
    print(f"   total {total:.2f} s; per segment {' '.join(f'{t:.2f}' for t in ts)} -> gap per command {total / N - TRAVEL:.2f} s; width {g.width:.4f}")
    g.move(FULL, 0.1)
    time.sleep(0.5)

    print("[probe7] 2: all six queued at once (move_async back to back)")
    t0 = time.monotonic()
    futs = [g.move_async(w, SPEED) for w in targets()]
    done_t = []
    for f in futs:
        try:
            f.get()
        except Exception as exc:  # noqa: BLE001
            print(f"      (a queued move raised {type(exc).__name__}: {str(exc)[:60]})")
        done_t.append(time.monotonic() - t0)
    total = time.monotonic() - t0
    print(f"   total {total:.2f} s; completions at {' '.join(f'{t:.2f}' for t in done_t)} -> gap per command {total / N - TRAVEL:.2f} s; width {g.width:.4f}")
    g.move(FULL, 0.1)
    time.sleep(0.5)

    print("[probe7] 3: each queued 0.3 s after the previous was issued (queue depth ~1)")
    t0 = time.monotonic()
    futs = []
    for w in targets():
        futs.append(g.move_async(w, SPEED))
        time.sleep(0.3)
    for f in futs:
        try:
            f.get()
        except Exception as exc:  # noqa: BLE001
            print(f"      (a queued move raised {type(exc).__name__}: {str(exc)[:60]})")
    total = time.monotonic() - t0
    print(f"   total {total:.2f} s -> gap per command {total / N - TRAVEL:.2f} s; width {g.width:.4f}")
    g.move(FULL, 0.1)
    time.sleep(0.5)

    print("[probe7] 4: three queued, 1.0 s pause, three more (release and re-hold)")
    t0 = time.monotonic()
    tg = targets()
    futs = [g.move_async(w, SPEED) for w in tg[:3]]
    for f in futs:
        f.get()
    t_mid = time.monotonic() - t0
    w_mid = g.width
    time.sleep(1.0)
    futs = [g.move_async(w, SPEED) for w in tg[3:]]
    for f in futs:
        f.get()
    total = time.monotonic() - t0
    print(f"   first three done at {t_mid:.2f} s (width then {w_mid:.4f}), all done at {total:.2f} s; width {g.width:.4f}")
    g.move(FULL, 0.1)
    print("[probe7] done, fingers open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
