#!/usr/bin/env python3
"""Hand-only probe, part 5: what makes stop() get lost? Same session, 15 mm/s close, stop() 1.5 s in, three stops per
condition: (A) gripper alone; (B) a thread reading the width at 10 Hz during the move; (C) franky.Robot connected to
the arm (FCI, no motion, no polling); (D) arm connected + polling. Run at the station with teleop closed:
    FRANKA_AT_STATION=1 .venv/bin/python scripts/gripper_probe5.py
"""
from __future__ import annotations

import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import ROBOT_IP, check_at_station  # noqa: E402

FULL, SPEED, K, T_START, T = 0.08, 0.015, 1.05, 0.43, 1.5


def trial(g, polling: bool) -> str:
    stop_poll = threading.Event()
    reads = [0]

    def poll():
        while not stop_poll.is_set():
            try:
                _ = g.width
                reads[0] += 1
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.1)

    th = threading.Thread(target=poll, daemon=True) if polling else None
    if th:
        th.start()
    fut = g.move_async(0.0, SPEED)
    time.sleep(T)
    t0 = time.monotonic()
    g.stop()
    t_ret = time.monotonic() - t0
    try:
        fut.get()
    except Exception:  # noqa: BLE001
        pass
    stop_poll.set()
    if th:
        th.join(1.0)
    time.sleep(0.6)
    w = float(g.width)
    tr = FULL - w
    lat = tr / (K * SPEED) + T_START - T
    g.move(FULL, 0.1)
    time.sleep(0.4)
    return (f"stop returned {t_ret:.2f} s, width {w:.4f}, kept moving {lat:.2f} s"
            f"{f', {reads[0]} width reads' if polling else ''}{'   LOST (ran to the end)' if w < 0.003 else ''}")


def main() -> int:
    check_at_station()
    import franky
    g = franky.Gripper(ROBOT_IP)
    g.move(FULL, 0.1)
    print(f"[probe5] width {g.width:.4f}")
    print("[probe5] A: gripper alone")
    for _ in range(3):
        print("   " + trial(g, polling=False))
    print("[probe5] B: gripper + width polling at 10 Hz during the move")
    for _ in range(3):
        print("   " + trial(g, polling=True))
    print("[probe5] connecting franky.Robot (FCI, no motion)")
    robot = franky.Robot(ROBOT_IP)
    st = robot.state
    print(f"   robot state read ok (q[0]={st.q[0]:+.3f})")
    print("[probe5] C: gripper + arm connected, no polling")
    for _ in range(3):
        print("   " + trial(g, polling=False))
    print("[probe5] D: gripper + arm connected + width polling")
    for _ in range(3):
        print("   " + trial(g, polling=True))
    print("[probe5] A again: no polling (arm still connected) -> does the state recover?")
    for _ in range(2):
        print("   " + trial(g, polling=False))
    print("[probe5] done, fingers open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
