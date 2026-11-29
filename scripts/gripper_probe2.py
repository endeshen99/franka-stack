#!/usr/bin/env python3
"""Hand-only probe, part 2 (no arm motion): what happens to a running move when another move arrives, and how
long each short move costs. Run at the station with teleop closed:
    FRANKA_AT_STATION=1 .venv/bin/python scripts/gripper_probe2.py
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
    g.move(0.08, 0.1)
    print(f"[probe2] width {g.width:.4f}")

    print("[probe2] A: new move while one runs: close at 0.02 m/s, after 0.8 s command OPEN at 0.02 m/s")
    f1 = g.move_async(0.0, 0.02)
    time.sleep(0.8)
    t0 = time.monotonic()
    w_at_cmd = g.width
    try:
        f2 = g.move_async(0.08, 0.02)
        r2 = f2.get()
        t_done = time.monotonic() - t0
        r2s = f"second move returned {r2} after {t_done:.2f} s"
    except Exception as exc:  # noqa: BLE001
        r2s = f"second move raised {type(exc).__name__}: {str(exc)[:90]} after {time.monotonic() - t0:.2f} s"
    try:
        r1 = f1.get()
        r1s = f"first move returned {r1}"
    except Exception as exc:  # noqa: BLE001
        r1s = f"first move raised {type(exc).__name__}: {str(exc)[:60]}"
    print(f"   width when the 2nd move was sent {w_at_cmd:.4f}; {r1s}; {r2s}; width now {g.width:.4f}")
    g.move(0.08, 0.1)

    print("[probe2] B: minimum width reached by the first move = how far it ran before the 2nd took over")
    f1 = g.move_async(0.0, 0.02)
    time.sleep(0.8)
    t0 = time.monotonic()
    g.move_async(0.08, 0.02)
    wmin, t_turn = 1.0, None
    while time.monotonic() - t0 < 4.0:
        w = g.width
        if w < wmin - 1e-4:
            wmin, t_turn = w, time.monotonic() - t0
        time.sleep(0.05)
    try:
        f1.get()
    except Exception:  # noqa: BLE001
        pass
    print(f"   fingers kept closing to {wmin:.4f} m, reversing {t_turn if t_turn is None else round(t_turn, 2)} s after the 2nd command")
    g.move(0.08, 0.1)

    print("[probe2] C: cost of short moves: ten 5 mm closes at 0.02 m/s (ideal 0.25 s each), blocking")
    ts = []
    w = 0.08
    for _ in range(10):
        w -= 0.005
        t0 = time.monotonic()
        g.move(w, 0.02)
        ts.append(time.monotonic() - t0)
    print(f"   per move: {' '.join(f'{t:.2f}' for t in ts)} s  (mean {sum(ts) / len(ts):.2f} s -> overhead {sum(ts) / len(ts) - 0.25:.2f} s each)")
    g.move(0.08, 0.1)
    print("[probe2] done, fingers open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
