#!/usr/bin/env python3
"""Move the arm over the place mark (black tape) or the cube's start spot (white marker) so a mark can be put back
where the demonstrations had it.

    .venv/bin/python scripts/goto_mark.py place           # where the demo released the cube (black tape)
    .venv/bin/python scripts/goto_mark.py grasp           # where the demo closed on the cube (white marker)
                                          [--episode data/episodes/ep_...] [--port 7447]

Needs the robot server running (scripts/robot_server.py). Takes the point from the episode's gripper events (default
episode: the Dec 3 demo the policies were trained on), streams the arm there through the server's ``servo_pose`` in
two legs (over the point at 15 cm, then down to 3 cm above the recorded height) at about 4 cm/s, and waits. Put the
mark back under the fingertips, press Enter, and it homes the arm the same way. MOVES THE ARM: station only, E-stop
in hand, Desk closed.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_episode import ServerClient  # noqa: E402

DEFAULT_EP = "data/episodes/ep_20261203_141336_623c"
TRANSIT_Z = 0.15          # height of the first leg [m]
HOVER_M = 0.03            # above the recorded release height
SPEED = 0.04              # m/s along the path
HZ = 15.0


def mark_pose(ep_dir: str, which: str):
    """EE position and orientation (xyzw) at the episode's first grasp (open -> closed on the cube) or last release
    (closed -> open)."""
    z = np.load(os.path.join(ep_dir, "steps.npz"))
    g = z["gripper_width"]
    closed = g < 0.05
    if which == "grasp":
        idx = [i for i in range(1, len(g)) if not closed[i - 1] and closed[i]]
        i = idx[0] if idx else None
    else:
        idx = [i for i in range(1, len(g)) if closed[i - 1] and not closed[i]]
        i = idx[-1] if idx else None
    if i is None:
        raise SystemExit(f"{ep_dir}: no gripper {which} in the episode")
    return np.asarray(z["ee_pos"][i], dtype=float), np.asarray(z["ee_quat"][i], dtype=float)


def stream_to(call, target, quat, speed=SPEED, hz=HZ) -> np.ndarray:
    """Straight line from the current commanded/measured position to `target`, one servo_pose per control period."""
    s = call("state")
    start = np.asarray(s["cmd_pos"] or s["ee_pos"], dtype=float)
    d = float(np.linalg.norm(target - start))
    n = max(1, int(np.ceil(d / speed * hz)))
    for k in range(1, n + 1):
        p = start + (target - start) * (k / n)
        r = call("servo_pose", pos=p.tolist(), quat_xyzw=quat.tolist())
        if r.get("takeover"):
            raise SystemExit("the server is in a takeover: release it first")
    # hold the final target until the arm has arrived (servo tracking lags the command a little)
    for _ in range(int(3 * hz)):
        call("servo_pose", pos=target.tolist(), quat_xyzw=quat.tolist())
        err = np.linalg.norm(np.asarray(call("state")["ee_pos"]) - target)
        if err < 0.005:
            break
    return np.asarray(call("state")["ee_pos"], dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("which", nargs="?", choices=("place", "grasp"), default="place",
                    help="place = the release point (black tape), grasp = where the cube was picked (white marker)")
    ap.add_argument("--episode", default=DEFAULT_EP)
    ap.add_argument("--port", type=int, default=7447)
    ap.add_argument("--no-wait", action="store_true", help="do not wait for Enter / do not home (tests)")
    args = ap.parse_args()
    pos, quat = mark_pose(args.episode, args.which)
    label = "place mark (release)" if args.which == "place" else "cube start (grasp)"
    print(f"{label} from {os.path.basename(args.episode)}: x {pos[0]:.3f} y {pos[1]:.3f} z {pos[2]:.3f} m")
    call = ServerClient("127.0.0.1", args.port)
    info = call("info")
    print(f"server: backend {info.get('backend')}, max step {info.get('max_step_m')} m per command")
    s = call("state")
    print(f"arm now: {np.round(s['ee_pos'], 3).tolist()}, gripper {s['gripper_width']:.3f} m")
    over = np.array([pos[0], pos[1], TRANSIT_Z])
    hover = np.array([pos[0], pos[1], pos[2] + HOVER_M])
    print(f"leg 1: over the mark at z {TRANSIT_Z:.2f} ...", flush=True)
    reached = stream_to(call, over, quat)
    print(f"  at {np.round(reached, 3).tolist()}")
    print(f"leg 2: down to {HOVER_M * 100:.0f} cm above the recorded height ...", flush=True)
    reached = stream_to(call, hover, quat)
    err = float(np.linalg.norm(reached - hover))
    print(f"  at {np.round(reached, 3).tolist()} ({err * 1000:.1f} mm from the target)")
    if args.no_wait:
        return 0 if err < 0.01 else 1
    print(f"\nThe fingertips are over the {label}. Put the mark back under them, then press Enter to home the arm.")
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        print("not homing")
        return 0
    print("leg 3: back up to transit height ...", flush=True)
    stream_to(call, over, quat)
    print("homing ...", flush=True)
    r = call("home")
    print(f"home: {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
