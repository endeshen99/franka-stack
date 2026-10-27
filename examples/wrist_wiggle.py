"""Wrist wiggle: read q, move joint 7 by +0.035 rad with a slow JointMotion, print done.

Reproduces the libfranka smoke test with franky.  Refuses to touch the arm unless
``--robot-run`` is given; ``--dry-run`` exercises the same code path on FakeRobot.

Timing: franky/Ruckig motions are time-optimal under the scaled limits, so there is no
duration argument.  With the global factor 0.1 and a per-motion factor of 0.05 the
effective factor is 0.005, which for a 0.035 rad move on joint 7 (FR3 limits ~2.6 rad/s,
10 rad/s^2) gives a trapezoid of roughly 3 s.  Tune with ``--motion-dyn``.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import DEFAULT_COLLISION_FORCE_N, DEFAULT_COLLISION_TORQUE_NM, ROBOT_IP, FakeRobot, FrankaArm  # noqa: E402

DELTA_J7 = 0.035  # rad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot-run", action="store_true", help="REQUIRED to connect to the real arm")
    ap.add_argument("--dry-run", action="store_true", help="use FakeRobot (no network)")
    ap.add_argument("--ip", default=ROBOT_IP)
    ap.add_argument("--robot-dyn", type=float, default=0.1, help="global relative dynamics factor")
    ap.add_argument("--motion-dyn", type=float, default=0.05, help="per-motion factor (multiplies global)")
    ap.add_argument("--delta", type=float, default=DELTA_J7, help="joint-7 delta [rad]")
    ap.add_argument("--collision-nm", type=float, default=DEFAULT_COLLISION_TORQUE_NM, help="collision torque threshold [Nm]")
    ap.add_argument("--collision-n", type=float, default=DEFAULT_COLLISION_FORCE_N, help="collision force threshold [N]")
    args = ap.parse_args()

    if args.dry_run or not args.robot_run:
        if not args.dry_run:
            print("Refusing to connect: pass --robot-run to use the arm, or --dry-run to simulate.")
            if not args.robot_run:
                print("Running in dry-run mode instead.")
        robot = FakeRobot()
    else:
        print(f"*** Connecting to the REAL robot at {args.ip}. Stay clear of the arm. ***")
        robot = FrankaArm()

    robot.connect(args.ip, relative_dynamics_factor=args.robot_dyn,
                  collision_torque_nm=args.collision_nm, collision_force_n=args.collision_n)
    state = robot.get_state()
    q0 = state["q"]
    print("q now   :", np.round(q0, 5).tolist())

    q1 = q0.copy()
    q1[6] += args.delta
    print("q target:", np.round(q1, 5).tolist(),
          f"(joint 7 {'+' if args.delta >= 0 else ''}{args.delta} rad, effective dyn={args.robot_dyn * args.motion_dyn:.4f})")

    if args.robot_run and not args.dry_run:
        input(f"Press Enter to move joint 7 by {args.delta:+.3f} rad (Ctrl-C aborts)... ")
    t0 = time.time()
    robot.move_joints(q1, blocking=True, dynamics=args.motion_dyn)
    dt = time.time() - t0

    q_end = robot.get_state()["q"]
    print("q after :", np.round(q_end, 5).tolist())
    print(f"joint 7 moved {q_end[6] - q0[6]:+.5f} rad in {dt:.2f} s")
    print("done")
    robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
