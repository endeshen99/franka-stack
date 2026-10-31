#!/usr/bin/env python3
"""Choose WORKSPACE_YAW and WORKSPACE_REACH (robot.py) for the real table rectangle.

The tasks lay out their objects in a workspace frame yawed about the base z axis: the cube_on_target box is the
cube's +-RESET_RANGE randomisation square (plus half an edge) at lateral -0.10 and the 10 x 10 cm marker at
lateral +0.15, both at the nominal reach; cup_on_scale's box is the cup's reset rectangle (plus its radius) and
the scale. This script sweeps yaw and reach, keeps layouts whose boxes sit inside TABLE_X x TABLE_Y with at
least MARGIN on every side, and prints the best ones: largest minimum margin first, the calibration board's
distance from the box centre as the tie-break. Run it after re-measuring the table; copy the numbers into
robot.py and the commit message.

    .venv/bin/python scripts/workspace_layout.py [--margin 0.03] [--table-x -0.20,0.38] [--table-y -0.10,0.60]
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot as R  # noqa: E402

CUBE_HALF = 0.08 + 0.0145      # reset range + half an edge
MARKER_HALF = 0.05
CUBE_LAT, TARGET_LAT = -0.10, 0.15
CUP_F = (-0.05 - 0.03, 0.10 + 0.03)   # cup reset rectangle relative to the reach, plus the cup radius
CUP_L = (-0.15 - 0.03, -0.05 + 0.03)


def corners(fr, lr):
    return [(f, l) for f in fr for l in lr]


def boxes(d):
    cube = corners((d - CUBE_HALF, d + CUBE_HALF), (CUBE_LAT - CUBE_HALF, CUBE_LAT + CUBE_HALF))
    target = corners((d - MARKER_HALF, d + MARKER_HALF), (TARGET_LAT - MARKER_HALF, TARGET_LAT + MARKER_HALF))
    cup = corners((d + CUP_F[0], d + CUP_F[1]), CUP_L)
    return cube + target, cup + target


def margin(pts, tx, ty):
    return min(min(p[0] - tx[0], tx[1] - p[0], p[1] - ty[0], ty[1] - p[1]) for p in pts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--table-x", default=f"{R.TABLE_X[0]},{R.TABLE_X[1]}")
    ap.add_argument("--table-y", default=f"{R.TABLE_Y[0]},{R.TABLE_Y[1]}")
    ap.add_argument("--board", default=f"{R.BOARD_XY[0]},{R.BOARD_XY[1]}")
    ap.add_argument("--reach", default="0.33,0.52", help="reach range to sweep [m]")
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args(argv)
    tx = tuple(float(v) for v in args.table_x.split(","))
    ty = tuple(float(v) for v in args.table_y.split(","))
    board = np.array([float(v) for v in args.board.split(",")])
    r0, r1 = (float(v) for v in args.reach.split(","))
    rows = []
    for deg in np.arange(-180.0, 180.0, 0.5):
        rot = R.rot_z(math.radians(deg))[:2, :2]
        for d in np.arange(r0, r1 + 1e-9, 0.005):
            b1, b2 = boxes(d)
            m1 = margin([rot @ np.array(p) for p in b1], tx, ty)
            m2 = margin([rot @ np.array(p) for p in b2], tx, ty)
            centre = rot @ np.array([d, (CUBE_LAT + TARGET_LAT) / 2])
            rows.append((m1, m2, deg, d, float(np.linalg.norm(centre - board)), centre))
    ok = [r for r in rows if r[0] >= args.margin and r[1] >= args.margin]
    if not ok:
        print("no layout keeps both boxes inside the table with the requested margin")
        return 1
    best = max(r[0] for r in ok)
    ok.sort(key=lambda r: (-(min(r[0], r[1])), r[4]))
    print(f"table x {tx} y {ty}; margin >= {args.margin}; best cube-box margin {best:.4f} m")
    print("min(cube,cup) margin | cube | cup | yaw deg | reach m | board dist m | box centre")
    for r in ok[:args.top]:
        print(f"  {min(r[0], r[1]):.4f} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:6.1f} | {r[3]:.3f} | {r[4]:.3f} | {np.round(r[5], 3)}")
    r = ok[0]
    rot = R.rot_z(math.radians(r[2]))[:2, :2]
    print(f"\nchosen: yaw {r[2]:.1f} deg, reach {r[3]:.3f} m")
    print("  cube nominal  ->", np.round(rot @ np.array([r[3], CUBE_LAT]), 4).tolist())
    print("  target nominal->", np.round(rot @ np.array([r[3], TARGET_LAT]), 4).tolist())
    b1, b2 = boxes(r[3])
    pts = [rot @ np.array(p) for p in b1]
    print("  cube+target box corners (base frame):", [np.round(p, 3).tolist() for p in pts])
    print(f"  x range {min(p[0] for p in pts):.3f}..{max(p[0] for p in pts):.3f}, y range {min(p[1] for p in pts):.3f}..{max(p[1] for p in pts):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
