#!/usr/bin/env python3
"""Record base-frame positions by touching them with the fingertip centre (station measurements).

Hand-guide the arm (pilot buttons, white "guiding" mode on the pilot; FCI stays active, no controller runs) so
the point between the fingertips sits on the thing to measure, press Enter, repeat. Writes a JSON of labelled
points plus the derived numbers the code needs: the table top z (mean of the "table" touches), the table
rectangle (min/max of the edge touches), and the tape marks for the cube and the target square.

CONNECTS TO THE ARM with --robot-run (read-only: it never commands a motion). Station only, E-stop in hand;
check nothing else holds the robot first (pgrep -af 'arc run|franka|zed'; ss -tnp | grep 172.16.0.2).

Usage:
  FRANKA_AT_STATION=1 .venv/bin/python scripts/touch_points.py --robot-run            # the default point list
  .venv/bin/python scripts/touch_points.py --robot-run --points table,edge_front,cube_mark   # a subset
  .venv/bin/python scripts/touch_points.py --fake                                      # dry run on FakeRobot

Default point list (type a label of your own at any prompt to add extra points, "s" skips, "q" quits and writes):
  table x3        three spots on the table top (table z and its tilt)
  edge_front/back/left/right   the table edges, fingertip just past the edge, touching the top surface
  cube_mark       centre of the tape mark for the cube
  target_mark     centre of the tape mark for the blue square
  mug, dripper_home, kettle_switch, scoop, filter_stack, tray   pour-over object marks (later session, optional)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Callable, Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from robot import ROBOT_IP, FakeRobot, FrankaArm  # noqa: E402

DEFAULT_POINTS = ["table", "table", "table", "edge_front", "edge_back", "edge_left", "edge_right",
                  "cube_mark", "target_mark"]
OPTIONAL_POINTS = ["mug", "dripper_home", "kettle_switch", "scoop", "filter_stack", "tray"]
WHAT = {
    "table": "a spot on the bare table top; closed fingertips resting on the wood, no pressure. Three spots spread "
             "across the work area (near the base, far, and off to one side) give the table height and its tilt",
    "edge_front": "the FAR edge of the table (away from the base, along +x): fingertips on the top surface, as close "
                  "to the edge as they can be while still on the wood",
    "edge_back": "the NEAR edge (behind the base, -x) or, if the base plate sits at that edge, the closest point you "
                 "can reach on it; skip with s if unreachable",
    "edge_left": "the table edge to the arm's LEFT (+y, your left when you stand behind the base facing the work area)",
    "edge_right": "the table edge to the arm's RIGHT (-y)",
    "cube_mark": "the centre of the tape cross where the cube will be placed for every trial",
    "target_mark": "the centre of the blue square (tape its outline so the centre is this point)",
    "mug": "centre of the mug's base position", "dripper_home": "centre of where the dripper starts",
    "kettle_switch": "the kettle's power switch (kettle on its base, fingertip on the switch)",
    "scoop": "where the scoop handle rests", "filter_stack": "centre of the filter paper stack", "tray": "centre of the tray",
}
PREAMBLE = """
How to measure
  * Desk: brakes released, FCI active, nothing else connected. This script only READS the arm pose.
  * Hand guiding: hold the pilot's guiding buttons (the grip on the end of the arm) and move the arm by hand;
    release to hold. If the arm will not move, check Desk's guiding mode and that no program or controller runs.
  * The point we record is the robot's end-effector frame: the point between the closed fingertips. Close the
    fingers first (--close-fingers, or the Desk gripper widget) and touch with the tips, not the pads' side.
    Every height we use later (grasp height, floor) is relative to the table reading taken this way.
  * Put the fingertips on the point, let go of the guiding buttons, then press Enter. Repeat a point if the arm
    moved while you pressed; the script keeps every touch and averages them.
"""
OUT_PATH = os.path.join(REPO, "real2sim", "station_points.json")


def record(robot, labels: List[str], ask: Optional[Callable[[str], str]] = None, log=print) -> Dict[str, List[List[float]]]:
    """Prompt once per label; return {label: [xyz, ...]} (several touches per label are kept)."""
    ask = ask or input
    pts: Dict[str, List[List[float]]] = {}
    queue = list(labels)
    i = 0
    while queue:
        label = queue.pop(0)
        i += 1
        what = WHAT.get(label, "a point of your own")
        ans = ask(f"\n[{i}] {label}: {what}.\n    Fingertips on it, then Enter  (s = skip, q = finish and write, or type another label): ").strip()
        if ans.lower() == "q":
            break
        if ans.lower() == "s":
            continue
        if ans:
            queue.insert(0, label)      # come back to this one
            label = ans
        p = np.asarray(robot.get_state()["ee_pose"], dtype=float)[:3, 3]
        pts.setdefault(label, []).append([round(float(v), 4) for v in p])
        log(f"    {label}: {np.round(p, 4).tolist()}")
    return pts


def derive(pts: Dict[str, List[List[float]]]) -> Dict[str, object]:
    """Table z / tilt, table rectangle, and the marks, from the labelled touches."""
    out: Dict[str, object] = {}
    table = np.array(pts.get("table", []), dtype=float)
    if len(table):
        out["table_z"] = round(float(table[:, 2].mean()), 4)
        out["table_z_spread_mm"] = round(float(np.ptp(table[:, 2]) * 1000), 1)
    edges = {k: np.array(v, dtype=float).mean(axis=0) for k, v in pts.items() if k.startswith("edge_")}
    if {"edge_front", "edge_back"} <= set(edges):
        out["table_x"] = [round(float(min(edges["edge_back"][0], edges["edge_front"][0])), 3),
                          round(float(max(edges["edge_back"][0], edges["edge_front"][0])), 3)]
    if {"edge_left", "edge_right"} <= set(edges):
        out["table_y"] = [round(float(min(edges["edge_left"][1], edges["edge_right"][1])), 3),
                          round(float(max(edges["edge_left"][1], edges["edge_right"][1])), 3)]
    for k, v in pts.items():
        if k.endswith("_mark") or k in OPTIONAL_POINTS:
            out[k] = [round(float(x), 4) for x in np.array(v, dtype=float).mean(axis=0)]
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--robot-run", action="store_true", help="connect to the arm (read-only)")
    mode.add_argument("--fake", action="store_true", help="FakeRobot, no network")
    ap.add_argument("--ip", default=ROBOT_IP)
    ap.add_argument("--points", default=",".join(DEFAULT_POINTS), help="comma-separated labels to prompt for")
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--close-fingers", action="store_true", help="close the gripper before measuring (fingers only; "
                    "asks for Enter first)")
    args = ap.parse_args(argv)
    robot = FrankaArm() if args.robot_run else FakeRobot(verbose=False)
    robot.connect(args.ip)
    print(PREAMBLE)
    if args.close_fingers:
        if input("Close the fingers now? Keep hands clear of the gripper. Enter = yes, anything else = skip: ").strip() == "":
            robot.gripper_move(0.0)
            robot.gripper_wait(5.0)
            print(f"    fingers closed, width now {robot.gripper_width * 1000:.1f} mm")
    if args.robot_run:
        print("Connected read-only; the arm is yours to guide.")
    try:
        pts = record(robot, [p for p in args.points.split(",") if p])
    finally:
        robot.close()
    d = derive(pts)
    doc = dict(points=pts, derived=d, recorded_at=datetime.now().isoformat(timespec="seconds"),
               frame="robot base (O_T_EE translation), metres", source="fake" if args.fake else args.ip)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)
    print(json.dumps(d, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
