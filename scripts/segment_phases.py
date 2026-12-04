#!/usr/bin/env python3
"""Cut recorded cube episodes into the five goal phases, from the gripper and the hand height alone.

    scripts/segment_phases.py data/episodes --episodes-from data/lerobot/cube_v1 --out data/phases/cube_v1.json

Phases (each labelled by the goal it reaches, so a window that starts earlier is still correctly described):

  1 reach    "Move the gripper over the small orange cube."              episode start -> the descent begins
  2 grasp    "Grasp the small orange cube."                               descent -> closed on the cube and lifting off
  3 carry    "Lift the cube and carry it to the black tape mark."         lift-off -> the top of the carry arc
  4 place    "Lower the cube onto the black tape mark and release it."    the arc comes down -> gripper opened
  5 retreat  "Move the gripper up and away from the cube."                gripper opened -> episode end

Boundaries: the carry is the longest run with the gripper closed (a regrasp episode keeps its failed attempts inside
"grasp"); "grasp" begins when the hand is over the cube (horizontally within OVER_M of where it closes, and stays
there); the lift starts when the hand has risen 1 cm after the close; "place" begins when the hand is over the mark
(within OVER_M of where it opens, and stays there); the retreat starts when the hand has risen 1 cm after the open. Writes the cut table as JSON (step indices
and seconds) plus a Markdown review table next to it; ``scripts/episodes_to_lerobot.py --windows`` consumes the JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recorder import list_episodes, load_episode  # noqa: E402
from episodes_to_lerobot import select_frames  # noqa: E402

PHASES = [
    ("reach", "Move the gripper over the small orange cube."),
    ("grasp", "Grasp the small orange cube."),
    ("carry", "Lift the cube and carry it to the black tape mark."),
    ("place", "Lower the cube onto the black tape mark and release it."),
    ("retreat", "Move the gripper up and away from the cube."),
]
CLOSED_WIDTH = 0.055          # m: the FR3 hand reads ~0.033 closed on the cube, ~0.079 open
OVER_M = 0.06                 # m: horizontally "over" the cube / the mark (the demos begin their descent 4-8 cm out)
RISE_TOL = 0.01               # m: "has started to rise"


def smooth(x: np.ndarray, n: int) -> np.ndarray:
    n = max(1, int(n))
    k = np.ones(n) / n
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def cut_episode(ep: Dict[str, Any], cameras: List[str]) -> Dict[str, Any]:
    s = ep["steps"]
    t = s["t"] - s["t"][0]
    hz = len(t) / max(float(t[-1]), 1e-9)
    idx = select_frames(s, hz, True, cameras)           # idle-trimmed active range at the recording rate
    lo, hi = int(idx[0]), int(idx[-1])
    z = smooth(s["ee_pos"][:, 2], round(0.2 * hz))
    closed = s["gripper_width"] < CLOSED_WIDTH
    edges = np.flatnonzero(np.diff(np.concatenate([[False], closed, [False]]).astype(np.int8)))
    runs = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if lo <= a <= hi]
    if not runs:
        raise ValueError("the gripper never closed")
    t_close, t_open = max(runs, key=lambda r: r[1] - r[0])
    t_open = min(t_open, hi)
    z_app = z[lo:t_close].max()
    xy = s["ee_pos"][:, :2]

    def arrives(a: int, b: int, goal_xy: np.ndarray) -> int:
        """First step in [a, b) from which the hand stays within OVER_M of goal_xy."""
        far = np.flatnonzero(np.linalg.norm(xy[a:b] - goal_xy, axis=1) > OVER_M)
        return a + int(far[-1]) + 1 if far.size else a

    descent = arrives(lo, t_close, xy[t_close])
    after = np.flatnonzero(z[t_close:t_open] > z[t_close] + RISE_TOL)
    lift = t_close + int(after[0]) if after.size else min(t_close + int(0.3 * hz), t_open)
    top = arrives(lift, t_open, xy[t_open])
    after = np.flatnonzero(z[t_open:hi + 1] > z[t_open] + RISE_TOL)
    retreat = t_open + int(after[0]) if after.size else min(t_open + int(0.3 * hz), hi)
    bounds = [lo, descent, lift, top, retreat, hi + 1]
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            raise ValueError(f"empty phase in {bounds}")
    phases = []
    for (name, prompt), a, b in zip(PHASES, bounds, bounds[1:]):
        phases.append({"name": name, "prompt": prompt, "start_step": int(a), "end_step": int(b),
                       "t0": round(float(t[a]), 2), "t1": round(float(t[min(b, len(t) - 1)]), 2)})
    return {"episode_id": ep["meta"]["episode_id"], "hz": round(hz, 1), "regrasp": len(runs) > 1,
            "grasp_z": round(float(s["ee_pos"][t_close, 2]), 3), "approach_z": round(float(z_app), 3),
            "carry_top_z": round(float(z[top]), 3), "phases": phases}


def review_table(cuts: List[Dict[str, Any]]) -> str:
    head = "| episode | " + " | ".join(f"{n} (s)" for n, _ in PHASES) + " | regrasp |\n|---|" + "---|" * (len(PHASES) + 1) + "\n"
    rows = []
    for c in cuts:
        cells = [f"{p['t0']:.1f}–{p['t1']:.1f}" for p in c["phases"]]
        rows.append(f"| {c['episode_id'][-9:]} | " + " | ".join(cells) + f" | {'yes' if c['regrasp'] else ''} |")
    return head + "\n".join(rows) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="directory of recorded episodes")
    ap.add_argument("--out", required=True, help="JSON cut table to write (a .md review table goes next to it)")
    ap.add_argument("--episodes-from", default=None, help="a LeRobot dataset dir: cut only its source episodes, in its order")
    ap.add_argument("--cameras", default="shoulder,wrist")
    a = ap.parse_args(argv)
    cams = [c for c in a.cameras.split(",") if c]
    if a.episodes_from:
        ids = [json.loads(l)["source_episode"] for l in open(os.path.join(a.episodes_from, "meta", "episodes.jsonl"))]
        paths = [os.path.join(a.root, i) for i in dict.fromkeys(ids)]
    else:
        paths = list_episodes(a.root)
    cuts, bad = [], []
    for p in paths:
        ep = load_episode(p)
        if ep["meta"].get("success") is not True:
            continue
        try:
            cuts.append(cut_episode(ep, cams))
        except ValueError as e:
            bad.append((ep["meta"]["episode_id"], str(e)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"phases": [{"name": n, "prompt": pr} for n, pr in PHASES], "episodes": cuts}, f, indent=1)
    md = os.path.splitext(a.out)[0] + ".md"
    with open(md, "w") as f:
        f.write(f"# Phase cuts for {len(cuts)} episodes\n\n" + review_table(cuts))
    print(review_table(cuts))
    durs = np.array([[p["t1"] - p["t0"] for p in c["phases"]] for c in cuts])
    print("median phase length (s): " + ", ".join(f"{n} {d:.1f}" for (n, _), d in zip(PHASES, np.median(durs, axis=0))))
    for e, why in bad:
        print(f"skipped {e}: {why}")
    print(f"wrote {a.out} and {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
