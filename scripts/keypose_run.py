#!/usr/bin/env python3
"""Key-pose pick-and-place through the robot server: the same plan in the twin and on the arm.

    # sim (server: scripts/robot_server.py --backend sim [--no-sim-realtime] [--record]):
    .venv/bin/python scripts/keypose_run.py run --trials 50 --seed 0            # random cube poses, stage-scored
    .venv/bin/python scripts/keypose_run.py run --starts keypose/starts_cube.json --record sim_keypose
    .venv/bin/python scripts/keypose_run.py grasps                              # candidates for the cube as it stands
    .venv/bin/python scripts/keypose_run.py plan                                # the key-pose table

    # arm (station only, E-stop in hand; the server with --backend real --robot-run):
    .venv/bin/python scripts/keypose_run.py run --robot-run --object-pose 0.4717 -0.084 0      # cube on its mark, no perception
    .venv/bin/python scripts/keypose_run.py run --robot-run --pose-from-scan data/scans/cube/primitives.json
    .venv/bin/python scripts/keypose_run.py run --robot-run --pose-live data/scans/cube/primitives.json --trials 20

Object state: sim reads the body pose (privileged); the arm takes a known pose, the scan's primitives.json, or a live
single-view pose from the shoulder camera (scan stack).  Each trial writes one row to data/keypose/<run>/trials.jsonl
(controller, start state, furthest stage, failure, code version); ``--record`` brackets each trial with the server's
episode recorder (LeRobot conversion: scripts/episodes_to_lerobot.py).  On the arm the operator confirms each trial's
outcome on the terminal unless ``--pose-live`` observes the object afterwards.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bench"))
from keypose import checks as C  # noqa: E402
from keypose.grasps import Reachability, filter_reachable, generate  # noqa: E402
from keypose.plan import STAGES, describe, load_plan  # noqa: E402
from keypose.primitives import Primitives  # noqa: E402
from keypose.runner import Runner  # noqa: E402
from keypose.state import CUBE_HALF, CUBE_MARK, TARGET_MARK, KnownPose, LivePose, ScanFilePose, SimBody, StateQuery, station_table  # noqa: E402

RUNS_DIR = os.path.join(REPO, "data", "keypose")
CUBE_BODY = "red_cube/red_cube"
TARGET_BODY = "target_marker/target"


def connect(server: str):
    from franka_bench.link import RobotLink
    host, port = server.rsplit(":", 1) if ":" in server else (server, 7447)
    link = RobotLink(host, int(port), timeout_s=120.0).connect()
    return lambda op, **a: link.call(op, **a)


def random_starts(n: int, seed: int, jitter_m: float = 0.05, yaw_deg: float = 45.0) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        out.append({"index": i, "x": float(CUBE_MARK[0] + rng.uniform(-jitter_m, jitter_m)), "y": float(CUBE_MARK[1] + rng.uniform(-jitter_m, jitter_m)),
                    "yaw_deg": float(rng.uniform(-yaw_deg, yaw_deg))})
    return out


def build(a, call) -> tuple:
    info = call("info")
    table = station_table()
    prims = Primitives(call, log=(lambda s: print("    " + s, flush=True)) if a.verbose else None)
    if info["sim"]:
        src = SimBody(call, "cube", CUBE_BODY, "box", [CUBE_HALF] * 3, 90.0, table)
        query = StateQuery(call, {"cube": src}, TARGET_MARK, table, target_body=TARGET_BODY)
    else:
        if not a.robot_run:
            raise SystemExit("the server holds the real arm: add --robot-run (station only, E-stop in hand)")
        if a.object_pose:
            src = KnownPose("cube", a.object_pose[:2], a.object_pose[2], "box", [CUBE_HALF] * 3, 90.0, table)
        elif a.pose_from_scan:
            src = ScanFilePose(a.pose_from_scan, "cube")
        elif a.pose_live:
            src = LivePose(call, a.pose_live, a.centre or CUBE_MARK, name="cube")
        else:
            raise SystemExit("real arm: give the object pose (--object-pose X Y YAW_DEG | --pose-from-scan FILE | --pose-live PRIMS)")
        query = StateQuery(call, {"cube": src}, a.target or TARGET_MARK, table)
    reach = Reachability(info.get("box")) if a.reach else None
    return prims, query, reach, info


def cmd_plan(a) -> int:
    plan = load_plan(a.plan)
    print(f"plan {plan['name']}; goal {plan.get('goal')}; stages {STAGES}")
    print(describe(plan))
    return 0


def cmd_grasps(a) -> int:
    call = connect(a.server)
    prims, query, reach, info = build(a, call)
    w = query.query()
    obj = w.obj()
    print("object:", json.dumps(obj.as_dict()))
    cands = generate(obj, w.robot.yaw)
    if reach is not None:
        filter_reachable(cands, obj, reach)
    for g in cands:
        print(json.dumps(g.as_dict(obj)))
    if not cands:
        print("no candidate fits the gripper")
    return 0


def cmd_run(a) -> int:
    call = connect(a.server)
    prims, query, reach, info = build(a, call)
    plan = load_plan(a.plan)
    if a.starts:
        with open(a.starts) as f:
            starts = json.load(f)["starts"]
    elif info["sim"]:
        starts = random_starts(a.trials, a.seed, a.jitter, a.yaw_range)
    else:
        starts = [{"index": i} for i in range(a.trials)]
    starts = starts[: a.trials] if a.trials else starts
    run_name = a.name or time.strftime("%Y%m%d_%H%M%S") + ("_sim" if info["sim"] else "_real")
    out = os.path.join(RUNS_DIR, run_name)
    if a.record:
        st = call("record_status")
        if not st.get("enabled"):
            raise SystemExit("--record: the server was started without --record")
        if info["sim"] and not info["realtime"]:
            raise SystemExit("--record needs a realtime sim server (the recorder samples by wall clock; --no-sim-realtime "
                             "compresses an 18 s trial into 2 s of video and wrong timestamps)")
    place = None
    if info["sim"]:
        def place(start: Dict[str, Any]) -> None:
            yaw = math.radians(float(start.get("yaw_deg", 0.0)))
            call("place", name="red_cube", pos=[start["x"], start["y"], None], quat_wxyz=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            call("place", name="target_marker", pos=[TARGET_MARK[0], TARGET_MARK[1], None])
            call("settle", seconds=0.5)
    runner = Runner(prims, query, plan, reach=reach, record=a.record, tag=a.tag,
                    log=lambda s: print(s, flush=True))
    if not info["sim"]:
        runner = _operator_wrap(runner, query)
    print(f"{len(starts)} trial(s) -> {out}")
    summary = runner.run_trials(starts, out, place=place, home_between=not a.no_home)
    print(json.dumps(summary, indent=1))
    return 0 if summary["successes"] == summary["trials"] else 1


def _operator_wrap(runner: Runner, query: StateQuery) -> Runner:
    """On the arm, without a live object pose, the operator judges each trial (the bench's stage ladder) and
    places the cube for the next one."""
    inner = runner.run_trial

    def run_trial(index: int = 0, start: Optional[Dict[str, Any]] = None):
        print(f"\n== trial {index + 1}: put the cube at its start pose, clear the table, then press Enter (q to stop) ==", flush=True)
        if input().strip().lower() == "q":
            raise KeyboardInterrupt
        tr = inner(index, start)
        if tr.success is None:
            ans = input(f"  stage reached by the checks: {tr.stage}. Cube on the target (within 2 cm), released, arm clear? [y/n/stage#] ").strip().lower()
            if ans.startswith("y"):
                tr.success, tr.stage_index, tr.stage = True, len(STAGES), STAGES[-1]
            elif ans.isdigit():
                tr.success, tr.stage_index = False, int(ans)
                tr.stage = STAGES[tr.stage_index - 1] if tr.stage_index else None
            else:
                tr.success = False
            tr.final = {**tr.final, "operator": ans}
        return tr

    runner.run_trial = run_trial  # type: ignore[method-assign]
    return runner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--server", default="127.0.0.1:7447")
        p.add_argument("--plan", default=None, help="plan JSON (default: the built-in top-down pick-and-place)")
        p.add_argument("--robot-run", action="store_true", help="required when the server holds the real arm")
        p.add_argument("--object-pose", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"), help="real: the cube's known pose")
        p.add_argument("--pose-from-scan", default=None, metavar="PRIMS", help="real: pose and shape from the scan stack's primitives.json")
        p.add_argument("--pose-live", default=None, metavar="PRIMS", help="real: shape from PRIMS, pose measured from the shoulder camera each trial")
        p.add_argument("--centre", type=float, nargs=2, default=None, metavar=("X", "Y"), help="--pose-live: where to look (default the cube mark)")
        p.add_argument("--target", type=float, nargs=2, default=None, metavar=("X", "Y"), help="real: the place point (default the tape mark)")
        p.add_argument("--reach", action=argparse.BooleanOptionalAction, default=True, help="IK reachability filter on the candidates")
        p.add_argument("-v", "--verbose", action="store_true", help="print every primitive")

    p = sub.add_parser("plan"); p.add_argument("--plan", default=None); p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("grasps"); common(p); p.set_defaults(fn=cmd_grasps)
    p = sub.add_parser("run"); common(p)
    p.add_argument("--trials", type=int, default=None, help="number of trials (sim default 50; real default 1)")
    p.add_argument("--starts", default=None, help="JSON {starts: [{x, y, yaw_deg}, ...]} (sim places the cube; real: a checklist)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jitter", type=float, default=0.05, help="sim random starts: +- m around the cube mark")
    p.add_argument("--yaw-range", type=float, default=45.0, help="sim random starts: +- deg")
    p.add_argument("--record", default=None, metavar="LABEL", help="record each trial as an episode (server started with --record)")
    p.add_argument("--name", default=None, help="run directory name under data/keypose/")
    p.add_argument("--tag", default=None, help="free text stored with every row (calibration, notes)")
    p.add_argument("--no-home", action="store_true", help="do not home the arm between trials")
    p.set_defaults(fn=cmd_run)
    a = ap.parse_args(argv)
    if a.cmd == "run" and a.trials is None:
        a.trials = 50 if not (a.object_pose or a.pose_from_scan or a.pose_live) else 1
    try:
        return a.fn(a)
    except KeyboardInterrupt:
        print("\nstopped")
        return 130


if __name__ == "__main__":
    sys.exit(main())
