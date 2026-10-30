"""Replay one trial of a saved skill, in the viewer or headless with a PNG.

    .venv/bin/mjpython agent/replay.py --skill agent/generated/<run>/best_skill.py --seed 3     # viewer (macOS)
    .venv/bin/python   agent/replay.py --skill agent/reference_skill.py --seed 3 --headless     # PNG
"""
from __future__ import annotations

import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import datetime as dt  # noqa: E402

import numpy as np  # noqa: E402

from agent.runner import add_safety_args, pair_assets, run_trial, safety_from_args  # noqa: E402
from sim.sim_robot import SimRobot, write_png  # noqa: E402
from tasks import make_task, task_assets  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skill", required=True, help="path to a skill.py")
    ap.add_argument("--task", default="cup_on_scale")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--headless", action="store_true", help="no viewer; write a PNG of the final state")
    ap.add_argument("--out", default=None, help="PNG path (default logs/replay_<skill>_<seed>.png)")
    ap.add_argument("--hold", type=float, default=3.0, help="viewer: seconds to hold after the trial")
    ap.add_argument("--honest-grasp", action="store_true")
    ap.add_argument("--mode", choices=["privileged", "implementor"], default=None,
                    help="default: implementor if the skill calls get_rgbd, else privileged")
    ap.add_argument("--depth-noise", action="store_true")
    ap.add_argument("--camera-jitter", default=None, metavar="DPOS_M,DDEG")
    ap.add_argument("--asset", action="append", default=None, metavar="XML", help="attach sim/assets/<name>/<name>.xml (repeatable)")
    ap.add_argument("--asset-pos", action="append", default=None, metavar="x,y,z|BODY+dx,dy,dz",
                    help="where to put the matching --asset at reset (e.g. cup+0,0.12,0)")
    add_safety_args(ap)
    ap.add_argument("--save-frames", action="store_true",
                    help="write shoulder/wrist RGB + depth PNGs at every get_rgbd call to logs/replay_<ts>/")
    args = ap.parse_args()
    mode = args.mode or ("implementor" if "get_rgbd" in open(args.skill).read() else "privileged")
    jitter = None if args.camera_jitter is None else tuple(float(x) for x in args.camera_jitter.split(","))
    frame_dir = os.path.join("logs", f"replay_{dt.datetime.now():%Y%m%d_%H%M%S}") if args.save_frames else None
    counter = {"n": 0}

    def frame_sink(cam, frame, t):
        os.makedirs(frame_dir, exist_ok=True)
        counter["n"] += 1
        stem = os.path.join(frame_dir, f"{counter['n']:02d}_{cam}_t{t:05.2f}")
        write_png(stem + "_rgb.png", frame["rgb"])
        d = frame["depth"]
        g = np.nan_to_num(d, nan=0.0)
        g = (255 * np.clip(g / (0.6 if cam == "wrist" else 2.0), 0, 1)).astype(np.uint8)
        g[~np.isfinite(d)] = 0
        write_png(stem + "_depth.png", np.stack([g, g, g], -1))

    kw = dict(honest_grasp=args.honest_grasp, mode=mode, depth_noise=args.depth_noise, camera_jitter=jitter,
              asset_positions=pair_assets(args.asset, args.asset_pos), frame_sink=frame_sink if args.save_frames else None,
              safety=safety_from_args(args))

    with open(args.skill) as f:
        src = f.read()
    robot = SimRobot(verbose=False, extra_assets=list(args.asset or []) + task_assets(args.task)).connect(relative_dynamics_factor=1.0)
    task = make_task(args.task, robot)
    print(f"[replay] mode={mode}" + (f" assets={args.asset} at {args.asset_pos}" if args.asset else "")
          + (f" frames -> {frame_dir}" if frame_dir else ""))

    if args.headless:
        r = run_trial(task, src, args.seed, **kw)
        out = args.out or os.path.join("logs", f"replay_{os.path.splitext(os.path.basename(args.skill))[0]}_{args.seed}.png")
        write_png(out, robot.render("scene_cam"))
        print(f"seed {r['seed']}: {'SUCCESS' if r['success'] else 'FAIL ' + r['reason']} after {r['sim_time']} s "
              f"({r['n_calls']} API calls); png -> {out}")
        return 0 if r["success"] else 1

    import mujoco
    import mujoco.viewer

    try:
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data, show_left_ui=False, show_right_ui=False)
    except RuntimeError as exc:
        print(f"ERROR: could not open the viewer ({exc}).\nOn macOS run: .venv/bin/mjpython agent/replay.py ... "
              f"or add --headless", file=sys.stderr)
        return 2
    with viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = robot.model.camera("scene_cam").id
        clock = {"wall0": time.perf_counter(), "sim0": robot.sim_time}

        def on_step(r: SimRobot) -> None:
            if not viewer.is_running():
                raise KeyboardInterrupt
            viewer.sync()
            lag = (r.sim_time - clock["sim0"]) - (time.perf_counter() - clock["wall0"])
            if lag > 0:
                time.sleep(lag)

        robot.step_callback = on_step
        try:
            r = run_trial(task, src, args.seed, **kw)
            print(f"seed {r['seed']}: {'SUCCESS' if r['success'] else 'FAIL ' + r['reason']} after {r['sim_time']} s")
            t_end = time.time()
            while viewer.is_running() and time.time() - t_end < args.hold:
                robot.step(robot.control_dt)
        except KeyboardInterrupt:
            print("viewer closed")
    robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
