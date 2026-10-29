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

from agent.runner import run_trial  # noqa: E402
from sim.sim_robot import SimRobot, write_png  # noqa: E402
from tasks import make_task  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skill", required=True, help="path to a skill.py")
    ap.add_argument("--task", default="cup_on_scale")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--headless", action="store_true", help="no viewer; write a PNG of the final state")
    ap.add_argument("--out", default=None, help="PNG path (default logs/replay_<skill>_<seed>.png)")
    ap.add_argument("--hold", type=float, default=3.0, help="viewer: seconds to hold after the trial")
    ap.add_argument("--honest-grasp", action="store_true")
    ap.add_argument("--mode", choices=["privileged", "implementor"], default="privileged")
    ap.add_argument("--depth-noise", action="store_true")
    args = ap.parse_args()
    kw = dict(honest_grasp=args.honest_grasp, mode=args.mode, depth_noise=args.depth_noise)

    with open(args.skill) as f:
        src = f.read()
    robot = SimRobot(verbose=False).connect(relative_dynamics_factor=1.0)
    task = make_task(args.task, robot)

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
