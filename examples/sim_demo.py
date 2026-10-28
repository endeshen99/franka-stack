"""Pick-up demo on the MuJoCo SimRobot (sim/sim_robot.py): no robot, no franky, no network.

Sequence: home -> EE 10 cm above the grasp pose over the cup -> descend -> close the gripper
-> lift 10 cm -> hold.  The state is printed after each phase.

Viewer (macOS needs mjpython, MuJoCo's launcher that owns the UI thread):

    .venv/bin/mjpython examples/sim_demo.py            # macOS
    .venv/bin/python   examples/sim_demo.py            # Linux

Headless (any platform): runs the same sequence without a viewer and writes a render from
the scene camera to logs/sim_demo.png:

    .venv/bin/python examples/sim_demo.py --headless
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import HOME_POSE  # noqa: E402
from sim.sim_robot import GRIPPER_MAX_WIDTH, SimRobot, write_png  # noqa: E402

GRASP_Z = 0.065        # EE height for the grasp: pads 2-3 cm below the 9 cm rim, palm clear of it
APPROACH_DZ = 0.10
LIFT_DZ = 0.10


def print_state(robot: SimRobot, phase: str) -> None:
    st = robot.get_state()
    print(f"--- {phase:12s} t={st['robot_time']:6.2f}s  ee_pos={np.round(st['ee_pos'], 4).tolist()}  "
          f"ee_quat(xyzw)={np.round(st['ee_quat'], 3).tolist()}\n"
          f"    q={np.round(st['q'], 3).tolist()}  gripper={st['gripper_width']:.4f} m  "
          f"cup_z={robot.body_pos('cup')[2]:.3f}  errors={st['errors']!r}")


def run_sequence(robot: SimRobot, dyn: float) -> None:
    robot.home()
    print_state(robot, "home")
    robot.gripper_move(GRIPPER_MAX_WIDTH).wait(3.0)
    cup = robot.body_pos("cup")
    grasp = HOME_POSE.copy()                 # keep the home orientation: fingers pointing down, x forward
    grasp[:3, 3] = [cup[0], cup[1], GRASP_Z]
    above = grasp.copy()
    above[2, 3] += APPROACH_DZ
    robot.move_ee(above, dynamics=dyn)
    print_state(robot, "above cup")
    robot.move_ee(grasp, dynamics=dyn)
    print_state(robot, "at cup")
    ok = robot.gripper_grasp(width=0.0, force=20.0).wait(5.0)
    print(f"    grasp future: done={ok} grasped={robot.gripper_wait(0.0)}")
    print_state(robot, "grasped")
    lifted = grasp.copy()
    lifted[2, 3] += LIFT_DZ
    robot.move_ee(lifted, dynamics=dyn)
    print_state(robot, "lifted")


def _is_mjpython() -> bool:
    import mujoco.viewer as mv
    base = getattr(mv, "_MjPythonBase", None)
    return sys.platform != "darwin" or (base is not None and isinstance(getattr(mv, "_MJPYTHON", None), base))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no viewer; save logs/sim_demo.png from the scene camera")
    ap.add_argument("--out", default=os.path.join("logs", "sim_demo.png"), help="PNG path for --headless")
    ap.add_argument("--dyn", type=float, default=0.3, help="global relative dynamics factor (as FrankaArm.connect)")
    ap.add_argument("--hold", type=float, default=2.0, help="--headless: seconds to hold after the lift before rendering")
    ap.add_argument("--realtime", action="store_true", help="viewer: pace the sim to wall-clock (default: as fast as it renders)")
    args = ap.parse_args()

    if args.headless:
        robot = SimRobot(verbose=False).connect(relative_dynamics_factor=args.dyn)
        run_sequence(robot, 1.0)
        robot.step(args.hold)
        print_state(robot, "hold")
        img = robot.render("scene_cam", width=1280, height=720)
        write_png(args.out, img)
        print(f"saved {args.out} ({img.shape[1]}x{img.shape[0]})")
        return 0

    if not _is_mjpython():
        print("ERROR: on macOS the MuJoCo viewer must run under mjpython, which owns the UI thread:\n"
              "    .venv/bin/mjpython examples/sim_demo.py\n"
              "or run without a viewer:\n"
              "    .venv/bin/python examples/sim_demo.py --headless", file=sys.stderr)
        return 2

    import mujoco.viewer

    robot = SimRobot(verbose=False).connect(relative_dynamics_factor=args.dyn)
    try:
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data, show_left_ui=False, show_right_ui=False)
    except RuntimeError as exc:  # belt and braces for the mjpython check
        print(f"ERROR: could not open the MuJoCo viewer: {exc}", file=sys.stderr)
        return 2
    with viewer:
        cam = robot.model.camera("scene_cam")
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = cam.id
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
            run_sequence(robot, 1.0)
            print("holding: close the viewer window to exit")
            while viewer.is_running():
                robot.step(robot.control_dt)
        except KeyboardInterrupt:
            print("viewer closed")
    robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
