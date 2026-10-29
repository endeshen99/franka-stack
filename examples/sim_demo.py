"""Pick-up demo on the MuJoCo SimRobot (sim/sim_robot.py): no robot, no franky, no network.

Sequence: home -> EE 10 cm above the grasp pose over the cup -> descend -> close the gripper
-> lift 10 cm -> hold.  The state is printed after each phase.

--asset sim/assets/<name>/<name>.xml loads a scanned asset (real2sim/scan_to_mjcf.py) in place of the
placeholder cylinder at the cup's position; grasp height and expected width come from its meta.json.

Viewer (macOS needs mjpython, MuJoCo's launcher that owns the UI thread):

    .venv/bin/mjpython examples/sim_demo.py            # macOS
    .venv/bin/python   examples/sim_demo.py            # Linux

Headless (any platform): runs the same sequence without a viewer and writes a render from
the scene camera to logs/sim_demo.png:

    .venv/bin/python examples/sim_demo.py --headless
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import HOME_POSE  # noqa: E402
from sim.sim_robot import GRIPPER_MAX_WIDTH, SimRobot, write_png  # noqa: E402

GRASP_Z = 0.065        # EE height for the grasp: pads 2-3 cm below the 9 cm rim, palm clear of it
APPROACH_DZ = 0.10
LIFT_DZ = 0.10
CUP_POS = (0.45, 0.0)  # where the placeholder cup stands; a loaded asset is put there instead


class Target:
    """What the demo grasps: the placeholder cup body or a loaded asset."""

    def __init__(self, body: str, grasp_z: float, expected_width: float, label: str) -> None:
        self.body, self.grasp_z, self.expected_width, self.label = body, grasp_z, expected_width, label


def load_asset_target(robot: SimRobot, xml_path: str, grasp_width: Optional[float]) -> Target:
    """Place the attached asset at the cup position, park the placeholder cup, derive grasp geometry."""
    import mujoco

    name = os.path.splitext(os.path.basename(xml_path))[0]
    meta_path = os.path.join(os.path.dirname(xml_path), "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    bbox = (meta.get("scale") or {}).get("bbox_size") or [0.06, 0.06, 0.09]
    m, d = robot.model, robot.data
    body = f"{name}/{name}"
    jnt = m.joint(f"{name}/{name}_free")
    qa = m.jnt_qposadr[jnt.id]
    d.qpos[qa:qa + 3] = [CUP_POS[0], CUP_POS[1], 0.001]      # asset origin = base, so z ~ table
    d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    cj = m.joint("cup_free")
    ca = m.jnt_qposadr[cj.id]
    d.qpos[ca:ca + 3] = [-0.15, -0.38, 0.045]                # park the placeholder on the table corner
    mujoco.mj_forward(m, d)
    robot.step(0.5)
    top = float(robot.body_pos(body)[2]) + bbox[2]
    grasp_z = max(top - 0.025, 0.02)                         # pads 1.5-3.5 cm below the top; palm (EE + 3.25 cm) clears the rim
    width = grasp_width if grasp_width is not None else float(bbox[1])
    print(f"[asset] {name}: bbox {np.round(bbox, 3).tolist()} m, mass {(meta.get('physics') or {}).get('mass_kg')} kg "
          f"({(meta.get('physics') or {}).get('mass_source', 'measured')}); grasp at z={grasp_z:.3f}, expected width {width:.3f}")
    return Target(body, grasp_z, width, name)


def print_state(robot: SimRobot, phase: str, target: Target) -> None:
    st = robot.get_state()
    print(f"--- {phase:12s} t={st['robot_time']:6.2f}s  ee_pos={np.round(st['ee_pos'], 4).tolist()}  "
          f"ee_quat(xyzw)={np.round(st['ee_quat'], 3).tolist()}\n"
          f"    q={np.round(st['q'], 3).tolist()}  gripper={st['gripper_width']:.4f} m  "
          f"{target.label}_z={robot.body_pos(target.body)[2]:.3f}  errors={st['errors']!r}")


def run_sequence(robot: SimRobot, dyn: float, target: Optional[Target] = None) -> None:
    target = target or Target("cup", GRASP_Z, 0.06, "cup")
    robot.home()
    print_state(robot, "home", target)
    robot.gripper_move(GRIPPER_MAX_WIDTH).wait(3.0)
    obj = robot.body_pos(target.body)
    grasp = HOME_POSE.copy()                 # keep the home orientation: fingers pointing down, x forward
    grasp[:3, 3] = [obj[0], obj[1], target.grasp_z]
    above = grasp.copy()
    above[2, 3] += APPROACH_DZ
    robot.move_ee(above, dynamics=dyn)
    print_state(robot, "above", target)
    robot.move_ee(grasp, dynamics=dyn)
    print_state(robot, "at object", target)
    ok = robot.gripper_grasp(width=0.0, force=20.0).wait(5.0)
    w = robot.gripper_width
    print(f"    grasp future: done={ok} grasped={robot.gripper_wait(0.0)} width={w:.4f} "
          f"(expected {target.expected_width:.3f}, {'ok' if abs(w - target.expected_width) < 0.01 else 'MISMATCH'})")
    print_state(robot, "grasped", target)
    lifted = grasp.copy()
    lifted[2, 3] += LIFT_DZ
    robot.move_ee(lifted, dynamics=dyn)
    print_state(robot, "lifted", target)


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
    ap.add_argument("--asset", default=None, help="sim/assets/<name>/<name>.xml to grasp instead of the placeholder cup")
    ap.add_argument("--grasp-width", type=float, default=None, help="--asset: expected width [m] (default: bbox y extent)")
    args = ap.parse_args()
    extra = [args.asset] if args.asset else None

    def make_robot() -> "tuple[SimRobot, Optional[Target]]":
        r = SimRobot(verbose=False, extra_assets=extra).connect(relative_dynamics_factor=args.dyn)
        t = load_asset_target(r, args.asset, args.grasp_width) if args.asset else None
        return r, t

    if args.headless:
        robot, target = make_robot()
        run_sequence(robot, 1.0, target)
        robot.step(args.hold)
        print_state(robot, "hold", target or Target("cup", GRASP_Z, 0.06, "cup"))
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

    robot, target = make_robot()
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
            run_sequence(robot, 1.0, target)
            print("holding: close the viewer window to exit")
            while viewer.is_running():
                robot.step(robot.control_dt)
        except KeyboardInterrupt:
            print("viewer closed")
    robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
