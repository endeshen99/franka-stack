#!/usr/bin/env python3
"""What the ZED Mini would see from the bracket: MuJoCo renders from the candidate camera poses on the Panda hand.

    MUJOCO_GL=egl .venv/bin/python real2sim/hardware/zedmini_wrist/wrist_view_sim.py [--tilts 25,30,35,40] [--cam-z 38]

Moves the simulated arm over the red cube (the benchmark scene), then renders the wrist camera at 640x360 with the
Mini's 60 deg vertical FOV from each tilt, at two heights: fingertips 15 cm above the cube (approach) and 3 cm above
it (just before the grasp). Writes ``wrist_view_sim.png`` (rows = heights, columns = tilts) next to this file. The
first column is the current D405 view for reference. Robot venv (MuJoCo); no hardware.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.environ.setdefault("MUJOCO_GL", "egl")

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from robot import HOME_POSE, matrix_to_quat  # noqa: E402
from robot_server import attach_recorder, build_parser, make_backend  # noqa: E402,F401

W, H = 640, 360
FOVY = 60.0
CUBE_XY = (0.50, 0.0)
CUBE_TOP_Z = 0.045                    # cube top above the base plane (table + 4 cm cube), approximately


def camera_quat_wxyz(tilt_deg: float) -> list:
    """MuJoCo camera in the hand frame: looks along -Z_cam, +Y_cam up. Optical axis = (sin t, 0, cos t) (hand frame),
    image up = outboard-and-up = (-cos t, 0, sin t), image right = -y_hand."""
    t = math.radians(tilt_deg)
    Zc = np.array([-math.sin(t), 0.0, -math.cos(t)])
    Yc = np.array([-math.cos(t), 0.0, math.sin(t)])
    Xc = np.cross(Yc, Zc)
    R = np.stack([Xc, Yc, Zc], axis=1)
    x, y, z, w = matrix_to_quat(R)
    return [w, x, y, z]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tilts", default="25,30,35,40")
    ap.add_argument("--cam-x", type=float, default=-62.0, help="block frame mm (outboard of the hand axis)")
    ap.add_argument("--cam-z", type=float, default=38.0, help="block frame mm (hand z = this + 7.5, the base ring's height)")
    ap.add_argument("--side", choices=("-x", "+x"), default="-x", help="which broad face of the hand the bracket is on")
    ap.add_argument("--out", default=os.path.join(HERE, "wrist_view_sim.png"))
    a = ap.parse_args()
    tilts = [float(v) for v in a.tilts.split(",")]
    args = build_parser().parse_args(["--backend", "sim", "--no-sim-realtime", "--hz", "15"])
    g = make_backend(args)
    robot = g.robot
    import mujoco
    cid = robot.model.camera("wrist").id
    pos0, quat0, fovy0 = robot.model.cam_pos[cid].copy(), robot.model.cam_quat[cid].copy(), float(robot.model.cam_fovy[cid])
    g.home()
    g.place("red_cube", [CUBE_XY[0], CUBE_XY[1], None])
    g.settle(0.5)
    q_down = matrix_to_quat(HOME_POSE[:3, :3])

    def go(z_fingertips: float) -> None:
        for _ in range(40):
            r = g.servo_pose([CUBE_XY[0], CUBE_XY[1], z_fingertips], q_down)
            if not r["clamped"]:
                break
        g.settle(2.0)

    sx = -1.0 if a.side == "-x" else 1.0
    heights = [("fingertips 15 cm above the cube", CUBE_TOP_Z + 0.15), ("fingertips 3 cm above the cube", CUBE_TOP_Z + 0.03)]
    cols = ["current D405"] + [f"ZED Mini, tilt {t:g} deg" for t in tilts]
    sheet = Image.new("RGB", (W * len(cols) + 10 * (len(cols) - 1), (H + 28) * len(heights) + 30), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for r, (label, z) in enumerate(heights):
        go(z)
        st = g.state()
        y0 = 30 + r * (H + 28)
        draw.text((6, y0 - 22), f"{label} (EE z {st['ee_pos'][2]:.3f} m, cube at x {CUBE_XY[0]:.2f})", fill=(20, 20, 20), font=font)
        for c, name in enumerate(cols):
            if c == 0:
                robot.model.cam_pos[cid], robot.model.cam_quat[cid], robot.model.cam_fovy[cid] = pos0, quat0, fovy0
                with robot._lock:
                    mujoco.mj_forward(robot.model, robot.data)
                img = robot.render("wrist", width=W, height=int(W * 3 / 4))      # D405 is 4:3
                img = np.asarray(Image.fromarray(img).resize((W, H)))             # squeezed to the sheet's cell; reference only
            else:
                t = tilts[c - 1]
                robot.model.cam_pos[cid] = [sx * abs(a.cam_x) / 1000.0, 0.0, (a.cam_z + 7.5) / 1000.0]
                qw = camera_quat_wxyz(t)
                if sx > 0:          # mirror the bracket to the other face: optical axis toward -x, up toward +x
                    tt = math.radians(t)
                    Zc = np.array([math.sin(tt), 0.0, -math.cos(tt)]); Yc = np.array([math.cos(tt), 0.0, math.sin(tt)])
                    Rm = np.stack([np.cross(Yc, Zc), Yc, Zc], axis=1); x, y, z_, w = matrix_to_quat(Rm); qw = [w, x, y, z_]
                robot.model.cam_quat[cid] = qw
                robot.model.cam_fovy[cid] = FOVY
                with robot._lock:
                    mujoco.mj_forward(robot.model, robot.data)     # camera pose changes apply on the next forward pass
                img = robot.render("wrist", width=W, height=H)
            x0 = c * (W + 10)
            sheet.paste(Image.fromarray(np.ascontiguousarray(img)), (x0, y0))
            draw.rectangle([x0, y0, x0 + W - 1, y0 + H - 1], outline=(120, 120, 120))
            draw.text((x0 + 6, y0 + 4), name, fill=(255, 255, 255), font=font)
            draw.text((x0 + 5, y0 + 3), name, fill=(0, 0, 0), font=font)
    sheet.save(a.out)
    print(a.out)
    g.close()


if __name__ == "__main__":
    main()
