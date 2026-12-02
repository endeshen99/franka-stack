#!/usr/bin/env python3
"""ZED Mini wrist bracket for the Franka Hand (DROID-style view: fingertips in the lower part of the image).

Attachment = Franka's own ``Generic_Camera_Mount`` block, unchanged (franka.de 3D assets, guide R02241): its lip hugs
the hand's base ring, one of the hand's M6x12 flange screws is replaced by an M6x28 through the block's 28 mm bore
(head pocket reached from the finger side). The block's camera face (1/4"-20) is covered by our cradle instead.

Frames: the block's frame has +z toward the fingers and the hand's base-ring underside at z = 0, i.e. z_block =
z_hand - 10 mm (hand frame: flange face z = 0, fingertips z = 103.4). x points away from the hand across its
broad face (the block sits at x = -40..-15), y along the finger axis. The ZED Mini (124.5 x 30.5 x 26.5 mm) lies
with its baseline along y, optical axis = +z tilted by ``--tilt`` toward +x... no: toward the hand axis, which is
+x from the camera, so the fingertips at (0, 0, 93) in block coordinates sit ~12 deg below the image centre.

    .venv312/bin/python real2sim/hardware/zedmini_wrist/bracket.py [--tilt 25] [--cam-x -58 --cam-z 18]

Writes bracket.stl (block + cradle, one print) and cap.stl (clamps the camera's middle, 2x M3x10 into the cradle's
top/bottom walls: heat-set inserts or self-tapping into 2.5 mm holes) next to this file.
"""
import argparse
import math
import os

import cadquery as cq

MINI_L, MINI_H, MINI_D = 124.5, 30.5, 26.5   # ZED Mini: length (baseline axis), height, depth (along the optical axis)
CLEAR = 0.3                                   # pocket clearance per side
BACK, END_WALL, TOP_WALL = 5.0, 3.0, 6.0      # cradle walls: behind the camera, at its ends, along its long edges
RETAIN = 20.0                                 # how far the end/top walls reach along the camera's depth from its back
CAP_W, CAP_T = 45.0, 3.0                      # cap: a bar over the camera's front between the two lenses


def camera_frame(tilt_deg, cam_x, cam_z):
    """Local camera frame -> block frame. Local: X = baseline, Y = camera 'up' (away from the fingers in the
    image), Z = optical axis. Block: X_local -> +y, Z_local -> (sin t, 0, cos t), Y_local = Z x X."""
    def place(w):
        w = w.rotate((0, 0, 0), (0, 0, 1), 90)          # X_local -> +y, Y_local -> -x
        w = w.rotate((0, 0, 0), (0, 1, 0), tilt_deg)    # tilt the optical axis toward +x (the hand axis)
        return w.translate((cam_x, 0, cam_z))
    return place


def local_point(tilt_deg, cam_x, cam_z, X, Y, Z):
    t = math.radians(tilt_deg)
    # block coords of a local point (X along y; Y along (-cos t, 0, sin t); Z along (sin t, 0, cos t))
    return (cam_x - Y * math.cos(t) + Z * math.sin(t), X, cam_z + Y * math.sin(t) + Z * math.cos(t))


def build(tilt_deg, cam_x, cam_z, franka_step):
    block = cq.importers.importStep(franka_step)
    place = camera_frame(tilt_deg, cam_x, cam_z)
    pl, ph, pd = MINI_L + 2 * CLEAR, MINI_H + 2 * CLEAR, MINI_D + 2 * CLEAR          # pocket
    zb = -(MINI_D / 2 + CLEAR)                                                       # pocket back plane (local Z)
    # cradle body: a box from the back wall to RETAIN mm in front of the pocket back
    body = cq.Workplane("XY").box(pl + 2 * END_WALL, ph + 2 * TOP_WALL, BACK + RETAIN, centered=(True, True, False)).translate((0, 0, zb - BACK))
    pocket = cq.Workplane("XY").box(pl, ph, 80, centered=(True, True, False)).translate((0, 0, zb))
    cradle = body.cut(pocket)
    # end walls: keep only their back half, so the USB-C plug and cable at either end stay clear
    endcut = cq.Workplane("XY").box(pl + 2 * END_WALL + 2, ph, 80, centered=(True, True, False)).translate((0, 0, zb + 9.0))
    cradle = cradle.cut(endcut)
    # cap screw holes down the top/bottom walls (2.5 mm, along Z) and the cap itself
    yh = ph / 2 + TOP_WALL / 2
    for sy in (-1, 1):
        cradle = cradle.cut(cq.Workplane("XY").center(0, sy * yh).circle(1.25).extrude(40).translate((0, 0, zb - BACK + 8)))
    zf = -zb                                                                          # camera front plane (local)
    cap = cq.Workplane("XY").box(CAP_W, ph + 2 * TOP_WALL, CAP_T, centered=(True, True, False)).translate((0, 0, zf + CLEAR))
    for sy in (-1, 1):
        cap = cap.cut(cq.Workplane("XY").center(0, sy * yh).circle(1.7).extrude(20).translate((0, 0, zf - 1)))
    # the walls' front edge sits at zb + BACK + RETAIN - BACK... = zb + RETAIN; the cap bridges from there to the
    # camera front: give it legs down to the wall tops
    legs = cq.Workplane("XY").box(CAP_W, ph + 2 * TOP_WALL, zf + CLEAR - (zb + RETAIN), centered=(True, True, False)).translate((0, 0, zb + RETAIN))
    legs = legs.cut(cq.Workplane("XY").box(CAP_W + 2, ph, 80, centered=(True, True, False)).translate((0, 0, zb)))
    cap = cap.union(legs)
    for sy in (-1, 1):
        cap = cap.cut(cq.Workplane("XY").center(0, sy * yh).circle(1.7).extrude(60).translate((0, 0, zb)))
    cradle_p, cap_p = place(cradle), place(cap)
    # gusset: fill between the block's -x face and the cradle, but never in front of the camera's lens plane
    gusset = cq.Workplane("XY").box(30, 60, 60, centered=(False, True, False)).translate((-70, 0, -7.5))
    front_halfspace = place(cq.Workplane("XY").box(400, 400, 200, centered=(True, True, False)).translate((0, 0, zf - 1.0)))
    pocket_p = place(pocket)
    gusset = gusset.cut(front_halfspace).cut(pocket_p)
    bracket = block.union(gusset).union(cradle_p)
    return bracket, cap_p


def report(tilt_deg, cam_x, cam_z):
    t = math.radians(tilt_deg)
    ax = (math.sin(t), math.cos(t))
    tip = (0.0 - cam_x, 93.4 - cam_z)                       # fingertips (hand z 103.4) in block coords
    d = math.hypot(*tip); off = math.degrees(math.acos((tip[0] * ax[0] + tip[1] * ax[1]) / d))
    print(f"camera centre block=({cam_x:.0f}, 0, {cam_z:.0f}) = hand z {cam_z + 10:.0f}; tilt {tilt_deg:.0f} deg; "
          f"fingertips {d:.0f} mm away, {off:.1f} deg below the image centre (vertical half-FOV 30 deg)")
    for name, (X, Y, Z) in {"front-top": (0, MINI_H / 2 + TOP_WALL, MINI_D / 2), "front-bottom": (0, -MINI_H / 2 - TOP_WALL, MINI_D / 2),
                            "back-top": (0, MINI_H / 2 + TOP_WALL, -MINI_D / 2 - BACK), "back-bottom": (0, -MINI_H / 2 - TOP_WALL, -MINI_D / 2 - BACK)}.items():
        x, y, z = local_point(tilt_deg, cam_x, cam_z, X, Y, Z)
        print(f"  cradle {name:12s}: block x {x:6.1f} z {z:6.1f}  (hand z {z + 10:6.1f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tilt", type=float, default=25.0)
    ap.add_argument("--cam-x", type=float, default=-62.0)
    ap.add_argument("--cam-z", type=float, default=18.0)
    ap.add_argument("--franka-step", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "Generic_Camera_Mount.step"))
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    report(a.tilt, a.cam_x, a.cam_z)
    bracket, cap = build(a.tilt, a.cam_x, a.cam_z, a.franka_step)
    for name, w in (("bracket", bracket), ("cap", cap)):
        p = os.path.join(a.out, f"{name}.stl"); cq.exporters.export(w, p, tolerance=0.05)
        bb = w.val().BoundingBox(); v = w.val().Volume() / 1000
        print(f"{p}: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm, {v:.1f} cm3 (~{v * 1.27:.0f} g PETG solid)")


if __name__ == "__main__":
    main()
