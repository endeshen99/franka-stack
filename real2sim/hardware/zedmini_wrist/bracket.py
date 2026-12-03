#!/usr/bin/env python3
"""ZED Mini wrist bracket for the Franka Hand (DROID-style view: fingertips in the lower part of the image).

Attachment = Franka's own ``Generic_Camera_Mount`` block, unchanged (franka.de 3D assets, guide R02241): its lip hugs
the hand's base ring, one of the hand's M6x12 flange screws is replaced by an M6x28 through the block's 28 mm bore
(head pocket reached from the finger side). The block's camera face (1/4"-20) is covered by our cradle instead.

Frames: the block's frame has +z toward the fingers and z = 0 at the plane that sits on the hand's base ring,
i.e. z_block = z_hand - RING_TOP (hand frame: flange face z = 0, fingertips z = 103.4; the ring is 7.5 tall in
Franka's hand mesh and the block's lip is 7.5 tall, hand_fit.py; 10 was assumed until 2026-12-02). x points away from the hand across its
broad face (the block sits at x = -40..-15), y along the finger axis. The ZED Mini (124.5 x 30.5 x 26.5 mm) lies
with its baseline along y, optical axis = +z tilted by ``--tilt`` toward +x... no: toward the hand axis, which is
+x from the camera, so the fingertips at (0, 0, 95.9) in block coordinates sit 17 deg below the image centre.

    .venv312/bin/python real2sim/hardware/zedmini_wrist/bracket.py [--tilt 25] [--cam-x -58 --cam-z 18]

Writes bracket.stl (block + slide-in cradle, one print) next to this file. The camera slides in from the open end;
one M3 clamp screw through a long wall (2.5 mm hole, self-tapping) presses it against the opposite wall.
"""
import argparse
import math
import os

import cadquery as cq

# ZED Mini body, from Stereolabs' STEP (stereolabs.com/3dmodels, "ZED Mini.step"): length (baseline axis), height
# (image up), depth (along the optical axis). The spec sheet's 124.5 x 30.5 x 26.5 counts the two lens pods in the
# 30.5. Ende's calipers on the casing that fits the camera: 26.65 x 14.45 (2026-12-02). Until then the cradle was cut
# for a 30.5 x 26.5 box, i.e. 4 mm too tall and 12 mm too deep.
MINI_L, MINI_H, MINI_D = 125.2, 26.6, 14.45
POD_D, POD_H, POD_X = 19.0, 15.8, (22.75, -40.25)   # lens pods on the front face: diameter, protrusion, centres along X from the body centre
# POD_X[0] is the LEFT eye (Stereolabs' left = the camera's own left, the lens 40 mm from its end of the body), POD_X[1]
# the right eye (22 mm from its end). +X is the open end of the cradle = the USB-C end: Ende measured on the camera
# (2026-12-03) that the pod nearest the port has its edge 30 mm from it, i.e. the port is at the LEFT-eye end (the
# STEP body model carries no connector). Until then the file had the left eye at -22.75, i.e. the camera modelled the
# wrong way round: that roll gives an upside-down image, which is what the camera did with the cable through the notch.
# The lenses are not centred on the body: the pair's midpoint is 8.75 mm toward the closed end, the left eye
# 22.75 mm toward the open (USB) end. LENS_CENTRE says which point of the camera sits on the finger plane (block y = 0):
# "left" (default since rev 5, 2026-12-03: the eye DROID policies see sits on the finger plane, fingertips centred in
# its image; DROID's own wrist frames have the finger midpoint 3-8 % of the width right of centre, rev 4 had 15 %),
# "pair" (the stereo pair straddles the finger plane; symmetric to look at, but the left image is worse: 21 %) or
# "body" (rev 4 and earlier: Ende saw the lenses sit asymmetrically about the gripper on the print).
LENS_MID_X = (POD_X[0] + POD_X[1]) / 2
LENS_CENTRE = "left"
LENS_SHIFT = {"pair": LENS_MID_X, "left": POD_X[0], "body": 0.0}   # local X of the point that goes on the finger plane
CLEAR = 0.3                                   # pocket clearance per side
BACK, END_WALL, TOP_WALL = 5.0, 3.0, 4.0      # cradle walls: behind the camera, at its closed end, along its long edges
LIP_W, LIP_T = 2.5, 2.0                       # front lips over the camera's long edges (width across Y, thickness along Z)
RING_TOP = 7.5                                # hand z of the base ring's top = block z 0 (hand_fit.py)
# Franka's block has its tongue 5.2 mm proud of the hand-side face (STEP); the yellow NT bracket that fits the hand's
# recess well has ~6.0 (calipers 2026-12-02), and the rev 4 print showed play on the tongue. Rev 5 extends the tongue's
# tip face by TONGUE_EXTRA (5.6 proud; the recess floor is 0.79 beyond the STEP's tip per hand_fit.py, so 0.39 remains).
TONGUE_EXTRA = 0.4
TONGUE_TIP_X = -15.0                          # STEP: the tongue's tip face (x toward the hand)
FINGERTIP_Z = 103.4 - RING_TOP                # fingertips (TCP) in the block frame


def camera_frame(tilt_deg, cam_x, cam_z, lens_centre=None):
    """Local camera frame -> block frame. Local: X = baseline, Y = camera 'up' (away from the fingers in the
    image), Z = optical axis. Block: X_local -> +y, Z_local -> (sin t, 0, cos t), Y_local = Z x X. The local
    point LENS_SHIFT[lens_centre] (pair midpoint by default) lands on the finger plane y = 0."""
    sx = LENS_SHIFT[lens_centre or LENS_CENTRE]

    def place(w):
        w = w.translate((-sx, 0, 0))                    # put the chosen lens point at local X = 0
        w = w.rotate((0, 0, 0), (0, 0, 1), 90)          # X_local -> +y, Y_local -> -x
        w = w.rotate((0, 0, 0), (0, 1, 0), tilt_deg)    # tilt the optical axis toward +x (the hand axis)
        return w.translate((cam_x, 0, cam_z))
    return place


def camera_body():
    """The ZED Mini in the local frame (origin = body centre, Z = optical axis): slab body + two lens pods."""
    body = cq.Workplane("XY").box(MINI_L, MINI_H, MINI_D).edges("|Y").fillet(5.0)
    for x in POD_X:
        body = body.union(cq.Workplane("XY").center(x, 0).circle(POD_D / 2).extrude(POD_H).translate((0, 0, MINI_D / 2)))
    return body


def local_point(tilt_deg, cam_x, cam_z, X, Y, Z, lens_centre=None):
    t = math.radians(tilt_deg)
    X = X - LENS_SHIFT[lens_centre or LENS_CENTRE]
    # block coords of a local point (X along y; Y along (-cos t, 0, sin t); Z along (sin t, 0, cos t))
    return (cam_x - Y * math.cos(t) + Z * math.sin(t), X, cam_z + Y * math.sin(t) + Z * math.cos(t))


NOTCH_W, NOTCH_H, NOTCH_UP = 13.0, 9.0, 1.0   # cable notch in the closed end wall: width (Y), height (Z), start above the pocket back
CABLE_NOTCH = False                           # rev 5 (2026-12-03): no notch. It let the camera go in either way round; with the left
                                              # eye centred the camera must go in cable-at-the-open-end (image upright, Ende's check)
CLAMP_D = 2.5                                 # clamp screw hole (M3 self-tapping), along Y through both long walls at mid-length


def cradle_geometry():
    """Derived cradle dimensions (local frame: X = camera baseline, Y = camera up, Z = optical axis, origin = camera centre)."""
    pl, ph, pd = MINI_L + 2 * CLEAR, MINI_H + 2 * CLEAR, MINI_D + 2 * CLEAR
    return dict(pl=pl, ph=ph, pd=pd, zb=-pd / 2, zf=pd / 2, outer_h=ph + 2 * TOP_WALL, outer_d=BACK + pd + LIP_T,
                outer_l=pl + END_WALL, window=ph - 2 * LIP_W)


def cradle_local():
    """The cradle alone, in the local camera frame (before tilt and placement)."""
    g = cradle_geometry()
    pl, ph, pd, zb, zf = g["pl"], g["ph"], g["pd"], g["zb"], g["zf"]
    body = cq.Workplane("XY").box(pl + END_WALL, g["outer_h"], g["outer_d"], centered=(False, True, False)).translate((-pl / 2 - END_WALL, 0, zb - BACK))
    pocket = cq.Workplane("XY").box(pl + 1, ph, pd, centered=(False, True, False)).translate((-pl / 2, 0, zb))
    # the front opening between the lips (lens span): everything in front of the camera face between |Y| < ph/2 - LIP_W
    window = cq.Workplane("XY").box(pl + 1, ph - 2 * LIP_W, LIP_T + 1, centered=(False, True, False)).translate((-pl / 2, 0, zf))
    notch = cq.Workplane("XY").box(END_WALL + 2, NOTCH_W, NOTCH_H, centered=(False, True, False)).translate((-pl / 2 - END_WALL - 1, 0, zb + NOTCH_UP))
    cradle = body.cut(pocket).cut(window)
    if CABLE_NOTCH:
        cradle = cradle.cut(notch)
    clamp = cq.Workplane("XZ").center(0, 0).circle(CLAMP_D / 2).extrude(g["outer_h"] + 2, both=True)   # along Y through both long walls
    return cradle.cut(clamp.translate((0, 0, zb + pd / 2)))


def franka_block(franka_step, tongue_extra=None):
    """Franka's Generic_Camera_Mount from its STEP, with the tongue's tip face extruded by ``tongue_extra`` toward the
    hand (TONGUE_EXTRA by default; 0 = the STEP verbatim). The tip face keeps its outline (58 wide between the chamfers)."""
    block = cq.importers.importStep(franka_step)
    extra = TONGUE_EXTRA if tongue_extra is None else tongue_extra
    if extra <= 0:
        return block
    tips = [f for f in block.val().Faces()
            if abs(f.Center().x - TONGUE_TIP_X) < 0.05 and f.normalAt().x > 0.99]
    if not tips:
        raise RuntimeError("tongue tip face (x = %.1f, normal +x) not found in %s" % (TONGUE_TIP_X, franka_step))
    for f in tips:
        block = block.union(cq.Workplane("XY").add(cq.Solid.extrudeLinear(f, cq.Vector(extra, 0, 0))))
    return block


def build(tilt_deg, cam_x, cam_z, franka_step, lens_centre=None):
    """Bracket = Franka block + slide-in C-channel cradle (like the casing the ZED Mini in the lab came in):
    back wall, two long walls, 2 mm lips over the camera's front edges; the camera slides in from the +X end
    (open), where the USB-C plug is; the -X end wall is closed (rev 5: no notch, so the camera only fits with the
    left eye toward the closed end, which puts it on the finger plane and the image upright). One M3 clamp screw through
    a long wall (2.5 mm hole at mid-length, camera mid-depth) presses the camera against the opposite long wall."""
    block = franka_block(franka_step)
    place = camera_frame(tilt_deg, cam_x, cam_z, lens_centre)
    g = cradle_geometry()
    pl, ph, pd, zb, zf = g["pl"], g["ph"], g["pd"], g["zb"], g["zf"]
    cradle_p = place(cradle_local())
    # gusset between the block's -x face and the cradle, never in front of the lens plane and never in the pocket
    gusset = cq.Workplane("XY").box(30, 60, 60, centered=(False, True, False)).translate((-70, 0, -7.5))
    front_halfspace = place(cq.Workplane("XY").box(400, 400, 200, centered=(True, True, False)).translate((0, 0, zf - 1.0)))
    slide = place(cq.Workplane("XY").box(pl + 80, ph, pd, centered=(False, True, False)).translate((-pl / 2, 0, zb)))   # the slide-in path too
    gusset = gusset.cut(front_halfspace).cut(slide)
    bracket = block.union(gusset).union(cradle_p)
    return bracket, None


def report(tilt_deg, cam_x, cam_z):
    t = math.radians(tilt_deg)
    ax = (math.sin(t), math.cos(t))
    tip = (0.0 - cam_x, FINGERTIP_Z - cam_z)                # fingertips (hand z 103.4) in block coords
    d = math.hypot(*tip); off = math.degrees(math.acos((tip[0] * ax[0] + tip[1] * ax[1]) / d))
    print(f"camera centre block=({cam_x:.0f}, 0, {cam_z:.0f}) = hand z {cam_z + RING_TOP:.1f}; tilt {tilt_deg:.0f} deg; "
          f"fingertips {d:.0f} mm away, {off:.1f} deg below the image centre (vertical half-FOV 30 deg)")
    for name, (X, Y, Z) in {"front-top": (0, MINI_H / 2 + TOP_WALL, MINI_D / 2 + LIP_T), "front-bottom": (0, -MINI_H / 2 - TOP_WALL, MINI_D / 2 + LIP_T),
                            "back-top": (0, MINI_H / 2 + TOP_WALL, -MINI_D / 2 - BACK), "back-bottom": (0, -MINI_H / 2 - TOP_WALL, -MINI_D / 2 - BACK),
                            "pod front-bot": (0, -POD_D / 2, MINI_D / 2 + POD_H)}.items():
        x, y, z = local_point(tilt_deg, cam_x, cam_z, X, Y, Z)
        print(f"  cradle {name:12s}: block x {x:6.1f} z {z:6.1f}  (hand z {z + RING_TOP:6.1f})")
    ys = {n: local_point(tilt_deg, cam_x, cam_z, X, 0, 0)[1] for n, X in
          (("left eye", POD_X[0]), ("right eye", POD_X[1]), ("lens midpoint", LENS_MID_X), ("body centre", 0.0),
           ("closed end", -MINI_L / 2), ("open end", MINI_L / 2))}
    print("  along the finger axis (block y, finger plane = 0; lens centre mode %r): " % LENS_CENTRE
          + ", ".join(f"{n} {v:+.2f}" for n, v in ys.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tilt", type=float, default=45.0,
                    help="optical axis from the approach axis toward the gripper axis [deg]. 25 until 2026-12-02 (fingertips at "
                         "row 306 of 360); 30 put them at row 275 (measured 270 on the rev-4 print) with an object 5 cm beyond them at the "
                         "image centre; 35 would put them at row 246; 45 since rev 5 (2026-12-03, Ende's call after the sim sheet "
                         "wrist_view_sim_30_45.png: fingertips at the image centre, the hand body a strip across the bottom, which Ende "
                         "accepts; a cube 15 cm ahead sits at the top edge). At 45 the lower lens pod clips Franka's block at cam-x -62, "
                         "hence cam-x -65")
    ap.add_argument("--cam-x", type=float, default=-65.0)
    ap.add_argument("--cam-z", type=float, default=38.0,
                    help="camera centre along the hand axis, block frame (hand z = this + 7.5). 18 until 2026-12-02; "
                         "38 = 20 mm lower, Ende's call from the side view: the cradle sat too high on a downward-pointing hand")
    ap.add_argument("--lens-centre", choices=tuple(LENS_SHIFT), default=None,
                    help="which point of the camera sits on the finger plane: pair (stereo midpoint, default), left (the left "
                         "eye, the image DROID policies see) or body (the casing centre; the rev 4 print, lenses 8.75 mm off)")
    ap.add_argument("--franka-step", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "Generic_Camera_Mount.step"))
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    global LENS_CENTRE
    if a.lens_centre:
        LENS_CENTRE = a.lens_centre
    report(a.tilt, a.cam_x, a.cam_z)
    bracket, cap = build(a.tilt, a.cam_x, a.cam_z, a.franka_step)
    p = os.path.join(a.out, "bracket.stl"); cq.exporters.export(bracket, p, tolerance=0.05)
    bb = bracket.val().BoundingBox(); v = bracket.val().Volume() / 1000
    print(f"{p}: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm, {v:.1f} cm3 (~{v * 1.27:.0f} g PETG solid), "
          f"{len(bracket.solids().vals())} solid(s)")
    cam = camera_frame(a.tilt, a.cam_x, a.cam_z)(camera_body())
    hit = bracket.intersect(cam).val().Volume() / 1000
    low = max(bracket.val().BoundingBox().zmax, cam.val().BoundingBox().zmax)
    print(f"camera/bracket intersection {hit:.2f} cm3 (0 = the camera sits in the pocket with clearance); lowest point of bracket+camera "
          f"{FINGERTIP_Z - low:.0f} mm above the fingertips")


if __name__ == "__main__":
    main()
