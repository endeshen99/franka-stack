#!/usr/bin/env python3
"""Dimensioned 2D drawings of the bracket, for a caliper check before the long print.

    .venv312/bin/python real2sim/hardware/zedmini_wrist/drawing.py [--out DIR]

Writes, next to this file: ``drawing_cradle_section.svg`` (cross-section looking down the slide-in axis),
``drawing_cradle_side.svg`` (section along the length through the notch, plus the closed end), ``drawing_block.svg``
(four sections of Franka's mount block), ``drawing_block_hand.svg`` (only the faces that touch the hand, as numbers to measure on the hand) and ``dimensions.md`` (every dimension with its design value, its source and
an empty "measured" column). A PNG of each SVG too when cairosvg is installed.

Outlines are exact B-rep sections (CadQuery/OCC), never the STL mesh. Cradle values are the parameters in
``bracket.py``; block values are read from ``Generic_Camera_Mount.step`` (Franka's part, not our code) and are
flagged as such. Local cradle frame: X = camera baseline (slide-in axis, open end at +X), Y = camera up, Z = optical
axis (lens side +Z), origin at the camera centre. Block frame: x toward the hand (the hand's broad face at x = -20.2,
the hand axis at x = 0), y across the hand, z toward the fingers, z = 0 at the plane that sits on the hand's base
ring.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface
import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bracket as B  # noqa: E402

STEP = os.path.join(HERE, "Generic_Camera_Mount.step")
INK, DIM, HAND, GHOST, NOTE = "#1b1b1b", "#1f5fbf", "#e07b00", "#8a8a8a", "#444444"


# ----------------------------------------------------------------------------------------------------- geometry
def section_curves(shape: cq.Shape, origin, normal, u_axis, v_axis, n: int = 64):
    """Intersect ``shape`` with a plane; return [(points_uv (k,2), points_xyz (k,3)), ...] per edge."""
    op = BRepAlgoAPI_Section(shape.wrapped, gp_Pln(gp_Pnt(*origin), gp_Dir(*normal)), True)
    op.Build()
    comp = cq.Shape.cast(op.Shape())
    O, U, V = (np.asarray(a, dtype=float) for a in (origin, u_axis, v_axis))
    out = []
    for e in comp.Edges():
        ps = [e.startPoint(), e.endPoint()] if e.geomType() == "LINE" else e.positions(np.linspace(0, 1, n).tolist())
        P = np.array([[p.x, p.y, p.z] for p in ps])
        R = P - O
        out.append((np.stack([R @ U, R @ V], axis=1), P))
    return out


# ------------------------------------------------------------------------------------------------------- drawing
class Sheet:
    """An SVG sheet in pixels; ``frame`` opens a panel with its own mm -> px mapping."""

    def __init__(self, width: int, height: int, title: str) -> None:
        self.w, self.h = width, height
        self.parts = [f'<rect width="{width}" height="{height}" fill="white"/>',
                      f'<text x="16" y="26" font-size="17" font-weight="bold" fill="{INK}" font-family="Helvetica, Arial, sans-serif">{esc(title)}</text>']

    def text(self, x, y, s, size=12, color=INK, anchor="start", weight="normal") -> None:
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                          f'font-weight="{weight}" font-family="Helvetica, Arial, sans-serif">{esc(s)}</text>')

    def frame(self, ox, oy, scale, u0=0.0, v0=0.0) -> "Frame":
        return Frame(self, ox, oy, scale, u0, v0)

    def svg(self) -> str:
        body = "\n".join(self.parts)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
                f"{body}\n</svg>\n")


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Frame:
    """Panel: drawing coordinates (u right, v up, mm) -> sheet pixels. (u0, v0) lands at pixel (ox, oy)."""

    def __init__(self, sheet: Sheet, ox, oy, scale, u0, v0) -> None:
        self.s, self.ox, self.oy, self.k, self.u0, self.v0 = sheet, ox, oy, scale, u0, v0

    def px(self, u, v):
        return self.ox + (u - self.u0) * self.k, self.oy - (v - self.v0) * self.k

    def poly(self, pts, color=INK, width=1.6, dash=None, fill="none", close=False) -> None:
        d = " ".join(f"{x:.2f},{y:.2f}" for x, y in (self.px(u, v) for u, v in pts))
        tag = "polygon" if close else "polyline"
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.s.parts.append(f'<{tag} points="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{dash_attr}/>')

    def line(self, a, b, color=INK, width=1.0, dash=None) -> None:
        self.poly([a, b], color, width, dash)

    def circle(self, c, r_mm, color=INK, width=1.4, dash=None, fill="none") -> None:
        x, y = self.px(*c)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.s.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r_mm * self.k:.2f}" fill="{fill}" stroke="{color}" stroke-width="{width}"{dash_attr}/>')

    def label(self, u, v, s, size=11, color=INK, anchor="middle", dx=0, dy=0, angle=0.0, weight="normal") -> None:
        x, y = self.px(u, v)
        x, y = x + dx, y + dy
        rot = f' transform="rotate({-angle:.1f} {x:.1f} {y:.1f})"' if angle else ""
        self.s.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}" '
                            f'font-family="Helvetica, Arial, sans-serif"{rot}>{esc(s)}</text>')

    def arrow(self, tip, direction, color=DIM, size=7.0) -> None:
        """Filled arrowhead at pixel ``tip`` pointing along pixel ``direction``."""
        dx, dy = direction
        L = math.hypot(dx, dy) or 1.0
        dx, dy = dx / L, dy / L
        bx, by = tip[0] - dx * size, tip[1] - dy * size
        nx, ny = -dy * size * 0.35, dx * size * 0.35
        self.s.parts.append(f'<polygon points="{tip[0]:.2f},{tip[1]:.2f} {bx + nx:.2f},{by + ny:.2f} {bx - nx:.2f},{by - ny:.2f}" fill="{color}"/>')

    def dim(self, a, b, offset, text=None, color=DIM, text_side=1, ext=True, fmt="{:.1f}") -> None:
        """Linear dimension between drawing points a, b (mm); the dimension line is ``offset`` mm to the left of a->b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        L = float(np.linalg.norm(d))
        d = d / L if L else np.array([1.0, 0.0])
        n = np.array([-d[1], d[0]])
        A, Bp = a + n * offset, b + n * offset
        if ext:
            sgn = 1 if offset >= 0 else -1
            self.line(a + n * 0.6 * sgn, A + n * 1.5 * sgn, color, 0.8)
            self.line(b + n * 0.6 * sgn, Bp + n * 1.5 * sgn, color, 0.8)
        pa, pb = self.px(*A), self.px(*Bp)
        self.line(A, Bp, color, 1.0)
        if L * self.k > 22:
            self.arrow(pa, (pa[0] - pb[0], pa[1] - pb[1]), color)
            self.arrow(pb, (pb[0] - pa[0], pb[1] - pa[1]), color)
        else:                                   # short: arrows outside
            self.arrow(pa, (pb[0] - pa[0], pb[1] - pa[1]), color)
            self.arrow(pb, (pa[0] - pb[0], pa[1] - pb[1]), color)
        s = text if text is not None else fmt.format(L)
        mid = (A + Bp) / 2 + n * 1.3 * text_side
        ang = math.degrees(math.atan2(d[1], d[0]))
        if ang > 90 or ang <= -90:
            ang += 180
        self.label(mid[0], mid[1], s, 11, color, "middle", angle=ang, weight="bold")

    def leader(self, point, text_at, text, color=DIM, anchor="start", size=11) -> None:
        self.line(point, text_at, color, 0.8)
        p = self.px(*point)
        t = self.px(*text_at)
        self.arrow(p, (p[0] - t[0], p[1] - t[1]), color, 6)
        self.label(text_at[0], text_at[1], text, size, color, anchor, dx=4 if anchor == "start" else -4, dy=4)

    def curves(self, curves, color=INK, width=1.6, highlight=None, hl_color=HAND) -> None:
        for uv, xyz in curves:
            hl = highlight is not None and highlight(xyz)
            self.poly(uv, hl_color if hl else color, 3.0 if hl else width)

    def axis_note(self, u, v, s, color=NOTE) -> None:
        self.label(u, v, s, 10, color, "start")


def write(sheet: Sheet, path: str) -> None:
    with open(path, "w") as f:
        f.write(sheet.svg())
    try:
        import cairosvg
        cairosvg.svg2png(bytestring=sheet.svg().encode(), write_to=path[:-4] + ".png", output_width=sheet.w * 2)
    except ImportError:
        pass
    print(path)


# ---------------------------------------------------------------------------------------------- the three sheets
def cradle_section(out: str) -> None:
    g = B.cradle_geometry()
    cr = B.cradle_local().val()
    sh = Sheet(1280, 880, "Cradle cross-section, looking down the slide-in axis (local X): camera up = right, lens side = up. "
               "Values from bracket.py (mm).")
    k = 11.0
    fr = sh.frame(300, 620, k, -g["outer_h"] / 2, g["zb"] - B.BACK)          # outer back-bottom corner at the pixel origin
    yb, yt = g["zb"] - B.BACK, g["zf"] + B.LIP_T                            # outer back face / lip front face (local Z)
    # section at X = 0 (through the clamp hole, which shows as a gap in each long wall)
    cur = section_curves(cr, (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    fr.curves(cur)
    # camera ghost
    fr.poly([(-B.MINI_H / 2, -B.MINI_D / 2), (B.MINI_H / 2, -B.MINI_D / 2), (B.MINI_H / 2, B.MINI_D / 2), (-B.MINI_H / 2, B.MINI_D / 2)],
            GHOST, 1.2, dash="6,4", close=True)
    fr.poly([(-B.POD_D / 2, B.MINI_D / 2), (B.POD_D / 2, B.MINI_D / 2), (B.POD_D / 2, B.MINI_D / 2 + B.POD_H), (-B.POD_D / 2, B.MINI_D / 2 + B.POD_H)],
            GHOST, 1.0, dash="3,3", close=True)
    fr.label(0, 0.5, f"ZED Mini body {B.MINI_H:g} x {B.MINI_D:g}", 11, GHOST)
    fr.label(0, -3.5, f"clearance {B.CLEAR:g} per side (body: Stereolabs STEP)", 10, GHOST)
    fr.label(0, B.MINI_D / 2 + B.POD_H + 2.5, f"lens pod Ø{B.POD_D:g}, {B.POD_H:g} proud of the body, passes between the lips", 10, GHOST)
    H, Dp = g["outer_h"], g["outer_d"]
    hy = H / 2
    # outer
    fr.dim((-hy, yb), (hy, yb), -7, text=f"{H:.1f} outer height")
    fr.dim((hy, yb), (hy, yt), -12, text=f"{Dp:.1f} outer depth")
    # pocket
    ph, pd = g["ph"], g["pd"]
    fr.dim((-ph / 2, g["zb"]), (ph / 2, g["zb"]), 3, text=f"{ph:.1f} pocket height (= {B.MINI_H:g} + 2 x {B.CLEAR:g})", text_side=-1)
    fr.dim((ph / 2, g["zb"]), (ph / 2, g["zf"]), 3.5, text=f"{pd:.1f} pocket depth", text_side=1)
    # walls
    fr.dim((-hy, yb), (-hy, g["zb"]), 12, text=f"{B.BACK:.1f} back wall")
    fr.dim((-hy, yt), (-ph / 2, yt), 7, text=f"{B.TOP_WALL:.1f} wall", text_side=1)
    fr.dim((ph / 2, yt), (hy, yt), 7, text=f"{B.TOP_WALL:.1f} wall", text_side=1)
    # lips and window
    w = g["window"]
    fr.dim((-w / 2, yt), (w / 2, yt), 9, text=f"{w:.1f} window between the lips")
    fr.dim((-ph / 2, g["zf"]), (-ph / 2 + B.LIP_W, g["zf"]), -6, text=f"{B.LIP_W:.1f} lip", text_side=1)
    fr.dim((hy, g["zf"]), (hy, yt), -5, text=f"{B.LIP_T:.1f} lip thickness", text_side=1)
    # clamp hole: gap in each long wall at Z = 0
    fr.leader((hy - B.TOP_WALL / 2, B.CLAMP_D / 2), (hy + 8, 16), f"Ø{B.CLAMP_D:.1f} clamp hole, both long walls (M3 self-tapping)")
    fr.dim((hy, yb), (hy, 0), -26, text=f"{B.BACK + pd / 2:.2f} to the hole axis", text_side=1)
    sh.text(16, 760, "Section at the cradle's mid-length (local X = 0), so the clamp hole appears as a 2.5 mm gap in each 4.0 mm wall.", 12, NOTE)
    sh.text(16, 780, "Check against the casing that fits the Mini: pocket height and depth (same clearance class), lip width, window.", 12, NOTE)
    sh.text(16, 800, "Body size from Stereolabs' ZED Mini STEP (125.2 x 26.6 x 14.45; calipers on the casing 26.65 x 14.45). If your Mini", 12, NOTE)
    sh.text(16, 820, "measures differently, change MINI_L / MINI_H / MINI_D / CLEAR in bracket.py.", 12, NOTE)
    write(sh, os.path.join(out, "drawing_cradle_section.svg"))


def cradle_side(out: str) -> None:
    g = B.cradle_geometry()
    cr = B.cradle_local().val()
    sh = Sheet(1600, 1100, "Cradle side section along the length (local Y = 0, through the cable notch) and the closed end. "
               "Values from bracket.py (mm).")
    k = 7.2
    pl = g["pl"]
    x_end, x_open = -pl / 2 - B.END_WALL, pl / 2                              # outer closed end / open end
    yb, yt = g["zb"] - B.BACK, g["zf"] + B.LIP_T
    fr = sh.frame(260, 470, k, x_end, yb)
    cur = section_curves(cr, (0, 0, 0), (0, 1, 0), (1, 0, 0), (0, 0, 1))
    fr.curves(cur)
    # camera ghost
    fr.poly([(-B.MINI_L / 2, -B.MINI_D / 2), (B.MINI_L / 2, -B.MINI_D / 2), (B.MINI_L / 2, B.MINI_D / 2), (-B.MINI_L / 2, B.MINI_D / 2)],
            GHOST, 1.2, dash="6,4", close=True)
    for px_ in B.POD_X:
        fr.poly([(px_ - B.POD_D / 2, B.MINI_D / 2), (px_ + B.POD_D / 2, B.MINI_D / 2), (px_ + B.POD_D / 2, B.MINI_D / 2 + B.POD_H),
                 (px_ - B.POD_D / 2, B.MINI_D / 2 + B.POD_H)], GHOST, 1.0, dash="3,3", close=True)
    fr.label(8, 3, f"ZED Mini body {B.MINI_L:g} long (Stereolabs STEP), slides in from the open end (right); lens pods Ø{B.POD_D:g} at "
             f"{B.POD_X[0]:g} and {B.POD_X[1]:g} from the body centre (baseline 63)", 11, GHOST)
    # clamp hole (axis along Y, hidden in this section)
    fr.circle((0, 0), B.CLAMP_D / 2, DIM, 1.0, dash="3,2")
    fr.leader((B.CLAMP_D / 2, B.CLAMP_D / 2), (18, -20), f"Ø{B.CLAMP_D:.1f} clamp hole, axis along Y (hidden), at mid-length of the pocket")
    # dims
    fr.dim((x_end, yb), (x_open, yb), -9, text=f"{g['outer_l']:.1f} overall length")
    fr.dim((-pl / 2, yt), (x_open, yt), 6, text=f"{pl:.1f} pocket length (= {B.MINI_L:g} + 2 x {B.CLEAR:g}), open end")
    fr.dim((x_end, yt), (-pl / 2, yt), 16, text=f"{B.END_WALL:.1f} end wall", text_side=1)
    fr.dim((x_open, yb), (x_open, yt), -10, text=f"{g['outer_d']:.1f}", text_side=1)
    fr.dim((x_open, yb), (x_open, g["zb"]), -22, text=f"{B.BACK:.1f} back wall", text_side=1)
    fr.dim((x_open, g["zf"]), (x_open, yt), -22, text=f"{B.LIP_T:.1f} lip", text_side=1)
    fr.dim((-pl / 2, g["zb"]), (0, g["zb"]), 4, text=f"{pl / 2:.2f} to the hole axis", text_side=-1)
    # notch: gap in the end wall from zb + NOTCH_UP to zb + NOTCH_UP + NOTCH_H
    nz0, nz1 = g["zb"] + B.NOTCH_UP, g["zb"] + B.NOTCH_UP + B.NOTCH_H
    if B.CABLE_NOTCH:
        fr.dim((x_end, nz0), (x_end, nz1), 10, text=f"{B.NOTCH_H:.1f} notch", text_side=-1)
        fr.dim((x_end, yb), (x_end, nz0), 24, text=f"{B.BACK + B.NOTCH_UP:.1f} from the back face", text_side=-1)
        fr.leader((x_end + B.END_WALL / 2, (nz0 + nz1) / 2), (x_end + 12, nz1 + 22),
                  f"cable notch through the end wall: {B.NOTCH_W:g} wide (Y) x {B.NOTCH_H:g} tall (Z), {B.NOTCH_UP:g} above the pocket back")
    else:
        fr.leader((x_end + B.END_WALL / 2, (nz0 + nz1) / 2), (x_end + 12, nz1 + 22),
                  "end wall closed (rev 5): the cable leaves at the open end, so the camera only fits one way round")
    sh.text(16, 560, "Local Z (optical axis) is up: lips at the top, back wall at the bottom.", 12, NOTE)

    # closed end, section through the end wall (X = x_end + END_WALL/2), looking from outside (-X): u = -Y, v = Z
    H = g["outer_h"]
    fe = sh.frame(1150, 1010, 7.2, -H / 2, yb)
    xe = x_end + B.END_WALL / 2
    cur = section_curves(cr, (xe, 0, 0), (1, 0, 0), (0, -1, 0), (0, 0, 1))
    fe.curves(cur)
    fe.label(0, yt + 4, "closed end, from outside", 11, INK)
    fe.dim((-H / 2, yb), (H / 2, yb), -8, text=f"{H:.1f}")
    if B.CABLE_NOTCH:
        fe.dim((-B.NOTCH_W / 2, nz0), (B.NOTCH_W / 2, nz0), 4, text=f"{B.NOTCH_W:.1f} notch", text_side=-1)
        fe.dim((B.NOTCH_W / 2, nz0), (B.NOTCH_W / 2, nz1), -4, text=f"{B.NOTCH_H:.1f}", text_side=1)
    fe.dim((H / 2, yb), (H / 2, yt), -8, text=f"{g['outer_d']:.1f}", text_side=1)
    if B.CABLE_NOTCH:
        fe.dim((H / 2, yb), (H / 2, nz0), -22, text=f"{B.BACK + B.NOTCH_UP:.1f}", text_side=1)
    write(sh, os.path.join(out, "drawing_cradle_side.svg"))


def block_sheet(out: str) -> dict:
    blk = B.franka_block(STEP).val()          # Franka's STEP with the rev-5 tongue (+TONGUE_EXTRA)
    # faces that touch the hand (block frame), from the STEP: hand-side face x = -20.2, tongue x = -15 (+TONGUE_EXTRA, rev 5) / z = 4 / z = 18.5,
    # ring ceiling z = 0 (x -31.6..-20.2), ring arc R 31.6 (z -6.5..0)
    F = dict(face_x=-20.2, tongue_x=B.TONGUE_TIP_X + B.TONGUE_EXTRA, tongue_z0=4.0, tongue_z1=18.5, ceiling_z=0.0, arc_r=31.6, arc_x=-31.6,
             out_x=-40.0, top_z=49.5, bot_z=-7.5, half_w=30.0, bore_x=-25.0, bore_d=7.0, bore_z1=28.0, head_d=11.5, head_z1=41.4,
             quarter_z=42.6, quarter_d=6.75, quarter_wall_x=-36.1, nut_d=11.1, nut_x1=-27.7, tip_half_w=29.0)
    check_block(blk, F)

    def hand_face(xyz):
        x, y, z = xyz.mean(axis=0)
        x_all, z_all = xyz[:, 0], xyz[:, 2]
        r = np.hypot(xyz[:, 0], xyz[:, 1])
        return (np.allclose(x_all, F["face_x"], atol=0.05) or np.allclose(x_all, F["tongue_x"], atol=0.05)
                or (np.allclose(z_all, F["tongue_z0"], atol=0.05) and x > F["face_x"] - 0.1)
                or (np.allclose(z_all, F["tongue_z1"], atol=0.05) and x > F["face_x"] - 0.1)
                or (np.allclose(z_all, F["ceiling_z"], atol=0.05) and F["arc_x"] - 0.1 < x < F["face_x"] + 0.1)
                or (np.allclose(r, F["arc_r"], atol=0.05) and z <= 0.01))

    sh = Sheet(1700, 1250, "Franka Generic_Camera_Mount block: sections. ALL values here are read from Generic_Camera_Mount.step "
               "(Franka's part, kept verbatim), not from our code. Orange = faces that touch the hand (assumed).")
    k = 7.0
    # --- A: y = 0, u = x (hand side to the right), v = z (fingers up)
    fa = sh.frame(560, 600, k, F["out_x"], F["bot_z"])
    fa.curves(section_curves(blk, (0, 0, 0), (0, 1, 0), (1, 0, 0), (0, 0, 1)), highlight=hand_face)
    sh.text(130, 100, "A: section at y = 0 (through the M6 bore and the 1/4\"-20 hole). Hand side on the right, fingers up.", 13, INK, weight="bold")
    ox, fx, tx, bz, tz = F["out_x"], F["face_x"], F["tongue_x"], F["bot_z"], F["top_z"]
    fa.dim((ox, bz), (tx, bz), -9, text=f"{tx - ox:.1f} overall (x)")
    fa.dim((ox, bz), (fx, bz), -22, text=f"{fx - ox:.1f} outboard face to hand-side face")
    fa.dim((fx, F["tongue_z1"]), (tx, F["tongue_z1"]), 5, text=f"{tx - fx:.1f}", text_side=1)
    fa.dim((tx, F["tongue_z0"]), (tx, F["tongue_z1"]), -7, text=f"{F['tongue_z1'] - F['tongue_z0']:.1f} tongue height", text_side=1)
    fa.dim((fx, F["ceiling_z"]), (fx, F["tongue_z0"]), -22, text=f"{F['tongue_z0']:.1f} ceiling to tongue", text_side=1)
    fa.dim((fx, F["tongue_z1"]), (fx, tz), -22, text=f"{tz - F['tongue_z1']:.1f} tongue to top", text_side=1)
    fa.dim((ox, bz), (ox, tz), 10, text=f"{tz - bz:.1f} overall height (z)")
    fa.dim((ox, bz), (ox, F["ceiling_z"]), 24, text=f"{-bz:.1f} lip below the ceiling", text_side=1)
    fa.dim((ox, F["ceiling_z"]), (F["arc_x"], F["ceiling_z"]), 3, text=f"{F['arc_x'] - ox:.1f} lip wall", text_side=1)
    fa.dim((F["arc_x"], F["ceiling_z"]), (fx, F["ceiling_z"]), -3, text=f"{fx - F['arc_x']:.1f} ceiling", text_side=-1)
    bx, bd = F["bore_x"], F["bore_d"]
    fa.dim((ox, tz), (bx, tz), 8, text=f"{bx - ox:.1f} to bore axis", text_side=1)
    fa.dim((bx, tz), (fx, tz), 8, text=f"{fx - bx:.1f}", text_side=1)
    fa.dim((bx - bd / 2, F["ceiling_z"] + 6), (bx + bd / 2, F["ceiling_z"] + 6), 0, text=f"Ø{bd:.1f} bore", text_side=1, ext=False)
    fa.dim((bx + bd / 2, F["ceiling_z"]), (bx + bd / 2, F["bore_z1"]), -2.5, text=f"{F['bore_z1']:.1f} ceiling to head seat", text_side=-1)
    hd = F["head_d"]
    fa.dim((bx - hd / 2, F["bore_z1"] + 4), (bx + hd / 2, F["bore_z1"] + 4), 0, text=f"Ø{hd:.1f} head pocket", text_side=1, ext=False)
    fa.dim((bx + hd / 2, F["bore_z1"]), (bx + hd / 2, F["head_z1"]), -2.5, text=f"{F['head_z1'] - F['bore_z1']:.1f} pocket depth", text_side=-1)
    qz = F["quarter_z"]
    fa.leader((ox + 1.5, qz), (ox - 8, tz + 9), f"Ø{F['quarter_d']:.2f} 1/4\"-20 hole (unused), {tz - qz:.1f} below the top, "
              f"{F['quarter_wall_x'] - ox:.1f} wall", anchor="end")
    fa.label(ox - 8, tz + 5, f"Ø{F['nut_d']:.1f} nut pocket behind it, covered by our cradle", 11, DIM, "end", dx=-4, dy=4)
    fa.leader((F["arc_x"] - 3, -3.5), (ox - 2, bz - 30), "R31.6 arc hugs the hand's base ring (hand axis at x = 0, 40.0 from the outboard face)", anchor="end")
    fa.label(tx + 1, F["tongue_z1"] + 3, "1 mm chamfers", 10, NOTE, "start")

    # --- B: z = -3.75 (through the lip), u = y, v = x (hand side up)
    fb = sh.frame(900, 300, 6.5, -F["half_w"], F["out_x"])
    fb.curves(section_curves(blk, (0, 0, -3.75), (0, 0, 1), (0, 1, 0), (1, 0, 0)), highlight=hand_face)
    sh.text(900, 90, "B: section at z = -3.75, through the lip that hugs the base ring (hand side up).", 13, INK, weight="bold")
    hw, ch = F["half_w"], math.sqrt(F["arc_r"] ** 2 - F["face_x"] ** 2)
    fb.dim((-hw, ox), (hw, ox), -8, text=f"{2 * hw:.1f} width (y)")
    fb.dim((-ch, fx), (ch, fx), 8, text=f"{2 * ch:.1f} chord where the arc meets the hand-side face", text_side=1)
    fb.dim((hw, ox), (hw, fx), -8, text=f"{fx - ox:.1f}", text_side=1)
    fb.dim((0, ox), (0, F["arc_x"]), 6, text=f"{F['arc_x'] - ox:.1f} lip wall", text_side=1)
    fb.leader((-28.8, -38.8), (-hw - 8, ox - 10), "R4 corners")
    fb.leader((0, F["arc_x"] + 0.5), (10, F["arc_x"] - 4.5), f"R{F['arc_r']:.1f} about the hand axis", anchor="start")

    # --- C: x = -17.6 through the tongue, u = y, v = z
    fc = sh.frame(900, 600, 6.5, -F["half_w"], F["tongue_z0"] - 5)
    fc.curves(section_curves(blk, (-17.6, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)), highlight=lambda xyz: True)
    sh.text(900, 410, "C: section at x = -17.6, through the tongue that sits in the hand's recess.", 13, INK, weight="bold")
    fc.dim((-hw, F["tongue_z0"]), (hw, F["tongue_z0"]), -8, text=f"{2 * hw:.1f} tongue width ({2 * F['tip_half_w']:.1f} at the tip face, 1 mm chamfers)")
    fc.dim((hw, F["tongue_z0"]), (hw, F["tongue_z1"]), -8, text=f"{F['tongue_z1'] - F['tongue_z0']:.1f} tongue height", text_side=1)

    # --- D: x = -25 (bore axis plane), u = y, v = z
    fd = sh.frame(900, 1150, 6.5, -F["half_w"], F["bot_z"])
    fd.curves(section_curves(blk, (F["bore_x"], 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)))
    sh.text(900, 740, "D: section at x = -25.0, the M6 bore's axis plane (bore, head pocket, the top cavity for the hex key).", 13, INK, weight="bold")
    fd.dim((-bd / 2, 14), (bd / 2, 14), 0, text=f"Ø{bd:.1f}", text_side=1, ext=False)
    fd.dim((-hd / 2, 35), (hd / 2, 35), 0, text=f"Ø{hd:.1f}", text_side=1, ext=False)
    fd.dim((hw, F["bot_z"]), (hw, F["ceiling_z"]), -8, text=f"{-F['bot_z']:.1f}", text_side=1)
    fd.dim((hw, F["ceiling_z"]), (hw, F["bore_z1"]), -8, text=f"{F['bore_z1']:.1f}", text_side=1)
    fd.dim((hw, F["bore_z1"]), (hw, tz), -8, text=f"{tz - F['bore_z1']:.1f}", text_side=1)
    fd.dim((-hw, F["bot_z"]), (0, F["bot_z"]), -8, text=f"{hw:.1f} bore on the centreline", text_side=-1)
    for i, t in enumerate(["The M6 screw: the head seat is 28.0 above the ceiling plane that rests on the base ring. The ring is",
                           "7.5 tall and its holes are plain O6.5 (hand manual 5.2.2), so the robot flange's thread starts 35.5 below",
                           "the head seat; max screw-in depth 8 (manual). M6x28 (guide R02241) cannot reach; M6x40 engages 4.5.",
                           "Measure the yellow bracket's screw L and seat S: today's engagement is L - S, the block needs 35.5 + (L - S)."]):
        sh.text(130, 1000 + 18 * i, t, 12, HAND)
    write(sh, os.path.join(out, "drawing_block.svg"))
    return F


def block_hand_sheet(out: str, F: dict) -> None:
    """Only the features of Franka's block that touch the hand, written as what to measure on the hand / the current bracket."""
    blk = B.franka_block(STEP).val()          # Franka's STEP with the rev-5 tongue (+TONGUE_EXTRA)

    def hand_face(xyz):
        x, y, z = xyz.mean(axis=0)
        x_all, z_all = xyz[:, 0], xyz[:, 2]
        r = np.hypot(xyz[:, 0], xyz[:, 1])
        return (np.allclose(x_all, F["face_x"], atol=0.05) or np.allclose(x_all, F["tongue_x"], atol=0.05)
                or (np.allclose(z_all, F["tongue_z0"], atol=0.05) and x > F["face_x"] - 0.1)
                or (np.allclose(z_all, F["tongue_z1"], atol=0.05) and x > F["face_x"] - 0.1)
                or (np.allclose(z_all, F["ceiling_z"], atol=0.05) and F["arc_x"] - 0.1 < x < F["face_x"] + 0.1)
                or (np.allclose(r, F["arc_r"], atol=0.05) and z <= 0.01))

    sh = Sheet(1500, 900, "Mount block, hand-contact features only (Franka's Generic_Camera_Mount.step). Orange = touches the hand; "
               "each number is what the block assumes about the hand.")
    ox, fx, tx, bz, tz = F["out_x"], F["face_x"], F["tongue_x"], F["bot_z"], F["top_z"]
    k = 8.0
    fa = sh.frame(560, 640, k, ox, bz)
    fa.curves(section_curves(blk, (0, 0, 0), (0, 1, 0), (1, 0, 0), (0, 0, 1)), color="#9a9a9a", highlight=hand_face)
    sh.text(130, 70, "A: side section at the hand's centre plane (y = 0). Hand on the right, fingers up. Grey = rest of the block.", 13, INK, weight="bold")
    # the hand, schematic: broad face at x = -20.2, ring top at z = 0, ring outer at x = -31.5
    hx = fx
    fa.poly([(hx, bz - 12), (hx, F["tongue_z0"])], HAND, 1.0, dash="5,3")
    fa.poly([(hx, F["tongue_z1"]), (hx, tz + 12)], HAND, 1.0, dash="5,3")
    fa.poly([(hx, F["tongue_z0"]), (tx + 2, F["tongue_z0"])], HAND, 1.0, dash="5,3")
    fa.poly([(hx, F["tongue_z1"]), (tx + 2, F["tongue_z1"])], HAND, 1.0, dash="5,3")
    fa.poly([(F["arc_x"], F["ceiling_z"]), (tx + 14, F["ceiling_z"])], HAND, 1.0, dash="5,3")
    fa.label(tx + 3, tz + 6, "hand's broad face", 10, HAND, "start")
    fa.label(tx + 16, (F["tongue_z0"] + F["tongue_z1"]) / 2 - 1.5, "recess in the broad face", 10, HAND, "start")
    fa.label(tx + 3, F["ceiling_z"] - 4, "top of the hand's base ring", 10, HAND, "start")
    # dims = what to measure on the hand
    fa.dim((tx, F["tongue_z0"]), (tx, F["tongue_z1"]), -9, text=f"{F['tongue_z1'] - F['tongue_z0']:.1f} recess height", text_side=1)
    fa.dim((fx, F["tongue_z1"] + 2), (tx, F["tongue_z1"] + 2), 0, text=f"{tx - fx:.1f} recess depth", text_side=1, ext=False)
    fa.dim((fx, F["ceiling_z"]), (fx, F["tongue_z0"]), -20, text=f"{F['tongue_z0']:.1f} ring top to recess bottom", text_side=1)
    fa.dim((ox, F["ceiling_z"]), (ox, bz), 10, text=f"{-bz:.1f} lip down the ring", text_side=1)
    fa.dim((F["arc_x"], F["ceiling_z"]), (fx, F["ceiling_z"]), -5, text=f"{fx - F['arc_x']:.1f} on the ring top", text_side=-1)
    bx, bd = F["bore_x"], F["bore_d"]
    fa.dim((bx, tz), (fx, tz), 8, text=f"{fx - bx:.1f} screw axis to broad face", text_side=1)
    fa.dim((bx - bd / 2, 10), (bx + bd / 2, 10), 0, text=f"Ø{bd:.1f} (M6)", text_side=1, ext=False)
    fa.dim((bx - bd / 2, F["ceiling_z"]), (bx - bd / 2, F["bore_z1"]), 2.5, text=f"{F['bore_z1']:.1f} ring top to head seat", text_side=1)
    fa.leader((F["arc_x"] - 2, -4), (ox - 4, bz - 16), f"R{F['arc_r']:.1f} = ring Ø{2 * F['arc_r']:.1f} (hand's base ring, measure its diameter)", anchor="end")
    fa.leader((tx - 0.5, F["tongue_z1"] - 1), (tx + 16, F["tongue_z1"] + 14), "1 mm chamfers on the tongue", anchor="start")

    # B: the lip from below
    fb = sh.frame(1000, 520, 7.0, -F["half_w"], ox)
    fb.curves(section_curves(blk, (0, 0, -3.75), (0, 0, 1), (0, 1, 0), (1, 0, 0)), color="#9a9a9a", highlight=hand_face)
    sh.text(1000, 70, "B: the lip from below (section z = -3.75), hand side up.", 13, INK, weight="bold")
    hw, ch = F["half_w"], math.sqrt(F["arc_r"] ** 2 - F["face_x"] ** 2)
    fb.dim((-hw, ox), (hw, ox), -8, text=f"{2 * hw:.1f} block width = recess width needed")
    fb.dim((-ch, fx), (ch, fx), 8, text=f"{2 * ch:.1f} where the arc meets the broad face", text_side=1)
    fb.leader((0, F["arc_x"] + 0.3), (-26, F["arc_x"] - 7), f"R{F['arc_r']:.1f} about the hand axis; axis to broad face {-fx:.1f} (hand {-2 * fx:.1f} wide)")
    fb.label(0, ox - 20, "hand axis is 40.0 below the outboard face in this view (off the panel)", 10, NOTE)
    notes = ["Measure on the hand (no robot power needed): width across the broad faces (block assumes 40.4), recess depth, height and",
             "its distance above the base ring, base ring diameter (63.2 assumed), and the M6 hole's distance from the broad face (4.8) and",
             "from the hand axis (25.0, the O50 bolt circle). On the yellow bracket: head seat to hand-contact face, and the screw's length.",
             "The hand-contact faces are Franka's own design and proven on this hand; the orange numbers are to confirm, not to re-derive."]
    for i, t in enumerate(notes):
        sh.text(130, 800 + 20 * i, t, 12, NOTE)
    write(sh, os.path.join(out, "drawing_block_hand.svg"))


def check_block(blk: cq.Shape, F: dict) -> None:
    """Assert the numbers written into the drawing against the STEP itself (bounding box, planes, cylinders)."""
    bb = blk.BoundingBox()
    assert abs(bb.xmin - F["out_x"]) < 0.01 and abs(bb.xmax - F["tongue_x"]) < 0.01, (bb.xmin, bb.xmax)
    assert abs(bb.ymin + F["half_w"]) < 0.01 and abs(bb.zmin - F["bot_z"]) < 0.01 and abs(bb.zmax - F["top_z"]) < 0.01
    planes_x, planes_z, cyls = set(), set(), []
    for f in blk.Faces():
        gt = f.geomType()
        if gt == "PLANE":
            n = f.normalAt()
            c = f.Center()
            if abs(abs(n.x) - 1) < 1e-6:
                planes_x.add(round(c.x, 1))
            if abs(abs(n.z) - 1) < 1e-6:
                planes_z.add(round(c.z, 1))
        elif gt == "CYLINDER":
            cyl = BRepAdaptor_Surface(f.wrapped).Cylinder()   # also for a trimmed cylinder (the rev-5 tongue union splits faces)
            loc, ax = cyl.Location(), cyl.Axis().Direction()
            cyls.append((round(cyl.Radius() * 2, 2), round(ax.X()), round(ax.Y()), round(ax.Z()), round(loc.X(), 1), round(loc.Y(), 1), f.BoundingBox()))
    for x in (F["face_x"], F["tongue_x"], F["out_x"], F["quarter_wall_x"]):
        assert round(x, 1) in planes_x, (x, sorted(planes_x))
    for z in (F["tongue_z0"], F["tongue_z1"], F["ceiling_z"], F["bore_z1"], F["bot_z"], F["top_z"]):
        assert round(z, 1) in planes_z, (z, sorted(planes_z))
    bore = [c for c in cyls if c[0] == F["bore_d"] and abs(c[3]) == 1 and c[4] == F["bore_x"] and c[5] == 0.0]
    assert bore and abs(bore[0][6].zmax - F["bore_z1"]) < 0.05 and abs(bore[0][6].zmin) < 0.05, bore
    head = [c for c in cyls if c[0] == F["head_d"] and abs(c[3]) == 1 and c[4] == F["bore_x"]]
    assert head and abs(head[0][6].zmax - F["head_z1"]) < 0.05, head
    arc = [c for c in cyls if abs(c[0] - 2 * F["arc_r"]) < 0.01]
    assert arc and arc[0][4] == 0.0 and arc[0][5] == 0.0, arc
    q = [c for c in cyls if abs(c[0] - F["quarter_d"]) < 0.02 and abs(c[1]) == 1]
    assert q and abs(q[0][6].zmin + q[0][6].zmax - 2 * F["quarter_z"]) < 0.1, q


# ---------------------------------------------------------------------------------------------------------- table
# Ende's calipers, 2026-12-02 (on the casing the Mini fits in, and on the yellow NT bracket that is on the hand now)
MEASURED = {
    "ZED Mini body length / height / depth": "casing: ? / 26.65 / 14.45",
    "Tongue protrusion beyond the hand-side face": "yellow bracket: ~6.0 (fits, so the slot is >= 6.0 deep)",
    "Tongue height": "yellow bracket: 14.45",
    "Ring ceiling plane to tongue underside": "yellow bracket: ~4.0",
    "Ring arc radius (about the hand axis)": "yellow bracket's curve: chord 38 x sagitta 7.33 -> r ~28, i.e. it does not hug the ring; the ring itself is O63 (hand manual fig. 5.3, mesh 63.0)",
    "M6 bore diameter": "screw thread 5.87 = M6",
    "Current bracket: screw length L": "48 (head included or not: unclear); head does not reach its seat, screw bottoms out",
    "Current bracket: head seat to hand-contact face S": "~13 where the head sits now",
}


def table(out: str, F: dict) -> None:
    g = B.cradle_geometry()
    rows = [("**Cradle (bracket.py parameters)**", "", ""),
            ("Pocket height (camera body 26.6 direction, image up)", g["ph"], "MINI_H + 2 CLEAR"),
            ("Pocket depth, back wall to lip underside (camera body 14.45 direction)", g["pd"], "MINI_D + 2 CLEAR"),
            ("Pocket length, end wall to open end (camera body 125.2 direction)", g["pl"], "MINI_L + 2 CLEAR"),
            ("Window between the lips", g["window"], "ph - 2 LIP_W"),
            ("Lip width (each)", B.LIP_W, "LIP_W"),
            ("Lip thickness", B.LIP_T, "LIP_T"),
            ("Back wall", B.BACK, "BACK"),
            ("Long walls (each)", B.TOP_WALL, "TOP_WALL"),
            ("End wall (closed end)", B.END_WALL, "END_WALL"),
            ("Outer height", g["outer_h"], "ph + 2 TOP_WALL"),
            ("Outer depth", g["outer_d"], "BACK + pd + LIP_T"),
            ("Outer length", g["outer_l"], "pl + END_WALL"),
            ("Cable notch in the closed end wall", "none (rev 5: closed, camera fits one way round only)" if not B.CABLE_NOTCH else f"{B.NOTCH_W:g} x {B.NOTCH_H:g}", "CABLE_NOTCH"),
            ("Clamp hole diameter (M3 self-tapping, both long walls)", B.CLAMP_D, "CLAMP_D"),
            ("Clamp hole axis from the open end", g["pl"] / 2, "pl / 2"),
            ("Clamp hole axis from the outer back face", B.BACK + g["pd"] / 2, "BACK + pd / 2"),
            ("ZED Mini body length / height / depth", f"{B.MINI_L:g} / {B.MINI_H:g} / {B.MINI_D:g}", "MINI_L, MINI_H, MINI_D (Stereolabs STEP; calipers 26.65 x 14.45)"),
            ("Lens pods: diameter / protrusion beyond the body face", f"{B.POD_D:g} / {B.POD_H:g}", "POD_D, POD_H (STEP); clear of the window by 1.6 per side"),
            ("**Franka block (Generic_Camera_Mount.step, not our code)**", "", ""),
            ("Overall x (outboard face to tongue tip)", F["tongue_x"] - F["out_x"], f"STEP 25.0 + {B.TONGUE_EXTRA:g} (rev 5 tongue)"),
            ("Outboard face to hand-side face", F["face_x"] - F["out_x"], "STEP"),
            ("Overall width (y)", 2 * F["half_w"], "STEP"),
            ("Overall height (z)", F["top_z"] - F["bot_z"], "STEP"),
            ("Tongue protrusion beyond the hand-side face", F["tongue_x"] - F["face_x"], f"STEP 5.2 + {B.TONGUE_EXTRA:g} (rev 5, Ende's call: 5.2 had play, the yellow bracket's 6.0 fits), hand contact"),
            ("Tongue height", F["tongue_z1"] - F["tongue_z0"], "STEP, hand contact"),
            ("Tongue width (tip face, after 1 mm chamfers)", 2 * F["tip_half_w"], "STEP, hand contact"),
            ("Ring ceiling plane to tongue underside", F["tongue_z0"], "STEP, hand contact"),
            ("Tongue top to block top", F["top_z"] - F["tongue_z1"], "STEP"),
            ("Lip height below the ring ceiling", -F["bot_z"], "STEP, hand contact"),
            ("Ring arc radius (about the hand axis)", F["arc_r"], "STEP, hand contact"),
            ("Lip wall at the centre (outboard face to arc)", F["arc_x"] - F["out_x"], "STEP"),
            ("Ceiling width at the centre (arc to hand-side face)", F["face_x"] - F["arc_x"], "STEP, hand contact"),
            ("Chord where the arc meets the hand-side face", 2 * math.sqrt(F["arc_r"] ** 2 - F["face_x"] ** 2), "STEP"),
            ("M6 bore diameter", F["bore_d"], "STEP"),
            ("Bore axis from the outboard face", F["bore_x"] - F["out_x"], "STEP"),
            ("Bore axis from the hand-side face", F["face_x"] - F["bore_x"], "STEP, compare with the current bracket"),
            ("Bore axis from the hand axis (bolt circle radius)", -F["bore_x"], "STEP (Ø50 bolt circle)"),
            ("Bore length, ring ceiling to head seat", F["bore_z1"], "STEP, sets the screw length"),
            ("Head pocket diameter", F["head_d"], "STEP"),
            ("Head pocket depth", F["head_z1"] - F["bore_z1"], "STEP"),
            ("1/4\"-20 camera hole diameter (unused)", F["quarter_d"], "STEP"),
            ("1/4\"-20 hole axis below the top", F["top_z"] - F["quarter_z"], "STEP"),
            ("**Screw (Franka guide R02241)**", "", ""),
            ("Replacement screw", "M6x28 per the guide; arithmetic says 35.5 + engagement", "guide R02241 vs hand manual, see the note"),
            ("Current bracket: screw length L", "", "measure"),
            ("Current bracket: head seat to hand-contact face S", "", "measure"),
            ("Screw for the block: 35.5 + engagement, engagement <= 8", "M6x40 (4.5 in) or M6x45 + 1.5 washer (8 in)", "hand manual: ring 7.5, max screw-in 8")]
    lines = ["# Bracket dimensions for the caliper check", "",
             "Generated by `drawing.py` on 2026-12-02 from `bracket.py` and `Generic_Camera_Mount.step`. Drawings: "
             "`drawing_cradle_section.svg`, `drawing_cradle_side.svg`, `drawing_block.svg` (PNG copies alongside).", "",
             "Check the cradle rows against the casing the Mini fits in (pocket, lips, window: within about 0.2 mm) and the block rows marked "
             "\"hand contact\" against the current bracket on the hand where it shares the feature (recess tongue, screw position; within about 0.5 mm). "
             "The current bracket is a different design, so compare only features both parts share.", "",
             "| Dimension | Design (mm) | Source | Measured (mm) |", "|---|---|---|---|"]
    for name, val, src in rows:
        v = f"{val:.2f}".rstrip("0").rstrip(".") if isinstance(val, float) else (f"{val}" if val != "" else "")
        if isinstance(val, float) and "." not in v:
            v += ".0"
        lines.append(f"| {name} | {v} | {src} | {MEASURED.get(name, '')} |")
    lines += ["", "**Screw engagement note.** Franka's block puts the screw head seat 28.0 mm above the plane that rests on the hand's base ring; "
              "the ring is 7.5 mm tall and the hand's flange holes are plain Ø6.5 through holes (Franka Hand manual 5.2.2), so the thread is in the "
              "robot flange 35.5 mm below the head seat, and the manual caps the screw-in depth at 8 mm. An M6x28 cannot reach; M6x40 engages "
              "4.5 mm, M6x45 9.5 mm (1.5 mm washer under the head brings it to 8). Measure the current bracket's screw length L and seat thickness S "
              "before buying: today's engagement is L - S and the block needs 35.5 + (L - S).", ""]
    p = os.path.join(out, "dimensions.md")
    with open(p, "w") as f:
        f.write("\n".join(lines))
    print(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    cradle_section(a.out)
    cradle_side(a.out)
    F = block_sheet(a.out)
    block_hand_sheet(a.out, F)
    table(a.out, F)


if __name__ == "__main__":
    main()
