#!/usr/bin/env python3
"""Check the pointing tool against the running robot server (station checklist E).

Grabs the two camera images the agent would see (shoulder 640x360, wrist 640x480), writes them with a 20-px grid
and pixel labels next to this script's output directory, and asks the server's ``locate`` for the pixels you name
(interactively, or with --pixel). Compare the printed base-frame points with a fingertip touch. Read-only: it
moves nothing. Harness venv: .venv312/bin/python scripts/locate_check.py [--port 7447] [--pixel wrist=320,240 ...]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "bench"))
from franka_bench.link import RobotLink, RobotLinkError  # noqa: E402

SIZES = {"shoulder": (640, 360), "wrist": (640, 480)}


def save_with_grid(rgb: np.ndarray, path: str, step: int = 20) -> None:
    from PIL import Image, ImageDraw
    im = Image.fromarray(rgb).convert("RGB")
    d = ImageDraw.Draw(im)
    w, h = im.size
    for x in range(0, w, step):
        d.line([(x, 0), (x, h)], fill=(255, 255, 255) if x % 100 else (255, 220, 0), width=1)
        if x % 100 == 0:
            d.text((x + 2, 2), str(x), fill=(255, 220, 0))
    for y in range(0, h, step):
        d.line([(0, y), (w, y)], fill=(255, 255, 255) if y % 100 else (255, 220, 0), width=1)
        if y % 100 == 0:
            d.text((2, y + 2), str(y), fill=(255, 220, 0))
    im.save(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=7447)
    ap.add_argument("--out", default=os.path.join(REPO, "logs", "locate_check"), help="where the grid images go")
    ap.add_argument("--pixel", action="append", default=[], metavar="CAM=X,Y",
                    help="non-interactive: locate this pixel (repeatable), e.g. wrist=320,240")
    args = ap.parse_args()
    link = RobotLink(args.host, args.port)
    info = link.call("info")
    print(f"server: {info['backend']} backend, cameras {info['cameras']}")
    frames = link.frames(list(SIZES), sizes=SIZES, with_depth=True)
    os.makedirs(args.out, exist_ok=True)
    for cam, (rgb, ts) in frames.items():
        p = os.path.join(args.out, f"{cam}_grid.png")
        save_with_grid(rgb, p)
        print(f"{cam}: {rgb.shape[1]}x{rgb.shape[0]} -> {p}")
    st = link.call("state")
    print(f"fingertip point now: {np.round(st['ee_pos'], 4).tolist()}")

    def ask(cam: str, x: int, y: int) -> None:
        w, h = SIZES[cam]
        try:
            r = link.call("locate", camera=cam, u=x, v=y, width=w, height=h)
        except RobotLinkError as exc:
            print(f"  {cam} ({x},{y}): {exc}")
            return
        p = r["point"]
        above = r.get("above_table_m")
        print(f"  {cam} ({x},{y}) -> x={p[0]:.4f} y={p[1]:.4f} z={p[2]:.4f}  [{r['method']}]"
              + (f"  {above * 100:+.1f} cm above the table top" if above is not None else "")
              + f"  {r['camera_distance_m']:.2f} m from the camera")

    if args.pixel:
        for spec in args.pixel:
            cam, xy = spec.split("=", 1)
            x, y = (int(v) for v in xy.split(","))
            ask(cam.strip(), x, y)
        return 0
    print("Open the grid images, then type: <camera> <x> <y>   (e.g. 'wrist 320 240'); 'r' re-grabs frames; 'q' quits")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            return 0
        if line in ("q", "quit", ""):
            return 0
        if line == "r":
            frames = link.frames(list(SIZES), sizes=SIZES, with_depth=True)
            for cam, (rgb, ts) in frames.items():
                save_with_grid(rgb, os.path.join(args.out, f"{cam}_grid.png"))
            print("frames refreshed")
            continue
        try:
            cam, x, y = line.split()
            ask(cam, int(x), int(y))
        except ValueError:
            print("usage: <shoulder|wrist> <x> <y>")


if __name__ == "__main__":
    sys.exit(main())
