#!/usr/bin/env python3
"""Browser preview of both cameras: ZED 2i (left | depth) and the wrist RealSense D405 (colour | depth).

    .venv/bin/python scripts/cam_stream.py              # then open http://<nt-box>:8080
    .venv/bin/python scripts/cam_stream.py --full       # ZED at HD2K, D405 at 1280x720, native-size streams and stills
    .venv/bin/python scripts/cam_stream.py --no-zed     # wrist only (leaves the ZED free)
    .venv/bin/python scripts/cam_stream.py --no-wrist   # ZED only
    .venv/bin/python scripts/cam_stream.py --no-wrist --zed-serial 15750990   # the ZED Mini on the wrist (left | depth)

URLs: ``/`` both cameras side by side (each pair shrunk to 1280x360); ``/zed`` and ``/wrist`` those pairs as
MJPEG; ``/zed/left``, ``/zed/depth``, ``/wrist/color``, ``/wrist/depth`` one image each at the camera's own
resolution as MJPEG, and the same with ``.jpg`` appended as a single still (the cheap way to judge image quality);
``/status`` frame counters, sizes and open errors as text.

Each camera runs in its own grabber thread. A camera that fails to open shows a placeholder with the error instead
of killing the page. Holds both cameras while it runs (one process per camera on this box): stop it with Ctrl-C
before `cameras.py`, `calibrate.py` or anything else needs them.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # for cameras.ZedUVC (fallback)

JPEG_Q = 80
ZED_MODES = {"720p": ("HD720", 30), "1080p": ("HD1080", 30), "2k": ("HD2K", 15)}
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>cameras</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif}h3{margin:8px 12px 4px}
img{width:100%%;display:block}.row{padding:0 12px 8px}small{color:#999}a{color:#8ab}</style></head><body>
<div class="row"><h3>ZED 2i (shoulder) &mdash; left | depth <small>%(zed)s &middot; full size:
<a href="/zed/left.jpg">left</a> <a href="/zed/depth.jpg">depth</a> (stills) &middot;
<a href="/zed/left">left</a> <a href="/zed/depth">depth</a> (live)</small></h3><img src="/zed"></div>
<div class="row"><h3>RealSense D405 (wrist) &mdash; colour | depth <small>%(wrist)s &middot; full size:
<a href="/wrist/color.jpg">colour</a> <a href="/wrist/depth.jpg">depth</a> (stills) &middot;
<a href="/wrist/color">colour</a> <a href="/wrist/depth">depth</a> (live)</small></h3><img src="/wrist"></div>
<div class="row"><small><a href="/status">/status</a> &middot; Ctrl-C the script to release the cameras</small></div>
</body></html>"""


class Feed:
    """Latest JPEGs of one camera (the shrunk pair plus each image at native size) and bookkeeping."""

    def __init__(self, name: str, size=(1280, 360)) -> None:
        self.name, self.size = name, size
        self.jpg: Optional[bytes] = None                 # the pair, shrunk to `size`
        self.parts: Dict[str, bytes] = {}                # native-size single images, by part name
        self.native: Dict[str, Tuple[int, int]] = {}     # part -> (w, h)
        self.frames = 0
        self.t_last = 0.0
        self.error: Optional[str] = None
        self.info = ""
        self.placeholder("starting...")

    def placeholder(self, text: str) -> None:
        img = np.full((self.size[1], self.size[0], 3), 40, np.uint8)
        for i, line in enumerate(text.split("\n")):
            cv2.putText(img, line, (20, 60 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
        self.jpg = self._enc(img)

    @staticmethod
    def _enc(bgr: np.ndarray) -> Optional[bytes]:
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        return jpg.tobytes() if ok else None

    def push(self, pair: np.ndarray, parts: Optional[Dict[str, np.ndarray]] = None) -> None:
        if pair.shape[1] != self.size[0] or pair.shape[0] != self.size[1]:
            pair = cv2.resize(pair, self.size, interpolation=cv2.INTER_AREA)
        j = self._enc(pair)
        if j is not None:
            self.jpg = j
        if parts:
            for k, img in parts.items():
                pj = self._enc(img)
                if pj is not None:
                    self.parts[k] = pj
                    self.native[k] = (img.shape[1], img.shape[0])
        self.frames += 1
        self.t_last = time.time()

    def fail(self, msg: str) -> None:
        self.error = msg
        print(f"[{self.name}] {msg}")
        self.placeholder(f"{self.name}: not available\n{msg[:70]}")


def zed_uvc_grabber(feed: Feed, fps_cap: float, why: str, mode: str, parts_on: bool) -> None:
    """ZED through plain UVC/V4L2 (cameras.ZedUVC): the left image only, no depth. Used when pyzed is unusable."""
    try:
        import cameras
        cam = cameras.ZedUVC(mode=mode)
    except Exception as exc:
        feed.fail(f"UVC fallback failed too: {exc}")
        return
    feed.info = f"UVC fallback {cam.width // 2}x{cam.height}, no depth"
    print(f"[zed] pyzed unusable ({why}); UVC fallback on /dev/video{cam.index}: left image only, no depth")
    right = np.full((cam.height, cam.width // 2, 3), 40, np.uint8)
    for i, line in enumerate(("no depth: pyzed does not match", "the installed ZED SDK", why[:60])):
        cv2.putText(right, line, (20, 60 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
    min_dt = 1.0 / fps_cap
    try:
        while True:
            t0 = time.time()
            r = cam.read()
            if r is not None:
                left = cv2.cvtColor(r[0], cv2.COLOR_RGB2BGR)
                feed.push(np.hstack([left, right]), {"left": left} if parts_on else None)
            dt = time.time() - t0
            if dt < min_dt:
                time.sleep(min_dt - dt)
    finally:
        cam.close()


def zed_grabber(feed: Feed, depth_mode: str, fps_cap: float, mode: str, parts_on: bool, serial: int = 0) -> None:
    try:
        import pyzed.sl as sl
    except Exception as exc:  # the wheel was built against another SDK version, or pyzed is missing
        zed_uvc_grabber(feed, fps_cap, f"{type(exc).__name__}: {str(exc)[-80:]}", mode, parts_on)
        return
    res_name, fps = ZED_MODES[mode]
    cam = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, res_name)
    init.camera_fps = fps
    init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode.upper())
    init.coordinate_units = sl.UNIT.METER
    if serial:
        init.set_from_serial_number(serial)              # e.g. the ZED Mini on the wrist (15750990) instead of the 2i
    err = cam.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        feed.fail(f"open failed: {err} (another process holding it? pgrep -af 'zed|cam_stream')")
        return
    info = cam.get_camera_information()
    res = info.camera_configuration.resolution
    feed.info = f"{res.width}x{res.height} @ {fps} fps, depth {depth_mode}"
    print(f"[zed] open: S/N {info.serial_number}, {res_name} {res.width}x{res.height} @ {fps} fps, depth {depth_mode}")
    left, depth = sl.Mat(), sl.Mat()
    rt = sl.RuntimeParameters()
    min_dt = 1.0 / fps_cap
    try:
        while True:
            t0 = time.time()
            if cam.grab(rt) == sl.ERROR_CODE.SUCCESS:
                cam.retrieve_image(left, sl.VIEW.LEFT)
                cam.retrieve_image(depth, sl.VIEW.DEPTH)
                l = cv2.cvtColor(left.get_data(), cv2.COLOR_BGRA2BGR)
                d = cv2.cvtColor(depth.get_data(), cv2.COLOR_BGRA2BGR)
                feed.push(np.hstack([l, d]), {"left": l, "depth": d} if parts_on else None)
            dt = time.time() - t0
            if dt < min_dt:
                time.sleep(min_dt - dt)
    finally:
        cam.close()


def wrist_grabber(feed: Feed, max_depth_m: float, fps_cap: float, full: bool, parts_on: bool) -> None:
    try:
        import pyrealsense2 as rs
    except Exception as exc:  # pragma: no cover - hardware
        feed.fail(f"pyrealsense2 import failed: {exc}")
        return
    ctx = rs.context()
    if len(ctx.query_devices()) == 0:
        feed.fail("no RealSense device found (unplugged, or another process holds it)")
        return
    pipe = rs.pipeline(ctx)
    # colour + depth together; the first mode the link allows wins (on a USB 2 port the D405 offers 848x480 only
    # at 5-10 fps and 640x480 at up to 30 - 2026-11-30 the wrist camera sat on the USB 2 hub, "USB 2.1")
    modes = [(848, 480, 30), (640, 480, 30), (640, 480, 15), (480, 270, 30), (640, 480, 5)]
    if full:
        modes = [(1280, 720, 30), (1280, 720, 15), (1280, 720, 5)] + modes
    profile, last = None, None
    for w, h, fps in modes:
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        try:
            profile = pipe.start(cfg)
            mode = f"{w}x{h} @ {fps} fps"
            break
        except Exception as exc:
            last = exc
    if profile is None:
        feed.fail(f"start failed: {last}")
        return
    dev = profile.get_device()
    scale = dev.first_depth_sensor().get_depth_scale()          # m per unit (D405: 0.0001)
    usb = dev.get_info(rs.camera_info.usb_type_descriptor)
    feed.info = f"{mode}, USB {usb}"
    print(f"[wrist] open: {dev.get_info(rs.camera_info.name)} S/N {dev.get_info(rs.camera_info.serial_number)} on USB {usb}, "
          f"{mode}, depth scale {scale} m/unit, colour map 0-{max_depth_m:.2f} m"
          + ("  (USB 2 link: move it to a USB 3 port for full rates)" if usb.startswith("2") else ""))
    alpha = 255.0 / (max_depth_m / scale)
    align = rs.align(rs.stream.color)
    min_dt = 1.0 / fps_cap
    try:
        while True:
            t0 = time.time()
            frames = pipe.wait_for_frames(timeout_ms=2000)
            frames = align.process(frames)
            c, d = frames.get_color_frame(), frames.get_depth_frame()
            if c and d:
                color = np.asanyarray(c.get_data())
                z = np.asanyarray(d.get_data())
                dm = cv2.applyColorMap(cv2.convertScaleAbs(z, alpha=alpha), cv2.COLORMAP_JET)
                dm[z == 0] = 0                                   # no return = black
                feed.push(np.hstack([color, dm]), {"color": color, "depth": dm} if parts_on else None)
            dt = time.time() - t0
            if dt < min_dt:
                time.sleep(min_dt - dt)
    except Exception as exc:
        feed.fail(f"stream stopped: {exc}")
    finally:
        pipe.stop()


def make_handler(feeds: Dict[str, Feed], t_start: float):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _mjpeg(self, get_jpg) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            last = None
            try:
                while True:
                    j = get_jpg()
                    if j is not None and j is not last:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n")
                        last = j
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _still(self, j: Optional[bytes]) -> None:
            if j is None:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"no frame yet (or --full not given: native-size images need it)\n")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(j)))
            self.end_headers()
            self.wfile.write(j)

        def do_GET(self):
            path = self.path.split("?")[0].strip("/")
            if path == "":
                body = PAGE % {k: (f.info if f.error is None else "(unavailable)") for k, f in feeds.items()}
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body.encode())
                return
            if path == "status":
                lines = [f"up {time.time() - t_start:.0f} s"]
                for k, f in feeds.items():
                    age = (time.time() - f.t_last) if f.t_last else float("nan")
                    nat = ", ".join(f"{p} {w}x{h}" for p, (w, h) in f.native.items()) or "no native-size images (--full)"
                    lines.append(f"{k}: {f.info or '-'}; frames={f.frames} last_frame_age={age:.1f}s; {nat}"
                                 + (f" ERROR: {f.error}" if f.error else ""))
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(("\n".join(lines) + "\n").encode())
                return
            seg = path.split("/")
            feed = feeds.get(seg[0])
            if feed is None:
                self.send_response(404)
                self.end_headers()
                return
            if len(seg) == 1:
                self._mjpeg(lambda: feed.jpg)
                return
            part, still = seg[1], False
            if part.endswith(".jpg"):
                part, still = part[:-4], True
            if still:
                self._still(feed.parts.get(part))
            else:
                self._mjpeg(lambda: feed.parts.get(part))

    return H


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--full", action="store_true",
                    help="full resolution: ZED at --zed-mode 2k unless given, D405 at 1280x720 if the link allows, and the "
                         "per-image streams / stills at native size (more CPU and bandwidth)")
    ap.add_argument("--zed-mode", choices=sorted(ZED_MODES), default=None, help="ZED video mode (default 720p, or 2k with --full)")
    ap.add_argument("--no-zed", action="store_true", help="do not open the ZED (leave it for another process)")
    ap.add_argument("--zed-serial", type=int, default=0,
                    help="open this ZED by serial instead of the first one the SDK lists (ZED 2i shoulder 38898172, ZED Mini wrist 15750990)")
    ap.add_argument("--no-wrist", action="store_true", help="do not open the RealSense")
    ap.add_argument("--zed-depth", default="performance",
                    help="ZED depth mode: none, performance, quality, neural_light, neural (the neural modes optimise their "
                         "model on first use, which can take minutes and needs write access to the SDK's resources)")
    ap.add_argument("--wrist-max-m", type=float, default=1.0, help="far end of the wrist depth colour map [m] (D405 ideal range 7-50 cm; 1 m shows the table from home)")
    ap.add_argument("--fps", type=float, default=15.0, help="encode at most this many frames/s per camera")
    args = ap.parse_args()
    zed_mode = args.zed_mode or ("2k" if args.full else "720p")

    feeds = {"zed": Feed("zed"), "wrist": Feed("wrist")}
    if args.no_zed:
        feeds["zed"].fail("disabled with --no-zed")
    else:
        threading.Thread(target=zed_grabber, args=(feeds["zed"], args.zed_depth, args.fps, zed_mode, args.full, args.zed_serial), daemon=True).start()
    if args.no_wrist:
        feeds["wrist"].fail("disabled with --no-wrist")
    else:
        threading.Thread(target=wrist_grabber, args=(feeds["wrist"], args.wrist_max_m, args.fps, args.full, args.full), daemon=True).start()

    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(feeds, time.time()))
    srv.daemon_threads = True
    print(f"serving on http://0.0.0.0:{args.port}/  (both cameras; /zed, /wrist, /status"
          + ("; native-size: /zed/left[.jpg] /zed/depth[.jpg] /wrist/color[.jpg] /wrist/depth[.jpg]" if args.full else "")
          + ") - Ctrl-C to stop and release them")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
