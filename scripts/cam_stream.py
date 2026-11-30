#!/usr/bin/env python3
"""Browser preview of both cameras: ZED 2i (left | depth) and the wrist RealSense D405 (colour | depth).

    .venv/bin/python scripts/cam_stream.py              # then open http://<nt-box>:8080
    .venv/bin/python scripts/cam_stream.py --no-zed     # wrist only (leaves the ZED free)
    .venv/bin/python scripts/cam_stream.py --no-wrist   # ZED only

Each camera runs in its own grabber thread and is served as an MJPEG stream (``/zed``, ``/wrist``); ``/`` shows
both, ``/status`` prints frame counters and open errors as text. A camera that fails to open shows a placeholder
with the error instead of killing the page. Holds both cameras while it runs (one process per camera on this
box): stop it with Ctrl-C before `cameras.py`, `calibrate.py` or anything else needs them.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # for cameras.ZedUVC (fallback)

JPEG_Q = 80
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>cameras</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif}h3{margin:8px 12px 4px}
img{width:100%%;display:block}.row{padding:0 12px 8px}small{color:#999}</style></head><body>
<div class="row"><h3>ZED 2i (shoulder) &mdash; left | depth <small>%(zed)s</small></h3><img src="/zed"></div>
<div class="row"><h3>RealSense D405 (wrist) &mdash; colour | depth <small>%(wrist)s</small></h3><img src="/wrist"></div>
<div class="row"><small><a style="color:#8ab" href="/status">/status</a> &middot; Ctrl-C the script to release the cameras</small></div>
</body></html>"""


class Feed:
    """Latest JPEG of one camera plus bookkeeping; the grabber thread fills it."""

    def __init__(self, name: str, size=(1280, 360)) -> None:
        self.name, self.size = name, size
        self.jpg: bytes | None = None
        self.frames = 0
        self.t_last = 0.0
        self.error: str | None = None
        self.placeholder("starting...")

    def placeholder(self, text: str) -> None:
        img = np.full((self.size[1], self.size[0], 3), 40, np.uint8)
        for i, line in enumerate(text.split("\n")):
            cv2.putText(img, line, (20, 60 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
        self.encode(img)

    def encode(self, bgr: np.ndarray) -> None:
        if bgr.shape[1] != self.size[0] or bgr.shape[0] != self.size[1]:
            bgr = cv2.resize(bgr, self.size)
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        if ok:
            self.jpg = jpg.tobytes()

    def push(self, bgr: np.ndarray) -> None:
        self.encode(bgr)
        self.frames += 1
        self.t_last = time.time()

    def fail(self, msg: str) -> None:
        self.error = msg
        print(f"[{self.name}] {msg}")
        self.placeholder(f"{self.name}: not available\n{msg[:70]}")


def zed_uvc_grabber(feed: Feed, fps_cap: float, why: str) -> None:
    """ZED through plain UVC/V4L2 (cameras.ZedUVC): the left image only, no depth. Used when pyzed is unusable."""
    try:
        import cameras
        cam = cameras.ZedUVC(mode="720p")
    except Exception as exc:
        feed.fail(f"UVC fallback failed too: {exc}")
        return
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
                feed.push(np.hstack([left, right]))
            dt = time.time() - t0
            if dt < min_dt:
                time.sleep(min_dt - dt)
    finally:
        cam.close()


def zed_grabber(feed: Feed, depth_mode: str, fps_cap: float) -> None:
    try:
        import pyzed.sl as sl
    except Exception as exc:  # the wheel was built against another SDK version, or pyzed is missing
        zed_uvc_grabber(feed, fps_cap, f"{type(exc).__name__}: {str(exc)[-80:]}")
        return
    cam = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD720
    init.camera_fps = 30
    init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode.upper())
    init.coordinate_units = sl.UNIT.METER
    err = cam.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        feed.fail(f"open failed: {err} (another process holding it? pgrep -af zed)")
        return
    print(f"[zed] open: S/N {cam.get_camera_information().serial_number}, depth {depth_mode}")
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
                feed.push(np.hstack([l, d]))
            dt = time.time() - t0
            if dt < min_dt:
                time.sleep(min_dt - dt)
    finally:
        cam.close()


def wrist_grabber(feed: Feed, max_depth_m: float, fps_cap: float) -> None:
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
    profile = None
    for w, h, fps in ((848, 480, 30), (640, 480, 30), (640, 480, 15), (480, 270, 30), (640, 480, 5)):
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
                feed.push(np.hstack([color, dm]))
            dt = time.time() - t0
            if dt < min_dt:
                time.sleep(min_dt - dt)
    except Exception as exc:
        feed.fail(f"stream stopped: {exc}")
    finally:
        pipe.stop()


def make_handler(feeds: dict[str, Feed], t_start: float):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _mjpeg(self, feed: Feed) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            last = None
            try:
                while True:
                    j = feed.jpg
                    if j is not None and j is not last:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n")
                        last = j
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self):
            if self.path == "/":
                body = PAGE % {k: ("" if f.error is None else "(unavailable)") for k, f in feeds.items()}
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body.encode())
            elif self.path.startswith("/status"):
                lines = [f"up {time.time() - t_start:.0f} s"]
                for k, f in feeds.items():
                    age = (time.time() - f.t_last) if f.t_last else float("nan")
                    lines.append(f"{k}: frames={f.frames} last_frame_age={age:.1f}s"
                                 + (f" ERROR: {f.error}" if f.error else ""))
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(("\n".join(lines) + "\n").encode())
            elif self.path.lstrip("/").split("?")[0] in feeds:
                self._mjpeg(feeds[self.path.lstrip("/").split("?")[0]])
            else:
                self.send_response(404)
                self.end_headers()

    return H


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-zed", action="store_true", help="do not open the ZED (leave it for another process)")
    ap.add_argument("--no-wrist", action="store_true", help="do not open the RealSense")
    ap.add_argument("--zed-depth", default="performance",
                    help="ZED depth mode: none, performance, quality, neural_light, neural (the neural modes optimise their "
                         "model on first use, which can take minutes and needs write access to the SDK's resources)")
    ap.add_argument("--wrist-max-m", type=float, default=1.0, help="far end of the wrist depth colour map [m] (D405 ideal range 7-50 cm; 1 m shows the table from home)")
    ap.add_argument("--fps", type=float, default=15.0, help="encode at most this many frames/s per camera")
    args = ap.parse_args()

    feeds = {"zed": Feed("zed"), "wrist": Feed("wrist")}
    if args.no_zed:
        feeds["zed"].fail("disabled with --no-zed")
    else:
        threading.Thread(target=zed_grabber, args=(feeds["zed"], args.zed_depth, args.fps), daemon=True).start()
    if args.no_wrist:
        feeds["wrist"].fail("disabled with --no-wrist")
    else:
        threading.Thread(target=wrist_grabber, args=(feeds["wrist"], args.wrist_max_m, args.fps), daemon=True).start()

    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(feeds, time.time()))
    srv.daemon_threads = True
    print(f"serving on http://0.0.0.0:{args.port}/  (both cameras; /zed, /wrist, /status) - Ctrl-C to stop and release them")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
