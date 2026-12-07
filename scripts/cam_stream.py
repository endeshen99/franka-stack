#!/usr/bin/env python3
"""Browser preview of both cameras: ZED 2i (left | depth) and the wrist RealSense D405 (colour | depth).

    .venv/bin/python scripts/cam_stream.py              # then open http://<nt-box>:8080
    .venv/bin/python scripts/cam_stream.py --full       # ZED at HD2K, D405 at 1280x720, native-size streams and stills
    .venv/bin/python scripts/cam_stream.py --no-zed     # wrist only (leaves the ZED free)
    .venv/bin/python scripts/cam_stream.py --no-wrist   # ZED only
    .venv/bin/python scripts/cam_stream.py --no-wrist --zed-serial 15750990   # the ZED Mini on the wrist (left | depth)
    .venv/bin/python scripts/cam_stream.py --no-wrist --zed-depth none --overlay data/episodes/ep_20261203_141336_623c
                                                        # re-seat the shoulder camera: http://<nt-box>:8080/align

``--overlay`` takes an episode directory (its first shoulder frame; ``--overlay-frame N`` for another, ``--overlay-camera
wrist`` for the wrist video), a video file or an image, and adds ``/align``: the live image with the reference's edges
in green and the live image's edges in magenta (white where they coincide), a red/cyan anaglyph of the two (grey when
aligned), and the absolute difference (black = identical). The estimated shift between the two in pixels is written on both; nudge the mount
until it reads under 2 px and the edges are single. Then re-run the shoulder calibration.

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
import socket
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
<div class="row"><small><a href="/status">/status</a>%(align)s &middot; Ctrl-C the script to release the cameras</small></div>
</body></html>"""
ALIGN_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>align camera</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif}h3{margin:8px 12px 4px}
img{width:100%%;display:block}.row{padding:0 12px 8px}small{color:#999}a{color:#8ab}</style></head><body>
<div class="row"><h3>%(cam)s: edges <small>reference %(ref)s &middot; <span style="color:#0f0">green</span> = reference edges,
<span style="color:#f0f">magenta</span> = live edges, <b>white</b> = both: nudge until the green and magenta merge into white.
The number is the estimated shift of the live image against the reference (x right, y down, in pixels at the reference's %(w)dx%(h)d;
the views are computed at that size)</small></h3><img src="/%(feed)s/align"></div>
<div class="row"><h3>anaglyph <small><span style="color:#f55">red</span> = live, <span style="color:#5ff">cyan</span> = reference;
aligned = plain grey, misaligned = coloured fringes</small></h3><img src="/%(feed)s/anaglyph"></div>
<div class="row"><h3>absolute difference <small>black = identical; static scene only (the robot and your hands show up too)</small></h3>
<img src="/%(feed)s/diff"></div>
<div class="row"><small><a href="/">cameras</a> &middot; stills: <a href="/%(feed)s/align.jpg">edges</a>
<a href="/%(feed)s/anaglyph.jpg">anaglyph</a> <a href="/%(feed)s/diff.jpg">diff</a></small></div>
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
        self.overlay: Optional[np.ndarray] = None        # reference image (BGR) for /align, see set_overlay
        self.overlay_alpha = 0.4
        self.overlay_name = ""
        self._ov_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.shift: Optional[Tuple[float, float, float]] = None   # (dx, dy, response) of the last /align frame
        self.placeholder("starting...")

    def set_overlay(self, ref: np.ndarray, name: str, alpha: float) -> None:
        self.overlay, self.overlay_name, self.overlay_alpha = ref, name, alpha

    def _ov_for(self, w: int, h: int):
        """Reference resized to the live size, its edge mask (green), and the grayscale used for the shift estimate."""
        key = (w, h)
        if key not in self._ov_cache:
            ref = cv2.resize(self.overlay, (w, h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 150)
            edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
            self._ov_cache[key] = (ref, edges > 0, cv2.resize(gray, (640, int(640 * h / w))))
        return self._ov_cache[key]

    def align_views(self, live: np.ndarray) -> Dict[str, np.ndarray]:
        """/align (edges + blend + shift text) and /diff for one live frame against the reference."""
        rh, rw = self.overlay.shape[:2]
        if live.shape[1] > rw:                           # work at the reference's size (the recorded 640x360): a quarter of
            live = cv2.resize(live, (rw, rh), interpolation=cv2.INTER_AREA)   # the CPU and bandwidth, no detail the policy sees
        h, w = live.shape[:2]
        ref, edge_mask, ref_small = self._ov_for(w, h)
        live_gray = cv2.cvtColor(live, cv2.COLOR_BGR2GRAY)
        live_edges = cv2.dilate(cv2.Canny(cv2.GaussianBlur(live_gray, (5, 5), 0), 60, 150), np.ones((2, 2), np.uint8)) > 0
        # edge view: the live image dimmed, reference edges GREEN, live edges MAGENTA, WHITE where they coincide
        blend = (live * self.overlay_alpha).astype(np.uint8)
        blend[edge_mask] = (0, 255, 0)
        blend[live_edges] = (255, 0, 255)
        blend[edge_mask & live_edges] = (255, 255, 255)
        # anaglyph: live in red, reference in cyan; aligned = grey, misaligned = red / cyan fringes
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        anaglyph = cv2.merge([ref_gray, ref_gray, live_gray])
        diff = cv2.absdiff(live, ref)
        live_small = cv2.resize(cv2.cvtColor(live, cv2.COLOR_BGR2GRAY), (ref_small.shape[1], ref_small.shape[0]))
        try:                                             # translation of live vs reference, sub-pixel, on a 640-wide copy
            (dx, dy), resp = cv2.phaseCorrelate(np.float32(ref_small), np.float32(live_small), cv2.createHanningWindow(ref_small.shape[::-1], cv2.CV_32F))
            k = w / ref_small.shape[1]
            self.shift = (dx * k, dy * k, resp)
            sx, sy = dx * k, dy * k                      # the scene moves opposite to the camera: picture right = camera aimed left
            text = (f"live is {abs(sx):.1f} px {'right' if sx > 0 else 'left'}, {abs(sy):.1f} px {'down' if sy > 0 else 'up'}"
                    f" of the reference -> turn camera {'right' if sx > 0 else 'left'}, tilt {'down' if sy > 0 else 'up'}"
                    f"  (confidence {resp:.2f})")
        except cv2.error:
            text = "shift: n/a"
        for img in (blend, anaglyph, diff):
            cv2.putText(img, text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 80), 1, cv2.LINE_AA)
        return {"align": blend, "anaglyph": anaglyph, "diff": diff}

    def placeholder(self, text: str) -> None:
        img = np.full((self.size[1], self.size[0], 3), 40, np.uint8)
        for i, line in enumerate(text.split("\n")):
            cv2.putText(img, line, (20, 60 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
        self.jpg = self._enc(img)

    @staticmethod
    def _enc(bgr: np.ndarray, q: int = JPEG_Q) -> Optional[bytes]:
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
        return jpg.tobytes() if ok else None

    def push(self, pair: np.ndarray, parts: Optional[Dict[str, np.ndarray]] = None) -> None:
        if pair.shape[1] != self.size[0] or pair.shape[0] != self.size[1]:
            pair = cv2.resize(pair, self.size, interpolation=cv2.INTER_AREA)
        j = self._enc(pair)
        if j is not None:
            self.jpg = j
        if parts and self.overlay is not None:
            live = parts.get("left", parts.get("color"))
            if live is not None:
                parts = {**parts, **self.align_views(live)}
        if parts:
            for k, img in parts.items():
                pj = self._enc(img, 65 if k in ("align", "anaglyph", "diff") else JPEG_Q)   # the alignment views: smaller, fast over Wi-Fi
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
                feed.push(np.hstack([left, right]), {"left": left} if parts_on or feed.overlay is not None else None)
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
    no_depth = depth_mode.lower() == "none"
    min_dt = 1.0 / fps_cap
    try:
        while True:
            t0 = time.time()
            if cam.grab(rt) == sl.ERROR_CODE.SUCCESS:
                cam.retrieve_image(left, sl.VIEW.LEFT)
                l = cv2.cvtColor(left.get_data(), cv2.COLOR_BGRA2BGR)
                if no_depth:                            # depth off (--zed-depth none): the right half is a placeholder
                    d = np.full_like(l, 40)
                    cv2.putText(d, "depth off (--zed-depth none)", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2, cv2.LINE_AA)
                else:
                    cam.retrieve_image(depth, sl.VIEW.DEPTH)
                    d = cv2.cvtColor(depth.get_data(), cv2.COLOR_BGRA2BGR)
                feed.push(np.hstack([l, d]), {"left": l, "depth": d} if parts_on or feed.overlay is not None else None)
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
                feed.push(np.hstack([color, dm]), {"color": color, "depth": dm} if parts_on or feed.overlay is not None else None)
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
            # A small send buffer makes a slow link (Wi-Fi with power save) drop frames instead of queueing them: the
            # write blocks until the client has taken the last frame, then the loop sends the newest one. Seen 2026-12-06:
            # 200-600 KB queued per stream to a laptop on Wi-Fi, several seconds behind the camera.
            try:
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32768)
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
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
                ov = [k for k, f in feeds.items() if f.overlay is not None]
                body = PAGE % {**{k: (f.info if f.error is None else "(unavailable)") for k, f in feeds.items()},
                               "align": (' &middot; <a href="/align">align the camera against the reference</a>' if ov else "")}
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body.encode())
                return
            if path == "align":
                ov = [k for k, f in feeds.items() if f.overlay is not None]
                if not ov:
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b"no reference image: start with --overlay <episode dir | video | image>\n")
                    return
                f = feeds[ov[0]]
                h, w = f.overlay.shape[:2]
                body = ALIGN_PAGE % {"cam": f.name, "ref": f.overlay_name, "alpha": f.overlay_alpha, "feed": ov[0], "w": w, "h": h}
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
                                 + (f" ERROR: {f.error}" if f.error else "")
                                 + (f"; shift vs {f.overlay_name}: x {f.shift[0]:+.1f} y {f.shift[1]:+.1f} px (confidence {f.shift[2]:.2f})" if f.shift else ""))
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


def load_reference(path: str, frame: int, camera: str) -> Tuple[np.ndarray, str]:
    """Reference image for --overlay: an episode directory (its shoulder.avi / wrist.avi at `frame`), a video or an image."""
    src = path
    if os.path.isdir(path):
        src = os.path.join(path, "shoulder.avi" if camera == "zed" else "wrist.avi")
    if src.lower().endswith((".avi", ".mp4", ".mkv", ".mov")):
        cap = cv2.VideoCapture(src)
        if frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"--overlay: could not read frame {frame} of {src}")
        name = f"{os.path.basename(os.path.dirname(src) if os.path.isdir(path) else src)} frame {frame}"
    else:
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"--overlay: could not read {src}")
        name = os.path.basename(src)
    return img, name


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
    ap.add_argument("--overlay", default=None, metavar="EPISODE_DIR|VIDEO|IMAGE",
                    help="reference image for /align (re-seating a camera): an episode directory (its recorded shoulder or "
                         "wrist video), a video file or an image")
    ap.add_argument("--overlay-frame", type=int, default=0, help="frame index of the reference video (default 0)")
    ap.add_argument("--overlay-camera", choices=("zed", "wrist"), default="zed", help="which live camera /align compares (default zed)")
    ap.add_argument("--overlay-alpha", type=float, default=0.4, help="brightness of the live image under the edge view (default 0.4)")
    args = ap.parse_args()
    zed_mode = args.zed_mode or ("2k" if args.full else "720p")

    feeds = {"zed": Feed("zed"), "wrist": Feed("wrist")}
    if args.overlay:
        ref, ref_name = load_reference(args.overlay, args.overlay_frame, args.overlay_camera)
        feeds[args.overlay_camera].set_overlay(ref, ref_name, args.overlay_alpha)
        print(f"[align] reference {ref_name} {ref.shape[1]}x{ref.shape[0]} on the {args.overlay_camera} camera: http://0.0.0.0:{args.port}/align")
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
