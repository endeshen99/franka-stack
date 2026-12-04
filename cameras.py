"""Camera adapter: ZED 2i (as a plain UVC device via OpenCV) and optional RealSense.

* The ZED 2i enumerates as a USB Video Class camera that streams a side-by-side stereo
  frame (left | right).  No ZED SDK is needed: we open it with ``cv2.VideoCapture``,
  request a stereo resolution, and crop the left half.
* A RealSense is opened through ``pyrealsense2`` when the module imports and a device
  is present.  Only the colour stream is used here.

``Cameras.get_frames()`` returns ``{name: {"rgb": HxWx3 uint8 RGB, "timestamp": float}}``.
``--dry-run`` produces synthetic frames so the rest of the stack can be tested headless.
"""
from __future__ import annotations

import glob
import os
import re
import time
from typing import Dict, Optional

import numpy as np

# ZED 2i UVC side-by-side modes: (width_total, height, fps)
ZED_MODES = {
    "2k": (4416, 1242, 15),
    "1080p": (3840, 1080, 30),
    "720p": (2560, 720, 60),
    "vga": (1344, 376, 100),
}


def list_video_devices() -> list[dict]:
    """Enumerate /dev/video* with the kernel-reported device name (no camera is opened)."""
    devs = []
    for path in sorted(glob.glob("/dev/video*"), key=lambda p: int(p.replace("/dev/video", "") or 0)):
        idx = path.replace("/dev/video", "")
        name_file = f"/sys/class/video4linux/video{idx}/name"
        name = ""
        if os.path.exists(name_file):
            with open(name_file) as f:
                name = f.read().strip()
        devs.append({"path": path, "index": int(idx), "name": name})
    return devs


def find_device(name_substr: str) -> Optional[int]:
    """Return the lowest /dev/video index whose sysfs name contains ``name_substr``."""
    for d in list_video_devices():
        if name_substr.lower() in d["name"].lower():
            return d["index"]
    return None


class ZedSDK:
    """ZED 2i through the ZED SDK (pyzed): the RECTIFIED left image and depth in metres, in a grab thread.

    This is the image the hand-eye calibration was done on (calibrate.py uses the SDK), so pixels map to the
    calibrated camera model directly; the raw UVC image (ZedUVC) differs from it by lens distortion and a shifted
    principal point (about 7 x 12 px at HD720, 2-3 cm on the table from the shoulder's viewpoint, measured
    2026-12-01). ``read()`` returns the latest (rgb, time); ``last_depth`` is HxW float32 metres (0 = invalid) on
    the same pixel grid and ``intrinsics`` the SDK's left-camera fx, fy, ppx, ppy for this resolution."""

    rectified = True
    DEPTH_MODES = ("NEURAL_LIGHT", "NEURAL", "ULTRA", "PERFORMANCE")

    def __init__(self, mode: str = "720p", depth_mode: Optional[str] = None, fps: Optional[int] = None,
                 serial: Optional[int] = None) -> None:
        import threading

        import pyzed.sl as sl

        res_name = {"720p": "HD720", "1080p": "HD1080", "2k": "HD2K", "vga": "VGA"}[mode]
        self.sl = sl
        self.cam = sl.Camera()
        init = sl.InitParameters()
        if serial is not None:                      # two ZEDs on the box (2i exterior, Mini wrist): pick by serial
            init.set_from_serial_number(int(serial))
        init.camera_resolution = getattr(sl.RESOLUTION, res_name)
        init.camera_fps = int(fps or (15 if res_name == "HD2K" else 30))
        for name in ((depth_mode,) if depth_mode else ()) + self.DEPTH_MODES:
            if name and hasattr(sl.DEPTH_MODE, name):
                init.depth_mode = getattr(sl.DEPTH_MODE, name)
                self.depth_mode = name
                break
        init.coordinate_units = sl.UNIT.METER
        err = self.cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED SDK open failed: {err} (another process holding it? pgrep -af 'zed|cam_stream')")
        info = self.cam.get_camera_information()
        res = info.camera_configuration.resolution
        self.width, self.height = int(res.width), int(res.height)
        self.serial = int(info.serial_number)
        self.model = str(info.camera_model).split(".")[-1]        # "ZED2i", "ZED_M", ...
        left = info.camera_configuration.calibration_parameters.left_cam
        self.intrinsics = {"fx": float(left.fx), "fy": float(left.fy), "ppx": float(left.cx), "ppy": float(left.cy),
                           "width": self.width, "height": self.height}
        self.last_depth: Optional[np.ndarray] = None
        self._latest: Optional[tuple[np.ndarray, np.ndarray, float]] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="zed-grab", daemon=True)
        self._thread.start()
        # wait for the first frame so callers see images right away
        t0 = time.time()
        while self._latest is None and time.time() - t0 < 5.0:
            time.sleep(0.02)

    def _loop(self) -> None:
        sl = self.sl
        left, depth = sl.Mat(), sl.Mat()
        rt = sl.RuntimeParameters()
        while not self._stop.is_set():
            if self.cam.grab(rt) != sl.ERROR_CODE.SUCCESS:
                time.sleep(0.005)
                continue
            ts = time.time()
            self.cam.retrieve_image(left, sl.VIEW.LEFT)
            self.cam.retrieve_measure(depth, sl.MEASURE.DEPTH)
            bgra = left.get_data()
            rgb = np.ascontiguousarray(bgra[:, :, 2::-1])            # BGRA -> RGB
            d = np.array(depth.get_data(), dtype=np.float32, copy=True)
            d[~np.isfinite(d) | (d <= 0)] = 0.0
            with self._lock:
                self._latest = (rgb, d, ts)

    def read(self) -> Optional[tuple[np.ndarray, float]]:
        with self._lock:
            latest = self._latest
        if latest is None:
            return None
        rgb, d, ts = latest
        self.last_depth = d
        return rgb, ts

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.cam.close()


class ZedUVC:
    """ZED 2i left image through OpenCV/V4L2: the RAW left image (lens distortion, uncorrected principal point).
    Fallback when the SDK cannot open the camera; the pointing tool then uses the raw camera model from the
    ZED's factory calibration file (real2sim/extrinsics.py zed_raw_left_model)."""

    rectified = False

    def __init__(self, index: Optional[int] = None, mode: str = "720p") -> None:
        import cv2  # local import so --list / --dry-run work without OpenCV loaded

        self.cv2 = cv2
        if index is None:
            index = find_device("ZED")
            if index is None:
                raise RuntimeError("no /dev/video* device named like 'ZED' (run cameras.py --list)")
        w, h, fps = ZED_MODES[mode]
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open /dev/video{index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.index = index

    def read(self) -> Optional[tuple[np.ndarray, float]]:
        ok, frame = self.cap.read()
        ts = time.time()
        if not ok or frame is None:
            return None
        left = frame[:, : frame.shape[1] // 2]
        return self.cv2.cvtColor(left, self.cv2.COLOR_BGR2RGB), ts

    def close(self) -> None:
        self.cap.release()


class RealSenseColor:
    """RealSense colour stream via pyrealsense2 (returns None at construction if absent).

    With ``depth=True`` (default) the depth stream runs at the same resolution, aligned to the colour image;
    ``read()`` then also refreshes ``last_depth`` (HxW float32 metres, 0 = invalid, same pixel grid as the colour
    frame) and ``intrinsics`` (fx, fy, ppx, ppy, width, height of the colour stream) for the pointing tool
    (scripts/robot_server.py ``locate``). If depth cannot be enabled the camera falls back to colour only."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30, depth: bool = True) -> None:
        import pyrealsense2 as rs

        self.rs = rs
        ctx = rs.context()
        if len(ctx.query_devices()) == 0:
            raise RuntimeError("no RealSense device found")
        self.pipeline = rs.pipeline(ctx)
        self.last_depth: Optional[np.ndarray] = None
        self.intrinsics: Optional[Dict[str, float]] = None
        self.depth_scale: Optional[float] = None
        self.align = None
        self.has_depth = False
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        if depth:
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        try:
            self.profile = self.pipeline.start(cfg)
            self.has_depth = bool(depth)
        except Exception:
            if not depth:
                raise
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
            self.profile = self.pipeline.start(cfg)
            print("[Cameras] RealSense depth stream could not start; colour only (no wrist depth for locate)")
        if self.has_depth:
            self.align = rs.align(rs.stream.color)
            self.depth_scale = float(self.profile.get_device().first_depth_sensor().get_depth_scale())
        try:
            i = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.intrinsics = {"fx": float(i.fx), "fy": float(i.fy), "ppx": float(i.ppx), "ppy": float(i.ppy),
                               "width": int(i.width), "height": int(i.height)}
        except Exception:
            self.intrinsics = None

    def read(self) -> Optional[tuple[np.ndarray, float]]:
        frames = self.pipeline.poll_for_frames()
        if not frames:
            return None
        if self.align is not None:
            try:
                frames = self.align.process(frames)
            except Exception:
                pass
        color = frames.get_color_frame()
        if not color:
            return None
        if self.has_depth:
            depth = frames.get_depth_frame()
            if depth:
                self.last_depth = np.asanyarray(depth.get_data()).astype(np.float32) * float(self.depth_scale)
        # RealSense gives ms since epoch (or device time, depending on global time setting)
        ts = color.get_timestamp() / 1000.0
        return np.asanyarray(color.get_data()), ts

    def close(self) -> None:
        self.pipeline.stop()


class FakeCamera:
    """Synthetic moving-gradient frames for --dry-run."""

    def __init__(self, width: int = 1280, height: int = 720, label: str = "fake") -> None:
        self.w, self.h, self.label = width, height, label
        self.n = 0

    def read(self) -> tuple[np.ndarray, float]:
        self.n += 1
        x = np.linspace(0, 255, self.w, dtype=np.float32)
        y = np.linspace(0, 255, self.h, dtype=np.float32)
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        img[..., 0] = x[None, :]
        img[..., 1] = y[:, None]
        img[..., 2] = (self.n * 7) % 256
        return img, time.time()

    def close(self) -> None:
        pass


def zed_devices() -> list:
    """[(serial, model)] of the ZED cameras the SDK sees (model like "ZED2i", "ZED_M"); [] without the SDK."""
    try:
        import pyzed.sl as sl
    except ImportError:
        return []
    out = []
    for d in sl.Camera.get_device_list():
        out.append((int(d.serial_number), str(d.camera_model).split(".")[-1]))
    return out


def pick_zed_serials(devices, exterior_serial: Optional[int] = None, wrist_serial: Optional[int] = None):
    """Which ZED is the exterior (2i, or the first non-Mini) and which the wrist (Mini), by model unless given.

    Returns (exterior_serial, wrist_serial), either possibly None."""
    # the SDK spells the Mini "ZED-M" (str(MODEL.ZED_M) gives "ZED_M"); compare without punctuation
    minis = [s for s, m in devices if re.sub(r"[^A-Z0-9]", "", m.upper()) in ("ZEDM", "ZEDMINI")]
    others = [s for s, m in devices if s not in minis]
    ext = exterior_serial if exterior_serial is not None else (others[0] if others else None)
    wrist = wrist_serial if wrist_serial is not None else (minis[0] if minis else None)
    if ext is not None and wrist is not None and ext == wrist:
        wrist = None
    return ext, wrist


class Cameras:
    """Open whatever is available and hand back RGB frames keyed by camera name.

    Devices: ``zed_left`` (ZED 2i, exterior), ``realsense`` (D405, the LLM-era wrist camera) and, with
    ``wrist="zedmini"``, ``zed_mini`` (ZED Mini through the SDK, the DROID wrist camera: rectified left + depth).
    The two ZEDs are told apart by model through the SDK's device list (or ``zed_serial`` / ``wrist_serial``)."""

    def __init__(self, dry_run: bool = False, zed_index: Optional[int] = None, zed_mode: str = "720p",
                 use_realsense: bool = True, zed_uvc: bool = False, wrist: str = "realsense",
                 zed_serial: Optional[int] = None, wrist_serial: Optional[int] = None,
                 wrist_zed_mode: str = "720p") -> None:
        self.cams: Dict[str, object] = {}
        if wrist not in ("realsense", "zedmini", "both"):
            raise ValueError(f"wrist must be realsense, zedmini or both, got {wrist!r}")
        if dry_run:
            w, h, _ = ZED_MODES[zed_mode]
            self.cams["zed_left"] = FakeCamera(w // 2, h, "zed_left")
            if wrist in ("realsense", "both"):
                self.cams["realsense"] = FakeCamera(640, 480, "realsense")
            if wrist in ("zedmini", "both"):
                self.cams["zed_mini"] = FakeCamera(1280, 720, "zed_mini")
            print(f"[Cameras] dry-run: synthetic {', '.join(self.cams)}")
            return
        ext_serial, mini_serial = zed_serial, wrist_serial
        if not zed_uvc:
            devs = zed_devices()
            if devs:
                print("[Cameras] ZED devices: " + ", ".join(f"{m} S/N {s}" for s, m in devs))
            ext_serial, mini_serial = pick_zed_serials(devs, zed_serial, wrist_serial)
            try:
                if ext_serial is None and devs:
                    # only a Mini is listed: opening "the first camera" would take the wrist camera as the shoulder
                    raise RuntimeError("no exterior ZED in the SDK device list (ZED 2i unplugged, stuck, or held by "
                                       "another process; replug it) - not using the Mini as the shoulder camera")
                self.cams["zed_left"] = ZedSDK(zed_mode, serial=ext_serial)
                z = self.cams["zed_left"]
                print(f"[Cameras] {z.model} S/N {z.serial} through the SDK (exterior): rectified left {z.width}x{z.height} + depth "
                      f"({z.depth_mode}); fx {z.intrinsics['fx']:.1f} ppx {z.intrinsics['ppx']:.1f} ppy {z.intrinsics['ppy']:.1f}")
            except Exception as exc:
                print(f"[Cameras] ZED SDK not usable ({type(exc).__name__}: {str(exc)[:120]}); trying UVC")
        if wrist in ("zedmini", "both"):
            try:
                if mini_serial is None:
                    raise RuntimeError("no ZED Mini in the SDK device list (unplugged, or held by another process)")
                self.cams["zed_mini"] = ZedSDK(wrist_zed_mode, serial=mini_serial)
                z = self.cams["zed_mini"]
                print(f"[Cameras] {z.model} S/N {z.serial} through the SDK (wrist): rectified left {z.width}x{z.height} + depth "
                      f"({z.depth_mode}); fx {z.intrinsics['fx']:.1f} ppx {z.intrinsics['ppx']:.1f} ppy {z.intrinsics['ppy']:.1f}")
            except Exception as exc:
                print(f"[Cameras] ZED Mini not opened: {type(exc).__name__}: {str(exc)[:160]}")
        use_realsense = use_realsense and wrist in ("realsense", "both")
        if "zed_left" not in self.cams:
            try:
                self.cams["zed_left"] = ZedUVC(zed_index, zed_mode)
                z = self.cams["zed_left"]
                print(f"[Cameras] ZED on /dev/video{z.index}: {z.width}x{z.height} side-by-side, cropping left half "
                      f"(RAW image, no depth; locate uses the factory raw model)")
            except Exception as exc:
                print(f"[Cameras] ZED not opened: {exc}")
        if use_realsense:
            try:
                self.cams["realsense"] = RealSenseColor()
                print("[Cameras] RealSense colour stream started")
            except ImportError:
                print("[Cameras] pyrealsense2 not installed; skipping RealSense")
            except Exception as exc:
                print(f"[Cameras] RealSense not opened: {exc}")
        if not self.cams:
            print("[Cameras] WARNING: no cameras opened")

    @property
    def names(self) -> list[str]:
        return list(self.cams)

    def get_frames(self) -> Dict[str, Dict[str, object]]:
        out = {}
        for name, cam in self.cams.items():
            r = cam.read()
            if r is None:
                continue
            rgb, ts = r
            out[name] = {"rgb": rgb, "timestamp": ts}
        return out

    def close(self) -> None:
        for cam in self.cams.values():
            try:
                cam.close()
            except Exception:
                pass
        self.cams.clear()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Camera adapter")
    ap.add_argument("--list", action="store_true", help="print /dev/video* devices and exit")
    ap.add_argument("--dry-run", action="store_true", help="synthetic frames, open no hardware")
    ap.add_argument("--zed-index", type=int, default=None, help="/dev/video index of the ZED (auto by name)")
    ap.add_argument("--zed-mode", default="720p", choices=sorted(ZED_MODES))
    ap.add_argument("--no-realsense", action="store_true")
    ap.add_argument("--frames", type=int, default=10, help="number of frames to grab")
    ap.add_argument("--save", default=None, help="directory to write the last frame of each camera as PNG")
    args = ap.parse_args()

    if args.list:
        devs = list_video_devices()
        if not devs:
            print("no /dev/video* devices present")
        for d in devs:
            print(f"{d['path']:<14} {d['name']}")
        try:
            import pyrealsense2 as rs

            n = len(rs.context().query_devices())
            print(f"pyrealsense2 {rs.__version__}: {n} RealSense device(s)")
        except ImportError:
            print("pyrealsense2: not installed")
        raise SystemExit(0)

    cams = Cameras(dry_run=args.dry_run, zed_index=args.zed_index, zed_mode=args.zed_mode,
                   use_realsense=not args.no_realsense)
    t0 = time.time()
    last = {}
    for i in range(args.frames):
        frames = cams.get_frames()
        last.update(frames)
        for name, f in frames.items():
            rgb = f["rgb"]
            print(f"frame {i:3d} {name:<10} shape={rgb.shape} dtype={rgb.dtype} ts={f['timestamp']:.3f}")
    dt = time.time() - t0
    print(f"{args.frames} iterations in {dt:.2f}s ({args.frames / max(dt, 1e-9):.1f} Hz)")
    if args.save:
        import cv2

        os.makedirs(args.save, exist_ok=True)
        for name, f in last.items():
            p = os.path.join(args.save, f"{name}.png")
            cv2.imwrite(p, cv2.cvtColor(f["rgb"], cv2.COLOR_RGB2BGR))
            print("wrote", p)
    cams.close()
