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


class ZedUVC:
    """ZED 2i left image through OpenCV/V4L2."""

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
    """RealSense colour stream via pyrealsense2 (returns None at construction if absent)."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        import pyrealsense2 as rs

        self.rs = rs
        ctx = rs.context()
        if len(ctx.query_devices()) == 0:
            raise RuntimeError("no RealSense device found")
        self.pipeline = rs.pipeline(ctx)
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self.profile = self.pipeline.start(cfg)

    def read(self) -> Optional[tuple[np.ndarray, float]]:
        frames = self.pipeline.poll_for_frames()
        if not frames:
            return None
        color = frames.get_color_frame()
        if not color:
            return None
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


class Cameras:
    """Open whatever is available and hand back RGB frames keyed by camera name."""

    def __init__(self, dry_run: bool = False, zed_index: Optional[int] = None, zed_mode: str = "720p",
                 use_realsense: bool = True) -> None:
        self.cams: Dict[str, object] = {}
        if dry_run:
            w, h, _ = ZED_MODES[zed_mode]
            self.cams["zed_left"] = FakeCamera(w // 2, h, "zed_left")
            self.cams["realsense"] = FakeCamera(640, 480, "realsense")
            print("[Cameras] dry-run: synthetic zed_left and realsense")
            return
        try:
            self.cams["zed_left"] = ZedUVC(zed_index, zed_mode)
            z = self.cams["zed_left"]
            print(f"[Cameras] ZED on /dev/video{z.index}: {z.width}x{z.height} side-by-side, cropping left half")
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
