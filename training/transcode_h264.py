#!/usr/bin/env python3
"""Re-encode a LeRobot dataset's videos (mp4v from nt-box's OpenCV) to H.264 in place and fix ``meta/info.json``.

    python training/transcode_h264.py /path/to/cube_v1 [--crf 18] [--jobs 8]

nt-box has no ffmpeg, so the converter writes MPEG-4 part 2 (``mp4v``). openpi's pinned lerobot decodes that through
pyav, GR00T N1.7's torchcodec backend documents only H.264 / HEVC / AV1 - so transcode once on the training box
(ffmpeg must be on the PATH there; ``sudo apt install ffmpeg`` on a Lambda instance). Frame count and fps are kept
(``-vsync passthrough``, ``-g`` = fps so random access stays cheap); each file is checked to still hold the same number
of frames before the original is replaced. Idempotent: files whose codec already reads h264 in info.json are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor


def nframes(path: str) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    return int(out.stdout.strip())


def transcode(path: str, crf: int, fps: float) -> str:
    n0 = nframes(path)
    fd, tmp = tempfile.mkstemp(suffix=".mp4", dir=os.path.dirname(path))
    os.close(fd)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                    "-pix_fmt", "yuv420p", "-g", str(int(round(fps))), "-vsync", "passthrough", "-an", tmp], check=True)
    n1 = nframes(tmp)
    if n1 != n0:
        os.unlink(tmp)
        raise RuntimeError(f"{path}: {n0} frames before, {n1} after")
    os.replace(tmp, path)
    return f"{os.path.relpath(path)}: {n0} frames"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    info_path = os.path.join(a.root, "meta", "info.json")
    with open(info_path) as f:
        info = json.load(f)
    fps = float(info["fps"])
    video_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    todo = [k for k in video_keys if info["features"][k]["info"].get("video.codec") != "h264"]
    if not todo:
        print("all video features already h264; nothing to do")
        return 0
    files = []
    for k in todo:
        d = os.path.join(a.root, "videos")
        for chunk in sorted(os.listdir(d)):
            kd = os.path.join(d, chunk, k)
            if os.path.isdir(kd):
                files += [os.path.join(kd, fn) for fn in sorted(os.listdir(kd)) if fn.endswith(".mp4")]
    print(f"{len(files)} videos in {todo} -> libx264 crf {a.crf}, {a.jobs} jobs")
    with ThreadPoolExecutor(a.jobs) as ex:
        for line in ex.map(lambda p: transcode(p, a.crf, fps), files):
            print(line)
    for k in todo:
        info["features"][k]["info"]["video.codec"] = "h264"
        info["features"][k]["info"]["video.pix_fmt"] = "yuv420p"
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"updated {info_path}: video.codec = h264 for {todo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
