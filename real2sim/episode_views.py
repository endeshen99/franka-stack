"""Recorded teleop episodes (LeRobot v2.1 layout) -> scan views: wrist frames with the camera pose from the arm.

The recordings hold RGB only.  What makes them usable for reconstruction is the pose per frame: the recorded
TCP pose (``observation.cartesian_position`` + ``observation.ee_quat``, the robot state's ``ee_pose``) composed with the
hand-eye transform ``T_ee_cam`` (camera -> gripper, ``real2sim/calibration.json``) gives ``T_cam_base``.  Frames are
kept only while the scene is static (gripper still open, i.e. before the first grasp), while the arm moves slowly
(timing between image and joint reading matters while it moves), and spaced by travel so views differ.

Intrinsics come from the calibration entry (or ``--K-from``, a saved RGB-D view) rescaled to the video size.  The
shoulder camera (static, ``cam->base`` entry) can be added as one more view with ``--shoulder-key``.

    .venv/bin/python real2sim/episode_views.py --dataset data/lerobot/cube_corr_r1 --episode 11 \\
        --K-from data/scans/<name>/views/ring0.npz --calib-key 15750990_left --out data/scans/ep11_mono
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIB = os.path.join(REPO, "real2sim", "calibration.json")


def eef9d_to_T(v: np.ndarray) -> np.ndarray:
    """x y z r00 r01 r02 r10 r11 r12 -> 4x4 (third row = cross product of the first two)."""
    T = np.eye(4)
    r0, r1 = np.asarray(v[3:6], float), np.asarray(v[6:9], float)
    r0 = r0 / np.linalg.norm(r0)
    r1 = r1 - r0 * (r0 @ r1)
    r1 = r1 / np.linalg.norm(r1)
    T[:3, :3] = np.stack([r0, r1, np.cross(r0, r1)], axis=0)
    T[:3, 3] = v[:3]
    return T


def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def ee_poses(rows: Dict[str, Any]) -> List[np.ndarray]:
    """T_base_ee per frame from the recorder's TCP pose (``observation.cartesian_position`` xyz + ``observation.ee_quat``
    xyzw, both written from the robot state's ``ee_pose``, the frame the hand-eye calibration is expressed in).
    ``observation.eef_9d`` is the DROID-style flange pose, about 10 cm up the hand: NOT the calibration frame."""
    if "observation.ee_quat" in rows and "observation.cartesian_position" in rows:
        out = []
        for p, q in zip(rows["observation.cartesian_position"], rows["observation.ee_quat"]):
            T = np.eye(4)
            T[:3, :3] = quat_xyzw_to_R(q)
            T[:3, 3] = np.asarray(p, float)[:3]
            out.append(T)
        return out
    return [eef9d_to_T(np.asarray(v, float)) for v in rows["observation.eef_9d"]]


def load_calib(key: str, calib_path: str = CALIB) -> Dict[str, Any]:
    """-> {"T": 4x4, "frame": "cam->gripper" | "cam->base", "K": 3x3, "size": (w, h)} from calibration.json."""
    d = json.load(open(calib_path))
    m = d.get("matrices", {})
    if key not in m:
        raise SystemExit(f"{key} not in {calib_path} (keys: {sorted(m)})")
    e = m[key]
    intr = e.get("intrinsics") or {}
    return {"T": np.asarray(e["T"], float), "frame": e.get("frame", "cam->gripper"),
            "K": np.asarray(intr["K"], float) if "K" in intr else None, "size": tuple(intr.get("size", ())) or None}


def load_T_ee_cam(key: str, calib_path: str = CALIB) -> np.ndarray:
    return load_calib(key, calib_path)["T"]


def scaled_K(K0: np.ndarray, size0, shape) -> np.ndarray:
    """Intrinsics of a frame of ``shape`` (h, w) recorded by down-scaling a ``size0`` = (w, h) camera."""
    K = np.asarray(K0, float).copy()
    h, w = shape[:2]
    K[0] *= w / size0[0]
    K[1] *= h / size0[1]
    return K


def read_frames(path: str, wanted) -> Dict[int, np.ndarray]:
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    want, out, i, last = set(wanted), {}, 0, max(wanted, default=-1)
    while i <= last:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return out


def read_episode(dataset: str, episode: int) -> Dict[str, Any]:
    import pyarrow.parquet as pq
    info = json.load(open(os.path.join(dataset, "meta", "info.json")))
    chunk = episode // int(info.get("chunks_size", 1000))
    table = pq.read_table(os.path.join(dataset, info["data_path"].format(episode_chunk=chunk, episode_index=episode)))
    rows = table.to_pydict()
    return {"info": info, "chunk": chunk, "rows": rows, "n": table.num_rows}


def video_path(dataset: str, info: Dict[str, Any], chunk: int, episode: int, key: str) -> str:
    return os.path.join(dataset, info["video_path"].format(episode_chunk=chunk, video_key=key, episode_index=episode))


def select_frames(rows: Dict[str, Any], T_cam: List[np.ndarray], gripper_open_below: float = 0.2, max_joint_vel: float = 0.25,
                  min_travel_m: float = 0.02, min_turn_deg: float = 5.0, max_views: int = 24) -> List[int]:
    n = len(T_cam)
    grip = np.asarray(rows["observation.gripper_position"], float).reshape(n, -1)[:, 0]
    qd = np.abs(np.asarray(rows["observation.joint_velocity"], float).reshape(n, -1)).max(axis=1)
    static_until = n
    closed = np.where(grip > gripper_open_below)[0]
    if len(closed):
        static_until = int(closed[0])
    keep: List[int] = []
    last: Optional[np.ndarray] = None
    for i in range(static_until):
        if qd[i] > max_joint_vel:
            continue
        T = T_cam[i]
        if last is not None:
            dp = float(np.linalg.norm(T[:3, 3] - last[:3, 3]))
            dr = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(T[:3, :3] @ last[:3, :3].T) - 1) / 2))))
            if dp < min_travel_m and dr < min_turn_deg:
                continue
        keep.append(i)
        last = T
    if len(keep) > max_views:
        idx = np.linspace(0, len(keep) - 1, max_views).round().astype(int)
        keep = [keep[i] for i in idx]
    return keep


def extract(dataset: str, episode: int, out: str, K_from: Optional[str], calib_key: str, camera_key: str = "observation.images.wrist_image_left",
            max_views: int = 24, gripper_open_below: float = 0.2, max_joint_vel: float = 0.25, min_travel_m: float = 0.02,
            min_turn_deg: float = 5.0, shoulder_key: Optional[str] = None, shoulder_camera_key: str = "observation.images.exterior_image_1_left",
            log=print) -> Dict[str, Any]:
    ep = read_episode(dataset, episode)
    rows, info, n = ep["rows"], ep["info"], ep["n"]
    cal = load_calib(calib_key)
    T_ee_cam = cal["T"]
    T_base_ee = ee_poses(rows)
    T_cam = [T @ T_ee_cam for T in T_base_ee]
    keep = select_frames(rows, T_cam, gripper_open_below, max_joint_vel, min_travel_m, min_turn_deg, max_views)
    if K_from:
        ref = np.load(K_from, allow_pickle=False)
        K0, size0 = np.asarray(ref["K"], float), ref["rgb"].shape[1::-1]
    elif cal["K"] is not None:
        K0, size0 = cal["K"], cal["size"]
    else:
        raise SystemExit(f"{calib_key} has no intrinsics in calibration.json: give --K-from")
    vp = video_path(dataset, info, ep["chunk"], episode, camera_key)
    frames = read_frames(vp, keep)
    os.makedirs(os.path.join(out, "views"), exist_ok=True)
    saved = []
    for i in keep:
        if i not in frames:
            continue
        rgb = frames[i]
        name = f"ep{episode:03d}_f{i:04d}"
        path = os.path.join(out, "views", name + ".npz")
        np.savez_compressed(path, rgb=rgb, K=scaled_K(K0, size0, rgb.shape), T_cam_base=T_cam[i], ee_pose=T_base_ee[i],
                            q=np.asarray(rows["observation.joint_position"][i], float),
                            ts=float(np.asarray(rows["timestamp"][i]).reshape(-1)[0]), camera="wrist", name=name)
        saved.append({"frame": i, "file": os.path.basename(path), "pos": np.round(T_cam[i][:3, 3], 4).tolist()})
    if shoulder_key and shoulder_camera_key in info["features"]:
        sc = load_calib(shoulder_key)
        if sc["frame"] != "cam->base" or sc["K"] is None:
            raise SystemExit(f"{shoulder_key}: need a cam->base entry with intrinsics")
        f0 = keep[0] if keep else 0
        fr = read_frames(video_path(dataset, info, ep["chunk"], episode, shoulder_camera_key), [f0]).get(f0)
        if fr is not None:
            path = os.path.join(out, "views", f"ep{episode:03d}_shoulder.npz")
            np.savez_compressed(path, rgb=fr, K=scaled_K(sc["K"], sc["size"], fr.shape), T_cam_base=sc["T"], ee_pose=T_base_ee[f0],
                                q=np.asarray(rows["observation.joint_position"][f0], float),
                                ts=float(np.asarray(rows["timestamp"][f0]).reshape(-1)[0]), camera="shoulder", name=f"ep{episode:03d}_shoulder")
            saved.append({"frame": f0, "file": os.path.basename(path), "pos": np.round(sc["T"][:3, 3], 4).tolist(), "camera": "shoulder"})
    grip = np.asarray(rows["observation.gripper_position"], float).reshape(n, -1)[:, 0]
    closed = np.where(grip > gripper_open_below)[0]
    grasp_frame = int(closed[0]) if len(closed) else None          # where the hand closed: the object was under the TCP
    grasp_xy = np.round(T_base_ee[grasp_frame][:3, 3][:2], 4).tolist() if grasp_frame is not None else None
    meta = {"dataset": dataset, "episode": episode, "frames_total": n, "kept": len(saved), "camera_key": camera_key,
            "grasp_frame": grasp_frame, "grasp_xy": grasp_xy,
            "calib_key": calib_key, "shoulder_key": shoulder_key, "K_from": K_from, "video": vp, "views": saved}
    with open(os.path.join(out, "extract.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(f"episode {episode}: {n} frames, {len(saved)} views kept -> {out}")
    return meta


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K-from", default=None, help="a saved RGB-D view (.npz) of the same camera: its K and size (default: the calibration entry's intrinsics)")
    ap.add_argument("--calib-key", required=True, help="hand-eye entry in calibration.json, e.g. 15750990_left (ZED Mini) or 412622272773_left (D405)")
    ap.add_argument("--shoulder-key", default=None, help="cam->base entry for the shoulder camera (adds its first-frame view), e.g. 38898172_left")
    ap.add_argument("--camera-key", default="observation.images.wrist_image_left")
    ap.add_argument("--max-views", type=int, default=24)
    ap.add_argument("--gripper-open-below", type=float, default=0.2)
    ap.add_argument("--max-joint-vel", type=float, default=0.25)
    ap.add_argument("--min-travel", type=float, default=0.02)
    ap.add_argument("--min-turn-deg", type=float, default=5.0)
    a = ap.parse_args(argv)
    extract(a.dataset, a.episode, a.out, a.K_from, a.calib_key, a.camera_key, a.max_views, a.gripper_open_below, a.max_joint_vel,
            a.min_travel, a.min_turn_deg, shoulder_key=a.shoulder_key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
