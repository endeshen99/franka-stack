"""Convert recorded episodes (recorder.py layout) into a LeRobot v2.1 dataset for openpi / GR00T fine-tuning.

    .venv312/bin/python scripts/episodes_to_lerobot.py data/episodes --out data/lerobot/pour_over \
        [--fps 15] [--trim-idle] [--trim-clutch] [--trim-still] [--only-success] [--action droid_velocity|joint_position] [--gr00t]
        [--windows data/phases/cube_v1.json [--window-stride 0.5] [--window-reach 2.0]]

Output (LeRobot ``codebase_version`` v2.1, the format openpi's pinned lerobot and Isaac-GR00T read)::

    OUT/meta/info.json  episodes.jsonl  tasks.jsonl  episodes_stats.jsonl  [modality.json with --gr00t]
    OUT/data/chunk-000/episode_000000.parquet
    OUT/videos/chunk-000/observation.images.<camera>/episode_000000.mp4

Per frame (all float32 unless noted):

* ``observation.state`` [8]: joint positions (rad) + gripper position in DROID's convention (0 = open, 1 = closed);
  also split out as ``observation.joint_position`` [7], ``observation.joint_velocity`` [7] (measured, rad/s),
  ``observation.gripper_position`` [1], ``observation.gripper_width`` [1] (m), ``observation.cartesian_position`` [6]
  (xyz + rotation vector, base frame), ``observation.ee_quat`` [4] (xyzw), ``observation.f_ext`` [3] (N).
* ``action`` [8]: ``--action droid_velocity`` (default): DROID-normalised joint velocity, (q[t+1] - q[t]) / 0.2 rad
  per step, clipped to [-1, 1] (what pi05_droid was trained on; inspect-robots-franka's velocity_action_scale is the
  inverse), + the gripper target (DROID convention). ``--action joint_position``: q[t+1] + gripper target. Both kinds
  are also stored under their own names, plus ``action.joint_velocity`` [7] (rad/s), ``action.cartesian_position`` [6]
  (the commanded Cartesian target, teleop / LLM episodes; the measured next pose when the episode was joint-driven),
  ``action.cartesian_velocity`` [6] (per second), ``action.gripper_position`` [1]; pick the action space when training.
* ``timestamp`` (s, from 0), ``frame_index``, ``episode_index``, ``index``, ``task_index`` (int64), ``next.done`` (bool),
  ``next.reward`` (0.0), and with ``--gr00t`` ``annotation.human.action.task_description`` (= task_index).

Resampling: the recorder runs at 30 Hz; frames are picked nearest to a ``--fps`` grid. ``--trim-idle`` drops the
leading frames before the arm moves or the gripper is commanded (minus a 0.3 s margin) and the trailing still
frames: idle frames pair a ready scene with a zero action and teach the policy to stand still. ``--trim-clutch`` also
cuts the pauses INSIDE a teleop demo where the operator had released the side grip (the arm settles and stands
still until the next latch: about 13 % of the frames of the cube demos, as stop-and-go every few seconds); steps
within 0.3 s of a gripper command are kept even if unclutched. The clutch state comes from the recorder's ``clutch``
column (teleop stamps it every servo tick), or for older episodes from the matching ``logs/teleop_*.csv`` row
(``--teleop-logs``); the kept steps are resampled on their own compressed time axis, so the cut leaves no gap.
 ``--trim-still`` cuts the remaining standstills: runs of at least 0.33 s with the
end effector under 10 mm/s (clutched hovers, mostly aligning over the cube), except within 0.5 s of a gripper command
(the dwell to close or open stays).

Video glitches (always on): the ZED streams occasionally deliver one shifted or row-streaked frame (about 1 in 1000);
such a frame, which differs strongly from both neighbours while they agree, is replaced by the previous good frame
in the dataset video. An episode whose camera jumped abruptly on more than 2 % of its frames had a garbled stream
(the failing wrist link of 2026-12-08 delivered garbage before it dropped) and is skipped with a reason.

Videos are re-encoded with OpenCV (mp4v, the only MP4 encoder available on nt-box); transcode to H.264 / AV1 with
ffmpeg on the training box if the loader wants it (``--ffmpeg`` does that here when ffmpeg is on the PATH).
Layouts (``--layout``): ``openpi`` (default, the above: state 8 = joints + gripper, action 8 = DROID joint velocity +
gripper, what pi05-DROID's ``DroidInputs`` consume) and ``gr00t-droid`` (what GR00T-N1.7-DROID's embodiment
``oxe_droid_relative_eef_relative_joint`` consumes: ``observation.state`` [17] = eef_9d (9) + gripper_position (1) +
joint_position (7) and ``action`` [17] in the same order with the NEXT frame's measured values (not the teleop command,
see episode_frames); GR00T's processor
turns the absolute eef / joint targets into relative ones itself). ``eef_9d`` = flange xyz + the first two rows of a
rotation matrix, built the way NVIDIA built it from DROID: the pose of the flange (our O_T_EE with the Hand's F_T_EE
removed, DROID's Polymetis EE link being the flange), DROID's ``cartesian_position`` euler angles (scipy ``as_euler("xyz")``,
``droid/misc/transformations.py``), then Isaac-GR00T's ``compute_eef_9d`` (``from_euler("XYZ")`` and the
``DROID_EEF_ROTATION_CORRECT`` post-multiplication, ``gr00t/data/state_action/droid_frame.py``). Both layouts keep every
other column; ``meta/modality.json`` follows the layout (video keys are the model's names, annotation key
``language.language_instruction`` with ``original_key`` ``task_index`` as in NVIDIA's ``download_droid_sample.py``).
GR00T also needs ``meta/stats.json`` (``gr00t.data.stats.generate_stats``) - made on the training box, see training/.
Validate the result once with ``LeRobotDataset(repo_id, root=OUT)`` on the training box: lerobot is not installed
here (it needs torch).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recorder import (ABRUPT_FRAME_DIFF, CONTROL_CODES, CONTROL_NAMES, CORRECTION_CODES, frame_signature,  # noqa: E402
                      list_episodes, load_episode, read_video, stream_garbled)

CODEBASE_VERSION = "v2.1"
CHUNK_SIZE = 1000
GRIPPER_MAX_WIDTH = 0.08
DROID_VELOCITY_SCALE = 0.2          # rad per 15 Hz step for a normalised velocity of 1 (DROID robot_ik_solver.max_joint_delta)
DEFAULT_CAMERAS = "shoulder=exterior_image_1_left,wrist=wrist_image_left"   # recorder name -> DROID name
IDLE_DQ = 0.02                       # rad/s: below this on every joint the arm counts as still
IDLE_MARGIN_S = 0.3
CLUTCH_EVENT_MARGIN_S = 0.3          # unclutched steps this close to a gripper command stay (A/B pressed with the grip released)
CLUTCH_CUT_FPS = 15.0                # the cut across a pause may be at most one step at this rate at the entering speed ...
CLUTCH_CUT_MIN_STEP_M = 0.003        # ... and never less than this (the arm was already slow when the grip was released)
CLUTCH_STILL_M_S = 0.01              # below this end-effector speed a pause step is a standstill: cut from there at the latest
STILL_M_S = 0.01                     # --trim-still: end-effector speed (smoothed over 0.15 s) below which the arm stands still ...
STILL_MIN_S = 0.33                   # ... for at least this long to be cut ...
STILL_EVENT_MARGIN_S = 0.5           # ... unless within this of a gripper command (the dwell around a grasp / release stays)
DEFAULT_TELEOP_LOGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
JOINT_NAMES = [f"joint_{i}" for i in range(1, 8)]
CART_NAMES = ["x", "y", "z", "rx", "ry", "rz"]


# ------------------------------------------------------------------------------------------
# maths
# ------------------------------------------------------------------------------------------
def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# DROID / Isaac-GR00T end-effector convention (see the module docstring, "gr00t-droid")
HAND_F_T_EE = np.array([[math.cos(-math.pi / 4), -math.sin(-math.pi / 4), 0.0, 0.0],
                        [math.sin(-math.pi / 4), math.cos(-math.pi / 4), 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.1034], [0.0, 0.0, 0.0, 1.0]])      # the standard Hand's EE frame on the flange
DROID_EEF_ROTATION_CORRECT = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=np.float64)   # gr00t droid_frame.py


def droid_eef_9d(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """(N, 3) EE positions + (N, 4) xyzw quaternions of O_T_EE (Hand frame) -> (N, 9) GR00T-DROID ``eef_9d``."""
    from scipy.spatial.transform import Rotation  # the harness venv has scipy; the robot venv does not need this path
    n = len(pos)
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = Rotation.from_quat(np.asarray(quat, dtype=float)).as_matrix()
    T[:, :3, 3] = np.asarray(pos, dtype=float)
    Tf = T @ np.linalg.inv(HAND_F_T_EE)                                   # flange pose, DROID's EE link
    euler = Rotation.from_matrix(Tf[:, :3, :3]).as_euler("xyz")           # DROID quat_to_euler
    Rm = Rotation.from_euler("XYZ", euler).as_matrix() @ DROID_EEF_ROTATION_CORRECT   # GR00T compute_eef_9d
    return np.concatenate([Tf[:, :3, 3], Rm[:, :2, :].reshape(n, 6)], axis=1)


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    if abs(a - math.pi) < 1e-6:
        w, v = np.linalg.eigh(R)
        axis = v[:, np.argmin(np.abs(w - 1.0))]
        return axis / np.linalg.norm(axis) * a
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * a / (2.0 * math.sin(a))


def quat_to_rotvec(q: Sequence[float]) -> np.ndarray:
    return matrix_to_rotvec(quat_to_matrix(q))


def rot_delta(q_from: Sequence[float], q_to: Sequence[float]) -> np.ndarray:
    return matrix_to_rotvec(quat_to_matrix(q_to) @ quat_to_matrix(q_from).T)


# ------------------------------------------------------------------------------------------
# per-episode frame selection
# ------------------------------------------------------------------------------------------
def select_frames(steps: Dict[str, np.ndarray], fps: float, trim_idle: bool, cameras: Sequence[str],
                  keep: Optional[np.ndarray] = None) -> np.ndarray:
    """Indices into the recorded steps: resampled to ``fps`` (nearest step), idle ends trimmed on request, and only
    steps where every requested camera had delivered a frame. With a ``keep`` mask (clutch_keep_mask) the other steps
    are cut out and the kept ones resampled on their own cumulative time, as if the pauses had never happened."""
    t = steps["t"] - steps["t"][0]
    n = len(t)
    valid = np.ones(n, dtype=bool)
    if keep is not None:
        valid &= np.asarray(keep, dtype=bool)
    for cam in cameras:
        key = f"frame_ts_{cam}"
        if key in steps:
            valid &= ~np.isnan(steps[key])
    lo, hi = 0, n - 1
    if trim_idle and n > 1:
        speed = np.nanmax(np.abs(steps["dq"]), axis=1)
        moving = speed > IDLE_DQ
        grip = steps["cmd_gripper"]
        grip_change = np.zeros(n, dtype=bool)
        grip_change[1:] = ~np.isnan(grip[1:]) & (np.isnan(grip[:-1]) | (np.abs(np.diff(grip)) > 1e-6))
        active = np.flatnonzero(moving | grip_change)
        if active.size:
            hz = n / max(t[-1], 1e-9)
            margin = int(round(IDLE_MARGIN_S * hz))
            lo, hi = max(0, int(active[0]) - margin), min(n - 1, int(active[-1]) + margin)
    if keep is not None:
        kept = np.flatnonzero(valid[lo:hi + 1]) + lo
        if kept.size < 2:
            return kept
        dt = np.diff(t, prepend=t[0])                 # each kept step advances the compressed clock by its own tick
        tk = np.cumsum(dt[kept])
        tk -= tk[0]
        grid = np.arange(0.0, tk[-1] + 1e-9, 1.0 / fps)
        pos = np.clip(np.searchsorted(tk, grid), 0, len(tk) - 1)
        prev = np.clip(pos - 1, 0, len(tk) - 1)
        pos = np.where(np.abs(tk[prev] - grid) < np.abs(tk[pos] - grid), prev, pos)
        return kept[np.unique(pos)]
    grid = np.arange(t[lo], t[hi] + 1e-9, 1.0 / fps)
    idx = np.searchsorted(t, grid)
    idx = np.clip(idx, 0, n - 1)
    prev = np.clip(idx - 1, 0, n - 1)
    nearer_prev = np.abs(t[prev] - grid) < np.abs(t[idx] - grid)
    idx = np.where(nearer_prev, prev, idx)
    idx = np.unique(idx)
    idx = idx[valid[idx]]
    return idx


_LOG_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}


def teleop_log_clutch(log_dir: str, t: np.ndarray, episode_id: str = "") -> np.ndarray:
    """Clutch state (True = side grip held) of every step time ``t`` (wall clock) from the teleop CSV log of the run
    that recorded it: the latest ``teleop_YYYYMMDD_HHMMSS.csv`` started before the episode, which must cover it
    (the logs and the recorder share the wall clock; the join lands within one 30 Hz tick)."""
    import csv
    import time as _time
    starts = []
    for name in (os.listdir(log_dir) if os.path.isdir(log_dir) else []):
        if name.startswith("teleop_") and name.endswith(".csv") and len(name) == len("teleop_YYYYMMDD_HHMMSS.csv"):
            try:
                starts.append((_time.mktime(_time.strptime(name[7:22], "%Y%m%d_%H%M%S")), os.path.join(log_dir, name)))
            except ValueError:
                continue
    before = sorted(s for s in starts if s[0] <= float(t[0]) + 1.0)
    for _, path in reversed(before[-3:]):            # the newest log started before the episode, or the one before it
        if path not in _LOG_CACHE:
            with open(path, newline="") as f:
                rows = [(r["t"], r["clutch"]) for r in csv.DictReader(f) if r.get("t") and r.get("clutch") in ("0", "1")]
            _LOG_CACHE[path] = (np.array([float(a) for a, _ in rows]), np.array([b == "1" for _, b in rows]))
        lt, lc = _LOG_CACHE[path]
        if lt.size and lt[0] <= t[0] + 1.0 and t[-1] <= lt[-1] + 1.0:
            j = np.clip(np.searchsorted(lt, t), 0, lt.size - 1)
            prev = np.clip(j - 1, 0, lt.size - 1)
            j = np.where(np.abs(lt[prev] - t) < np.abs(lt[j] - t), prev, j)
            return lc[j]
    raise RuntimeError(f"{episode_id}: no clutch column in steps.npz and no teleop log in {log_dir} covers the episode "
                       f"(needed for --trim-clutch; see --teleop-logs)")


def clutch_keep_mask(ep: Dict[str, Any], log_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    """(clutched, keep) per recorded step: ``clutched`` from the recorder's clutch column when it has values, else from
    the teleop log; ``keep`` = clutched, or within CLUTCH_EVENT_MARGIN_S of a gripper command (events.jsonl), or the
    first unclutched steps of a pause while the arm is still settling toward where it resumes: the cut starts once one
    step at the speed the arm had entering the pause bridges the gap, or the arm has stopped, whichever comes first, so
    the cut reads as an ordinary step, not a lunge (the frozen target leads the arm by 10-30 mm at release and the arm
    catches up during the pause)."""
    steps = ep["steps"]
    t = steps["t"]
    col = steps.get("clutch")
    if col is not None and (np.asarray(col) >= 0).any():
        clutched = np.asarray(col) == 1
    else:
        clutched = teleop_log_clutch(log_dir, t, ep["meta"].get("episode_id", ep.get("dir", "")))
    keep = clutched.copy()
    ee = steps.get("ee_pos")
    n = len(t)
    if ee is not None and n > 1:
        hz = (n - 1) / max(float(t[-1] - t[0]), 1e-9)
        d = np.diff(np.concatenate([[0], (~clutched).astype(int), [0]]))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            if a == 0 or b >= n:                      # the idle lead-in / tail: trim-idle's business
                continue
            w0 = max(0, a - int(round(0.3 * hz)))
            v_in = np.nanmean(np.linalg.norm(np.diff(ee[w0:a + 1], axis=0), axis=1)) * hz if a > w0 else 0.0
            bridge = max(float(v_in) / CLUTCH_CUT_FPS, CLUTCH_CUT_MIN_STEP_M)
            gap = np.linalg.norm(ee[a:b] - ee[b], axis=1)
            sp = np.linalg.norm(np.diff(ee[a:b + 1], axis=0), axis=1) * hz
            settling = (gap > bridge) & (sp > CLUTCH_STILL_M_S)          # still catching up, and still moving
            keep[a:a + (b - a if settling.all() else int(np.argmin(settling)))] = True
    for e in ep.get("events") or []:
        if e.get("kind") == "gripper" and e.get("t") is not None:
            keep |= np.abs(t - float(e["t"])) <= CLUTCH_EVENT_MARGIN_S
    return clutched, keep


def still_keep_mask(ep: Dict[str, Any]) -> np.ndarray:
    """Per recorded step: False inside a standstill of at least STILL_MIN_S (end-effector speed below STILL_M_S) that is
    not within STILL_EVENT_MARGIN_S of a gripper command and not at either end of the episode (trim-idle's business).
    The arm does not move across such a cut, so the dataset stays continuous."""
    steps = ep["steps"]
    t = steps["t"]
    ee = steps.get("ee_pos")
    n = len(t)
    keep = np.ones(n, dtype=bool)
    if ee is None or n < 3:
        return keep
    hz = (n - 1) / max(float(t[-1] - t[0]), 1e-9)
    sp = np.linalg.norm(np.diff(ee, axis=0), axis=1) * hz
    sp = np.append(sp, sp[-1])
    k = max(1, int(round(0.15 * hz)))
    sp = np.convolve(np.nan_to_num(sp, nan=1.0), np.ones(k) / k, mode="same")
    still = sp < STILL_M_S
    for e in ep.get("events") or []:
        if e.get("kind") == "gripper" and e.get("t") is not None:
            still &= ~(np.abs(t - float(e["t"])) <= STILL_EVENT_MARGIN_S)
    d = np.diff(np.concatenate([[0], still.astype(int), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if a == 0 or b >= n:
            continue
        if t[b - 1] - t[a] >= STILL_MIN_S:
            keep[a:b] = False
    return keep


def episode_frames(ep: Dict[str, Any], idx: np.ndarray, fps: float, action_kind: str, layout: str = "openpi") -> Dict[str, np.ndarray]:
    """Per-frame feature arrays (N x dim) for the selected steps."""
    s = ep["steps"]
    q = s["q"][idx]
    dq = s["dq"][idx]
    n = len(idx)
    width = np.nan_to_num(s["gripper_width"][idx], nan=GRIPPER_MAX_WIDTH)
    grip_pos = np.clip(1.0 - width / GRIPPER_MAX_WIDTH, 0.0, 1.0)
    ee_pos, ee_quat = s["ee_pos"][idx], s["ee_quat"][idx]
    cart = np.concatenate([ee_pos, np.stack([quat_to_rotvec(qq) for qq in ee_quat])], axis=1)
    f_ext = np.nan_to_num(s["f_ext"][idx], nan=0.0)
    # actions: the next selected frame's joints as the target (the last frame repeats itself: zero velocity)
    nxt = np.minimum(np.arange(n) + 1, n - 1)
    q_next = q[nxt]
    dt = np.full(n, 1.0 / fps)
    joint_vel = (q_next - q) / dt[:, None]
    droid_vel = np.clip((q_next - q) / DROID_VELOCITY_SCALE, -1.0, 1.0)
    # gripper target: the last commanded width (DROID convention), else the measured one
    cmd_w = s["cmd_gripper"][idx]
    grip_target = np.where(np.isnan(cmd_w), grip_pos, np.clip(1.0 - np.nan_to_num(cmd_w, nan=GRIPPER_MAX_WIDTH) / GRIPPER_MAX_WIDTH, 0.0, 1.0))
    grasp = s["cmd_grasp"][idx]
    grip_target = np.where(grasp == 1, 1.0, grip_target)      # a grasp-with-force command means "closed"
    # Cartesian action: the commanded target where one exists, else the measured next pose
    cmd_pos, cmd_quat = s["cmd_ee_pos"][idx], s["cmd_ee_quat"][idx]
    have_cmd = ~np.isnan(cmd_pos).any(axis=1)
    tgt_pos = np.where(have_cmd[:, None], np.nan_to_num(cmd_pos), ee_pos[nxt])
    tgt_quat = np.where(have_cmd[:, None], np.nan_to_num(cmd_quat), ee_quat[nxt])
    cart_action = np.concatenate([tgt_pos, np.stack([quat_to_rotvec(qq) for qq in tgt_quat])], axis=1)
    cart_vel = np.concatenate([(ee_pos[nxt] - ee_pos) / dt[:, None],
                               np.stack([rot_delta(a, b) for a, b in zip(ee_quat, ee_quat[nxt])]) / dt[:, None]], axis=1)
    main_action = np.concatenate([droid_vel if action_kind == "droid_velocity" else q_next, grip_target[:, None]], axis=1)
    # eef action = the NEXT frame's measured flange pose (like q_next for the joints), not the teleop command: the
    # command leads the arm by 15-20 mm in steady tracking and by 100-190 mm for the first frames after a latch,
    # which as a RELATIVE action (GR00T) would teach a lunge; the measured step is <= 15 mm at 15 Hz
    eef_state, eef_action = droid_eef_9d(ee_pos, ee_quat), droid_eef_9d(ee_pos[nxt], ee_quat[nxt])
    main_state = np.concatenate([q, grip_pos[:, None]], axis=1)
    if layout == "gr00t-droid":
        main_state = np.concatenate([eef_state, grip_pos[:, None], q], axis=1)
        main_action = np.concatenate([eef_action, grip_target[:, None], q_next], axis=1)
    f32 = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
    return {
        "observation.state": f32(main_state),
        "observation.eef_9d": f32(eef_state), "action.eef_9d": f32(eef_action),
        "observation.joint_position": f32(q), "observation.joint_velocity": f32(dq),
        "observation.gripper_position": f32(grip_pos[:, None]), "observation.gripper_width": f32(width[:, None]),
        "observation.cartesian_position": f32(cart), "observation.ee_quat": f32(ee_quat), "observation.f_ext": f32(f_ext),
        "action": f32(main_action),
        "action.joint_position": f32(q_next), "action.joint_velocity": f32(joint_vel), "action.droid_velocity": f32(droid_vel),
        "action.cartesian_position": f32(cart_action), "action.cartesian_velocity": f32(cart_vel),
        "action.gripper_position": f32(grip_target[:, None]),
        "timestamp": f32(np.arange(n) / fps),
    }


# ------------------------------------------------------------------------------------------
# video
# ------------------------------------------------------------------------------------------
_FRAME_CACHE: Dict[str, Dict[int, np.ndarray]] = {}       # the last decoded source per camera file name


def decoded_frames(src_avi: str, idx: np.ndarray) -> List[np.ndarray]:
    """Frames ``idx`` of the AVI, decoded once per source: the phase windows and correction segments of an episode
    re-read the same video dozens of times, so the frames of the latest source (per camera) stay in memory."""
    wanted = [int(i) for i in idx]
    key = os.path.basename(src_avi)
    cache = _FRAME_CACHE.get(key)
    if cache is None or cache.get("_src") != src_avi or any(i not in cache for i in wanted):
        want = set(wanted)
        cache = {i: f for i, f in enumerate(read_video(src_avi)) if i in want or i <= max(wanted)}
        cache["_src"] = src_avi  # type: ignore[assignment]
        _FRAME_CACHE[key] = cache
    try:
        return [cache[i] for i in wanted]
    except KeyError:
        raise RuntimeError(f"{src_avi}: wanted {len(wanted)} frames, the video has fewer") from None


_GLITCH_CACHE: Dict[str, Tuple[set, int, int]] = {}


def video_glitches(src_avi: str) -> Tuple[set, int, int]:
    """(isolated glitch frames, abrupt frame changes, frame count) of a recorded video: a frame-to-frame jump above
    ABRUPT_FRAME_DIFF is abrupt; one or two frames with a jump on both sides are an isolated glitch (replaceable) when
    their neighbours agree with each other, or when the stream runs smoothly right after them (a glitch at the end of
    a stall: the scene moved on while the frames were stale, so the neighbours cannot agree); many abrupt frames mean a garbled stream (recorder.stream_garbled)."""
    if src_avi in _GLITCH_CACHE:
        return _GLITCH_CACHE[src_avi]
    sigs = [frame_signature(f) for f in read_video(src_avi)]
    n = len(sigs)
    d = np.zeros(n)
    for k in range(1, n):
        d[k] = float(np.abs(sigs[k] - sigs[k - 1]).mean())
    bad = set()
    for k in range(1, n - 1):                        # a glitch of one or two frames between frames that agree
        for length in (1, 2):
            j = k + length                            # first frame after the glitch
            if j < n and d[k] > ABRUPT_FRAME_DIFF and d[j] > ABRUPT_FRAME_DIFF and (
                    float(np.abs(sigs[j] - sigs[k - 1]).mean()) < 0.4 * min(d[k], d[j])      # the neighbours agree, or
                    or (j + 1 < n and d[j + 1] < 0.5 * ABRUPT_FRAME_DIFF)):                 # the stream settles right after
                bad.update(range(k, j))
                break
    _GLITCH_CACHE[src_avi] = (bad, int((d > ABRUPT_FRAME_DIFF).sum()), n)
    return _GLITCH_CACHE[src_avi]


def glitch_free_index(i: int, bad: set, n: int) -> int:
    """The nearest earlier frame that is not a glitch (else the nearest later one)."""
    j = i
    while j in bad and j > 0:
        j -= 1
    while j in bad and j < n - 1:
        j += 1
    return j


def write_video(src_avi: str, idx: np.ndarray, dst_mp4: str, fps: float, use_ffmpeg: bool,
                bad: Optional[set] = None) -> Tuple[int, int, int]:
    """Pick frames ``idx`` of the recorded AVI into an MP4 at ``fps``; returns (n_frames, width, height). Frames in
    ``bad`` (video_glitches) are replaced by the nearest good one."""
    import cv2
    picks = np.unique(np.asarray(idx, dtype=int))
    if bad:
        n_src = video_glitches(src_avi)[2]
        picks = np.array([glitch_free_index(int(i), bad, n_src) for i in picks])
    frames = decoded_frames(src_avi, picks)
    h, w = frames[0].shape[:2]
    os.makedirs(os.path.dirname(dst_mp4), exist_ok=True)
    if use_ffmpeg and shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps}",
               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "2", "-crf", "18", dst_mp4]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(np.ascontiguousarray(f).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        codec = "h264"
    else:
        vw = cv2.VideoWriter(dst_mp4, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
        if not vw.isOpened():
            raise RuntimeError(f"cannot open {dst_mp4} for writing")
        for f in frames:
            vw.write(cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2BGR))
        vw.release()
        codec = "mpeg4"
    return len(frames), w, h, codec   # type: ignore[return-value]


def image_stats(src_avi: str, idx: np.ndarray, max_frames: int = 20) -> Dict[str, Any]:
    """Per-channel mean/std/min/max over a sample of frames, in [0, 1], shaped [3, 1, 1] like LeRobot's."""
    pick = np.unique(np.linspace(idx[0], idx[-1], num=min(max_frames, len(idx))).astype(int))
    acc = [f.reshape(-1, 3).astype(np.float64) / 255.0 for f in decoded_frames(src_avi, pick)]
    px = np.concatenate(acc, axis=0) if acc else np.zeros((1, 3))
    shape = lambda v: np.asarray(v, dtype=float).reshape(3, 1, 1).tolist()  # noqa: E731
    return {"min": shape(px.min(0)), "max": shape(px.max(0)), "mean": shape(px.mean(0)), "std": shape(px.std(0)), "count": [len(acc)]}


def array_stats(a: np.ndarray) -> Dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(), "std": a.std(0).tolist(), "count": [int(a.shape[0])]}


# ------------------------------------------------------------------------------------------
# dataset writer
# ------------------------------------------------------------------------------------------
EEF9D_NAMES = ["x", "y", "z", "r00", "r01", "r02", "r10", "r11", "r12"]
GR00T_LANG_KEY = "annotation.language.language_instruction"


def feature_spec(cams: Dict[str, str], sizes: Dict[str, Tuple[int, int]], fps: float, codec: str, gr00t: bool,
                 layout: str = "openpi") -> Dict[str, Any]:
    def vec(dim: int, names: List[str]) -> Dict[str, Any]:
        return {"dtype": "float32", "shape": [dim], "names": names}
    f: Dict[str, Any] = {}
    for rec_name, out_name in cams.items():
        w, h = sizes[rec_name]
        f[f"observation.images.{out_name}"] = {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channel"],
                                               "info": {"video.fps": fps, "video.height": h, "video.width": w, "video.channels": 3,
                                                        "video.codec": codec, "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                                                        "has_audio": False}}
    if layout == "gr00t-droid":
        f["observation.state"] = vec(17, EEF9D_NAMES + ["gripper_position"] + JOINT_NAMES)
    else:
        f["observation.state"] = vec(8, JOINT_NAMES + ["gripper_position"])
    f["observation.eef_9d"] = vec(9, EEF9D_NAMES)
    f["observation.joint_position"] = vec(7, JOINT_NAMES)
    f["observation.joint_velocity"] = vec(7, JOINT_NAMES)
    f["observation.gripper_position"] = vec(1, ["gripper_position"])
    f["observation.gripper_width"] = vec(1, ["gripper_width_m"])
    f["observation.cartesian_position"] = vec(6, CART_NAMES)
    f["observation.ee_quat"] = vec(4, ["qx", "qy", "qz", "qw"])
    f["observation.f_ext"] = vec(3, ["fx", "fy", "fz"])
    if layout == "gr00t-droid":
        f["action"] = vec(17, EEF9D_NAMES + ["gripper_position"] + JOINT_NAMES)
    else:
        f["action"] = vec(8, JOINT_NAMES + ["gripper_position"])
    f["action.eef_9d"] = vec(9, EEF9D_NAMES)
    f["action.joint_position"] = vec(7, JOINT_NAMES)
    f["action.joint_velocity"] = vec(7, JOINT_NAMES)
    f["action.droid_velocity"] = vec(7, JOINT_NAMES)
    f["action.cartesian_position"] = vec(6, CART_NAMES)
    f["action.cartesian_velocity"] = vec(6, CART_NAMES)
    f["action.gripper_position"] = vec(1, ["gripper_position"])
    f["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}
    f["frame_index"] = {"dtype": "int64", "shape": [1], "names": None}
    f["episode_index"] = {"dtype": "int64", "shape": [1], "names": None}
    f["index"] = {"dtype": "int64", "shape": [1], "names": None}
    f["task_index"] = {"dtype": "int64", "shape": [1], "names": None}
    f["next.done"] = {"dtype": "bool", "shape": [1], "names": None}
    f["next.reward"] = {"dtype": "float32", "shape": [1], "names": None}
    if layout == "gr00t-droid":
        f[GR00T_LANG_KEY] = {"dtype": "int64", "shape": [1], "names": None}
    elif gr00t:
        f["annotation.human.action.task_description"] = {"dtype": "int64", "shape": [1], "names": None}
    return f


def write_parquet(path: str, frames: Dict[str, np.ndarray], ints: Dict[str, np.ndarray], bools: Dict[str, np.ndarray]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols: Dict[str, Any] = {}
    for k, v in frames.items():
        v = np.asarray(v, dtype=np.float32)
        if v.ndim == 1:
            cols[k] = pa.array(v, type=pa.float32())
        else:
            cols[k] = pa.array([row.tolist() for row in v], type=pa.list_(pa.float32()))
    for k, v in ints.items():
        cols[k] = pa.array(np.asarray(v, dtype=np.int64), type=pa.int64())
    for k, v in bools.items():
        cols[k] = pa.array(np.asarray(v, dtype=bool), type=pa.bool_())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.table(cols), path)


def human_segments(control: np.ndarray, idx: np.ndarray, min_frames: int,
                   events: Optional[Sequence[Dict[str, Any]]] = None) -> Optional[List[Tuple[int, np.ndarray]]]:
    """Split the selected steps ``idx`` into runs a correction drove (recorder ``control`` == human or expert),
    numbered in order and at least ``min_frames`` long. ``None`` when the episode has no correction step at all (not
    a takeover episode); ``[]`` when every takeover was too short. With the episode's ``events``, runs overlapping a
    failed scripted correction (an ``expert`` end event with ok=False) are dropped: a missed grasp is not a lesson."""
    is_h = np.isin(np.asarray(control).reshape(-1)[idx], CORRECTION_CODES)
    if not is_h.any():
        return None
    edges = np.flatnonzero(np.diff(np.concatenate([[False], is_h, [False]]).astype(np.int8)))
    runs = [idx[a:b] for a, b in zip(edges[::2], edges[1::2])]
    runs = [r for r in runs if not any(lo <= r[-1] and r[0] <= hi for lo, hi in failed_correction_windows(events or []))]
    return [(k, run) for k, run in enumerate(runs) if len(run) >= max(2, int(min_frames))]


def failed_correction_windows(events: Sequence[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """[first, last] recorder step of every scripted correction whose end event says ok=False."""
    out, begin = [], None
    for e in events:
        if e.get("kind") != "expert":
            continue
        if e.get("phase") == "begin":
            begin = int(e.get("step", 0))
        elif e.get("phase") == "end":
            if e.get("ok") is False:
                out.append((begin if begin is not None else 0, int(e.get("step", 0))))
            begin = None
    return out


def phase_windows(cuts: Dict[str, Any], steps: Dict[str, np.ndarray], idx: np.ndarray, stride_s: float,
                  reach_s: float) -> List[Tuple[str, np.ndarray, str, float]]:
    """Goal-labelled training windows of one episode from its phase cut table (scripts/segment_phases.py): for each
    phase, windows that all END at the phase's goal event and START at the phase boundary, then every ``stride_s``
    earlier, up to ``reach_s`` back into the previous phase (never before the previous phase began). Returns
    (label, frame indices, prompt, start offset in seconds before the boundary; 0 = the clean segment)."""
    t = steps["t"] - steps["t"][0]
    out = []
    phases = cuts["phases"]
    for k, ph in enumerate(phases):
        a, b = int(ph["start_step"]), int(ph["end_step"])
        floor = int(phases[k - 1]["start_step"]) if k else a
        starts = [a]
        off = stride_s
        while off <= reach_s + 1e-9:
            s = int(np.searchsorted(t, t[a] - off))
            if s < floor:
                break
            starts.append(s)
            off += stride_s
        for s in starts:
            sel = idx[(idx >= s) & (idx < b)]
            out.append((f"{ph['name']}-{t[a] - t[s]:.1f}s", sel, ph["prompt"], round(float(t[a] - t[s]), 2)))
    return out


def convert(root: str, out: str, fps: float = 15.0, trim_idle: bool = False, only_success: bool = False,
            cameras: str = DEFAULT_CAMERAS, action_kind: str = "droid_velocity", gr00t: bool = False,
            robot_type: str = "franka_fr3_hand", use_ffmpeg: bool = False, task_override: Optional[str] = None,
            episodes: Optional[Sequence[str]] = None, verbose: bool = True, layout: str = "openpi",
            frames_mode: str = "all", min_segment_frames: int = 15, windows: Optional[str] = None,
            window_stride: float = 0.5, window_reach: float = 2.0, trim_clutch: bool = False,
            teleop_logs: str = DEFAULT_TELEOP_LOGS, trim_still: bool = False) -> Dict[str, Any]:
    """``frames_mode="human"``: an episode recorded with takeovers (recorder ``control`` column) contributes only its
    human-driven segments, each at least ``min_segment_frames`` long after resampling, as separate dataset episodes
    (the correction data of the fine-tuning loop; the policy's own frames are left out, like HG-DAgger / RaC). An
    episode without a takeover is converted whole as usual (``--only-success`` still applies).

    ``windows``: a phase cut table (scripts/segment_phases.py). Every episode in it is converted whole under its task
    prompt AND as goal-labelled phase windows (see ``phase_windows``), each window a dataset episode with the phase's
    prompt as its task; the windows follow the whole episodes so episode indices 0..N-1 stay those of the plain
    dataset."""
    if action_kind not in ("droid_velocity", "joint_position"):
        raise ValueError("action must be droid_velocity or joint_position")
    if frames_mode not in ("all", "human"):
        raise ValueError("frames must be all or human")
    if layout not in ("openpi", "gr00t-droid"):
        raise ValueError("layout must be openpi or gr00t-droid")
    gr00t = gr00t or layout == "gr00t-droid"
    cams = dict(p.split("=", 1) for p in cameras.split(",") if p.strip())
    paths = list(episodes) if episodes else list_episodes(root)
    cut_table: Dict[str, Any] = {}
    if windows:
        with open(windows) as f:
            cut_table = {c["episode_id"]: c for c in json.load(f)["episodes"]}
        if not episodes:
            paths = [os.path.join(root, e) for e in cut_table]
    if os.path.exists(out) and os.listdir(out):
        raise FileExistsError(f"{out} exists and is not empty")
    os.makedirs(os.path.join(out, "meta"), exist_ok=True)
    tasks: Dict[str, int] = {}
    ep_rows, stats_rows = [], []
    total_frames = 0
    glitch_frames_replaced = 0
    ep_i = 0
    sizes: Dict[str, Tuple[int, int]] = {}
    codec = "mpeg4"
    skipped = []
    for p in paths:
        ep = load_episode(p)
        m = ep["meta"]
        if only_success and m.get("success") is not True:
            skipped.append((m["episode_id"], f"success={m.get('success')}"))
            continue
        if m.get("exclude"):                      # flagged after the fact (frozen camera, accidental recording, ...)
            skipped.append((m["episode_id"], "exclude=true" + (f" ({m['note']})" if m.get("note") else "")))
            continue
        missing = [c for c in cams if c not in m.get("cameras", {})]
        if missing:
            skipped.append((m["episode_id"], f"no camera(s) {missing}"))
            continue
        glitches: Dict[str, set] = {}
        garbled = []
        for rec_name in cams:
            bad, abrupt, n_src = video_glitches(os.path.join(p, m["cameras"][rec_name]["file"]))
            glitches[rec_name] = bad
            if stream_garbled(abrupt, n_src):
                garbled.append(f"{rec_name} jumped abruptly on {abrupt} of {n_src} frames")
        if garbled:
            skipped.append((m["episode_id"], "garbled video: " + "; ".join(garbled)))
            continue
        keep = None
        cut_steps = 0
        if trim_clutch:
            _, keep = clutch_keep_mask(ep, teleop_logs)
        if trim_still:
            ks = still_keep_mask(ep)
            keep = ks if keep is None else (keep & ks)
        if keep is not None:
            cut_steps = int((~keep).sum())
        idx = select_frames(ep["steps"], fps, trim_idle, list(cams), keep=keep)
        segments = [(None, idx)]
        if frames_mode == "human" and "control" in ep["steps"]:
            segments = human_segments(ep["steps"]["control"], idx, min_segment_frames, ep.get("events"))
            if segments is None:                 # no takeover in this episode: converted whole
                segments = [(None, idx)]
            elif not segments:
                skipped.append((m["episode_id"], f"takeovers only shorter than {min_segment_frames} frames"))
                continue
        task = task_override or m["task"]
        if m["episode_id"] in cut_table:
            segments = [(None, idx)] + [(lbl, sel, prompt, off) for lbl, sel, prompt, off
                                        in phase_windows(cut_table[m["episode_id"]], ep["steps"], idx, window_stride, window_reach)]
        ep_task = task
        for seg in segments:
            seg_k, idx = seg[0], seg[1]
            task, offset = (seg[2], seg[3]) if len(seg) > 2 else (ep_task, None)
            if len(idx) < 2:
                skipped.append((m["episode_id"] + ("" if seg_k is None else f"#{seg_k}"), "fewer than 2 usable frames"))
                continue
            if task not in tasks:
                tasks[task] = len(tasks)
            frames = episode_frames(ep, idx, fps, action_kind, layout)
            n = len(idx)
            chunk = ep_i // CHUNK_SIZE
            for rec_name, out_name in cams.items():
                src = os.path.join(p, m["cameras"][rec_name]["file"])
                dst = os.path.join(out, "videos", f"chunk-{chunk:03d}", f"observation.images.{out_name}", f"episode_{ep_i:06d}.mp4")
                nf, w, h, codec = write_video(src, idx, dst, fps, use_ffmpeg, bad=glitches.get(rec_name))
                if sizes.setdefault(rec_name, (w, h)) != (w, h):
                    raise RuntimeError(f"{m['episode_id']}: camera {rec_name} is {w}x{h} but the dataset's first episode has "
                                       f"{sizes[rec_name][0]}x{sizes[rec_name][1]} (openpi's norm-stats loader stacks raw frames and "
                                       f"fails on mixed sizes); exclude the episode or convert it separately")
                glitch_frames_replaced += int(sum(1 for i in idx if int(i) in glitches.get(rec_name, ())))
            ints = {"frame_index": np.arange(n), "episode_index": np.full(n, ep_i), "index": np.arange(total_frames, total_frames + n),
                    "task_index": np.full(n, tasks[task])}
            if layout == "gr00t-droid":
                ints[GR00T_LANG_KEY] = np.full(n, tasks[task])
            elif gr00t:
                ints["annotation.human.action.task_description"] = np.full(n, tasks[task])
            bools = {"next.done": np.arange(n) == n - 1}
            frames["next.reward"] = np.zeros(n, dtype=np.float32)
            write_parquet(os.path.join(out, "data", f"chunk-{chunk:03d}", f"episode_{ep_i:06d}.parquet"), frames, ints, bools)
            st: Dict[str, Any] = {k: array_stats(v) for k, v in frames.items()}
            for k, v in ints.items():
                st[k] = array_stats(v)
            st["next.done"] = array_stats(bools["next.done"].astype(float))
            for rec_name, out_name in cams.items():
                st[f"observation.images.{out_name}"] = image_stats(os.path.join(p, m["cameras"][rec_name]["file"]), idx)
            ep_rows.append({"episode_index": ep_i, "tasks": [task], "length": n,
                            "source_episode": m["episode_id"], "source": m.get("source"), "subtask": m.get("subtask"),
                            "start_state": m.get("start_state"), "success": m.get("success"),
                            "control": "all" if seg_k is None or offset is not None or "control" not in ep["steps"] else CONTROL_NAMES[int(np.bincount(np.asarray(ep["steps"]["control"]).reshape(-1)[idx].astype(int)).argmax())],
                            "segment": seg_k, "window_offset_s": offset,
                            "source_steps": [int(idx[0]), int(idx[-1]) + 1]})
            stats_rows.append({"episode_index": ep_i, "stats": st})
            if verbose:
                what = f"{m['episode_id']}" + ("" if seg_k is None else f" {'window' if offset is not None else 'correction segment'} {seg_k} (steps {idx[0]}..{idx[-1]})")
                print(f"[lerobot] episode {ep_i:06d} <- {what}: {n} frames at {fps:g} Hz from {m['n_steps']} steps"
                      f"{' (idle trimmed)' if trim_idle else ''}{f' ({cut_steps} unclutched/still steps cut)' if keep is not None else ''}; task {task!r}")
            total_frames += n
            ep_i += 1
    if ep_i == 0:
        shutil.rmtree(out, ignore_errors=True)
        raise RuntimeError("no episodes converted" + (f"; skipped: {skipped}" if skipped else ""))
    features = feature_spec(cams, sizes, fps, codec, gr00t, layout)
    info = {"codebase_version": CODEBASE_VERSION, "robot_type": robot_type, "total_episodes": ep_i, "total_frames": total_frames,
            "total_tasks": len(tasks), "total_videos": ep_i * len(cams), "total_chunks": (ep_i - 1) // CHUNK_SIZE + 1,
            "chunks_size": CHUNK_SIZE, "fps": fps, "splits": {"train": f"0:{ep_i}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features,
            "franka_stack": {"layout": layout, "action": action_kind, "droid_velocity_scale_rad_per_step": DROID_VELOCITY_SCALE,
                             "gripper_convention": "1 = closed (DROID); width_m = (1 - g) * 0.08", "cameras": cams,
                             "trim_idle": trim_idle, "trim_clutch": trim_clutch, "trim_still": trim_still,
                             "glitch_frames_replaced": glitch_frames_replaced,
                             "clutch_event_margin_s": CLUTCH_EVENT_MARGIN_S if trim_clutch else None,
                             "source_root": os.path.abspath(root), "frames": frames_mode,
                             "min_segment_frames": min_segment_frames if frames_mode == "human" else None,
                             "windows": os.path.basename(windows) if windows else None,
                             "window_stride_s": window_stride if windows else None, "window_reach_s": window_reach if windows else None}}
    with open(os.path.join(out, "meta", "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    with open(os.path.join(out, "meta", "episodes.jsonl"), "w") as f:
        for r in ep_rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out, "meta", "tasks.jsonl"), "w") as f:
        for task, i in sorted(tasks.items(), key=lambda kv: kv[1]):
            f.write(json.dumps({"task_index": i, "task": task}) + "\n")
    with open(os.path.join(out, "meta", "episodes_stats.jsonl"), "w") as f:
        for r in stats_rows:
            f.write(json.dumps(r) + "\n")
    if layout == "gr00t-droid":
        slices = {"eef_9d": {"start": 0, "end": 9}, "gripper_position": {"start": 9, "end": 10}, "joint_position": {"start": 10, "end": 17}}
        modality = {"state": dict(slices), "action": dict(slices),
                    "video": {out_name: {"original_key": f"observation.images.{out_name}"} for out_name in cams.values()},
                    "annotation": {"language.language_instruction": {"original_key": "task_index"}}}
    elif gr00t:
        modality = {"state": {"joint_position": {"start": 0, "end": 7}, "gripper_position": {"start": 7, "end": 8}},
                    "action": {("joint_velocity" if action_kind == "droid_velocity" else "joint_position"): {"start": 0, "end": 7},
                               "gripper_position": {"start": 7, "end": 8}},
                    "video": {out_name: {"original_key": f"observation.images.{out_name}"} for out_name in cams.values()},
                    "annotation": {"human.action.task_description": {}}}
    if gr00t:
        with open(os.path.join(out, "meta", "modality.json"), "w") as f:
            json.dump(modality, f, indent=1)
    summary = {"out": os.path.abspath(out), "episodes": ep_i, "frames": total_frames, "fps": fps, "tasks": list(tasks),
               "glitch_frames_replaced": glitch_frames_replaced,
               "cameras": {k: list(v) for k, v in sizes.items()}, "codec": codec, "skipped": skipped}
    if verbose:
        print(f"[lerobot] wrote {ep_i} episodes / {total_frames} frames at {fps:g} Hz -> {out} (videos {codec})"
              + (f"; skipped {len(skipped)}: {skipped}" if skipped else ""))
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="directory of recorded episodes (recorder.py)")
    ap.add_argument("--out", required=True, help="output dataset directory (must not exist or be empty)")
    ap.add_argument("--fps", type=float, default=15.0, help="frame rate of the dataset (DROID checkpoints: 15)")
    ap.add_argument("--trim-idle", action="store_true", help="drop still frames at both ends of each episode")
    ap.add_argument("--trim-clutch", action="store_true",
                    help="cut the steps where the teleop grip was released (recorder clutch column, else the teleop CSV log)")
    ap.add_argument("--trim-still", action="store_true",
                    help="cut standstills of 0.33 s or more inside an episode (end effector under 10 mm/s), except around gripper commands")
    ap.add_argument("--teleop-logs", default=DEFAULT_TELEOP_LOGS,
                    help="directory of teleop_*.csv logs for --trim-clutch on episodes without a clutch column (default: <repo>/logs)")
    ap.add_argument("--only-success", action="store_true", help="skip episodes not marked success=true (episodes with exclude=true in meta.json are always skipped)")
    ap.add_argument("--cameras", default=DEFAULT_CAMERAS, help="recorder camera -> dataset image name map")
    ap.add_argument("--action", choices=("droid_velocity", "joint_position"), default="droid_velocity",
                    help="what the main 'action' column holds (all kinds are stored under their own names too)")
    ap.add_argument("--gr00t", action="store_true", help="also write meta/modality.json and the annotation column")
    ap.add_argument("--layout", choices=("openpi", "gr00t-droid"), default="openpi",
                    help="openpi: state/action 8 (pi05-DROID); gr00t-droid: state/action 17 with eef_9d (GR00T-N1.7-DROID)")
    ap.add_argument("--robot-type", default="franka_fr3_hand")
    ap.add_argument("--ffmpeg", action="store_true", help="encode H.264 with ffmpeg when it is on the PATH")
    ap.add_argument("--task", default=None, help="override every episode's task text")
    ap.add_argument("--episode", action="append", default=None, help="convert only these episode directories (repeatable)")
    ap.add_argument("--frames", choices=("all", "human"), default="all",
                    help="human: from a takeover episode (robot_server.py --takeover) keep only the human-driven segments, each "
                         "as its own dataset episode; episodes without a takeover are converted whole")
    ap.add_argument("--windows", default=None, help="phase cut table (scripts/segment_phases.py): also emit goal-labelled phase windows")
    ap.add_argument("--window-stride", type=float, default=0.5, help="seconds between window starts (with --windows)")
    ap.add_argument("--window-reach", type=float, default=2.0, help="how far a window may start before its phase, seconds")
    ap.add_argument("--min-segment-frames", type=int, default=15,
                    help="--frames human: shortest human segment kept, in dataset frames (15 = 1 s at 15 Hz)")
    args = ap.parse_args(argv)
    try:
        convert(args.root, args.out, fps=args.fps, trim_idle=args.trim_idle, only_success=args.only_success, cameras=args.cameras,
                action_kind=args.action, gr00t=args.gr00t, robot_type=args.robot_type, use_ffmpeg=args.ffmpeg,
                task_override=args.task, episodes=args.episode, layout=args.layout, frames_mode=args.frames,
                min_segment_frames=args.min_segment_frames, windows=args.windows, window_stride=args.window_stride,
                window_reach=args.window_reach, trim_clutch=args.trim_clutch, teleop_logs=args.teleop_logs,
                trim_still=args.trim_still)
    except (RuntimeError, FileExistsError, ValueError) as exc:
        print(f"[lerobot] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
