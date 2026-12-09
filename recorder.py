"""Episode recorder: robot state, commanded actions and camera frames at a fixed rate, one directory per episode.

The same recorder sits behind every way the arm gets driven (teleop.py, scripts/robot_server.py and so every
agent / VLA trial through the harness), so teleop demonstrations, agent runs and policy rollouts all land in one
format and a successful agent trial is training data like any demo.

Layout (``franka-episode/1``)::

    <root>/<episode_id>/
        meta.json        task, subtask, source, start_state, success, note, rate, cameras, backend, git sha, timing
        steps.npz        per-step arrays (see STEP_FIELDS), N rows at ``hz``
        events.jsonl     timestamped events: gripper commands, robot errors, operator markers
        <camera>.avi     MJPEG video, one frame per step (a step without a new camera frame repeats the previous
                         one; ``frame_new_<camera>`` says which steps carry a fresh image)

Per step (the sampler reads the robot state and the latest camera frames at ``hz``):

* measured: ``q`` (7), ``dq`` (7), ``ee_pos`` (3), ``ee_quat`` (4, xyzw), ``gripper_width``, ``f_ext`` (3, NaN when
  the backend has none), ``has_errors``, ``t`` (wall clock), ``t_robot`` (libfranka / sim time);
* commanded, whatever the controller last sent before the sample (NaN when nothing has been sent yet):
  ``cmd_ee_pos`` / ``cmd_ee_quat`` (Cartesian target: teleop, the LLM policies), ``cmd_q`` (joint target: the VLAs),
  ``cmd_gripper`` (width [m]), ``cmd_grasp`` (1 = grasp with force, 0 = move, -1 = none), ``cmd_age_s`` (seconds
  since that command was sent; a stale command means the controller was idle);
* per camera: ``frame_ts_<camera>`` (capture time) and ``frame_new_<camera>``.

Joint velocities as actions, Cartesian deltas and next-step joint targets are derived from these at conversion
time (scripts/episodes_to_lerobot.py), so the action space can be picked when training, not when recording.
Record at 30 Hz or more and downsample: the DROID checkpoints expect 15 Hz and one cannot upsample later.

Recording never touches the robot: it only reads ``robot.get_state()`` and the camera adapters. The controller
reports its commands with :meth:`EpisodeRecorder.set_command` from its own thread.
"""
from __future__ import annotations

import json
import math
import os
import secrets
import subprocess
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

FORMAT = "franka-episode/1"
#: who holds control of the arm at a recorded step (``steps.npz`` column ``control``, int8): the harness client (a
#: policy) or the human on the Quest controller (teleop, or a takeover inside the robot server). ``none``: nobody has
#: said (recordings from before the column existed load as all-``none``).
CONTROL_CODES = {"none": 0, "policy": 1, "human": 2, "expert": 3}   # expert: the sim's scripted corrections
CORRECTION_CODES = (CONTROL_CODES["human"], CONTROL_CODES["expert"])  # frames a correction (not the policy) produced
CONTROL_NAMES = {v: k for k, v in CONTROL_CODES.items()}
DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "episodes")
#: recording sizes per (server-named) camera: the ZED left eye is 16:9, the D405 colour 4:3
DEFAULT_RECORD_SIZES: Dict[str, Tuple[int, int]] = {"shoulder": (640, 360), "wrist": (640, 480)}
#: real camera adapter name -> recording name (same map as the robot server's)
REAL_CAMERA_MAP = {"zed_left": "shoulder", "realsense": "wrist", "zed_mini": "wrist"}
START_STATES = ("reset", "continued")
VIDEO_FOURCC = "MJPG"
ABRUPT_FRAME_DIFF = 25.0       # mean |gray difference| (0-255, 1/4-res) between consecutive new frames above which the frame
                               # is a glitch, not motion (2026-12-08: ZED frames arrive shifted or row-streaked over a bad link)
GARBLED_ABRUPT_SHARE = 0.02    # abrupt frames above this share of the steps AND at least GARBLED_MIN_ABRUPT of them: the
GARBLED_MIN_ABRUPT = 12        # stream was garbled, not a one-off (clean cube demos: 0-8 abrupt frames; garbled: 37-103)


def stream_garbled(abrupt: int, n_frames: int) -> bool:
    return abrupt >= GARBLED_MIN_ABRUPT and abrupt > GARBLED_ABRUPT_SHARE * max(int(n_frames), 1)


def frame_signature(rgb: np.ndarray) -> np.ndarray:
    """Quarter-resolution gray image (float32) for cheap frame-to-frame comparison."""
    return np.asarray(rgb, dtype=np.float32)[::4, ::4].mean(axis=2)
VIDEO_EXT = ".avi"

FrameSource = Callable[[], Dict[str, Dict[str, Any]]]   # -> {camera: {"rgb": HxWx3 uint8, "timestamp": float}}


def git_sha(repo: Optional[str] = None) -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo or os.path.dirname(os.path.abspath(__file__)),
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def new_episode_id(now: Optional[float] = None) -> str:
    return datetime.fromtimestamp(now or time.time()).strftime("ep_%Y%m%d_%H%M%S_") + secrets.token_hex(2)


def _quat_of(T: np.ndarray) -> np.ndarray:
    """4x4 pose -> quaternion xyzw (local copy so the recorder imports nothing from robot.py)."""
    R = T[:3, :3]
    tr = float(np.trace(R))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w], dtype=float)
    return q / np.linalg.norm(q)


def _resize(rgb: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    h, w = rgb.shape[:2]
    if (w, h) == tuple(size):
        return rgb
    import cv2
    return cv2.resize(rgb, (int(size[0]), int(size[1])), interpolation=cv2.INTER_AREA)


class _Video:
    """One MJPEG .avi per camera, one frame per step (OpenCV's bundled ffmpeg has no H.264 encoder on nt-box;
    the conversion step re-encodes)."""

    def __init__(self, path: str, size: Tuple[int, int], fps: float) -> None:
        import cv2
        self.path, self.size = path, (int(size[0]), int(size[1]))
        self._w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*VIDEO_FOURCC), float(fps), self.size)
        if not self._w.isOpened():
            raise RuntimeError(f"cannot open video writer {path} ({VIDEO_FOURCC} {self.size} @ {fps:g})")
        self.frames = 0

    def write(self, rgb: np.ndarray) -> None:
        import cv2
        self._w.write(cv2.cvtColor(np.ascontiguousarray(_resize(rgb, self.size)), cv2.COLOR_RGB2BGR))
        self.frames += 1

    def close(self) -> None:
        self._w.release()


class EpisodeRecorder:
    """Records episodes from a robot (``get_state()``) and a frame source into ``root``.

    ``frame_source`` returns ``{camera: {"rgb", "timestamp"}}`` keyed by recording names (shoulder / wrist); see
    :func:`frames_from_cameras` and :func:`frames_from_sim`. ``camera_sizes`` fixes each video's size.
    One episode at a time; :meth:`start` / :meth:`stop` / :meth:`discard` may be called from any thread."""

    def __init__(self, root: str = DEFAULT_ROOT, robot=None, frame_source: Optional[FrameSource] = None, hz: float = 30.0,
                 camera_sizes: Optional[Dict[str, Sequence[int]]] = None, source: str = "teleop", backend: str = "real",
                 extra_meta: Optional[Dict[str, Any]] = None, verbose: bool = True) -> None:
        if hz <= 0:
            raise ValueError("hz must be positive")
        self.root = os.path.abspath(root)
        self.robot, self.frame_source, self.hz = robot, frame_source, float(hz)
        self.camera_sizes = {k: (int(v[0]), int(v[1])) for k, v in (camera_sizes or DEFAULT_RECORD_SIZES).items()}
        self.source, self.backend = source, backend
        self.extra_meta = dict(extra_meta or {})
        self.verbose = verbose
        self._lock = threading.RLock()
        self._cmd: Dict[str, Any] = {"ee_pose": None, "q": None, "gripper": None, "grasp": None, "t": None}
        self._control = CONTROL_CODES["none"]
        self._clutch = -1                      # teleop grip state at the last servo tick: 1 clutched, 0 not, -1 unknown
        self._ep: Optional[_Episode] = None
        self._thread: Optional[threading.Thread] = None
        self._reset_pending = True           # a homing move since the last episode -> the next start is a "reset"
        self.episodes: List[Dict[str, Any]] = []   # summaries of the episodes stopped so far

    # ----- controller side -----------------------------------------------------------------
    def set_command(self, ee_pose: Optional[np.ndarray] = None, q: Optional[Sequence[float]] = None,
                    gripper: Optional[float] = None, grasp: Optional[bool] = None) -> None:
        """Latest command from the controller thread (any subset; a Cartesian target clears a joint one and vice
        versa). Cheap: a dict update under a lock, no I/O."""
        with self._lock:
            now = time.time()
            if ee_pose is not None:
                self._cmd["ee_pose"], self._cmd["q"], self._cmd["t"] = np.array(ee_pose, dtype=float), None, now
            if q is not None:
                self._cmd["q"], self._cmd["ee_pose"], self._cmd["t"] = np.asarray(q, dtype=float).reshape(7), None, now
            if gripper is not None:
                self._cmd["gripper"], self._cmd["grasp"] = float(gripper), (None if grasp is None else bool(grasp))
                self._cmd["t_grip"] = now
                if self._ep is not None:
                    self._ep.event("gripper", width=float(gripper), grasp=grasp, t=now)

    def set_control(self, who: str) -> None:
        """Who commands the arm from now on ("policy" / "human" / "none"): stamped on every step sampled until the
        next call and logged as a ``control`` event in the running episode (a takeover and its hand-back)."""
        code = CONTROL_CODES[who]
        with self._lock:
            changed = code != self._control
            self._control = code
            if changed and self._ep is not None:
                self._ep.event("control", who=who)

    def set_clutch(self, clutched: bool) -> None:
        """Teleop's clutch (side grip) state, stamped on every step sampled until the next call: the converter cuts the
        unclutched pauses (``--trim-clutch``). Cheap: one int under the lock."""
        with self._lock:
            self._clutch = 1 if clutched else 0

    @property
    def control(self) -> str:
        return CONTROL_NAMES[self._control]

    def mark_reset(self) -> None:
        """The arm was homed: the next episode starts from a clean reset (unless start() says otherwise)."""
        with self._lock:
            self._reset_pending = True

    def event(self, kind: str, **data: Any) -> None:
        with self._lock:
            if self._ep is not None:
                self._ep.event(kind, **data)

    # ----- episode control -------------------------------------------------------------------
    @property
    def recording(self) -> bool:
        return self._ep is not None

    def status(self) -> Dict[str, Any]:
        with self._lock:
            ep = self._ep
            if ep is None:
                return {"recording": False, "episodes": len(self.episodes), "root": self.root}
            return {"recording": True, "episode": ep.id, "task": ep.meta["task"], "steps": ep.n, "seconds": round(time.time() - ep.t0, 1),
                    "late_ticks": ep.late, "root": self.root}

    def start(self, task: str, subtask: Optional[str] = None, start_state: Optional[str] = None, note: Optional[str] = None,
              source: Optional[str] = None, extra: Optional[Dict[str, Any]] = None) -> str:
        """Begin an episode; returns its directory. ``start_state`` defaults to "reset" if the arm was homed since the
        last episode (``mark_reset``), else "continued" (the previous subtask's end state is this one's start)."""
        if not task or not str(task).strip():
            raise ValueError("an episode needs a task (language instruction)")
        if start_state is not None and start_state not in START_STATES:
            raise ValueError(f"start_state must be one of {START_STATES}, got {start_state!r}")
        with self._lock:
            if self._ep is not None:
                raise RuntimeError(f"already recording {self._ep.id}; stop() or discard() it first")
            if start_state is None:
                start_state = "reset" if self._reset_pending else "continued"
            self._reset_pending = False
            meta = {"format": FORMAT, "task": str(task).strip(), "subtask": subtask, "source": source or self.source,
                    "start_state": start_state, "note": note, "backend": self.backend, "hz": self.hz,
                    "control_start": CONTROL_NAMES[self._control],
                    "git_sha": git_sha(), "robot": type(self.robot).__name__ if self.robot is not None else None,
                    **self.extra_meta, **(extra or {})}
            ep = _Episode(self.root, meta, self.camera_sizes, self.hz)
            self._ep = ep
            self._thread = threading.Thread(target=self._loop, args=(ep,), daemon=True, name="episode-recorder")
            self._thread.start()
        if self.verbose:
            print(f"[recorder] REC {ep.id}: {meta['task']!r}" + (f" / {subtask}" if subtask else "") + f" ({start_state}) -> {ep.dir}")
        return ep.dir

    def stop(self, success: Optional[bool] = None, note: Optional[str] = None, reason: str = "operator") -> Dict[str, Any]:
        """End the episode, write steps.npz and meta.json; returns the summary (also kept in ``episodes``)."""
        with self._lock:
            ep, self._ep = self._ep, None
            th, self._thread = self._thread, None
        if ep is None:
            raise RuntimeError("not recording")
        if th is not None:
            th.join(timeout=max(2.0, 3.0 / self.hz))
        summary = ep.finish(success=success, note=note, reason=reason)
        with self._lock:
            self.episodes.append(summary)
        if self.verbose:
            print(f"[recorder] saved {ep.id}: {summary['n_steps']} steps, {summary['seconds']:.1f} s, "
                  f"success={summary['success']}, cameras {summary['cameras']} -> {ep.dir}")
        return summary

    def discard(self) -> Optional[str]:
        """Drop the running episode and delete its directory (a false start). Returns the id, None if idle."""
        with self._lock:
            ep, self._ep = self._ep, None
            th, self._thread = self._thread, None
        if ep is None:
            return None
        if th is not None:
            th.join(timeout=max(2.0, 3.0 / self.hz))
        ep.delete()
        if self.verbose:
            print(f"[recorder] discarded {ep.id}")
        return ep.id

    def close(self) -> None:
        if self._ep is not None:
            self.stop(success=None, reason="close")

    # ----- sampler -----------------------------------------------------------------------------
    def _snapshot_cmd(self, now: float) -> Dict[str, Any]:
        with self._lock:
            c = dict(self._cmd)
            c["control"] = self._control
            c["clutch"] = self._clutch
        c["age"] = math.nan if c.get("t") is None else now - c["t"]
        return c

    def _loop(self, ep: "_Episode") -> None:
        dt = 1.0 / self.hz
        next_t = time.perf_counter()
        while self._ep is ep:
            t_tick = time.perf_counter()
            try:
                st = self.robot.get_state() if self.robot is not None else {}
                frames = self.frame_source() if self.frame_source is not None else {}
                ep.append(st, frames, self._snapshot_cmd(time.time()))
            except Exception as exc:  # noqa: BLE001 - a sampler error must not kill the controller; it is logged
                ep.event("recorder_error", error=f"{type(exc).__name__}: {str(exc)[:200]}")
            ep.tick_ms.append((time.perf_counter() - t_tick) * 1000.0)
            next_t += dt
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                ep.late += 1
                next_t = time.perf_counter()


class _Episode:
    """Buffers one episode and writes it out."""

    def __init__(self, root: str, meta: Dict[str, Any], camera_sizes: Dict[str, Tuple[int, int]], hz: float) -> None:
        self.t0 = time.time()
        self.id = new_episode_id(self.t0)
        self.dir = os.path.join(root, self.id)
        os.makedirs(self.dir, exist_ok=False)
        self.meta = dict(meta, episode_id=self.id, t_start=self.t0, t_start_iso=datetime.fromtimestamp(self.t0).isoformat(timespec="seconds"))
        self.camera_sizes, self.hz = camera_sizes, hz
        self.n = 0
        self.late = 0
        self.tick_ms: List[float] = []
        self.cols: Dict[str, List[Any]] = {k: [] for k in ("t", "t_robot", "q", "dq", "ee_pos", "ee_quat", "gripper_width", "f_ext",
                                                            "has_errors", "cmd_ee_pos", "cmd_ee_quat", "cmd_q", "cmd_gripper",
                                                            "cmd_grasp", "cmd_age_s", "control", "clutch")}
        self.frame_ts: Dict[str, List[float]] = {}
        self.frame_new: Dict[str, List[bool]] = {}
        self._videos: Dict[str, _Video] = {}
        self._last_ts: Dict[str, float] = {}
        self._last_rgb: Dict[str, np.ndarray] = {}
        self._last_sig: Dict[str, np.ndarray] = {}
        self.abrupt: Dict[str, int] = {}            # per camera: new frames that jumped (glitch / garbled stream)
        self._events = open(os.path.join(self.dir, "events.jsonl"), "w")
        self._ev_lock = threading.Lock()
        self.errors_seen: List[str] = []

    def event(self, kind: str, **data: Any) -> None:
        rec = {"t": data.pop("t", None) or time.time(), "step": self.n, "kind": kind, **data}
        with self._ev_lock:
            if not self._events.closed:
                self._events.write(json.dumps(rec, default=_jsonable) + "\n")

    def append(self, st: Dict[str, Any], frames: Dict[str, Dict[str, Any]], cmd: Dict[str, Any]) -> None:
        now = time.time()
        nan3, nan4, nan7 = np.full(3, np.nan), np.full(4, np.nan), np.full(7, np.nan)
        c = self.cols
        c["t"].append(now)
        c["t_robot"].append(float(st.get("robot_time", math.nan)))
        c["q"].append(np.asarray(st["q"], dtype=float).reshape(7) if st.get("q") is not None else nan7)
        c["dq"].append(np.asarray(st["dq"], dtype=float).reshape(7) if st.get("dq") is not None else nan7)
        if st.get("ee_pose") is not None:
            T = np.asarray(st["ee_pose"], dtype=float)
            c["ee_pos"].append(T[:3, 3].copy())
            c["ee_quat"].append(_quat_of(T))
        else:
            c["ee_pos"].append(np.asarray(st.get("ee_pos", nan3), dtype=float))
            c["ee_quat"].append(np.asarray(st.get("ee_quat", nan4), dtype=float))
        w = st.get("gripper_width")
        c["gripper_width"].append(math.nan if w is None else float(w))
        f = st.get("f_ext")
        c["f_ext"].append(nan3 if f is None else np.asarray(f, dtype=float).reshape(-1)[:3])
        has = bool(st.get("has_errors", False))
        c["has_errors"].append(has)
        if has:
            err = str(st.get("errors", ""))
            if err not in self.errors_seen:
                self.errors_seen.append(err)
                self.event("robot_error", errors=err)
        T = cmd.get("ee_pose")
        c["cmd_ee_pos"].append(nan3 if T is None else np.asarray(T, dtype=float)[:3, 3].copy())
        c["cmd_ee_quat"].append(nan4 if T is None else _quat_of(np.asarray(T, dtype=float)))
        q = cmd.get("q")
        c["cmd_q"].append(nan7 if q is None else np.asarray(q, dtype=float).reshape(7))
        g = cmd.get("gripper")
        c["cmd_gripper"].append(math.nan if g is None else float(g))
        gr = cmd.get("grasp")
        c["cmd_grasp"].append(-1 if g is None else (1 if gr else 0))
        c["cmd_age_s"].append(float(cmd.get("age", math.nan)))
        c["control"].append(int(cmd.get("control", 0)))
        c["clutch"].append(int(cmd.get("clutch", -1)))
        # cameras: every known camera gets one video frame per step; a camera without a new frame repeats its last
        for name, fr in frames.items():
            if name not in self._videos:
                size = self.camera_sizes.get(name) or (int(fr["rgb"].shape[1]), int(fr["rgb"].shape[0]))
                self._videos[name] = _Video(os.path.join(self.dir, name + VIDEO_EXT), size, self.hz)
                self.frame_ts[name], self.frame_new[name] = [math.nan] * self.n, [False] * self.n
                self.meta.setdefault("cameras", {})[name] = {"file": name + VIDEO_EXT, "width": size[0], "height": size[1],
                                                               "native": [int(fr["rgb"].shape[1]), int(fr["rgb"].shape[0])],
                                                               "fourcc": VIDEO_FOURCC}
            ts = float(fr.get("timestamp", now))
            new = ts != self._last_ts.get(name)
            if new:
                sig = frame_signature(fr["rgb"])
                prev = self._last_sig.get(name)
                if prev is not None and prev.shape == sig.shape and float(np.abs(sig - prev).mean()) > ABRUPT_FRAME_DIFF:
                    self.abrupt[name] = self.abrupt.get(name, 0) + 1
                self._last_sig[name] = sig
            self._last_ts[name], self._last_rgb[name] = ts, fr["rgb"]
            self.frame_ts[name].append(ts)
            self.frame_new[name].append(new)
        for name, vid in self._videos.items():
            if name not in frames:                     # a camera that skipped this tick: repeat its last frame
                self.frame_ts[name].append(self._last_ts.get(name, math.nan))
                self.frame_new[name].append(False)
            rgb = self._last_rgb.get(name)
            if rgb is not None:
                vid.write(rgb)
        self.n += 1

    def finish(self, success: Optional[bool], note: Optional[str], reason: str) -> Dict[str, Any]:
        t_end = time.time()
        for vid in self._videos.values():
            vid.close()
        with self._ev_lock:
            self._events.close()
        arrays: Dict[str, np.ndarray] = {}
        for k, v in self.cols.items():
            if k in ("has_errors",):
                arrays[k] = np.asarray(v, dtype=bool)
            elif k in ("cmd_grasp", "control", "clutch"):
                arrays[k] = np.asarray(v, dtype=np.int8)
            else:
                arrays[k] = np.asarray(v, dtype=np.float64) if v else np.zeros((0,))
        for name in self._videos:
            arrays[f"frame_ts_{name}"] = np.asarray(self.frame_ts[name], dtype=np.float64)
            arrays[f"frame_new_{name}"] = np.asarray(self.frame_new[name], dtype=bool)
        np.savez_compressed(os.path.join(self.dir, "steps.npz"), **arrays)
        tick = np.asarray(self.tick_ms) if self.tick_ms else np.zeros(1)
        self.meta.update({
            "success": success, "end_reason": reason, "t_end": t_end, "n_steps": self.n, "seconds": round(t_end - self.t0, 3),
            "effective_hz": round(self.n / max(t_end - self.t0, 1e-9), 2), "late_ticks": self.late,
            "tick_ms": {"mean": round(float(tick.mean()), 2), "max": round(float(tick.max()), 2)},
            "fresh_frame_ratio": {name: round(float(np.mean(self.frame_new[name])), 3) if self.n else 0.0 for name in self._videos},
            "abrupt_frames": {name: int(self.abrupt.get(name, 0)) for name in self._videos},
            "robot_errors": self.errors_seen,
            "control_codes": CONTROL_CODES, "interventions": control_segments(arrays["control"], CORRECTION_CODES),
        })
        self.meta["human_steps"] = int(np.sum(arrays["control"] == CONTROL_CODES["human"]))
        self.meta["expert_steps"] = int(np.sum(arrays["control"] == CONTROL_CODES["expert"]))
        if note:
            self.meta["note"] = (self.meta.get("note") + " | " if self.meta.get("note") else "") + note
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(self.meta, f, indent=1, default=_jsonable)
        return {"episode_id": self.id, "dir": self.dir, "n_steps": self.n, "seconds": self.meta["seconds"], "success": success,
                "task": self.meta["task"], "subtask": self.meta.get("subtask"), "start_state": self.meta["start_state"],
                "cameras": sorted(self._videos), "late_ticks": self.late,
                "fresh_frame_ratio": self.meta.get("fresh_frame_ratio", {}), "abrupt_frames": self.meta.get("abrupt_frames", {})}

    def delete(self) -> None:
        import shutil
        for vid in self._videos.values():
            vid.close()
        with self._ev_lock:
            self._events.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def control_segments(control: np.ndarray, code) -> List[Tuple[int, int]]:
    """[start, end) step ranges where the ``control`` column equals ``code`` (an int or a tuple of codes: the takeovers
    of an episode, human and/or expert)."""
    c = np.isin(np.asarray(control).reshape(-1), np.atleast_1d(code))
    if not c.size:
        return []
    edges = np.flatnonzero(np.diff(np.concatenate([[False], c, [False]]).astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


# ------------------------------------------------------------------------------------------
# frame sources
# ------------------------------------------------------------------------------------------
def frames_from_cameras(cameras, camera_map: Optional[Dict[str, str]] = None, lock: Optional[threading.Lock] = None) -> FrameSource:
    """``cameras.Cameras`` (adapter names zed_left / realsense / zed_mini) -> recording names. ``lock`` serialises the
    adapter reads with another consumer (the robot server's ``frames`` op)."""
    cmap = dict(camera_map or REAL_CAMERA_MAP)

    def source() -> Dict[str, Dict[str, Any]]:
        if lock is not None:
            with lock:
                raw = cameras.get_frames()
        else:
            raw = cameras.get_frames()
        return {cmap[k]: v for k, v in raw.items() if k in cmap}
    return source


def frames_from_sim(robot, names: Sequence[str] = ("shoulder", "wrist"), sizes: Optional[Dict[str, Sequence[int]]] = None,
                    lock: Optional[threading.Lock] = None) -> FrameSource:
    """MuJoCo SimRobot renders (``robot.render(camera, width, height)``)."""
    sizes = {k: tuple(v) for k, v in (sizes or DEFAULT_RECORD_SIZES).items()}

    def source() -> Dict[str, Dict[str, Any]]:
        out = {}
        for name in names:
            w, h = sizes.get(name, (640, 480))
            if lock is not None:
                with lock:
                    rgb = robot.render(name, width=int(w), height=int(h))
            else:
                rgb = robot.render(name, width=int(w), height=int(h))
            out[name] = {"rgb": rgb, "timestamp": time.time()}
        return out
    return source


# ------------------------------------------------------------------------------------------
# reading back
# ------------------------------------------------------------------------------------------
def list_episodes(root: str) -> List[str]:
    """Episode directories under ``root`` (those with a meta.json), oldest first."""
    if not os.path.isdir(root):
        return []
    out = [os.path.join(root, d) for d in sorted(os.listdir(root)) if os.path.isfile(os.path.join(root, d, "meta.json"))]
    return out


def load_episode(path: str) -> Dict[str, Any]:
    """{"meta": dict, "steps": {name: ndarray}, "events": [dict], "dir": path}."""
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    with np.load(os.path.join(path, "steps.npz")) as z:
        steps = {k: z[k] for k in z.files}
    events: List[Dict[str, Any]] = []
    ev_path = os.path.join(path, "events.jsonl")
    if os.path.exists(ev_path):
        with open(ev_path) as f:
            events = [json.loads(line) for line in f if line.strip()]
    return {"meta": meta, "steps": steps, "events": events, "dir": path}


def read_video(path: str):
    """Yield RGB frames (H x W x 3 uint8) of an episode video."""
    import cv2
    cap = cv2.VideoCapture(path)
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                return
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def summarize(ep: Dict[str, Any]) -> str:
    m, s = ep["meta"], ep["steps"]
    n = int(m.get("n_steps", 0))
    moving = ""
    if n and "dq" in s and s["dq"].size:
        speed = np.nanmax(np.abs(s["dq"]), axis=1)
        active = int(np.sum(speed > 0.02))
        moving = f", {active} steps moving (>0.02 rad/s)"
    cams = ", ".join(f"{k} {v['width']}x{v['height']} fresh {m.get('fresh_frame_ratio', {}).get(k, 0):.0%}" for k, v in m.get("cameras", {}).items())
    return (f"{m.get('episode_id')}: {m.get('task')!r}" + (f" / {m['subtask']}" if m.get("subtask") else "") +
            f" [{m.get('source')}, {m.get('start_state')}] success={m.get('success')} {n} steps / {m.get('seconds')} s "
            f"@ {m.get('effective_hz')} Hz{moving}; cameras: {cams or 'none'}; late ticks {m.get('late_ticks')}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="List / summarise recorded episodes")
    ap.add_argument("root", nargs="?", default=DEFAULT_ROOT)
    ap.add_argument("--events", action="store_true", help="also print each episode's events")
    args = ap.parse_args()
    eps = list_episodes(args.root)
    if not eps:
        print(f"no episodes under {args.root}")
    for d in eps:
        ep = load_episode(d)
        print(summarize(ep))
        if args.events:
            for e in ep["events"]:
                print("   ", json.dumps(e))
