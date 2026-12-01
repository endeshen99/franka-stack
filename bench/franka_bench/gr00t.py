"""GR00T N1.7 (DROID checkpoint) as an Inspect Robots policy, talking to NVIDIA's own policy server.

Server (GPU box): ``uv run python gr00t/eval/run_gr00t_server.py --model-path nvidia/GR00T-N1.7-DROID
--embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT --port 5555`` (Isaac-GR00T). Protocol: ZeroMQ REQ/REP, one
msgpack blob per message (msgpack-numpy arrays), request ``{"endpoint": "get_action", "data": {"observation": ...,
"options": None}}``, reply ``[action, info]`` or ``{"error": ...}``. Only pyzmq + msgpack-numpy are needed here.

Observation, as NVIDIA's DROID client (examples/DROID/main_gr00t.py) builds it: two cameras resized-with-pad to
180x320, ``video`` ``{name: (1, T, H, W, 3) uint8}``; ``state`` ``{"eef_9d": xyz + the first two rows of
R_ee @ DROID_EEF_ROTATION_CORRECT, "gripper_position": DROID units (0 open, 1 closed), "joint_position": 7 rad}``
each ``(1, 1, D) float32``; ``language`` ``{key: [[instruction]]}``. The reply's ``joint_position`` (absolute
radians in physical units, as that client applies them directly) and ``gripper_position`` (> 0.5 = closed) become
our 8-D ``joint_pos`` chunk with grip 1 = open; the first ``execution_horizon`` rows are executed, then the policy
is queried again (NVIDIA's client: 15 of 40 at 15 Hz).
"""
from __future__ import annotations

import json
import sys
import time
from typing import Any, Dict, Mapping, Optional

import numpy as np

from inspect_robots.embodiment import EmbodimentInfo
from inspect_robots.policy import PolicyBase, PolicyConfig, PolicyInfo
from inspect_robots.scene import Scene
from inspect_robots.spaces import ActionSemantics, Box, CameraSpec, ObservationSpace
from inspect_robots.types import Action, ActionChunk, Observation

from franka_bench.embodiment import _Q_MAX, _Q_MIN

DROID_EEF_ROTATION_CORRECT = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=np.float64)
RESOLUTION = (180, 320)                                   # (height, width) NVIDIA's DROID client sends
DEFAULT_CAMERAS = ("exterior_cam", "wrist_cam")           # our names (-E camera_names=exterior_cam,wrist_cam)
DROID_VIDEO_KEYS = ("exterior_image_1_left", "wrist_image_left")
DEFAULT_LANGUAGE_KEY = "annotation.language.language_instruction"


def _quat_xyzw_to_matrix(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in np.asarray(q, dtype=float).reshape(4))
    n = x * x + y * y + z * z + w * w
    s = 0.0 if n < 1e-12 else 2.0 / n
    return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def eef_9d(pos, quat_xyzw) -> np.ndarray:
    """DROID's 9-D end-effector state: xyz + rot6d of (R_ee @ DROID_EEF_ROTATION_CORRECT)."""
    R = _quat_xyzw_to_matrix(quat_xyzw) @ DROID_EEF_ROTATION_CORRECT
    return np.concatenate([np.asarray(pos, dtype=float).reshape(3), R[:2, :].reshape(6)]).astype(np.float32)


def resize_with_pad(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """tf.image.resize_with_pad semantics (what the DROID clients use), via PIL."""
    from PIL import Image
    h, w = img.shape[:2]
    scale = min(height / h, width / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    im = Image.fromarray(np.ascontiguousarray(img)).resize((nw, nh), Image.BILINEAR)
    out = np.zeros((height, width, 3), dtype=np.uint8)
    y0, x0 = (height - nh) // 2, (width - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = np.asarray(im)[..., :3]
    return out


class Gr00tClient:
    """Minimal client for Isaac-GR00T's PolicyServer (ZMQ REQ, msgpack-numpy)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5555, timeout_s: float = 15.0,
                 api_token: Optional[str] = None) -> None:
        import msgpack
        import msgpack_numpy
        import zmq
        self._msgpack, self._mnp, self._zmq = msgpack, msgpack_numpy, zmq
        self.host, self.port, self.timeout_s, self.api_token = host, int(port), float(timeout_s), api_token
        self._ctx = zmq.Context.instance()
        self._sock = None
        self._connect()

    def _connect(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
        s = self._ctx.socket(self._zmq.REQ)
        s.setsockopt(self._zmq.LINGER, 0)
        s.setsockopt(self._zmq.RCVTIMEO, int(self.timeout_s * 1000))
        s.setsockopt(self._zmq.SNDTIMEO, int(self.timeout_s * 1000))
        s.connect(f"tcp://{self.host}:{self.port}")
        self._sock = s

    def call(self, endpoint: str, data: Optional[Dict[str, Any]] = None) -> Any:
        req: Dict[str, Any] = {"endpoint": endpoint}
        if data is not None:
            req["data"] = data
        if self.api_token:
            req["api_token"] = self.api_token
        try:
            self._sock.send(self._msgpack.packb(req, default=self._mnp.encode))
            raw = self._sock.recv()
        except self._zmq.error.Again as exc:
            self._connect()
            raise TimeoutError(f"GR00T server at {self.host}:{self.port} did not answer within {self.timeout_s:g} s "
                               f"(endpoint {endpoint!r}; is the tunnel / server up?)") from exc
        if raw == b"ERROR":
            raise RuntimeError("GR00T server error (wrong policy server?)")
        resp = self._msgpack.unpackb(raw, object_hook=self._mnp.decode, raw=False)
        if isinstance(resp, dict) and "error" in resp:
            raise RuntimeError(f"GR00T server error: {resp['error']}")
        return resp

    def ping(self) -> Any:
        return self.call("ping")

    def modality_config(self) -> Dict[str, Dict[str, Any]]:
        """{modality: {"delta_indices": [...], "modality_keys": [...]}} (the server's ModalityConfig objects)."""
        raw = self.call("get_modality_config")
        out: Dict[str, Dict[str, Any]] = {}
        for name, v in (raw or {}).items():
            if isinstance(v, dict) and v.get("__ModalityConfig__"):
                v = json.loads(v["as_json"]) if isinstance(v.get("as_json"), str) else v.get("as_json", {})
            out[str(name)] = dict(v) if isinstance(v, dict) else {}
        return out

    def get_action(self, observation: Dict[str, Any]) -> Dict[str, np.ndarray]:
        resp = self.call("get_action", {"observation": observation, "options": None})
        action = resp[0] if isinstance(resp, (list, tuple)) else resp
        if not isinstance(action, dict):
            raise RuntimeError(f"GR00T server returned {type(action).__name__}, expected an action dict")
        return action

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None


def _joint_box() -> Box:
    low = np.concatenate([_Q_MIN, [0.0]])
    high = np.concatenate([_Q_MAX, [1.0]])
    return Box(shape=(8,), low=low, high=high, semantics=ActionSemantics(
        control_mode="joint_pos", gripper="continuous", frame="base",
        dim_labels=("j1", "j2", "j3", "j4", "j5", "j6", "j7", "grip")))


class Gr00tDroidPolicy(PolicyBase):
    """GR00T-N1.7-DROID through NVIDIA's policy server, on our ``franka_joint`` interface."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5555, execution_horizon: int = 15,
                 timeout_s: float = 15.0, api_token: Optional[str] = None, cameras: str = ",".join(DEFAULT_CAMERAS),
                 image_height: int = RESOLUTION[0], image_width: int = RESOLUTION[1], joints_relative: bool = False,
                 gripper_threshold: float = 0.5, control_hz: float = 15.0, client: Optional[Gr00tClient] = None,
                 name: str = "gr00t_droid") -> None:
        self.host, self.port = host, int(port)
        self.execution_horizon = max(1, int(execution_horizon))
        self.timeout_s, self.api_token = float(timeout_s), api_token
        self.cameras = tuple(c.strip() for c in str(cameras).split(",")) if isinstance(cameras, str) else tuple(cameras)
        if len(self.cameras) != 2:
            raise ValueError(f"cameras must name the exterior and the wrist camera, got {cameras!r}")
        self.image_hw = (int(image_height), int(image_width))
        self.joints_relative = str(joints_relative).lower() in ("1", "true", "yes") if isinstance(joints_relative, str) else bool(joints_relative)
        self.gripper_threshold = float(gripper_threshold)
        self._client = client
        self._modality: Optional[Dict[str, Dict[str, Any]]] = None
        self._instruction = ""
        self._history: Dict[str, list] = {}
        self._checked_first_chunk = False
        self._calls = 0
        self.info = PolicyInfo(
            name=name, action_space=_joint_box(),
            observation_space=ObservationSpace(
                cameras=(CameraSpec(self.cameras[0], 360, 640), CameraSpec(self.cameras[1], 480, 640)),
                state_keys=frozenset({"joint_pos", "eef_pos", "eef_quat"})),
            control_hz=float(control_hz), checkpoint="nvidia/GR00T-N1.7-DROID")
        self.config = PolicyConfig(action_horizon=self.execution_horizon)

    # ----- framework hooks ---------------------------------------------------------------
    def bind(self, embodiment_info: EmbodimentInfo) -> None:
        missing = [c for c in self.cameras if c not in embodiment_info.observation_space.camera_names]
        if missing:
            raise ValueError(f"embodiment has no camera(s) {missing}; run franka_joint with "
                             f"-E camera_names={self.cameras[0]},{self.cameras[1]}")

    def reset(self, scene: Scene) -> None:
        self._instruction = scene.instruction or ""
        self._history = {}
        self._checked_first_chunk = False

    def transcript(self) -> Any:
        return {"server": f"{self.host}:{self.port}", "calls": self._calls, "execution_horizon": self.execution_horizon,
                "modality": self._modality}

    # ----- inference -----------------------------------------------------------------------
    def _ensure_client(self) -> Gr00tClient:
        if self._client is None:
            self._client = Gr00tClient(self.host, self.port, self.timeout_s, self.api_token)
        if self._modality is None:
            try:
                self._modality = self._client.modality_config()
            except Exception as exc:  # noqa: BLE001 - an older server without the endpoint
                print(f"[gr00t_droid] get_modality_config failed ({exc}); using DROID defaults", file=sys.stderr)
                self._modality = {}
        return self._client

    def _video_T(self) -> int:
        d = (self._modality or {}).get("video", {}).get("delta_indices")
        return max(1, len(d)) if d else 1

    def _language_key(self) -> str:
        keys = (self._modality or {}).get("language", {}).get("modality_keys") or []
        return str(keys[0]) if keys else DEFAULT_LANGUAGE_KEY

    def _state_keys(self) -> list:
        keys = (self._modality or {}).get("state", {}).get("modality_keys") or []
        return [str(k) for k in keys] or ["eef_9d", "gripper_position", "joint_position"]

    def build_observation(self, observation: Observation) -> Dict[str, Any]:
        self._ensure_client()                                   # the modality config decides T and the key names
        T = self._video_T()
        video: Dict[str, np.ndarray] = {}
        for our_name, droid_name in zip(self.cameras, DROID_VIDEO_KEYS):
            img = observation.images.get(our_name)
            if img is None:
                raise ValueError(f"observation has no image {our_name!r} (have {list(observation.images)})")
            frame = resize_with_pad(np.asarray(img, dtype=np.uint8), *self.image_hw)
            hist = self._history.setdefault(our_name, [])
            hist.append(frame)
            del hist[:-T]
            frames = ([hist[0]] * (T - len(hist))) + hist          # pad the history with the first frame
            video[droid_name] = np.stack(frames)[None]              # (1, T, H, W, 3)
        st = observation.state
        q8 = np.asarray(st["joint_pos"], dtype=float).reshape(-1)
        q, grip = q8[:7], float(q8[7]) if q8.shape[0] > 7 else 1.0
        sources = {"joint_position": q.astype(np.float32),
                   "gripper_position": np.array([1.0 - min(max(grip, 0.0), 1.0)], dtype=np.float32),   # DROID: 0 open
                   "eef_9d": eef_9d(st["eef_pos"], st["eef_quat"])}
        state = {k: sources[k][None, None, :] for k in self._state_keys() if k in sources}
        return {"video": video, "state": state, "language": {self._language_key(): [[self._instruction]]}}

    def act(self, observation: Observation) -> ActionChunk:
        client = self._ensure_client()
        obs = self.build_observation(observation)
        t0 = time.perf_counter()
        action = client.get_action(obs)
        latency = time.perf_counter() - t0
        self._calls += 1
        if "joint_position" not in action:
            raise RuntimeError(f"GR00T reply has no 'joint_position' (keys: {list(action)})")
        joints = np.asarray(action["joint_position"], dtype=float)
        joints = joints.reshape(-1, joints.shape[-1]) if joints.ndim >= 2 else joints.reshape(1, -1)
        if joints.shape[1] != 7:
            raise RuntimeError(f"GR00T joint_position has {joints.shape[1]} columns, expected 7")
        g = action.get("gripper_position")
        grip = np.asarray(g, dtype=float).reshape(-1) if g is not None else np.zeros(len(joints))
        if grip.shape[0] != joints.shape[0]:
            grip = np.resize(grip, joints.shape[0])
        q_now = np.asarray(observation.state["joint_pos"], dtype=float).reshape(-1)[:7]
        if self.joints_relative:
            joints = q_now[None, :] + joints
        if not self._checked_first_chunk:
            self._checked_first_chunk = True
            jump = float(np.max(np.abs(joints[0] - q_now)))
            print(f"[gr00t_droid] first chunk: {len(joints)} rows, first row is {jump:.3f} rad from the current joints"
                  + (" (large: are the actions relative? -P joints_relative=true)" if jump > 0.5 else ""), file=sys.stderr)
        n = min(self.execution_horizon, len(joints))
        rows = []
        for i in range(n):
            open_ = 0.0 if grip[i] > self.gripper_threshold else 1.0                 # DROID > 0.5 = closed
            rows.append(Action(data=np.concatenate([np.clip(joints[i], _Q_MIN, _Q_MAX), [open_]])))
        return ActionChunk(actions=rows, control_hz=self.info.control_hz, inference_latency_s=latency,
                           meta={"chunk_len": int(len(joints)), "executed": n})

    def close(self) -> None:
        if self._client is not None:
            self._client.close()


def gr00t_droid(**kwargs: Any) -> Gr00tDroidPolicy:
    """Registry factory (entry point ``gr00t_droid``); ``-P host= port= execution_horizon= joints_relative=``."""
    return Gr00tDroidPolicy(**kwargs)
