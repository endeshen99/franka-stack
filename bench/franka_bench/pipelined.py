"""Pipelined chunk execution and a JPEG transport for the openpi policy.

Why (2026-12-06 arm trials of run 3): the rollout plays 8 of each 15-step chunk and then blocks on the next
inference. Over nt-box's Wi-Fi uplink (about 2 Mbit/s, 140 ms round trip) the two 224x224 raw images of a request
take over a second to upload, so every chunk was half a second of motion followed by nearly three seconds of
standstill, and each new chunk was planned from a pose the arm had already left. Two fixes, independent of the policy:

``PipelinedPolicy`` wraps any inspect-robots policy. It keeps one inference in flight in a background thread while
the current chunk is still being played, and when it is asked for actions it returns the newest chunk *from the
action that matches the wall clock*: a chunk planned from the observation at time t0 and arriving L seconds later
starts at row round(L * hz). The arm never waits for the network as long as inference takes less than one chunk
(15 steps at 15 Hz = 1 s); beyond that it holds the last target and counts the starvation in the chunk meta.
It declares ``replan_interval`` 2 so the harness's default action manager asks again every two steps, and snaps the
gripper column to open or closed (the demos only ever commanded those; see ``_snap_gripper``).

``openpi_jpeg`` is the openpi policy with the images sent as JPEG bytes (about 15-25 kB each instead of 150 kB raw)
to a server started with ``training/openpi/serve_jpeg.py``, which decodes them before the policy's own transforms.
Use both:  arc run cube_pick -p pipelined -P inner=openpi_jpeg host=127.0.0.1 port=8000 -e franka_joint_real ...
"""
from __future__ import annotations

import dataclasses
import io
import threading
import time
from typing import Any, Callable, Dict, Optional

import numpy as np
from inspect_robots.policy import PolicyConfig
from inspect_robots.registry import resolve
from inspect_robots.scene import Scene
from inspect_robots.types import Action, ActionChunk, Observation

DEFAULT_HZ = 15.0
JPEG_QUALITY = 85


# --------------------------------------------------------------------------------------------------------------
# JPEG transport for the openpi websocket policy
# --------------------------------------------------------------------------------------------------------------
def encode_jpeg(rgb: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def decode_jpeg(data: bytes) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(bytes(data))).convert("RGB"), dtype=np.uint8)


def jpeg_infer(cfg: Any, quality: int = JPEG_QUALITY) -> Callable[[Dict[str, Any]], Dict[str, Any]]:  # pragma: no cover - network
    """The openpi adapter's transport with JPEG images: resize-with-pad as upstream, then encode."""
    from openpi_client import image_tools, websocket_client_policy
    client = websocket_client_policy.WebsocketClientPolicy(host=cfg.host, port=cfg.port, api_key=cfg.api_key)

    def infer(observation: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(observation)
        for key in ("observation/exterior_image_1_left", "observation/wrist_image_left"):
            payload[key] = encode_jpeg(image_tools.resize_with_pad(np.asarray(payload[key]), cfg.resize_px, cfg.resize_px), quality)
        return client.infer(payload)

    return infer


def openpi_jpeg(*, jpeg_quality: int = JPEG_QUALITY, **kwargs: Any):
    """Registry factory (entry point ``openpi_jpeg``): the openpi policy over the JPEG transport; same ``-P`` keys
    as ``openpi`` (host, port, action_horizon, replan_interval, resize_px, ...) plus ``jpeg_quality``."""
    from inspect_robots_franka.config import OpenpiConfig
    from inspect_robots_franka.policy import OpenpiPolicy
    cfg = OpenpiConfig.from_kwargs(**kwargs)
    return OpenpiPolicy(cfg, infer_fn=jpeg_infer(cfg, jpeg_quality))


# --------------------------------------------------------------------------------------------------------------
# Pipelined execution
# --------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class _Plan:
    chunk: ActionChunk
    t_obs: float          # clock time of the observation the chunk was planned from
    latency_s: float      # wall time of the inference
    t_ref: float = 0.0    # row 0 of the chunk is at this clock time: t_obs, plus the time the arm stood waiting for it

    def __post_init__(self) -> None:
        self.t_ref = self.t_obs


GRIPPER_COL = 7


def _snap_gripper(data) -> np.ndarray:
    """Copy of an 8-D action with the gripper column snapped to fully open (1) or fully closed (0).

    The demos only ever commanded those two (grasp or open); a regressed in-between value such as 0.7 would part-open
    the fingers from the cube's 33 mm to 56 mm and drop it (2026-12-09 arm round: 12 of 474 steps). Other action
    widths pass through unchanged."""
    out = np.array(data, dtype=float, copy=True)
    if out.ndim == 1 and out.shape[0] == GRIPPER_COL + 1:
        out[GRIPPER_COL] = 1.0 if out[GRIPPER_COL] >= 0.5 else 0.0
    return out


class PipelinedPolicy:
    """Keep one inference in flight; serve the newest chunk from the row that matches the wall clock."""

    def __init__(self, inner: Any, *, replan_interval: int = 2, hz: Optional[float] = None,
                 clock: Optional[Callable[[], float]] = None) -> None:
        if not isinstance(replan_interval, int) or isinstance(replan_interval, bool) or replan_interval < 1:
            raise ValueError("replan_interval must be a positive integer")
        self.inner = inner
        self.hz = hz
        self._clock = clock or time.monotonic
        self.info = dataclasses.replace(inner.info, name=f"{inner.info.name}+pipelined")
        self.config = PolicyConfig(action_horizon=inner.config.action_horizon, replan_interval=replan_interval,
                                   temperature=getattr(inner.config, "temperature", None))
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._pending: Optional[_Plan] = None       # finished in the background, not yet served
        self._error: Optional[BaseException] = None
        self._plan: Optional[_Plan] = None          # the chunk being played
        self.starved = 0                            # calls that found no future row in the newest chunk
        self.inferences = 0
        self.offsets: list[int] = []                # row offset at every swap, for the transcript / tests

    # ----- delegation: bind, bind_task, on_trial_*, transcript, close ... go to the wrapped policy -----
    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def reset(self, scene: Scene) -> None:
        self._join()
        self.inner.reset(scene)
        with self._lock:
            self._pending, self._error, self._plan = None, None, None
        self.starved, self.inferences, self.offsets = 0, 0, []

    def close(self) -> None:
        self._join()
        close = getattr(self.inner, "close", None)
        if callable(close):
            close()

    # ----- the background inference -----
    def _infer(self, observation: Observation, t_obs: float) -> None:
        try:
            started = self._clock()
            chunk = self.inner.act(observation)
            plan = _Plan(chunk, t_obs, self._clock() - started)
            with self._lock:
                self._pending = plan
        except BaseException as exc:  # noqa: BLE001 - surfaced on the next act()
            with self._lock:
                self._error = exc

    def _start(self, observation: Observation) -> None:
        self._thread = threading.Thread(target=self._infer, args=(observation, self._clock()), daemon=True, name="pipelined-infer")
        self._thread.start()

    def _in_flight(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _join(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def _take_pending(self) -> bool:
        """Swap a finished background chunk in; raise what the inference raised."""
        with self._lock:
            err, plan, self._error, self._pending = self._error, self._pending, None, None
        if err is not None:
            raise err
        if plan is None:
            return False
        self._plan = plan
        self.inferences += 1
        return True

    def _hz(self) -> float:
        hz = self.hz or (self._plan.chunk.control_hz if self._plan is not None else None)
        return float(hz) if hz else DEFAULT_HZ

    def _offset(self, now: float) -> int:
        return int(round((now - self._plan.t_ref) * self._hz()))

    def _wait(self) -> bool:
        """Block for the inference in flight (the arm holds still meanwhile) and swap its chunk in with the clock
        shifted by the wait: the rows the arm did not move through are not skipped."""
        t = self._clock()
        self._join()
        waited = self._clock() - t
        if self._take_pending():
            self._plan.t_ref += waited
            return True
        return False

    # ----- the policy protocol -----
    def act(self, observation: Observation) -> ActionChunk:
        fresh = self._take_pending()
        if self._plan is None:                              # the first chunk of a trial: nothing to play yet, wait
            if not self._in_flight():
                self._start(observation)
            fresh = self._wait()
        if not self._in_flight():                           # keep exactly one inference going, from the newest observation
            self._start(observation)
        now = self._clock()
        offset = self._offset(now)
        n = len(self._plan.chunk)
        if offset >= n and self._in_flight():               # out of future rows: the next chunk is the only way forward
            fresh = self._wait() or fresh
            now = self._clock()
            offset = self._offset(now)
            n = len(self._plan.chunk)
            if not self._in_flight():
                self._start(observation)
        starved = offset >= n
        if starved:
            self.starved += 1
        offset = max(0, min(offset, n - 1))
        if fresh:
            self.offsets.append(offset)
        rows = list(self._plan.chunk.actions)[offset:]
        meta = {**dict(self._plan.chunk.meta), "pipelined": True, "offset": offset, "starved": starved,
                "inference_s": round(self._plan.latency_s, 3)}
        return ActionChunk(actions=[Action(data=_snap_gripper(a.data)) for a in rows],
                           control_hz=self._plan.chunk.control_hz, terminal=self._plan.chunk.terminal,
                           inference_latency_s=self._plan.latency_s if fresh else None, meta=meta)


def pipelined(*, inner: str = "openpi", replan_interval: int = 2, hz: Optional[float] = None, **kwargs: Any) -> PipelinedPolicy:
    """Registry factory (entry point ``pipelined``): ``-P inner=<policy name> replan_interval=2 <inner's params>``."""
    return PipelinedPolicy(resolve("policy", inner, **kwargs), replan_interval=int(replan_interval), hz=hz)
