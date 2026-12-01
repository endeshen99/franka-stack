"""RobotLink: JSON-lines TCP client of scripts/robot_server.py (the robot venv process that holds the arm)."""
from __future__ import annotations

import base64
import io
import json
import socket
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


class RobotLinkError(RuntimeError):
    """The server answered ok=false (the error text is the server's)."""


class RobotLink:
    """One connection, one request at a time; ``call(op, **args)`` returns the server's ``result``."""

    def __init__(self, host: str = "127.0.0.1", port: int = 7447, timeout_s: float = 60.0) -> None:
        self.host, self.port, self.timeout_s = host, int(port), float(timeout_s)
        self._sock: Optional[socket.socket] = None
        self._file = None
        self._next_id = 0

    # ----- lifecycle --------------------------------------------------------------------
    @property
    def connected(self) -> bool:
        return self._sock is not None

    def connect(self) -> "RobotLink":
        if self._sock is None:
            try:
                self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            except OSError as exc:
                raise RobotLinkError(
                    f"cannot reach the robot server at {self.host}:{self.port} ({exc}). Start it in the robot venv: "
                    f".venv/bin/python scripts/robot_server.py --backend sim   (or --backend real --robot-run at the station)"
                ) from exc
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._file = self._sock.makefile("rwb")
        return self

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._file.close()
                self._sock.close()
            finally:
                self._sock, self._file = None, None

    # ----- requests ---------------------------------------------------------------------
    def call(self, op: str, **args: Any) -> Any:
        self.connect()
        self._next_id += 1
        req = {"id": self._next_id, "op": op, **_jsonable(args)}
        try:
            self._file.write((json.dumps(req) + "\n").encode("utf-8"))
            self._file.flush()
            line = self._file.readline()
        except OSError as exc:
            self.close()
            raise RobotLinkError(f"robot server connection lost during {op!r}: {exc}") from exc
        if not line:
            self.close()
            raise RobotLinkError(f"robot server closed the connection during {op!r}")
        reply = json.loads(line.decode("utf-8"))
        if not reply.get("ok"):
            raise RobotLinkError(f"{op}: {reply.get('error', 'unknown error')}")
        return reply.get("result")

    def frames(self, cameras: Optional[Sequence[str]] = None,
               sizes: Optional[Dict[str, Tuple[int, int]]] = None, with_depth: bool = False) -> Dict[str, Tuple[np.ndarray, float]]:
        """Decoded RGB frames keyed by camera name, with the capture time; ``sizes[name]`` = (width, height).
        ``with_depth`` asks the server to keep what ``locate`` needs for these frames (the pointing tool)."""
        args: Dict[str, Any] = {}
        if cameras is not None:
            args["cameras"] = list(cameras)
        if with_depth:
            args["with_depth"] = True
        if sizes:
            args["sizes"] = {k: [int(v[0]), int(v[1])] for k, v in sizes.items()}
        raw = self.call("frames", **args)
        out: Dict[str, Tuple[np.ndarray, float]] = {}
        for name, entry in raw.items():
            out[name] = (decode_jpeg(entry["jpeg"]), float(entry.get("ts", 0.0)))
        return out


def decode_jpeg(b64: str) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj
