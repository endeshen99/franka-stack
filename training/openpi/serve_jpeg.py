#!/usr/bin/env python3
"""Serve a pi05 checkpoint like openpi's scripts/serve_policy.py, accepting JPEG-encoded images.

The bench's ``openpi_jpeg`` policy (franka_bench/pipelined.py) sends the two 224x224 images as JPEG bytes (15-25 kB
each) instead of raw uint8 arrays (150 kB each): over nt-box's Wi-Fi uplink that is the difference between a
0.3 s and a 1.5 s request. Any observation value that is ``bytes`` is decoded to an RGB uint8 array before the
policy's own input transforms run; raw arrays pass through unchanged, so the plain ``openpi`` policy still works.

    cd $FS/openpi && uv run python $FS/franka-stack-training/openpi/serve_jpeg.py --config <train config> --dir <checkpoint dir> [--port 8000]

training/openpi/serve_finetuned.sh uses this when JPEG=1.
"""
from __future__ import annotations

import argparse
import io
import logging
from typing import Any, Dict


def decode_jpeg(data: bytes):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(bytes(data))).convert("RGB"), dtype=np.uint8)


def decode_observation(obs: Dict[str, Any]) -> Dict[str, Any]:
    """JPEG bytes -> RGB arrays; everything else untouched."""
    return {k: decode_jpeg(v) if isinstance(v, (bytes, bytearray)) else v for k, v in obs.items()}


class JpegDecodingPolicy:
    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(getattr(self._inner, "metadata", {}) or {}) | {"accepts_jpeg": True}

    def infer(self, obs: Dict[str, Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return self._inner.infer(decode_observation(obs), *args, **kwargs)

    def reset(self) -> None:
        reset = getattr(self._inner, "reset", None)
        if callable(reset):
            reset()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--default-prompt", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    from openpi.policies import policy_config as _policy_config
    from openpi.serving import websocket_policy_server
    from openpi.training import config as _config
    policy = JpegDecodingPolicy(_policy_config.create_trained_policy(_config.get_config(a.config), a.dir, default_prompt=a.default_prompt))
    logging.info("serving %s from %s on port %d (JPEG images accepted)", a.config, a.dir, a.port)
    websocket_policy_server.WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=a.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
