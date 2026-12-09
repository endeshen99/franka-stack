#!/usr/bin/env python3
"""A stand-in for openpi's policy server (harness venv), for wiring checks without a GPU.

Speaks the openpi websocket protocol (msgpack-numpy; metadata on connect, then obs -> {"actions"}), prints what
the client sends (keys, shapes, prompt) and answers a constant DROID-style chunk: normalised joint velocities
(default 0 on every joint, ``--j1 0.3`` for a visible motion) and gripper 0 (= open in DROID units).
Usage: .venv312/bin/python scripts/mock_openpi_server.py [--port 8000] [--horizon 15] [--j1 0.0] [--gripper 0.0] [--jpeg]
``--jpeg``: decode JPEG-encoded images like training/openpi/serve_jpeg.py does (the bench's openpi_jpeg policy).
"""
import argparse
import io
import time

import numpy as np
import websockets.sync.server as ws_server
from openpi_client import msgpack_numpy

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--horizon", type=int, default=15); ap.add_argument("--j1", type=float, default=0.0)
ap.add_argument("--gripper", type=float, default=0.0, help="DROID units: 0 open, 1 closed")
ap.add_argument("--latency-s", type=float, default=0.3)
ap.add_argument("--jpeg", action="store_true", help="accept JPEG bytes for the images (serve_jpeg.py behaviour)")
args = ap.parse_args()
packer = msgpack_numpy.Packer()


def handler(conn):
    conn.send(packer.pack({"server": "mock_openpi_server", "note": "constant velocity chunk; no model"}))
    n = 0
    for msg in conn:
        obs = msgpack_numpy.unpackb(msg)
        n += 1
        wire = {k: (len(v) if isinstance(v, (bytes, bytearray)) else getattr(v, "nbytes", 0)) for k, v in obs.items() if "image" in k}
        if args.jpeg:
            from PIL import Image
            obs = {k: (np.asarray(Image.open(io.BytesIO(bytes(v))).convert("RGB"), dtype=np.uint8) if isinstance(v, (bytes, bytearray)) else v)
                   for k, v in obs.items()}
        desc = {k: (getattr(v, "shape", None), getattr(v, "dtype", type(v).__name__)) for k, v in obs.items() if k != "prompt"}
        print(f"[mock_openpi] infer {n}: prompt={obs.get('prompt')!r} {desc} wire_bytes={wire}", flush=True)
        time.sleep(args.latency_s)
        actions = np.zeros((args.horizon, 8), dtype=np.float32)
        actions[:, 0] = args.j1
        actions[:, 7] = args.gripper
        conn.send(packer.pack({"actions": actions, "policy_timing": {"infer_ms": args.latency_s * 1000}}))


print(f"[mock_openpi] serving on ws://{args.host}:{args.port} horizon {args.horizon} j1 {args.j1}", flush=True)
with ws_server.serve(handler, args.host, args.port, compression=None, max_size=None) as server:
    server.serve_forever()
