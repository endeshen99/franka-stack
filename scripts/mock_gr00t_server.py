#!/usr/bin/env python3
"""A stand-in for Isaac-GR00T's PolicyServer (harness venv), for wiring checks without a GPU.

Same protocol (ZMQ REP, msgpack-numpy): endpoints ping, get_modality_config (DROID-shaped), get_action. Prints the
observation it receives (keys, shapes, instruction) and answers a 40-row chunk of ABSOLUTE joint positions equal to
the observed joints plus a drift on j1 (``--j1-per-step`` rad), gripper ``--gripper`` in DROID units (0 open).
Usage: .venv312/bin/python scripts/mock_gr00t_server.py [--port 5555] [--j1-per-step 0.01] [--video-t 1]
"""
import argparse
import json
import time

import msgpack
import msgpack_numpy
import numpy as np
import zmq

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=5555)
ap.add_argument("--horizon", type=int, default=40); ap.add_argument("--j1-per-step", type=float, default=0.01)
ap.add_argument("--gripper", type=float, default=0.0); ap.add_argument("--video-t", type=int, default=1)
ap.add_argument("--latency-s", type=float, default=0.25)
args = ap.parse_args()


def cfg(delta, keys):
    return {"__ModalityConfig__": True, "as_json": json.dumps({"delta_indices": delta, "modality_keys": keys})}


MODALITY = {"video": cfg(list(range(-args.video_t + 1, 1)), ["exterior_image_1_left", "wrist_image_left"]),
            "state": cfg([0], ["eef_9d", "gripper_position", "joint_position"]),
            "action": cfg(list(range(args.horizon)), ["eef_9d", "gripper_position", "joint_position"]),
            "language": cfg([0], ["annotation.language.language_instruction"])}

ctx = zmq.Context()
sock = ctx.socket(zmq.REP)
sock.bind(f"tcp://{args.host}:{args.port}")
print(f"[mock_gr00t] serving on tcp://{args.host}:{args.port} horizon {args.horizon} j1 drift {args.j1_per_step} rad/step", flush=True)
n = 0
while True:
    req = msgpack.unpackb(sock.recv(), object_hook=msgpack_numpy.decode, raw=False)
    ep = req.get("endpoint", "get_action")
    try:
        if ep == "ping":
            resp = {"status": "ok", "message": "mock gr00t"}
        elif ep == "get_modality_config":
            resp = MODALITY
        elif ep == "get_action":
            n += 1
            obs = req["data"]["observation"]
            vid = {k: tuple(np.asarray(v).shape) for k, v in obs.get("video", {}).items()}
            st = {k: (tuple(np.asarray(v).shape), np.round(np.asarray(v).reshape(-1)[:3], 3).tolist()) for k, v in obs.get("state", {}).items()}
            print(f"[mock_gr00t] infer {n}: lang={obs.get('language')} video={vid} state={st}", flush=True)
            q = np.asarray(obs["state"]["joint_position"], dtype=np.float32).reshape(-1)[:7]
            joints = np.repeat(q[None], args.horizon, axis=0)
            joints[:, 0] += args.j1_per_step * np.arange(1, args.horizon + 1)
            time.sleep(args.latency_s)
            action = {"joint_position": joints[None].astype(np.float32),
                      "gripper_position": np.full((1, args.horizon, 1), args.gripper, dtype=np.float32),
                      "eef_9d": np.zeros((1, args.horizon, 9), dtype=np.float32)}
            resp = [action, {}]
        else:
            resp = {"error": f"unknown endpoint {ep!r}"}
    except Exception as exc:  # noqa: BLE001
        resp = {"error": str(exc)}
    sock.send(msgpack.packb(resp, default=msgpack_numpy.encode))
