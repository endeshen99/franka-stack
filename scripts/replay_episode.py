"""Replay a recorded episode's commands open-loop through the robot server: the test that proves the recording.

If the arm reproduces the motion (and the pick), the action labels, timing and scaling in the episode are right;
if not, no training will fix the data. Run this on a handful of episodes before collecting many.

    .venv/bin/python scripts/replay_episode.py data/episodes/ep_...  [--port 7447] [--speed 1.0] [--no-home]

The server (scripts/robot_server.py) does the clamping and pacing: the episode's commands are resampled to the
server's control rate, Cartesian targets go through ``servo_pose`` (teleop / LLM episodes), joint targets through
``servo_joints`` (VLA episodes), gripper commands at their recorded times. MOVES THE ARM when the server holds the
real robot: run only at the station, E-stop in hand, after ``home``. Prints the tracking error against the recorded
measured pose at the end (and per second with --verbose).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recorder import load_episode  # noqa: E402

Call = Callable[..., Any]   # call(op, **args) -> result (the server's JSON-lines ops, or GuardedRobot.dispatch)


class ServerClient:
    """Minimal JSON-lines client for scripts/robot_server.py (no harness dependency)."""

    def __init__(self, host: str, port: int, timeout_s: float = 60.0) -> None:
        self.sock = socket.create_connection((host, port), timeout=timeout_s)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = self.sock.makefile("rwb")
        self.n = 0

    def __call__(self, op: str, **args: Any) -> Any:
        self.n += 1
        self.f.write((json.dumps({"id": self.n, "op": op, **args}) + "\n").encode())
        self.f.flush()
        line = self.f.readline()
        if not line:
            raise RuntimeError("server closed the connection")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "server error"))
        return reply["result"]

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def plan(ep: Dict[str, Any], hz: float) -> List[Dict[str, Any]]:
    """Resample the episode's commands to ``hz``: one entry per control period, each the last command in force
    (Cartesian or joint) plus any gripper command that fell in the period."""
    s = ep["steps"]
    t = s["t"] - s["t"][0]
    n = len(t)
    out: List[Dict[str, Any]] = []
    k = 0
    gripper_events = [e for e in ep["events"] if e.get("kind") == "gripper"]
    for e in gripper_events:
        e["_t"] = e["t"] - s["t"][0]
    gi = 0
    tick = 0.0
    while tick <= t[-1] + 1e-9:
        while k + 1 < n and t[k + 1] <= tick:
            k += 1
        item: Dict[str, Any] = {"t": tick}
        if not np.isnan(s["cmd_q"][k]).any():
            item["q"] = s["cmd_q"][k].tolist()
        elif not np.isnan(s["cmd_ee_pos"][k]).any():
            item["pos"], item["quat"] = s["cmd_ee_pos"][k].tolist(), s["cmd_ee_quat"][k].tolist()
        while gi < len(gripper_events) and gripper_events[gi]["_t"] <= tick + 1.0 / hz:
            item["gripper"] = {"width": float(gripper_events[gi]["width"]), "grasp": gripper_events[gi].get("grasp")}
            gi += 1
        item["ref_pos"] = s["ee_pos"][k].tolist()
        out.append(item)
        tick += 1.0 / hz
    return out


def replay(ep: Dict[str, Any], call: Call, speed: float = 1.0, home: bool = True, verbose: bool = False,
           sleep: Callable[[float], None] = time.sleep) -> Dict[str, Any]:
    info = call("info")
    hz = float(info["hz"])
    steps = plan(ep, hz)
    if home:
        call("home")
    n_pose = n_joint = n_grip = 0
    errors: List[float] = []
    t0 = time.perf_counter()
    last_report = 0.0
    for item in steps:
        if "q" in item:
            call("servo_joints", q=item["q"]); n_joint += 1
        elif "pos" in item:
            call("servo_pose", pos=item["pos"], quat_xyzw=item["quat"]); n_pose += 1
        if "gripper" in item:
            g = item["gripper"]
            call("gripper", width=g["width"], grasp=g["grasp"]); n_grip += 1
        st = call("state")
        err = float(np.linalg.norm(np.asarray(st["ee_pos"]) - np.asarray(item["ref_pos"])))
        errors.append(err)
        if st.get("has_errors"):
            return {"ok": False, "reason": f"robot error: {st.get('errors')}", "steps_sent": len(errors)}
        if verbose and item["t"] - last_report >= 1.0:
            print(f"  t={item['t']:5.1f}s  |ee - recorded| = {err * 1000:5.1f} mm  gripper {st['gripper_width'] * 1000:.0f} mm")
            last_report = item["t"]
        # the server paces each command at 1/hz; speed < 1 adds idle time between them
        due = t0 + item["t"] / speed
        if (lag := due - time.perf_counter()) > 0:
            sleep(lag)
    e = np.asarray(errors) if errors else np.zeros(1)
    return {"ok": True, "hz": hz, "steps_sent": len(steps), "pose_commands": n_pose, "joint_commands": n_joint,
            "gripper_commands": n_grip, "tracking_mm": {"mean": round(float(e.mean()) * 1000, 1), "max": round(float(e.max()) * 1000, 1),
                                                         "final": round(float(e[-1]) * 1000, 1)},
            "seconds": round(time.perf_counter() - t0, 1)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("episode", help="episode directory (recorder.py layout)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7447)
    ap.add_argument("--speed", type=float, default=1.0, help="< 1 slows the replay down (the server still paces at its hz)")
    ap.add_argument("--no-home", action="store_true", help="do not home first (the arm must already be at the episode's start)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    ep = load_episode(args.episode)
    m = ep["meta"]
    print(f"[replay] {m['episode_id']}: {m['task']!r}, {m['n_steps']} steps / {m['seconds']} s recorded at {m['hz']:g} Hz "
          f"(source {m['source']}, start {m['start_state']}, success {m['success']})")
    client = ServerClient(args.host, args.port)
    try:
        info = client("info")
        if info["backend"] == "real":
            print("*** the server holds the REAL arm: this replay MOVES IT. Hand on the E-stop. ***")
        r = replay(ep, client, speed=args.speed, home=not args.no_home, verbose=args.verbose)
    finally:
        try:
            client("stop")
        except Exception:  # noqa: BLE001
            pass
        client.close()
    print("[replay] " + json.dumps(r))
    if r.get("ok") and not math.isnan(r["tracking_mm"]["max"]):
        print(f"[replay] tracking vs the recorded measured pose: mean {r['tracking_mm']['mean']} mm, max {r['tracking_mm']['max']} mm, "
              f"final {r['tracking_mm']['final']} mm; judge the pick by eye (replay is open-loop)")
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
