"""Read-only joint-state streamer for the FR3.

Opens one franky.Robot (libfranka TCP handshake + UDP state stream) and polls
``robot.state`` in a tight loop for ``--duration`` seconds.  It never constructs a
Gripper, never calls move()/stop()/recover()/set_*(), and never starts a control
loop, so nothing is commanded.  Each sample is appended to a CSV; at the end it
prints loop-rate statistics, robot-clock gaps (dropped state packets) and every
libfranka error flag seen, with ``communication_constraints_violation`` called out.

    .venv/bin/python examples/state_stream.py --ip 172.16.0.2 --duration 60
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter

import numpy as np

ERROR_FLAGS = None  # filled lazily from franky.Errors


def error_names(err) -> list[str]:
    global ERROR_FLAGS
    if ERROR_FLAGS is None:
        ERROR_FLAGS = [n for n in dir(err) if not n.startswith("_")
                       and isinstance(getattr(type(err), n, None), property)]
    return [n for n in ERROR_FLAGS if getattr(err, n)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default="172.16.0.2")
    ap.add_argument("--duration", type=float, default=60.0, help="seconds to stream")
    ap.add_argument("--print-every", type=float, default=5.0, help="console summary period [s]")
    ap.add_argument("--log", default=None, help="CSV path (default logs/state_stream_<ts>.csv)")
    args = ap.parse_args()

    import franky  # noqa: E402  (lazy: dry paths never load libfranka)

    log_path = args.log or os.path.join("logs", time.strftime("state_stream_%Y%m%d_%H%M%S.csv"))
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    print(f"[stream] connecting read-only to {args.ip} (no gripper, no motion) ...", flush=True)
    t_conn = time.perf_counter()
    robot = franky.Robot(args.ip)  # TCP handshake only; raises IncompatibleVersionException on mismatch
    print(f"[stream] connected in {time.perf_counter() - t_conn:.3f} s", flush=True)

    s0 = robot.state
    print(f"[stream] robot_mode={s0.robot_mode}  has_errors={robot.has_errors}  "
          f"is_in_control={robot.is_in_control}  current_errors={error_names(s0.current_errors)}  "
          f"last_motion_errors={error_names(s0.last_motion_errors)}", flush=True)
    print(f"[stream] q0 = {np.round(np.asarray(s0.q).ravel(), 4).tolist()}", flush=True)

    cols = (["t_wall", "t_robot", "robot_mode", "ccsr"] + [f"q{i}" for i in range(7)]
            + [f"dq{i}" for i in range(7)] + [f"tau{i}" for i in range(7)] + ["current_errors", "last_motion_errors"])
    f = open(log_path, "w", newline="")
    w = csv.writer(f)
    w.writerow(cols)

    wall, rob = [], []
    seen_cur, seen_last = Counter(), Counter()
    modes = Counter()
    n = 0
    t_start = time.perf_counter()
    t_print = t_start
    try:
        while True:
            now = time.perf_counter()
            if now - t_start >= args.duration:
                break
            s = robot.state
            n += 1
            tr = s.time.to_sec()
            wall.append(now)
            rob.append(tr)
            cur = error_names(s.current_errors)
            last = error_names(s.last_motion_errors)
            seen_cur.update(cur)
            seen_last.update(last)
            modes[str(s.robot_mode)] += 1
            q = np.asarray(s.q).ravel(); dq = np.asarray(s.dq).ravel(); tau = np.asarray(s.tau_J).ravel()
            w.writerow([f"{now:.6f}", f"{tr:.4f}", s.robot_mode, f"{s.control_command_success_rate:.3f}",
                        *[f"{v:.6f}" for v in q], *[f"{v:.6f}" for v in dq], *[f"{v:.4f}" for v in tau],
                        ";".join(cur), ";".join(last)])
            if now - t_print >= args.print_every:
                el = now - t_start
                print(f"[stream] t={el:5.1f}s  samples={n}  rate={n / el:7.1f} Hz  mode={s.robot_mode}  "
                      f"ccsr={s.control_command_success_rate:.2f}  cur_err={cur}", flush=True)
                t_print = now
    except KeyboardInterrupt:
        print("[stream] interrupted", flush=True)
    finally:
        f.close()

    el = time.perf_counter() - t_start
    print("\n[stream] ===== summary =====")
    print(f"duration        : {el:.2f} s, samples: {n}, mean loop rate: {n / el:.1f} Hz")
    if n > 2:
        dw = np.diff(np.asarray(wall)) * 1e3
        dr = np.diff(np.asarray(rob)) * 1e3
        print(f"wall dt [ms]    : p50={np.percentile(dw, 50):.3f} p99={np.percentile(dw, 99):.3f} max={dw.max():.3f}")
        print(f"robot dt [ms]   : p50={np.percentile(dr, 50):.3f} p99={np.percentile(dr, 99):.3f} max={dr.max():.3f}  "
              f"(robot clock ticks 1 ms per state packet; >1 ms = packets skipped between reads)")
        print(f"robot clock span: {rob[-1] - rob[0]:.3f} s over {el:.3f} s wall -> "
              f"{(rob[-1] - rob[0]) / el * 1000:.1f} robot packets/s produced, {n / el:.1f}/s consumed")
        q_all = np.asarray([row for row in np.genfromtxt(log_path, delimiter=",", skip_header=1, usecols=range(4, 11))]) if n > 1 else None
        if q_all is not None and q_all.ndim == 2:
            print(f"q drift [rad]   : max |q - q0| = {np.abs(q_all - q_all[0]).max():.5f}  (arm should be still)")
    print(f"robot modes     : {dict(modes)}")
    print(f"current_errors  : {dict(seen_cur) or 'none'}")
    print(f"last_motion_err : {dict(seen_last) or 'none'}")
    ccv = seen_cur.get("communication_constraints_violation", 0) + seen_last.get("communication_constraints_violation", 0)
    print(f"communication_constraints_violation: {'YES, in %d samples' % ccv if ccv else 'none'}")
    print(f"log             : {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
