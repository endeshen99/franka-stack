#!/usr/bin/env python
"""Scan a table-top object with the wrist camera and turn it into a scene asset (real2sim/scan_pipeline.py).

  capture   sweep the wrist camera round a table point through the robot server, save RGB-D views
  fuse      views -> object point cloud (table removed, clustered), view-consistency figures, agent summary
  fit       first primitives (box | cylinder | sphere) -> primitives.json
  score     a primitives.json against the views: point distance, silhouette IoU, depth error
  emit      primitives.json -> sim/assets/<name>/<name>.xml, then the drop/tilt check in the bench scene
  pose      pose only, shape known: one live view (shoulder or wrist) -> position + yaw
  summary   print the agent-readable summary of a fused scan

Sim (the robot server with --backend sim), no hardware:
  .venv/bin/python scripts/robot_server.py --backend sim --port 7447 &
  MUJOCO_GL=egl .venv/bin/python scripts/scan_object.py place --object red_cube --centre 0.4717 -0.084   # sim: the asset onto the mark
  MUJOCO_GL=egl .venv/bin/python scripts/scan_object.py capture --name cube --centre 0.4717 -0.084 --noise
  MUJOCO_GL=egl .venv/bin/python scripts/scan_object.py fuse --scan data/scans/cube
  MUJOCO_GL=egl .venv/bin/python scripts/scan_object.py fit --scan data/scans/cube
  MUJOCO_GL=egl .venv/bin/python scripts/scan_object.py score --scan data/scans/cube
  MUJOCO_GL=egl .venv/bin/python scripts/scan_object.py emit --scan data/scans/cube --mass-g 30

On the arm: ``capture`` and ``pose`` move or read the robot and are run only at the station (``--robot-run``, the
E-stop in hand); the arm goes through a ring of viewpoints at --radius from the centre, --elevation above the table,
looking at it, plus one from above; views the arm cannot reach are skipped and listed in capture.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np  # noqa: E402

from real2sim import scan_pipeline as sp  # noqa: E402

SCANS_DIR = os.path.join(REPO, "data", "scans")
Call = Callable[..., Any]


# --------------------------------------------------------------------------------------------- server link
def connect(server: str) -> Call:
    from bench.franka_bench.link import RobotLink
    host, _, port = server.partition(":")
    link = RobotLink(host or "127.0.0.1", int(port or 7447), timeout_s=120.0).connect()
    return link.call


def decode_rgbd(r: Dict[str, Any]) -> Dict[str, Any]:
    """The server's rgbd reply -> arrays (rgb uint8 HxWx3, depth float32 m with NaN, K, T_cam_base, ...)."""
    import base64
    import cv2
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(base64.b64decode(r["rgb_png"]), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mm = cv2.imdecode(np.frombuffer(base64.b64decode(r["depth_png_mm"]), np.uint8), cv2.IMREAD_UNCHANGED)
    depth = mm.astype(np.float32) / 1000.0
    depth[mm == 0] = np.nan
    return {"rgb": rgb, "depth": depth, "K": np.asarray(r["K"], dtype=float), "T_cam_base": np.asarray(r["T_cam_base"], dtype=float),
            "ee_pose": np.asarray(r["ee_pose"], dtype=float), "q": np.asarray(r["q"], dtype=float), "ts": float(r["ts"]),
            "camera": np.asarray(r["camera"])}


# --------------------------------------------------------------------------------------------- sweep geometry
def look_at_pose(ee_pos: Sequence[float], target: Sequence[float]) -> np.ndarray:
    """EE pose with the approach axis (+z, where the wrist camera looks) toward ``target`` and the EE x axis as
    close to the base +x as possible, which keeps the wrist near its home yaw for every ring position."""
    p = np.asarray(ee_pos, dtype=float)
    z = np.asarray(target, dtype=float) - p
    z /= max(np.linalg.norm(z), 1e-9)
    ex = np.array([1.0, 0.0, 0.0])
    x = ex - (ex @ z) * z
    if np.linalg.norm(x) < 1e-6:
        ey = np.array([0.0, 1.0, 0.0])
        x = ey - (ey @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, p
    return T


def sweep_poses(centre: Sequence[float], radius: float = 0.32, elevation_deg: float = 55.0, n_ring: int = 5,
                top_height: float = 0.35, yaw0_deg: float = 180.0) -> List[Dict[str, Any]]:
    """Ring viewpoints round ``centre`` (x, y, z of the table top) plus one straight above.  ``yaw0_deg`` is the
    first ring angle, measured from the base +x axis: 180 puts it between the object and the robot, the side the
    arm reaches most easily; the ring then spreads evenly round."""
    c = np.asarray(centre, dtype=float)
    el = math.radians(elevation_deg)
    out = []
    for k in range(n_ring):
        th = math.radians(yaw0_deg) + 2 * math.pi * k / n_ring
        p = c + radius * np.array([math.cos(th) * math.cos(el), math.sin(th) * math.cos(el), math.sin(el)])
        out.append({"name": f"ring{k}", "T": look_at_pose(p, c + [0, 0, 0.02])})
    out.append({"name": "top", "T": look_at_pose(c + [0, 0, top_height], c)})
    return out


# --------------------------------------------------------------------------------------------- motion
def _quat_xyzw(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


def current_pose(call: Call) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    s = call("state")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(np.asarray(s["ee_quat"], dtype=float)).as_matrix()
    T[:3, 3] = np.asarray(s["ee_pos"], dtype=float)
    return T


def move_to(call: Call, T_goal: np.ndarray, step_m: float = 0.01, step_deg: float = 2.0, settle_s: float = 3.0,
            pos_tol: float = 0.02, ang_tol_deg: float = 8.0) -> Dict[str, Any]:
    """Straight-line Cartesian move through servo_pose, one small step per call (the server paces the calls), then
    wait until the arm is still; reports whether the goal was reached within tolerance."""
    from scipy.spatial.transform import Rotation, Slerp
    T0 = current_pose(call)
    dist = float(np.linalg.norm(T_goal[:3, 3] - T0[:3, 3]))
    rots = Rotation.from_matrix(np.stack([T0[:3, :3], T_goal[:3, :3]]))
    ang = float(np.degrees((rots[0].inv() * rots[1]).magnitude()))
    n = max(1, int(math.ceil(max(dist / step_m, ang / step_deg))))
    slerp = Slerp([0.0, 1.0], rots)
    clamped = 0
    for k in range(1, n + 1):
        a = k / n
        p = T0[:3, 3] + a * (T_goal[:3, 3] - T0[:3, 3])
        q = slerp([a]).as_quat()[0]
        r = call("servo_pose", pos=p.tolist(), quat_xyzw=q.tolist())
        clamped += int(bool(r.get("clamped")))
    t0 = time.time()
    while time.time() - t0 < settle_s:
        s = call("state")
        if not s.get("moving") and np.max(np.abs(s.get("dq") or [0])) < 0.02:
            break
        time.sleep(0.05)
    T1 = current_pose(call)
    pos_err = float(np.linalg.norm(T1[:3, 3] - T_goal[:3, 3]))
    ang_err = float(np.degrees((Rotation.from_matrix(T1[:3, :3]).inv() * Rotation.from_matrix(T_goal[:3, :3])).magnitude()))
    return {"reached": pos_err < pos_tol and ang_err < ang_tol_deg, "pos_err_m": pos_err, "ang_err_deg": ang_err,
            "steps": n, "clamped_steps": clamped}


# --------------------------------------------------------------------------------------------- capture
def capture(call: Call, centre_xy: Sequence[float], out: str, plane: sp.Plane, radius: float = 0.32, elevation_deg: float = 55.0,
            n_ring: int = 5, top_height: float = 0.35, noise: bool = False, shoulder: bool = True,
            log: Callable[[str], None] = print) -> List[Dict[str, Any]]:
    """The sweep: shoulder view first (the arm at rest), then every reachable wrist viewpoint.  Each view is saved
    as ``<out>/views/<name>.npz`` and the list returned (loaded)."""
    os.makedirs(os.path.join(out, "views"), exist_ok=True)
    centre = [float(centre_xy[0]), float(centre_xy[1]), float(plane.z(centre_xy[0], centre_xy[1]))]
    info = call("info")
    views, record = [], {"centre": centre, "radius": radius, "elevation_deg": elevation_deg, "n_ring": n_ring,
                         "top_height": top_height, "noise": noise, "server": {k: info.get(k) for k in ("backend", "sim", "hz", "cameras")},
                         "plane": plane.as_dict(), "views": [], "skipped": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    def save(name: str, r: Dict[str, Any], extra: Dict[str, Any]) -> None:
        d = decode_rgbd(r)
        path = os.path.join(out, "views", f"{name}.npz")
        np.savez_compressed(path, rgb=d["rgb"], depth=d["depth"], K=d["K"], T_cam_base=d["T_cam_base"], ee_pose=d["ee_pose"],
                            q=d["q"], ts=d["ts"], camera=str(r["camera"]), name=name)
        views.append(sp.load_view(path))
        record["views"].append({"name": name, "camera": r["camera"], "valid_fraction": r.get("valid_fraction"), **extra})
        log(f"  {name}: {r['camera']} {r['width']}x{r['height']}, depth valid {100 * r.get('valid_fraction', 0):.0f}%")

    if shoulder and "shoulder" in (info.get("cameras") or []):
        save("shoulder", call("rgbd", camera="shoulder", noise=noise), {})
    for vp in sweep_poses(centre, radius, elevation_deg, n_ring, top_height):
        m = move_to(call, vp["T"])
        if not m["reached"]:
            record["skipped"].append({"name": vp["name"], **m, "target_pos": vp["T"][:3, 3].tolist()})
            log(f"  {vp['name']}: not reached (pos err {100 * m['pos_err_m']:.1f} cm, ang err {m['ang_err_deg']:.0f} deg), skipped")
            continue
        time.sleep(0.2)                                                   # let the depth settle after the move
        save(vp["name"], call("rgbd", camera="wrist", noise=noise), {"move": m, "target_pos": vp["T"][:3, 3].tolist()})
    record["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(out, "capture.json"), "w") as f:
        json.dump(record, f, indent=1)
    log(f"{len(views)} views saved to {out} ({len(record['skipped'])} skipped)")
    return views


# --------------------------------------------------------------------------------------------- stages as commands
def _scan_dir(a) -> str:
    return a.scan if a.scan else os.path.join(SCANS_DIR, a.name)


def _plane(a) -> sp.Plane:
    """The table plane the cameras saw (fuse.json) when fused, else the capture's nominal, else the station's."""
    d = _scan_dir(a)
    for name in ("fuse.json", "capture.json"):
        path = os.path.join(d, name)
        if os.path.exists(path):
            return sp.Plane.from_dict(json.load(open(path))["plane"])
    return sp.table_plane_from_station()


def _centre(a):
    if getattr(a, "centre", None):
        return a.centre
    cap = json.load(open(os.path.join(_scan_dir(a), "capture.json")))
    return cap["centre"][:2]


def cmd_capture(a) -> int:
    call = connect(a.server)
    info = call("info")
    if not info.get("sim") and not a.robot_run:
        raise SystemExit("this server drives the real arm: capture moves it, run with --robot-run at the station")
    out = _scan_dir(a)
    plane = sp.table_plane_from_station()
    capture(call, a.centre, out, plane, radius=a.radius, elevation_deg=a.elevation, n_ring=a.views, top_height=a.top_height,
            noise=a.noise, shoulder=not a.no_shoulder)
    if a.home_after:
        call("home")
    return 0


def cmd_fuse(a) -> int:
    d = _scan_dir(a)
    views = sp.load_views(os.path.join(d, "views"))
    views = [v for v in views if a.cameras == "all" or str(v["camera"]) in a.cameras.split(",")]
    f = sp.fuse(views, _plane(a), _centre(a), radius=a.radius, edge_jump_m=a.edge_jump, voxel_m=a.voxel)
    np.savez_compressed(os.path.join(d, "cloud.npz"), xyz=f["xyz"], rgb=f["rgb"], view_id=f["view_id"],
                        masks=np.stack(f["masks"]) if f["masks"] else np.zeros((0, 1, 1), bool))
    summary = sp.summarise(f["xyz"], f["plane"])
    report = {"n_views": len(views), "views": [str(v["camera"]) + ":" + str(v.get("name", "")) for v in views],
              "segmentation": {k: v for k, v in f["segmentation"].items() if k != "index"},
              "plane": f["plane"].as_dict(), "plane_info": f["plane_info"],
              "consistency": f["consistency"], "summary": summary}
    json.dump(report, open(os.path.join(d, "fuse.json"), "w"), indent=1)
    print_summary(report)
    return 0


def print_summary(report: Dict[str, Any]) -> None:
    s = report.get("summary", {})
    seg = report.get("segmentation", {})
    print(f"views {report.get('n_views')}; candidates above the table {seg.get('n_candidates')}, clusters {len(seg.get('clusters', []))}, "
          f"chosen {seg.get('chosen', {}).get('n')} points at {np.round(seg.get('chosen', {}).get('centre', [0, 0, 0]), 3).tolist()}")
    pi = report.get("plane_info") or {}
    if pi:
        print(f"table as seen: {1000 * pi['offset_at_centre_m']:+.1f} mm from the touched plane at the centre, tilt {pi['tilt_deg_about_y']:.2f} / "
              f"{pi['tilt_deg_about_x']:.2f} deg (y / x), residual rms {1000 * (pi['residual_rms_m'] or 0):.1f} mm over {pi['n_points']} points")
    for c in report.get("consistency", []):
        if c.get("median_m") is not None:
            print(f"  view {c['view']}: {c['n']} pts, to the other views median {1000 * c['median_m']:.1f} mm, p90 {1000 * c['p90_m']:.1f} mm")
    if "height_m" in s:
        print(f"object: height {100 * s['height_m']:.2f} cm from the table; footprint centre {np.round(s['footprint_centre'], 4).tolist()}, "
              f"yaw {s['yaw_deg']:.1f} deg, extent along/across {100 * s['extent_along_yaw_m']:.2f} / {100 * s['extent_across_yaw_m']:.2f} cm")
        print("  radius profile (height band -> median / p95 radius, xy extent):")
        for b in s["radius_profile"]:
            if "r_median" in b:
                print(f"    {100 * b['h_lo']:5.1f}-{100 * b['h_hi']:5.1f} cm: r {100 * b['r_median']:.2f} / {100 * b['r_p95']:.2f} cm, "
                      f"extent {100 * b['xy_extent'][0]:.2f} x {100 * b['xy_extent'][1]:.2f} cm ({b['n']} pts)")


def _cloud(a):
    d = _scan_dir(a)
    c = np.load(os.path.join(d, "cloud.npz"))
    return c["xyz"], c["rgb"], list(c["masks"])


def cmd_fit(a) -> int:
    d = _scan_dir(a)
    xyz, rgb, _ = _cloud(a)
    prims = sp.fit_auto(xyz, _plane(a), rgb, name=a.name or os.path.basename(d.rstrip("/")))
    path = a.prims or os.path.join(d, "primitives.json")
    sp.save_prims(prims, path)
    p = prims["parts"][0]
    print(f"best: {p['type']} size {np.round(p['size'], 4).tolist()} (MuJoCo half-sizes) at {np.round(prims['pose']['pos'], 4).tolist()} "
          f"yaw {prims['pose']['yaw_deg']:.1f} deg (symmetry {prims['pose']['symmetry_deg']}); mean point distance "
          f"{1000 * prims['fit']['mean_dist_m']:.2f} mm, candidates {{" + ", ".join(f"{k}: {1000 * v:.2f} mm" for k, v in prims['fit']['candidates'].items()) + "}")
    if p.get("rgb"):
        print(f"colour rgb {p['rgb']}")
    print(f"-> {path}")
    return 0


def cmd_score(a) -> int:
    d = _scan_dir(a)
    xyz, _, masks = _cloud(a)
    views = sp.load_views(os.path.join(d, "views"))
    prims = sp.load_prims(a.prims or os.path.join(d, "primitives.json"))
    s = sp.score(prims, xyz, views, masks, render=not a.no_render)
    json.dump(s, open(os.path.join(d, "score.json"), "w"), indent=1)
    print(f"points: mean {1000 * s['mean_dist_m']:.2f} mm, p95 {1000 * s['p95_dist_m']:.2f} mm, within 5 mm {100 * s['frac_within_5mm']:.0f}%")
    for v in s["views"]:
        derr = "-" if v["depth_err_m"] is None else f"{1000 * v['depth_err_m']:.1f} mm"
        print(f"  view {v['view']} {v['camera']}: IoU {v['iou'] if v['iou'] is None else round(v['iou'], 3)}, "
              f"depth err {derr} (real {v['real_px']} px, sim {v['sim_px']} px)")
    if s.get("iou_mean") is not None:
        print(f"IoU mean {s['iou_mean']:.3f}, depth error mean {1000 * (s['depth_err_mean_m'] or 0):.1f} mm")
    return 0


def cmd_emit(a) -> int:
    d = _scan_dir(a)
    prims = sp.load_prims(a.prims or os.path.join(d, "primitives.json"))
    name = a.name or prims["name"]
    xml = sp.emit(prims, name=name, mass_g=a.mass_g)
    print(f"asset -> {xml}")
    if not a.no_check:
        c = sp.check(xml, prims)
        json.dump(c, open(os.path.join(d, "check.json"), "w"), indent=1)
        print(f"check: drop {1000 * c['drop_m']:.1f} mm, slide {1000 * c['slide_m']:.1f} mm, tilt {c['tilt_deg']:.1f} deg -> "
              f"{'stable' if c['stable'] else 'NOT stable'}")
    return 0


def cmd_pose(a) -> int:
    call = connect(a.server)
    info = call("info")
    if not info.get("sim") and not a.robot_run:
        raise SystemExit("this server reads the real cameras: run with --robot-run at the station")
    known = sp.load_prims(a.known)
    r = call("rgbd", camera=a.camera, noise=a.noise)
    v = decode_rgbd(r)
    v["camera"] = a.camera
    res = sp.pose_from_views([v], known, sp.table_plane_from_station(), a.centre, radius=a.radius)
    print(json.dumps(res, indent=1))
    return 0 if res.get("ok") else 1


def cmd_place(a) -> int:
    """Sim servers only: put a scene asset at a table point (the bench assets start at their XML positions)."""
    import math
    call = connect(a.server)
    yaw = math.radians(a.yaw)
    r = call("place", name=a.object, pos=[a.centre[0], a.centre[1], None], quat_wxyz=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    call("settle", seconds=0.5)
    print(r)
    return 0


def cmd_summary(a) -> int:
    print_summary(json.load(open(os.path.join(_scan_dir(a), "fuse.json"))))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, scan=True):
        p.add_argument("--name", default=None, help="object name (scan dir data/scans/<name>, asset sim/assets/<name>)")
        if scan:
            p.add_argument("--scan", default=None, help="scan directory (default data/scans/<name>)")

    p = sub.add_parser("capture"); common(p)
    p.add_argument("--server", default="127.0.0.1:7447")
    p.add_argument("--centre", type=float, nargs=2, required=True, metavar=("X", "Y"), help="table point under the object [m, base frame]")
    p.add_argument("--radius", type=float, default=0.32, help="EE distance from the centre on the ring [m]")
    p.add_argument("--elevation", type=float, default=55.0, help="ring elevation above the table [deg]")
    p.add_argument("--views", type=int, default=5, help="ring viewpoints")
    p.add_argument("--top-height", type=float, default=0.35)
    p.add_argument("--noise", action="store_true", help="sim: apply the depth sensor noise model")
    p.add_argument("--no-shoulder", action="store_true")
    p.add_argument("--home-after", action="store_true")
    p.add_argument("--robot-run", action="store_true", help="required against a real-arm server (station only)")
    p.set_defaults(fn=cmd_capture)

    p = sub.add_parser("fuse"); common(p)
    p.add_argument("--centre", type=float, nargs=2, default=None, metavar=("X", "Y"), help="default: the capture's centre")
    p.add_argument("--radius", type=float, default=0.15, help="search radius round the centre [m]")
    p.add_argument("--edge-jump", type=float, default=0.015, help="depth-edge filter threshold [m]")
    p.add_argument("--voxel", type=float, default=0.004)
    p.add_argument("--cameras", default="all", help="e.g. wrist, or shoulder,wrist")
    p.set_defaults(fn=cmd_fuse)

    p = sub.add_parser("fit"); common(p)
    p.add_argument("--prims", default=None, help="output primitives.json (default in the scan dir)")
    p.set_defaults(fn=cmd_fit)

    p = sub.add_parser("score"); common(p)
    p.add_argument("--prims", default=None)
    p.add_argument("--no-render", action="store_true", help="point distance only")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("emit"); common(p)
    p.add_argument("--prims", default=None)
    p.add_argument("--mass-g", type=float, default=None, help="measured mass; default density 600 kg/m^3")
    p.add_argument("--no-check", action="store_true")
    p.set_defaults(fn=cmd_emit)

    p = sub.add_parser("pose"); common(p, scan=False)
    p.add_argument("--server", default="127.0.0.1:7447")
    p.add_argument("--camera", default="shoulder", choices=["shoulder", "wrist"])
    p.add_argument("--known", required=True, help="primitives.json of the known shape")
    p.add_argument("--centre", type=float, nargs=2, required=True, metavar=("X", "Y"), help="where to look [m]")
    p.add_argument("--radius", type=float, default=0.15)
    p.add_argument("--noise", action="store_true")
    p.add_argument("--robot-run", action="store_true")
    p.set_defaults(fn=cmd_pose)

    p = sub.add_parser("summary"); common(p)
    p.set_defaults(fn=cmd_summary)

    p = sub.add_parser("place", help="sim: put a scene asset at a table point before a capture")
    p.add_argument("--server", default="127.0.0.1:7447")
    p.add_argument("--object", required=True, help="asset name, e.g. red_cube")
    p.add_argument("--centre", type=float, nargs=2, required=True, metavar=("X", "Y"))
    p.add_argument("--yaw", type=float, default=0.0, help="deg")
    p.set_defaults(fn=cmd_place)

    a = ap.parse_args()
    if a.cmd not in ("pose", "place") and not a.name and not a.scan:
        ap.error("--name or --scan is required")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
