#!/usr/bin/env python
"""Frame pairs for the sim-vs-real action-discrepancy experiment (notes/sim_gap_spec.md, phase A).

For sampled frames of a LeRobot dataset (the real images the policy trained on, plus the recorded state) the MuJoCo
twin is put in the same state (joints, finger width, cube on its tape mark before the close / between the fingertips
after it) and both policy cameras are rendered at the served size, as the base twin and as one-change-at-a-time
variants. Output: ``<out>/frames.jsonl`` (one row per frame, image paths per column), ``images/<column>/<cam>/``,
``masks/<cam>/`` (segmentation classes of the base render), ``meta.json`` (variant parameters, camera refinement),
``contact.jpg`` (a strip to check by eye). Phase B (``training/openpi/eval_offline.py --frames``) runs the policy
on any column; phase C (``scripts/sim_gap_report.py``) compares the chunks.

Columns: ``real`` (dataset decode), ``sim_base``, ``sim_pipe`` (codec blur + JPEG + per-channel mean match),
``sim_cam`` (camera rotations refined so the cube centroid matches the real one on the on-table frames),
``sim_colour`` (cube + table material colours matched to the real means), ``sim_bg`` (real pixels everywhere but the
arm, hand, cube and marker), ``sim_bg_rev`` (real pixels only there), ``sim_light`` (key light moved, shadows on),
``sim_wrist`` (fingers black, as the real Hand's).  The pixel-shift control on real frames is applied at load time by
the eval script (``--images real@shift=dx,dy``), not stored.

  MUJOCO_GL=egl .venv/bin/python scripts/sim_twin_frames.py --dataset cube_v3 --episodes auto:10 --per-phase 8 --out logs/sim_gap/tune
  MUJOCO_GL=egl .venv/bin/python scripts/sim_twin_frames.py --dataset cube_v3_eval --episodes all --per-phase 10 --out logs/sim_gap/report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

CUBE_MARK, TARGET_MARK = (0.4717, -0.084), (0.4188, 0.1914)    # bench/franka_bench/tasks.py (its import needs the harness venv)
from sim.sim_robot import SimRobot  # noqa: E402
import robot_server as rs  # noqa: E402

CAMS = {"shoulder": "observation.images.exterior_image_1_left", "wrist": "observation.images.wrist_image_left"}
SIZE = (640, 360)                                   # the served size (w, h)
PHASES = ("approach", "pregrasp", "carry", "prerelease")
CLASSES = {"none": 0, "table": 1, "arm": 2, "hand": 3, "cube": 4, "marker": 5}
FOREGROUND = (CLASSES["arm"], CLASSES["hand"], CLASSES["cube"], CLASSES["marker"])
VARIANTS = ("base", "pipe", "cam", "colour", "bg", "bg_rev", "light", "wrist")
ORANGE_HSV = ((3, 90, 90), (24, 255, 255))         # OpenCV HSV window for the station cube in the real frames


# ------------------------------------------------------------------------------------------------- dataset side
def load_episode(root: str, ep: int) -> Dict[str, np.ndarray]:
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(root, "data", "chunk-000", f"episode_{ep:06d}.parquet"),
                      columns=["observation.joint_position", "observation.gripper_width", "observation.gripper_position",
                               "action.gripper_position", "frame_index"]).to_pydict()
    return {"q": np.asarray(t["observation.joint_position"], dtype=float),
            "width": np.asarray(t["observation.gripper_width"], dtype=float).ravel(),
            "gpos": np.asarray(t["observation.gripper_position"], dtype=float).ravel(),
            "cmd": np.asarray(t["action.gripper_position"], dtype=float).ravel(),
            "frame": np.asarray(t["frame_index"]).ravel()}


def phase_frames(cmd: np.ndarray, per_phase: int, margin: int = 15) -> Dict[str, List[int]]:
    """Frame indices per phase from the commanded gripper (1 = closed): close = first closed command, open = first
    open command after it.  approach: start+8 .. close-15; pregrasp: the 15 before the close; carry: close+8 ..
    open-15; prerelease: the 15 before the open.  After the open the cube pose is unknown: not sampled."""
    closed = cmd > 0.5
    n = len(cmd)
    close = int(np.argmax(closed)) if closed.any() else n
    after = np.where(~closed[close:])[0]
    opened = close + int(after[0]) if (close < n and after.size) else n
    has_close, has_open = close < n, opened < n
    ranges = {"approach": (8, close - margin), "pregrasp": (close - margin, close) if has_close else (0, 0),
              "carry": (close + 8, (opened - margin) if has_open else n) if has_close else (0, 0),
              "prerelease": (opened - margin, opened) if has_open else (0, 0)}
    out = {}
    for name, (lo, hi) in ranges.items():
        lo, hi = max(0, lo), min(n, hi)
        if hi - lo <= 0:
            out[name] = []
            continue
        k = min(per_phase, hi - lo)
        out[name] = sorted(set(np.linspace(lo, hi - 1, k).round().astype(int).tolist()))
    return out, close, opened


def decode_frames(path: str, wanted: Sequence[int]) -> Dict[int, np.ndarray]:
    want = set(int(i) for i in wanted)
    cap = cv2.VideoCapture(path)
    out, i = {}, 0
    while want:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = f
            want.discard(i)
        i += 1
    cap.release()
    if want:
        raise RuntimeError(f"{path}: frames {sorted(want)} not decodable")
    return out


def choose_episodes(root: str, spec: str) -> List[int]:
    rows = [json.loads(l) for l in open(os.path.join(root, "meta", "episodes.jsonl"))]
    if spec == "all":
        return [r["episode_index"] for r in rows]
    if spec.startswith("auto:"):
        k = int(spec[5:])
        # the most recent recording day's teleop demos from a reset (the camera pose the policy saw most), spread out
        teleop = [r for r in rows if r.get("source") == "teleop" and r.get("start_state") == "reset"]
        days = sorted({r["source_episode"][3:11] for r in teleop})
        pool = [r for r in teleop if r["source_episode"][3:11] == days[-1]] or teleop or rows
        pick = np.unique(np.linspace(0, len(pool) - 1, min(k, len(pool))).round().astype(int))
        return [pool[i]["episode_index"] for i in pick]
    return [int(x) for x in spec.split(",")]


# ------------------------------------------------------------------------------------------------- twin side
class Twin:
    def __init__(self, grasp_offset_z: float) -> None:
        self.robot = SimRobot(scene_path=rs.BENCH_SCENE, extra_assets=rs.BENCH_ASSETS, realtime=False, verbose=False)
        self.m, self.d = self.robot.model, self.robot.data
        self.plane = rs.load_plane(None)
        self.grasp_offset_z = grasp_offset_z
        m = self.m
        self.cube_body = m.body("red_cube/red_cube").id
        self.marker_body = m.body("target_marker/target").id
        self.cam = {name: m.camera(name).id for name in CAMS}
        aabb = m.geom_aabb[m.geom("red_cube/red_cube_visual").id]
        self.cube_zmin = float(aabb[2] - aabb[5])                 # lowest point of the cube mesh in the body frame
        self.classes = self._geom_classes()
        # one renderer for everything (a second one on the same EGL context corrupts the first's framebuffer); the
        # shadow map is sized when the context is created, so size it now and let the lights' castshadow flag
        # (off except in the light variant; the scene ships shadowsize=0) decide per variant
        m.vis.quality.shadowsize = 4096
        m.light_castshadow[:] = 0
        self._renderer = mujoco.Renderer(m, height=SIZE[1], width=SIZE[0])
        self._seg = False
        self.snapshot = self._snapshot()
        self.robot.place_fixed_body(self.marker_body, [TARGET_MARK[0], TARGET_MARK[1], self._top_z(*TARGET_MARK)])

    def _top_z(self, x: float, y: float) -> float:
        return float(self.plane.top_z(x, y)) if self.plane else 0.0

    def _geom_classes(self) -> np.ndarray:
        m = self.m
        cls = np.zeros(m.ngeom, dtype=np.uint8)
        for g in range(m.ngeom):
            body = m.body(m.geom_bodyid[g]).name
            gname = m.geom(g).name
            if body.startswith("fr3_") or body.startswith("link"):
                cls[g] = CLASSES["arm"]
            elif body.startswith("hand/"):
                cls[g] = CLASSES["hand"]
            elif body.startswith("red_cube"):
                cls[g] = CLASSES["cube"]
            elif body.startswith("target_marker"):
                cls[g] = CLASSES["marker"]
            elif gname == "table_top" or "table" in body:
                cls[g] = CLASSES["table"]
        return cls

    def _snapshot(self) -> Dict[str, Any]:
        m = self.m
        return {k: getattr(m, k).copy() for k in ("cam_quat", "cam_pos", "mat_rgba", "mat_texid", "light_pos", "light_dir",
                                                  "light_diffuse", "light_ambient", "light_castshadow", "geom_rgba",
                                                  "geom_matid")}

    def restore(self) -> None:
        m = self.m
        for k, v in self.snapshot.items():
            getattr(m, k)[:] = v

    def set_state(self, q: np.ndarray, width: float, grasped: bool) -> np.ndarray:
        """Arm + fingers at the recorded state; the cube on its mark, or between the fingertips once grasped.
        Returns the cube position used."""
        self.robot.reset(q, width)
        if grasped:
            pos = self.robot.ee_pose()[:3, 3] + np.array([0.0, 0.0, self.grasp_offset_z])
        else:
            pos = np.array([CUBE_MARK[0], CUBE_MARK[1], self._top_z(*CUBE_MARK) - self.cube_zmin])
        self.robot.place_asset("red_cube", pos)
        mujoco.mj_forward(self.m, self.d)
        return pos

    def render(self, cam: str, seg: bool = False) -> np.ndarray:
        r = self._renderer
        if seg != self._seg:
            (r.enable_segmentation_rendering if seg else r.disable_segmentation_rendering)()
            self._seg = seg
        r.update_scene(self.d, camera=cam)
        return r.render().copy()

    def mask(self, cam: str) -> np.ndarray:
        seg = self.render(cam, seg=True)[..., 0]
        out = np.zeros(seg.shape, dtype=np.uint8)
        ok = seg >= 0
        out[ok] = self.classes[seg[ok]]
        return out

    def rotate_camera(self, cam: str, pitch: float, yaw: float) -> None:
        """Rotate a camera about its own x (pitch, image moves vertically) and y (yaw, horizontally) axes, radians."""
        m = self.m
        q = m.cam_quat[self.cam[cam]].copy()
        for axis, ang in (((1.0, 0.0, 0.0), pitch), ((0.0, 1.0, 0.0), yaw)):
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, np.asarray(axis), float(ang))
            out = np.zeros(4)
            mujoco.mju_mulQuat(out, q, dq)
            q = out
        m.cam_quat[self.cam[cam]] = q


# ------------------------------------------------------------------------------------------------- image helpers
def centroid(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    ys, xs = np.nonzero(mask)
    if xs.size < 12:
        return None
    return float(xs.mean()), float(ys.mean())


def real_cube_centroid(bgr: np.ndarray, near: Tuple[float, float], win: int = 60) -> Optional[Tuple[float, float]]:
    """Centroid of the largest orange blob within ``win`` px of ``near`` (the sim cube's centroid)."""
    h, w = bgr.shape[:2]
    x0, y0 = int(max(0, near[0] - win)), int(max(0, near[1] - win))
    x1, y1 = int(min(w, near[0] + win)), int(min(h, near[1] + win))
    hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(ORANGE_HSV[0]), np.array(ORANGE_HSV[1]))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < 12:
        return None
    return float(cents[k][0] + x0), float(cents[k][1] + y0)


def pipe_match(sim_rgb: np.ndarray, real_bgr: np.ndarray, quality: int) -> np.ndarray:
    """Codec-blur proxy + JPEG round trip + per-channel mean gain toward the real frame."""
    real = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    sim = cv2.GaussianBlur(sim_rgb, (0, 0), 0.7).astype(np.float32)
    gain = (real.mean(axis=(0, 1)) + 1.0) / (sim.mean(axis=(0, 1)) + 1.0)
    sim = np.clip(sim * gain, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(sim, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def paste(sim_rgb: np.ndarray, real_bgr: np.ndarray, mask: np.ndarray, real_where_foreground: bool) -> np.ndarray:
    fg = np.isin(mask, FOREGROUND)
    real = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB)
    take_real = fg if real_where_foreground else ~fg
    out = sim_rgb.copy()
    out[take_real] = real[take_real]
    return out


def save(path: str, rgb: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


# ------------------------------------------------------------------------------------------------- calibration passes
def cube_residuals(twin: Twin, cam: str, samples: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Per-frame (real - twin) cube centroid offsets in px for ``cam``; frames without both centroids are skipped."""
    res = []
    for s in samples:
        twin.set_state(s["q"], s["width"], s["grasped"])
        c_sim = centroid(twin.mask(cam) == CLASSES["cube"])
        if c_sim is None:
            continue
        c_real = real_cube_centroid(s["real"][cam], c_sim)
        if c_real is None:
            continue
        res.append([c_real[0] - c_sim[0], c_real[1] - c_sim[1]])
    return np.asarray(res, dtype=float).reshape(-1, 2)


MAX_CAM_STEP_DEG = 3.0


def refine_cameras(twin: Twin, samples: List[Dict[str, Any]], log) -> Dict[str, Any]:
    """Rotate each camera so the twin's cube centroid lands on the real one, averaged over frames where the cube is
    in the hand (placed by FK, so no hand-placement error; the on-table frames carry a per-episode placement offset
    of a centimetre or two).  A numeric Jacobian (px per rad of pitch/yaw) is measured on the same frames, then one
    Gauss-Newton step, capped at MAX_CAM_STEP_DEG and kept only if the residual shrinks."""
    out = {}
    for cam in CAMS:
        def residuals() -> np.ndarray:
            return cube_residuals(twin, cam, samples)

        def sim_centroids() -> np.ndarray:
            cs = []
            for s in samples:
                twin.set_state(s["q"], s["width"], s["grasped"])
                c = centroid(twin.mask(cam) == CLASSES["cube"])
                cs.append([np.nan, np.nan] if c is None else list(c))
            return np.asarray(cs, dtype=float)

        twin.restore()
        r0 = residuals()
        if len(r0) < 3:
            log(f"[cam {cam}] only {len(r0)} usable frames, no refinement")
            out[cam] = {"frames": int(len(r0)), "pitch_deg": 0.0, "yaw_deg": 0.0}
            continue
        base = sim_centroids()
        eps = np.radians(0.5)
        J = np.zeros((2, 2))
        for j, (dp, dy) in enumerate(((eps, 0.0), (0.0, eps))):
            twin.restore()
            twin.rotate_camera(cam, dp, dy)
            d = np.nanmean(sim_centroids() - base, axis=0)
            J[:, j] = d / eps
        twin.restore()
        mean_res = np.median(r0, axis=0)
        step, *_ = np.linalg.lstsq(J, mean_res, rcond=None)
        step = np.clip(step, -np.radians(MAX_CAM_STEP_DEG), np.radians(MAX_CAM_STEP_DEG))
        twin.rotate_camera(cam, float(step[0]), float(step[1]))
        r1 = residuals()
        after = np.median(r1, axis=0) if len(r1) else mean_res
        kept = bool(np.linalg.norm(after) < np.linalg.norm(mean_res))
        if not kept:
            step[:] = 0.0
        out[cam] = {"frames": int(len(r0)), "pitch_deg": float(np.degrees(step[0])), "yaw_deg": float(np.degrees(step[1])),
                    "residual_before_px": mean_res.tolist(), "residual_after_px": after.tolist(), "kept": kept,
                    "spread_before_px": r0.std(axis=0).tolist(), "px_per_deg": (np.radians(1.0) * np.abs(J).max(axis=0)).tolist()}
        log(f"[cam {cam}] {len(r0)} in-hand frames: cube offset real-sim {mean_res.round(1).tolist()} px (spread {r0.std(axis=0).round(1).tolist()}) "
            f"-> pitch {np.degrees(step[0]):+.2f} deg yaw {np.degrees(step[1]):+.2f} deg -> residual {np.asarray(after).round(1).tolist()} px"
            + ("" if kept else " (worse: not applied)"))
        twin.restore()
    return out


def match_colours(twin: Twin, samples: List[Dict[str, Any]], log) -> Dict[str, Any]:
    """Per-channel material gains so the twin's cube (shoulder + wrist) and table (shoulder) render at the real
    frames' mean colours, measured inside the twin's own masks: two multiplicative iterations."""
    m = twin.m
    cube_geom = m.geom("red_cube/red_cube_visual").id
    # the cube as a flat colour on the geom itself: the scan texture is dark (a tint cannot reach the real mean) and a
    # material's texture binding does not follow mat_texid writes once the renderer exists; the table keeps its
    # texture and is tinted through its material
    targets = {"cube": (("geom", cube_geom), CLASSES["cube"], ("shoulder", "wrist")),
               "table": (("mat", m.material("table_mat").id), CLASSES["table"], ("shoulder",))}
    twin.restore()
    m.geom_matid[cube_geom] = -1
    m.geom_rgba[cube_geom] = [0.9, 0.45, 0.15, 1.0]
    report = {}
    for name, ((kind, idx), cls, cams) in targets.items():
        rgba = m.geom_rgba if kind == "geom" else m.mat_rgba
        for it in range(3):
            sim_sum, real_sum, n = np.zeros(3), np.zeros(3), 0
            for s in samples:
                twin.set_state(s["q"], s["width"], grasped=False)
                for cam in cams:
                    mk = twin.mask(cam) == cls
                    if mk.sum() < 50:
                        continue
                    sim_sum += twin.render(cam)[mk].mean(axis=0)
                    real = cv2.cvtColor(s["real"][cam], cv2.COLOR_BGR2RGB)
                    if name == "cube":          # the real cube is where the orange is, near the twin's cube
                        c = real_cube_centroid(s["real"][cam], centroid(mk) or (0, 0))
                        if c is None:
                            sim_sum -= twin.render(cam)[mk].mean(axis=0)
                            continue
                        hsv = cv2.cvtColor(s["real"][cam], cv2.COLOR_BGR2HSV)
                        om = cv2.inRange(hsv, np.array(ORANGE_HSV[0]), np.array(ORANGE_HSV[1])) > 0
                        yy, xx = np.ogrid[:om.shape[0], :om.shape[1]]
                        om &= (xx - c[0]) ** 2 + (yy - c[1]) ** 2 < 40 ** 2
                        real_sum += real[om].mean(axis=0)
                    else:
                        real_sum += real[mk].mean(axis=0)
                    n += 1
            if n == 0:
                break
            gain = (real_sum / n + 1.0) / (sim_sum / n + 1.0)
            rgba[idx, :3] = np.clip(rgba[idx, :3] * gain, 0.02, 1.0)
        report[name] = {"rgba": rgba[idx].tolist(), "sim_mean": (sim_sum / max(n, 1)).round(1).tolist(),
                        "real_mean": (real_sum / max(n, 1)).round(1).tolist(), "frames": n}
        log(f"[colour {name}] real mean {report[name]['real_mean']} sim at the last step {report[name]['sim_mean']} -> rgba {np.round(rgba[idx], 3).tolist()}")
    fit = {k: v["rgba"] for k, v in report.items()}
    twin.restore()
    return {"materials": {"table_mat": fit.get("table")}, "geoms": {"red_cube/red_cube_visual": fit.get("cube")}, "report": report}


def fit_grasp_offset(twin: Twin, samples: List[Dict[str, Any]], log) -> float:
    """Where the cube sits in the hand, from the wrist view of the in-hand frames: the offset below the EE point at
    which the twin's cube covers the same area as the real orange blob (apparent size = distance to the camera).
    The shoulder-camera refinement cannot separate this from pitch, so it is fitted first."""
    real_area = []
    for s in samples:
        hsv = cv2.cvtColor(s["real"]["wrist"], cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, np.array(ORANGE_HSV[0]), np.array(ORANGE_HSV[1]))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            real_area.append(stats[1:, cv2.CC_STAT_AREA].max())
    if len(real_area) < 3:
        log(f"[grasp offset] only {len(real_area)} usable wrist frames, keeping {twin.grasp_offset_z:+.3f} m")
        return twin.grasp_offset_z
    target = float(np.median(real_area))
    best, best_err, table = twin.grasp_offset_z, np.inf, []
    for z in np.arange(-0.03, 0.0151, 0.005):
        twin.grasp_offset_z = float(z)
        areas = []
        for s in samples:
            twin.set_state(s["q"], s["width"], True)
            areas.append((twin.mask("wrist") == CLASSES["cube"]).sum())
        area = float(np.median(areas))
        table.append((round(float(z), 3), int(area)))
        if abs(area - target) < best_err:
            best, best_err = float(z), abs(area - target)
    twin.grasp_offset_z = best
    log(f"[grasp offset] real cube area in the wrist view (median) {target:.0f} px; twin area per offset {table} -> {best:+.3f} m below the EE point")
    return best


def apply_variant(twin: Twin, name: str, calib: Dict[str, Any]) -> None:
    """Model-side part of a variant (the image-side part is in render_variants)."""
    m = twin.m
    twin.restore()
    if name == "cam":
        for cam, r in calib.get("cam", {}).items():
            twin.rotate_camera(cam, np.radians(r.get("pitch_deg", 0.0)), np.radians(r.get("yaw_deg", 0.0)))
    elif name == "colour":
        for mat, rgba in (calib.get("colour", {}).get("materials") or {}).items():
            if rgba is not None:
                m.mat_rgba[m.material(mat).id] = rgba
        for geom, rgba in (calib.get("colour", {}).get("geoms") or {}).items():
            if rgba is not None:
                m.geom_matid[m.geom(geom).id] = -1
                m.geom_rgba[m.geom(geom).id] = rgba
    elif name == "light":
        # key light above the table toward the shoulder camera's side, stronger, with shadows (the scene ships
        # shadowsize=0 for speed); the fill light keeps its place
        m.light_pos[0] = [0.4, 0.3, 1.6]
        m.light_dir[0] = [-0.1, -0.15, -1.0]
        m.light_diffuse[0] = [0.5, 0.5, 0.5]
        m.light_ambient[0] = [0.25, 0.25, 0.25]
        m.light_castshadow[:] = 1
    elif name == "wrist":
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name.startswith("hand/") and "finger" in m.body(m.geom_bodyid[g]).name:
                m.geom_matid[g] = -1
                m.geom_rgba[g] = [0.03, 0.03, 0.03, 1.0]


def render_variants(twin: Twin, frame: Dict[str, Any], real: Dict[str, np.ndarray], variants: Sequence[str],
                    calib: Dict[str, Any], quality: int) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, np.ndarray]]:
    images: Dict[str, Dict[str, np.ndarray]] = {}
    masks: Dict[str, np.ndarray] = {}
    twin.restore()
    twin.set_state(frame["q"], frame["width"], frame["grasped"])
    base = {cam: twin.render(cam) for cam in CAMS}
    for cam in CAMS:
        masks[cam] = twin.mask(cam)
    images["sim_base"] = base
    for v in variants:
        if v == "base":
            continue
        if v == "pipe":
            images["sim_pipe"] = {cam: pipe_match(base[cam], real[cam], quality) for cam in CAMS}
        elif v == "bg":
            images["sim_bg"] = {cam: paste(base[cam], real[cam], masks[cam], real_where_foreground=False) for cam in CAMS}
        elif v == "bg_rev":
            images["sim_bg_rev"] = {cam: paste(base[cam], real[cam], masks[cam], real_where_foreground=True) for cam in CAMS}
        else:
            apply_variant(twin, v, calib)
            twin.set_state(frame["q"], frame["width"], frame["grasped"])
            images[f"sim_{v}"] = {cam: twin.render(cam) for cam in CAMS}
            twin.restore()
    return images, masks


def contact_sheet(rows: List[Dict[str, Any]], out_dir: str, columns: Sequence[str], n: int = 6) -> None:
    pick = rows[:: max(1, len(rows) // n)][:n]
    tiles = []
    for r in pick:
        row = []
        for col in columns:
            for cam in CAMS:
                p = os.path.join(out_dir, r["images"][col][cam])
                img = cv2.imread(p)
                img = cv2.resize(img, (320, 180))
                cv2.putText(img, f"{col}/{cam} {r['phase']}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(img, f"{col}/{cam} {r['phase']}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                row.append(img)
        tiles.append(np.hstack(row))
    cv2.imwrite(os.path.join(out_dir, "contact.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])


# ------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cube_v3", help="data/lerobot/<name>")
    ap.add_argument("--episodes", default="auto:10", help="'all', 'auto:N' (N teleop demos of the latest day, spread) or a list")
    ap.add_argument("--per-phase", type=int, default=8, help="frames per phase per episode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--grasp-offset-z", default="auto", help="cube centre relative to the EE point once grasped [m], or 'auto' (fit from the wrist view)")
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--calib-samples", type=int, default=12, help="on-table frames used for the cam / colour fits")
    ap.add_argument("--calib", default=None, help="reuse another set's meta.json fits (the report set uses the tuning set's)")
    a = ap.parse_args()
    variants = [v for v in a.variants.split(",") if v]
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        ap.error(f"unknown variants {sorted(unknown)}; have {VARIANTS}")
    root = os.path.join(REPO, "data", "lerobot", a.dataset)
    os.makedirs(a.out, exist_ok=True)
    log_f = open(os.path.join(a.out, "build.log"), "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    episodes = choose_episodes(root, a.episodes)
    log(f"dataset {a.dataset}: episodes {episodes}, {a.per_phase} frames per phase, variants {variants}")
    t0 = time.time()

    # ---- frames and real images
    frames: List[Dict[str, Any]] = []
    for ep in episodes:
        d = load_episode(root, ep)
        by_phase, close, opened = phase_frames(d["cmd"], a.per_phase)
        wanted = sorted(set(i for idx in by_phase.values() for i in idx))
        real = {cam: decode_frames(os.path.join(root, "videos", "chunk-000", key, f"episode_{ep:06d}.mp4"), wanted)
                for cam, key in CAMS.items()}
        for phase, idx in by_phase.items():
            for i in idx:
                frames.append({"id": f"e{ep:03d}_f{i:04d}", "episode": ep, "frame": int(i), "phase": phase,
                               "q": d["q"][i].tolist(), "width": float(d["width"][i]), "gripper_position": float(d["gpos"][i]),
                               "grasped": bool(i >= close), "close_frame": int(close), "open_frame": int(opened),
                               "real": {cam: real[cam][i] for cam in CAMS}})
        log(f"  ep {ep}: {len(d['cmd'])} frames, close {close}, open {opened}, picked " + ", ".join(f"{k} {len(v)}" for k, v in by_phase.items()))
    log(f"{len(frames)} frames from {len(episodes)} episodes ({time.time() - t0:.0f} s)")

    # ---- twin + calibration passes
    twin = Twin(-0.01 if a.grasp_offset_z == "auto" else float(a.grasp_offset_z))
    on_table = [f for f in frames if not f["grasped"]]
    in_hand = [f for f in frames if f["grasped"]]
    pick = lambda fs: fs[:: max(1, len(fs) // a.calib_samples)][: a.calib_samples]   # noqa: E731
    if a.calib:
        calib = json.load(open(a.calib))["calib"]
        twin.grasp_offset_z = float(calib.get("grasp_offset_z", twin.grasp_offset_z))
        log(f"calibration fits reused from {a.calib}")
    else:
        calib = {}
        if a.grasp_offset_z == "auto":
            fit_grasp_offset(twin, pick(in_hand), log)
        calib["grasp_offset_z"] = twin.grasp_offset_z
        if "cam" in variants:
            calib["cam"] = refine_cameras(twin, pick(in_hand), log)
        if "colour" in variants:
            calib["colour"] = match_colours(twin, pick(on_table), log)
    # the cube's hand placement per episode: the real-vs-twin cube offset on the on-table frames once the camera
    # is refined (a known limit of the pre-grasp comparison; cm scale at the shoulder: ~10 px per cm)
    apply_variant(twin, "cam", calib)
    placement = {}
    for ep in episodes:
        r = cube_residuals(twin, "shoulder", [f for f in on_table if f["episode"] == ep][:6])
        placement[str(ep)] = np.median(r, axis=0).round(1).tolist() if len(r) else None
    twin.restore()
    log(f"cube placement offset per episode (real - twin, shoulder px, after cam refine): {placement}")

    # ---- renders
    rows = []
    for k, f in enumerate(frames):
        images, masks = render_variants(twin, f, f["real"], variants, calib, a.jpeg_quality)
        paths: Dict[str, Dict[str, str]] = {"real": {}}
        for cam in CAMS:
            p = os.path.join("images", "real", cam, f["id"] + ".png")
            os.makedirs(os.path.join(a.out, os.path.dirname(p)), exist_ok=True)
            cv2.imwrite(os.path.join(a.out, p), f["real"][cam])
            paths["real"][cam] = p
            mp = os.path.join("masks", cam, f["id"] + ".png")
            os.makedirs(os.path.join(a.out, os.path.dirname(mp)), exist_ok=True)
            cv2.imwrite(os.path.join(a.out, mp), masks[cam])
        for col, ims in images.items():
            paths[col] = {}
            for cam, rgb in ims.items():
                p = os.path.join("images", col, cam, f["id"] + ".png")
                save(os.path.join(a.out, p), rgb)
                paths[col][cam] = p
        cube_pos = twin.set_state(f["q"], f["width"], f["grasped"])
        row = {k2: v for k2, v in f.items() if k2 != "real"} | {"cube_pos": cube_pos.round(4).tolist(), "images": paths,
                                                                "masks": {cam: os.path.join("masks", cam, f["id"] + ".png") for cam in CAMS}}
        rows.append(row)
        if k % 20 == 0:
            log(f"  rendered {k + 1}/{len(frames)} ({time.time() - t0:.0f} s)")
    with open(os.path.join(a.out, "frames.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    meta = {"dataset": a.dataset, "episodes": episodes, "per_phase": a.per_phase, "variants": variants, "size": SIZE,
            "grasp_offset_z": twin.grasp_offset_z, "jpeg_quality": a.jpeg_quality, "classes": CLASSES, "calib": calib,
            "cube_placement_px": placement,
            "columns": ["real"] + [f"sim_{v}" for v in variants], "cameras": list(CAMS), "built": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    contact_sheet(rows, a.out, meta["columns"])
    counts = {p: sum(r["phase"] == p for r in rows) for p in PHASES}
    log(f"done: {len(rows)} frames {counts}, {len(meta['columns'])} columns -> {a.out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
