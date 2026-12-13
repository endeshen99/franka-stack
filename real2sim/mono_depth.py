"""Depth for scan views from RGB + known camera poses (MapAnything), so a single wrist camera can feed the scan pipeline.

Input: a directory of views as ``scripts/scan_object.py capture`` saves them (rgb, K, T_cam_base, ...; ``depth`` may be
absent or is ignored).  ``T_cam_base`` is camera -> base in OpenCV axes, which is exactly MapAnything's camera-to-world
convention with the robot base as the world.  Output: the same views with ``depth`` filled from the prediction
(NaN where the model masks), the original depth kept as ``depth_ref`` when it existed, and ``mono.json`` with per-view
statistics, so ``scan_object.py fit`` and the rest of ``real2sim/scan_pipeline.py`` run unchanged.

The model takes the poses as soft input: its output world is its first view and its camera baselines come out off by
tens of percent, with the depth scaled the same way.  ``--rescale`` multiplies the depth by the median ratio of
given to predicted baselines; on the sim sweep that made things worse (baselines too short, depth too long), so the
default keeps the model's scale.

Runs where ``mapanything`` is installed (nt-box: ``~/.venv_scan``, a Python 3.12 environment; see
notes/mono_scan_plan.md).  Model: ``facebook/map-anything-apache`` by default (Apache 2.0 weights).

    ~/.venv_scan/bin/python real2sim/mono_depth.py predict --views data/scans/mono_cube/views --out data/scans/mono_cube_mono
    ~/.venv_scan/bin/python real2sim/mono_depth.py compare --views data/scans/mono_cube_mono/views
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = "facebook/map-anything-apache"


# --------------------------------------------------------------------------------------------- views
def load_views(d: str) -> List[Dict[str, Any]]:
    files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".npz"))
    out = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        out.append({k: z[k] for k in z.files} | {"path": f})
    return out


def rot_angle_deg(R: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


# --------------------------------------------------------------------------------------------- remap
def remap_depth(depth_proc: np.ndarray, K_proc: np.ndarray, K_orig: np.ndarray, shape_orig: Sequence[int],
                mask_proc: Optional[np.ndarray] = None) -> np.ndarray:
    """Depth predicted on the processed image (resized / cropped, intrinsics ``K_proc``) -> the original pixel grid.

    The processed image is an affine re-sampling of the original, so a pixel (u, v) of the original maps to
    K_proc K_orig^-1 (u, v, 1) in the processed image.  Bilinear sampling; NaN outside or where masked."""
    import cv2
    H, W = int(shape_orig[0]), int(shape_orig[1])
    A = K_proc @ np.linalg.inv(K_orig)
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    up = (A[0, 0] * u + A[0, 1] * v + A[0, 2]).astype(np.float32)
    vp = (A[1, 0] * u + A[1, 1] * v + A[1, 2]).astype(np.float32)
    d = depth_proc.astype(np.float32)
    if mask_proc is not None:
        d = np.where(mask_proc.astype(bool), d, np.nan).astype(np.float32)
    out = cv2.remap(d, up, vp, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    hp, wp = depth_proc.shape[:2]
    out[(up < 0) | (up > wp - 1) | (vp < 0) | (vp > hp - 1)] = np.nan
    return out


# --------------------------------------------------------------------------------------------- prediction
def predict(views: List[Dict[str, Any]], model_id: str = DEFAULT_MODEL, use_poses: bool = True, use_intrinsics: bool = True,
            memory_efficient: bool = True, minibatch: Optional[int] = 1, device: Optional[str] = None,
            rescale_to_poses: bool = False, log=print) -> List[Dict[str, Any]]:
    """-> per view: depth (original resolution, NaN masked), conf_mean, mask_fraction, predicted pose and intrinsics."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    model = MapAnything.from_pretrained(model_id).to(dev)
    model.eval()
    log(f"model {model_id} on {dev} ({time.time() - t0:.0f} s)")
    inputs = []
    for v in views:
        rgb = np.ascontiguousarray(v["rgb"][..., :3])
        item: Dict[str, Any] = {"img": torch.tensor(rgb, dtype=torch.float32), "is_metric_scale": torch.tensor([True])}
        if use_intrinsics:
            item["intrinsics"] = torch.tensor(np.asarray(v["K"], dtype=np.float32))
        if use_poses:
            item["camera_poses"] = torch.tensor(np.asarray(v["T_cam_base"], dtype=np.float32))
        inputs.append(item)
    t0 = time.time()
    processed = preprocess_inputs(inputs)
    with torch.no_grad():
        preds = model.infer(processed, memory_efficient_inference=memory_efficient, minibatch_size=minibatch, use_amp=True,
                            amp_dtype="bf16", apply_mask=True, mask_edges=True, apply_confidence_mask=False,
                            ignore_pose_inputs=not use_poses, ignore_calibration_inputs=not use_intrinsics)
    log(f"inference on {len(views)} views: {time.time() - t0:.1f} s")
    scale_fix = 1.0
    if rescale_to_poses and len(views) > 1:
        T0, P0 = np.asarray(views[0]["T_cam_base"], float), _np(preds[0]["camera_poses"])[0]
        ratios = []
        for v, p in zip(views[1:], preds[1:]):
            b_in = np.linalg.norm((np.linalg.inv(T0) @ np.asarray(v["T_cam_base"], float))[:3, 3])
            b_pred = np.linalg.norm((np.linalg.inv(P0) @ _np(p["camera_poses"])[0])[:3, 3])
            if b_in > 0.02 and b_pred > 1e-6:
                ratios.append(b_in / b_pred)
        if ratios:
            scale_fix = float(np.median(ratios))
            log(f"rescale to the given baselines: x{scale_fix:.3f} (per-view ratios {np.round(ratios, 3).tolist()})")
    out = []
    for v, p in zip(views, preds):
        depth_proc = _np(p["depth_z"])[0, ..., 0] * scale_fix
        mask = _np(p["mask"])[0, ..., 0] if "mask" in p else np.ones_like(depth_proc, bool)
        K_proc = _np(p["intrinsics"])[0]
        depth = remap_depth(depth_proc, K_proc, np.asarray(v["K"], float), v["rgb"].shape[:2], mask)
        conf = _np(p["conf"])[0] if "conf" in p else None
        pose = _np(p["camera_poses"])[0].copy()
        pose[:3, 3] *= scale_fix
        out.append({"depth": depth, "conf_mean": float(np.nanmean(conf)) if conf is not None else None,
                    "mask_fraction": float(np.isfinite(depth).mean()), "pose_pred": pose, "K_pred": K_proc,
                    "scale": float(np.ravel(_np(p["metric_scaling_factor"]))[0]) if "metric_scaling_factor" in p else None,
                    "scale_fix": scale_fix})
    return out


def _np(t) -> np.ndarray:
    return t.detach().float().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)


# --------------------------------------------------------------------------------------------- commands
def cmd_predict(a) -> int:
    views = load_views(a.views)
    if a.max_views and len(views) > a.max_views:
        idx = np.linspace(0, len(views) - 1, a.max_views).round().astype(int)
        views = [views[i] for i in idx]
    if a.camera:
        views = [v for v in views if str(v.get("camera", "")) == a.camera]
    print(f"{len(views)} views from {a.views}")
    res = predict(views, a.model, use_poses=not a.no_poses, use_intrinsics=not a.no_intrinsics,
                  memory_efficient=not a.no_memory_efficient, minibatch=a.minibatch, rescale_to_poses=a.rescale)
    out_views = os.path.join(a.out, "views")
    os.makedirs(out_views, exist_ok=True)
    report = {"model": a.model, "use_poses": not a.no_poses, "use_intrinsics": not a.no_intrinsics, "views": []}
    for v, r in zip(views, res):
        d = {k: v[k] for k in v if k not in ("path", "depth")}
        d["depth"] = r["depth"].astype(np.float32)
        row = {"name": str(v.get("name", os.path.basename(v["path"]))), "mask_fraction": round(r["mask_fraction"], 3),
               "conf_mean": None if r["conf_mean"] is None else round(r["conf_mean"], 3), "scale": r["scale"]}
        if "depth" in v and np.isfinite(v["depth"]).any():
            d["depth_ref"] = v["depth"].astype(np.float32)
            row.update(depth_stats(r["depth"], v["depth"]))
        # the model's world frame is its reference view (view 0): compare poses RELATIVE to view 0
        T0, P0 = np.asarray(views[0]["T_cam_base"], float), res[0]["pose_pred"]
        rel_in = np.linalg.inv(T0) @ np.asarray(v["T_cam_base"], float)
        rel_pred = np.linalg.inv(P0) @ r["pose_pred"]
        row["relpose_drift_mm"] = round(1000 * float(np.linalg.norm(rel_pred[:3, 3] - rel_in[:3, 3])), 2)
        row["relpose_drift_deg"] = round(rot_angle_deg(rel_pred[:3, :3] @ rel_in[:3, :3].T), 3)
        row["baseline_in_mm"] = round(1000 * float(np.linalg.norm(rel_in[:3, 3])), 1)
        np.savez_compressed(os.path.join(out_views, os.path.basename(v["path"])), **d)
        report["views"].append(row)
        print("  " + " ".join(f"{k}={val}" for k, val in row.items()))
    with open(os.path.join(a.out, "mono.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {len(res)} views to {out_views}")
    return 0


def depth_stats(pred: np.ndarray, ref: np.ndarray, near: float = 0.05, far: float = 2.0) -> Dict[str, Any]:
    ok = np.isfinite(pred) & np.isfinite(ref) & (ref > near) & (ref < far)
    if ok.sum() < 100:
        return {"n_compared": int(ok.sum())}
    e = pred[ok] - ref[ok]
    return {"n_compared": int(ok.sum()), "pred_over_ref_median": round(float(np.median(pred[ok] / ref[ok])), 3),
            "abs_err_median_mm": round(1000 * float(np.median(np.abs(e))), 2),
            "abs_err_p90_mm": round(1000 * float(np.percentile(np.abs(e), 90)), 2), "bias_mm": round(1000 * float(np.median(e)), 2),
            "rel_err_median_pct": round(100 * float(np.median(np.abs(e) / ref[ok])), 2),
            "coverage_of_ref": round(float((np.isfinite(pred) & np.isfinite(ref)).sum() / max(1, np.isfinite(ref).sum())), 3)}


def plane_check(views_dir: str, plane_z: float = 0.0, far: float = 2.0) -> List[Dict[str, Any]]:
    """Per view: the predicted points in the base frame vs the table plane z = plane_z (a scale/orientation check when
    no reference depth exists): median height, spread, and fraction within 2 cm of the plane."""
    rows = []
    for v in load_views(views_dir):
        d, K, T = v["depth"], np.asarray(v["K"], float), np.asarray(v["T_cam_base"], float)
        H, W = d.shape
        u, vv = np.meshgrid(np.arange(W), np.arange(H))
        ok = np.isfinite(d) & (d < far)
        z = d[ok]
        pc = np.stack([(u[ok] - K[0, 2]) / K[0, 0] * z, (vv[ok] - K[1, 2]) / K[1, 1] * z, z])
        h = (T[:3, :3] @ pc).T[:, 2] + T[2, 3] - plane_z
        rows.append({"name": str(v.get("name", "")), "cam_height_m": round(float(T[2, 3] - plane_z), 3), "n": int(ok.sum()),
                     "height_median_mm": round(1000 * float(np.median(h)), 1), "height_p10_mm": round(1000 * float(np.percentile(h, 10)), 1),
                     "height_p90_mm": round(1000 * float(np.percentile(h, 90)), 1), "within_2cm": round(float((np.abs(h) < 0.02).mean()), 3)})
    return rows


def cmd_plane(a) -> int:
    for r in plane_check(a.views, a.plane_z):
        print("  " + " ".join(f"{k}={val}" for k, val in r.items()))
    return 0


def cmd_compare(a) -> int:
    views = load_views(a.views)
    rows = []
    for v in views:
        if "depth_ref" not in v:
            continue
        rows.append({"name": str(v.get("name", "")), **depth_stats(v["depth"], v["depth_ref"])})
        print("  " + " ".join(f"{k}={val}" for k, val in rows[-1].items()))
    if rows:
        med = np.median([r["abs_err_median_mm"] for r in rows if "abs_err_median_mm" in r])
        print(f"{len(rows)} views; median of per-view median abs error {med:.1f} mm")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--views", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--no-poses", action="store_true", help="do not give the model the camera poses")
    p.add_argument("--no-intrinsics", action="store_true")
    p.add_argument("--no-memory-efficient", action="store_true")
    p.add_argument("--minibatch", type=int, default=1)
    p.add_argument("--rescale", action="store_true", help="rescale depth so the predicted camera baselines match the given poses (sim test: made it worse, the model's baselines and depth disagree in opposite directions; off by default)")
    p.add_argument("--max-views", type=int, default=0)
    p.add_argument("--camera", default=None, help="keep only views of this camera (e.g. wrist)")
    p.set_defaults(fn=cmd_predict)
    t = sub.add_parser("plane", help="no reference depth: predicted points vs the table plane")
    t.add_argument("--views", required=True)
    t.add_argument("--plane-z", type=float, default=0.012, help="table height in the base frame [m]")
    t.set_defaults(fn=cmd_plane)
    c = sub.add_parser("compare")
    c.add_argument("--views", required=True)
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
