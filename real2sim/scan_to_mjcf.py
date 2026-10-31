"""Real-to-sim object pipeline: phone scan (OBJ/GLB/PLY + texture) -> MuJoCo asset.

    .venv/bin/python real2sim/scan_to_mjcf.py scan.obj --name cup --height-mm 90 --mass-g 250 \\
        --remove-floor --material ceramic [--width-mm 60] [--upright] [--hollow] [--grasp-width 0.06]

Stages (each a function with a unit test in tests/test_scan_pipeline.py):
  ingest -> clean -> canonicalize -> scale -> collision -> physics -> emit -> validate

Output: sim/assets/<name>/{visual.obj, <texture>, collision_XX.obj, <name>.xml, meta.json}.  The XML is an
MJCF fragment whose mesh/texture paths are plain filenames relative to its own directory.  MuJoCo has a
single global ``meshdir``, so a fragment included with ``<include>`` from a scene that overrides meshdir
(sim/scenes/table_cup.xml does, for the Menagerie robot) cannot find its meshes; attach it instead with
``sim.sim_robot.build_model(scene, extra_assets=[xml])`` (MjSpec.attach resolves paths per fragment), or
include it from a scene without a meshdir override.

Dependencies: trimesh, coacd, pymeshlab, numpy, Pillow (and mujoco for validation).  No scipy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import inspect
import json
import math
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from robot import WORKSPACE_REACH, workspace_to_base  # noqa: E402

DEFAULT_OUT = os.path.join(REPO_ROOT, "sim", "assets")
# where an emitted body stands until a task moves it: the cube nominal on the cell table (robot.py workspace frame)
DEFAULT_BODY_POS = tuple(round(float(v), 4) for v in workspace_to_base(WORKSPACE_REACH, -0.10, 0.0))
DEFAULT_LOGS = os.path.join(REPO_ROOT, "logs")

# MuJoCo friction triple (sliding, torsional, rolling) per material; torsional/rolling at MuJoCo defaults
MATERIALS: Dict[str, Tuple[float, float, float]] = {
    "ceramic": (0.8, 0.005, 0.0001),
    "glass": (0.5, 0.005, 0.0001),
    "plastic": (0.6, 0.005, 0.0001),
    "steel": (0.4, 0.005, 0.0001),
    "silicone": (1.2, 0.01, 0.0002),
    "paper": (0.6, 0.005, 0.0001),
    "wood": (0.7, 0.005, 0.0001),
}
MASS_SOURCES = ("measured", "estimated")
FLOOR_BAND_FRAC = 0.03        # lowest fraction of the height used to fit the floor plane
FLOOR_MARGIN_M_FRAC = 0.03    # cut everything within this fraction of the height above the plane ...
FLOOR_MARGIN_MIN_M = 0.003    # ... but at least this much: real table scans are not planar below ~3 mm
HANDLE_RADIUS_RATIO = 1.25    # points farther than this x median radius count as a protrusion
HANDLE_MIN_FRAC = 0.01


def log(msg: str) -> None:
    print(f"[scan_to_mjcf] {msg}")


# --------------------------------------------------------------------------------------
# 1. Ingest
# --------------------------------------------------------------------------------------
@dataclass
class Ingested:
    mesh: trimesh.Trimesh
    source: str
    texture: Optional[Image.Image]
    texture_name: str                 # output filename for the texture (follows the source)
    info: Dict[str, Any] = field(default_factory=dict)


def _source_texture_name(path: str, mesh: trimesh.Trimesh) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    if path.lower().endswith(".obj"):
        try:
            with open(path, errors="ignore") as f:
                mtls = [l.split(None, 1)[1].strip() for l in f if l.startswith("mtllib")]
            for m in mtls:
                mp = os.path.join(os.path.dirname(path), m)
                if os.path.exists(mp):
                    with open(mp, errors="ignore") as f:
                        for l in f:
                            if l.strip().startswith("map_Kd"):
                                return os.path.basename(l.split(None, 1)[1].strip())
        except OSError:
            pass
    img = getattr(getattr(mesh.visual, "material", None), "image", None)
    ext = ".png"
    if img is not None and getattr(img, "format", None):
        ext = "." + img.format.lower().replace("jpeg", "jpg")
    return f"{stem}_texture{ext}"


UP_AXES = {"z": None, "y": ([1, 0, 0], 90.0), "x": ([0, 1, 0], -90.0), "-z": ([1, 0, 0], 180.0),
           "-y": ([1, 0, 0], -90.0), "-x": ([0, 1, 0], 90.0)}


def ingest(path: str, up_axis: str = "z") -> Ingested:
    """Load OBJ/GLB/PLY as one triangle mesh, keeping UVs and the texture image.

    ``up_axis``: which scan axis points up; the mesh is rotated so it becomes +z (Scaniverse, Polycam and
    glTF exports are Y-up: pass "y")."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if up_axis not in UP_AXES:
        raise ValueError(f"up_axis must be one of {sorted(UP_AXES)}")
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{path}: no triangle mesh found")
    if UP_AXES[up_axis] is not None:
        axis, deg = UP_AXES[up_axis]
        uv = mesh.visual.uv.copy() if isinstance(mesh.visual, trimesh.visual.TextureVisuals) and mesh.visual.uv is not None else None
        img = getattr(getattr(mesh.visual, "material", None), "image", None)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(math.radians(deg), axis))
        if uv is not None:
            mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=img)
    tex = None
    vis = mesh.visual
    if isinstance(vis, trimesh.visual.TextureVisuals) and vis.uv is not None:
        tex = getattr(vis.material, "image", None)
        if tex is None and hasattr(vis.material, "baseColorTexture"):
            tex = vis.material.baseColorTexture
    elif isinstance(vis, trimesh.visual.ColorVisuals) and vis.kind is not None:
        log("source has vertex colours, no texture: colours are baked into a 1x1 texture-less visual")
    info = {"faces": int(len(mesh.faces)), "vertices": int(len(mesh.vertices)), "up_axis": up_axis,
            "extents": mesh.extents.tolist(), "has_uv": tex is not None, "watertight": bool(mesh.is_watertight)}
    return Ingested(mesh, os.path.abspath(path), tex, _source_texture_name(path, mesh), info)


# --------------------------------------------------------------------------------------
# 2. Clean (pymeshlab for topology + texture-preserving decimation; trimesh for analysis)
# --------------------------------------------------------------------------------------
@dataclass
class Cleaned:
    visual: trimesh.Trimesh           # decimated, textured
    solid: trimesh.Trimesh            # full-resolution, closed (watertight if we managed)
    texture: Optional[Image.Image]
    floor_plane: Optional[Tuple[np.ndarray, np.ndarray]]   # (point, unit normal pointing into the object)
    info: Dict[str, Any] = field(default_factory=dict)


def _write_textured_obj(mesh: trimesh.Trimesh, texture: Optional[Image.Image], path: str) -> None:
    m = mesh.copy()
    if texture is not None and isinstance(mesh.visual, trimesh.visual.TextureVisuals) and mesh.visual.uv is not None:
        m.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv.copy(), image=texture)
    m.export(path)


def _mesh_ids(ms) -> List[int]:
    out = []
    for i in range(max(64, 4 * ms.mesh_number() + 8)):
        try:
            ms.mesh(i)
            out.append(i)
        except Exception:  # noqa: BLE001 - id not present
            pass
    return out


def _largest_component(ms, pick_near: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Keep one connected component of the current mesh: the largest, or with ``pick_near`` the one whose
    vertex centroid is nearest that point (scan units). Returns what was chosen."""
    cur = ms.current_mesh_id()
    ms.generate_splitting_by_connected_components()
    ids = [i for i in _mesh_ids(ms) if i != cur]      # ids are not contiguous after deletions
    if not ids:
        return {"components": 1}
    sizes = {i: ms.mesh(i).face_number() for i in ids}
    if pick_near is not None:
        p0 = np.asarray(pick_near, dtype=float).reshape(3)
        dists = {i: float(np.linalg.norm(ms.mesh(i).vertex_matrix().mean(axis=0) - p0)) for i in ids}
        keep = min(dists, key=dists.get)
        chosen = {"components": len(ids), "rule": "pick_near", "distance": dists[keep], "faces": sizes[keep]}
    else:
        keep = max(sizes, key=sizes.get)
        chosen = {"components": len(ids), "rule": "largest", "faces": sizes[keep]}
    for i in list(sizes) + [cur]:
        if i != keep:
            ms.set_current_mesh(i)
            ms.delete_current_mesh()
    ms.set_current_mesh(keep)
    return chosen


def crop_mesh(mesh: trimesh.Trimesh, box: Sequence[float]) -> trimesh.Trimesh:
    """Drop faces that lie fully outside the axis-aligned box (xmin,ymin,zmin,xmax,ymax,zmax, scan units)."""
    b = np.asarray(box, dtype=float).reshape(6)
    lo, hi = np.minimum(b[:3], b[3:]), np.maximum(b[:3], b[3:])
    inside = np.all((mesh.vertices >= lo) & (mesh.vertices <= hi), axis=1)
    keep = inside[mesh.faces].any(axis=1)
    if not keep.any():
        raise ValueError(f"--crop {box}: no faces inside the box (mesh bounds {mesh.bounds.tolist()})")
    out = mesh.copy()
    out.update_faces(keep)
    out.remove_unreferenced_vertices()
    return out


def _fit_plane(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[-1] / np.linalg.norm(vt[-1])


def fit_floor_plane(vertices: np.ndarray, band_frac: float = FLOOR_BAND_FRAC) -> Tuple[np.ndarray, np.ndarray]:
    """Plane of the captured floor: seed with the lowest band of vertices, then refit on all vertices within
    a tolerance of the plane (so a tilted slab, whose lowest band is only a strip, is recovered whole).
    The normal points toward the object (up)."""
    z = vertices[:, 2]
    h = float(z.max() - z.min())
    seed = vertices[z <= z.min() + max(0.10 * h, 1e-6)]    # lowest 10 % of the height
    c, n = _fit_plane(seed)
    n0 = n.copy()
    tol = max(0.01 * h, 1e-6)                              # inlier band: 1 % of the height
    for _ in range(3):
        d = (vertices - c) @ n
        inl = vertices[np.abs(d) < tol]
        if len(inl) < 10:
            break
        c2, n2 = _fit_plane(inl)
        if abs(float(np.dot(n2, n0))) < math.cos(math.radians(30)):
            break                                          # refit drifted onto the object's walls: keep the seed
        c, n = c2, n2
    if np.dot(n, vertices.mean(axis=0) - c) < 0:
        n = -n
    return c, n


def clean(ing: Ingested, remove_floor: bool = False, visual_faces: int = 15000,
          work_dir: Optional[str] = None, crop: Optional[Sequence[float]] = None,
          pick_near: Optional[Sequence[float]] = None, floor_margin_m: Optional[float] = None) -> Cleaned:
    """crop: bounding box applied before anything else (uncropped scans of a whole table); pick_near: keep the
    connected component nearest this point instead of the largest (one object out of a multi-object scan)."""
    import pymeshlab

    work = work_dir or tempfile.mkdtemp(prefix="scan_clean_")
    src = os.path.join(work, "in.obj")
    mesh = ing.mesh
    info: Dict[str, Any] = {"faces_in": int(len(mesh.faces))}
    if crop is not None:
        mesh = crop_mesh(mesh, crop)
        info["crop"] = [float(x) for x in crop]
        info["faces_after_crop"] = int(len(mesh.faces))
    _write_textured_obj(mesh, ing.texture, src)
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(src)
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_duplicate_faces()
    info["component"] = _largest_component(ms, pick_near)
    info["faces_largest_component"] = ms.current_mesh().face_number()

    floor_plane = None
    if remove_floor:
        v = ms.current_mesh().vertex_matrix()
        c, n = fit_floor_plane(v)
        h = float(v[:, 2].max() - v[:, 2].min())
        margin = floor_margin_m if floor_margin_m is not None else max(FLOOR_MARGIN_M_FRAC * h, FLOOR_MARGIN_MIN_M)
        d0 = float(np.dot(c, n))
        cond = f"(x*({n[0]:.9f})+y*({n[1]:.9f})+z*({n[2]:.9f})) < {d0 + margin:.9f}"
        ms.compute_selection_by_condition_per_vertex(condselect=cond)
        ms.compute_selection_transfer_vertex_to_face(inclusive=False)   # faces touching any selected vertex
        ms.meshing_remove_selected_vertices_and_faces()
        _largest_component(ms, pick_near)
        # flatten the ragged cut boundary onto the offset plane so the base cap is planar and the object rests flat
        t = d0 + margin
        dist = f"(x*({n[0]:.9f})+y*({n[1]:.9f})+z*({n[2]:.9f}))"
        band = f"(({dist}) < {t + 0.4 * margin:.9f})"
        ms.compute_coord_by_function(
            x=f"{band} ? x + ({n[0]:.9f})*({t:.9f} - {dist}) : x",
            y=f"{band} ? y + ({n[1]:.9f})*({t:.9f} - {dist}) : y",
            z=f"{band} ? z + ({n[2]:.9f})*({t:.9f} - {dist}) : z")
        floor_plane = (c, n)
        info["floor_plane_point"] = c.tolist()
        info["floor_plane_normal"] = n.tolist()
        info["floor_cut_margin_m"] = margin
        info["faces_after_floor_cut"] = ms.current_mesh().face_number()

    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    full_id = ms.current_mesh_id()

    # --- visual: texture-preserving decimation of a copy BEFORE hole filling (filled faces have no UVs)
    target = max(int(visual_faces), 100)
    ms.generate_copy_of_current_mesh()
    vis_id = ms.current_mesh_id()
    if ms.current_mesh().face_number() > target:
        try:
            if ms.current_mesh().has_wedge_tex_coord():
                ms.meshing_decimation_quadric_edge_collapse_with_texture(targetfacenum=target, preserveboundary=True)
                info["decimation"] = "quadric_with_texture"
            else:
                raise RuntimeError("no wedge texcoords")
        except Exception as exc:  # noqa: BLE001 - inconsistent UVs: fall back to plain decimation (UVs lost)
            info["decimation"] = f"quadric_plain ({str(exc)[:80]})"
            ms.meshing_decimation_quadric_edge_collapse(targetfacenum=target, preserveboundary=True)
    vis_dir = os.path.join(work, "vis")       # fresh dir: pymeshlab will not overwrite an existing texture file
    os.makedirs(vis_dir, exist_ok=True)
    vis_path = os.path.join(vis_dir, "visual.obj")
    try:
        ms.save_current_mesh(vis_path)
    except Exception:  # noqa: BLE001 - pymeshlab >= 2025.7 raises its own PyMeshLabException (not a RuntimeError)
        # when it cannot write the texture copy ("Failed to save the image .../material_0.png"); the geometry and
        # UVs are what we need, the source texture is re-attached below either way, so the output is identical
        ms.save_current_mesh(vis_path, save_textures=False)
    visual = trimesh.load(vis_path, force="mesh", process=False)
    texture = ing.texture
    if isinstance(visual.visual, trimesh.visual.TextureVisuals) and visual.visual.uv is not None and texture is not None:
        visual.visual = trimesh.visual.TextureVisuals(uv=visual.visual.uv, image=texture)

    # --- solid: close holes on the full-resolution mesh, make it watertight
    ms.set_current_mesh(full_id)
    solid = None
    for rnd in range(4):     # merge -> repair -> close holes; the cut boundary usually needs two passes
        ms.meshing_remove_duplicate_vertices()
        ms.meshing_remove_duplicate_faces()
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()
        try:
            ms.meshing_close_holes(maxholesize=100000)
        except Exception as exc:  # noqa: BLE001 - closing can fail on bad boundaries; we check watertightness below
            info["close_holes_error"] = str(exc)[:200]
        ms.meshing_re_orient_faces_coherently()
        m = ms.current_mesh()
        solid = trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=True)
        info["watertight_rounds"] = rnd + 1
        if solid.is_watertight:
            break
        ms.add_mesh(pymeshlab.Mesh(np.asarray(solid.vertices, dtype=np.float64), np.asarray(solid.faces, dtype=np.int32)))
    trimesh.repair.fix_normals(solid)
    if solid.is_watertight and solid.volume < 0:
        solid.invert()
    info["watertight"] = bool(solid.is_watertight)
    if not solid.is_watertight:
        # Open mesh (typically the uncaptured bottom). If the convex hull hugs the surface (most of the open
        # mesh's area lies within 2 mm of its hull), the object is near-convex: use the hull as the solid.
        hull = convex_hull(solid)
        frac = _fraction_near_surface(solid, hull, 0.002)
        info["hull_surface_fraction"] = frac
        if frac > 0.85:
            solid = hull
            info["watertight"] = True
            info["solid_source"] = "convex_hull_of_open_mesh"
    info["faces_solid"] = int(len(solid.faces))
    info["faces_visual"] = int(len(visual.faces))
    info["visual_has_uv"] = bool(isinstance(visual.visual, trimesh.visual.TextureVisuals) and visual.visual.uv is not None)
    return Cleaned(visual, solid, texture, floor_plane, info)


# --------------------------------------------------------------------------------------
# 3. Canonicalize + 4. Scale
# --------------------------------------------------------------------------------------
def _rotation_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0])[:3, :3]
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


def detect_handle_yaw(solid: trimesh.Trimesh) -> Optional[float]:
    """Yaw (rad) of a handle-like protrusion about the z axis, or None if the object is round."""
    c = solid.triangles.mean(axis=1)                 # face centroids, area weighted (robust to remeshing density)
    a = solid.area_faces
    centre = (c[:, :2] * a[:, None]).sum(axis=0) / a.sum()
    xy = c[:, :2] - centre
    r = np.linalg.norm(xy, axis=1)
    order = np.argsort(r)
    cum = np.cumsum(a[order]) / a.sum()
    rmed = float(r[order][np.searchsorted(cum, 0.5)])    # area-weighted median radius
    far = r > HANDLE_RADIUS_RATIO * rmed
    if a[far].sum() / a.sum() < HANDLE_MIN_FRAC:
        return None
    w = a[far]
    ang = np.arctan2(xy[far, 1], xy[far, 0])
    mean_dir = np.array([(np.cos(ang) * w).sum(), (np.sin(ang) * w).sum()]) / w.sum()
    if np.linalg.norm(mean_dir) < 0.5:        # protrusions all around: not a handle
        return None
    return float(math.atan2(mean_dir[1], mean_dir[0]))


def canonicalize(cl: Cleaned, upright: bool = False, yaw_deg: Optional[float] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return the 4x4 transform (applied in place to visual + solid) and info.

    up axis: the scan's z by default; --upright rotates the floor-plane normal (if --remove-floor fitted one)
    or else the largest-variance PCA axis to +z.  Base on z=0, centroid on the z axis, handle to +x.
    """
    info: Dict[str, Any] = {"upright": upright}
    R = np.eye(3)
    if upright:
        if cl.floor_plane is not None:
            up = cl.floor_plane[1]
            info["up_source"] = "floor_plane_normal"
        else:
            c = cl.solid.vertices.mean(axis=0)
            _, _, vt = np.linalg.svd(cl.solid.vertices - c, full_matrices=False)
            up = vt[0]
            if up[2] < 0:
                up = -up
            info["up_source"] = "pca_largest_variance"
        R = _rotation_a_to_b(up, np.array([0.0, 0.0, 1.0]))
        info["upright_correction_deg"] = float(math.degrees(math.acos(max(-1.0, min(1.0, float(up[2]))))))
    T1 = np.eye(4)
    T1[:3, :3] = R
    for m in (cl.visual, cl.solid):
        m.apply_transform(T1)
    # yaw: handle to +x, or override
    if yaw_deg is not None:
        yaw = math.radians(yaw_deg)
        info["yaw_source"] = "override"
    else:
        h = detect_handle_yaw(cl.solid)
        yaw = -h if h is not None else 0.0
        info["yaw_source"] = "handle" if h is not None else "none"
        info["handle_yaw_detected_deg"] = None if h is None else float(math.degrees(h))
    T2 = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])
    for m in (cl.visual, cl.solid):
        m.apply_transform(T2)
    # base on z = 0, centroid on the z axis
    cen = cl.solid.center_mass if cl.solid.is_watertight else cl.solid.vertices.mean(axis=0)
    zmin = float(min(cl.solid.bounds[0][2], cl.visual.bounds[0][2]))
    T3 = trimesh.transformations.translation_matrix([-cen[0], -cen[1], -zmin])
    for m in (cl.visual, cl.solid):
        m.apply_transform(T3)
    T = T3 @ T2 @ T1
    info["yaw_applied_deg"] = float(math.degrees(yaw))
    return T, info


def scale_to_height(cl: Cleaned, height_mm: float, width_mm: Optional[float] = None) -> Dict[str, Any]:
    h = float(cl.solid.extents[2])
    s = (height_mm / 1000.0) / h
    S = np.diag([s, s, s, 1.0])
    for m in (cl.visual, cl.solid):
        m.apply_transform(S)
    ext = cl.solid.extents
    bb = cl.solid.bounds
    info = {"scale_factor": s, "scan_height_units": h, "height_m": float(ext[2]),
            "width_x_m": float(ext[0]), "width_y_m": float(ext[1]),
            "bbox_size": ext.tolist(), "bbox_min": bb[0].tolist(), "bbox_max": bb[1].tolist(),
            "bbox_center": ((bb[0] + bb[1]) / 2).tolist()}
    if cl.solid.is_watertight:
        vol, bbox_vol = float(cl.solid.volume), float(np.prod(ext))
        info["volume_m3"], info["volume_to_bbox"] = vol, vol / bbox_vol
        if vol < 0.1 * bbox_vol:
            log(f"WARNING: volume is only {100 * vol / bbox_vol:.1f} % of the bounding box; check the mesh")
    if width_mm is not None:
        meas = width_mm / 1000.0
        wmax = float(max(ext[0], ext[1]))
        info["width_mm_measured"] = width_mm
        info["width_residual_mm"] = (wmax - meas) * 1000.0
    return info


# --------------------------------------------------------------------------------------
# 5. Collision
# --------------------------------------------------------------------------------------
@dataclass
class Primitive:
    kind: str                      # cylinder | box | capsule | sphere
    size: List[float]              # MuJoCo size semantics
    pos: List[float]
    quat: List[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])   # wxyz

    def to_mesh(self) -> trimesh.Trimesh:
        if self.kind == "cylinder":
            m = trimesh.creation.cylinder(radius=self.size[0], height=2 * self.size[1], sections=32)
        elif self.kind == "box":
            m = trimesh.creation.box(extents=[2 * s for s in self.size])
        elif self.kind == "capsule":
            m = trimesh.creation.capsule(radius=self.size[0], height=2 * self.size[1])
        elif self.kind == "sphere":
            m = trimesh.creation.icosphere(radius=self.size[0])
        else:
            raise ValueError(self.kind)
        T = trimesh.transformations.quaternion_matrix(self.quat)
        T[:3, 3] = self.pos
        m.apply_transform(T)
        return m


def parse_primitive(spec: str) -> Primitive:
    """'cylinder:r=0.03,h=0.09[,pos=0,0,0.045]'  'box:x=0.05,y=0.05,z=0.02'  'capsule:r=0.01,h=0.08'  'sphere:r=0.02'.

    h is the full height; pos defaults to the primitive standing on z = 0 (centre at half height)."""
    kind, _, rest = spec.partition(":")
    kind = kind.strip().lower()
    kv: Dict[str, List[float]] = {}
    for m in re.finditer(r"(\w+)=((?:-?\d*\.?\d+(?:e-?\d+)?)(?:,-?\d*\.?\d+(?:e-?\d+)?)*)", rest):
        kv[m.group(1)] = [float(x) for x in m.group(2).split(",")]
    try:
        if kind == "cylinder":
            r, h = kv["r"][0], kv["h"][0]
            size, zc = [r, h / 2], h / 2
        elif kind == "box":
            x, y, z = kv["x"][0], kv["y"][0], kv["z"][0]
            size, zc = [x / 2, y / 2, z / 2], z / 2
        elif kind == "capsule":
            r, h = kv["r"][0], kv["h"][0]
            size, zc = [r, h / 2], h / 2 + r
        elif kind == "sphere":
            r = kv["r"][0]
            size, zc = [r], r
        else:
            raise ValueError(f"unknown primitive {kind!r}")
    except KeyError as exc:
        raise ValueError(f"primitive {spec!r} is missing {exc}") from exc
    pos = kv.get("pos", [0.0, 0.0, zc])
    quat = kv.get("quat", [1.0, 0.0, 0.0, 0.0])
    return Primitive(kind, size, pos, quat)


def _run_coacd_subprocess(solid: trimesh.Trimesh, kwargs: Dict[str, Any], timeout: float = 600.0):
    """Returns a list of (vertices, faces) or None if CoACD crashed/timed out."""
    import subprocess

    work = tempfile.mkdtemp(prefix="coacd_")
    in_path, out_path = os.path.join(work, "in.obj"), os.path.join(work, "out.npz")
    trimesh.Trimesh(solid.vertices, solid.faces, process=False).export(in_path)
    cmd = [sys.executable, "-m", "real2sim.coacd_runner", in_path, out_path, json.dumps(kwargs)]
    try:
        r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log("CoACD timed out")
        return None
    if r.returncode != 0 or not os.path.exists(out_path):
        log(f"CoACD failed (rc={r.returncode}): {(r.stderr or r.stdout).strip()[-200:]}")
        return None
    z = np.load(out_path)
    n = int(z["n"])
    return [(z[f"v{i}"], z[f"f{i}"]) for i in range(n)]


def _fraction_near_surface(mesh: trimesh.Trimesh, ref: trimesh.Trimesh, tol: float) -> float:
    """Fraction of ``mesh`` vertices within ``tol`` of ``ref``'s surface (pymeshlab distance filter; no rtree)."""
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(ref.vertices, dtype=np.float64), np.asarray(ref.faces, dtype=np.int32)))
    ref_id = ms.current_mesh_id()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)))
    mesh_id = ms.current_mesh_id()
    ms.compute_scalar_by_distance_from_another_mesh_per_vertex(measuremesh=mesh_id, refmesh=ref_id, signeddist=False)
    q = ms.mesh(mesh_id).vertex_scalar_array()
    return float((np.abs(q) < tol).mean())


def convex_hull(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Convex hull via pymeshlab (trimesh's needs scipy, which we do not depend on)."""
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)))
    ms.generate_convex_hull()
    m = ms.current_mesh()
    hull = trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=True)
    trimesh.repair.fix_normals(hull)
    return hull


def collision(solid: trimesh.Trimesh, threshold: float = 0.02, max_hulls: int = 16, hollow: bool = False,
              primitives: Optional[Sequence[str]] = None, seed: int = 0) -> Tuple[List[trimesh.Trimesh], List[Primitive], Dict[str, Any]]:
    """CoACD convex decomposition (or primitive specs). Returns (hull meshes, primitives, info)."""
    if primitives:
        prims = [parse_primitive(s) for s in primitives]
        return [], prims, {"method": "primitives", "n_primitives": len(prims), "specs": list(primitives)}
    kwargs = dict(threshold=float(threshold), max_convex_hull=int(max_hulls), preprocess_mode="auto",
                  resolution=2000, mcts_nodes=20, mcts_iterations=150, mcts_max_depth=3, pca=False,
                  merge=True, seed=int(seed))
    # near-convex short-circuit (SimFoundry does the same at a 0.90 volume ratio): one hull is cheaper and as good
    ch = convex_hull(solid) if solid.is_watertight else None
    hull_ratio = float(solid.volume / ch.volume) if ch is not None and ch.volume > 0 else None
    if hull_ratio is not None and hull_ratio > 0.9 and not hollow:
        h = ch
        return [h], [], {"method": "convex_hull", "threshold": threshold, "max_hulls": max_hulls, "hollow": hollow,
                         "volume_ratio": hull_ratio, "n_hulls": 1, "hull_faces": [int(len(h.faces))]}
    # CoACD in a subprocess: its asserts abort the interpreter. Retry with its own remeshing preprocess,
    # then fall back to a single convex hull.
    parts, attempts = None, []
    for mode in ("auto", "on"):
        kwargs["preprocess_mode"] = mode
        parts = _run_coacd_subprocess(solid, kwargs)
        attempts.append({"preprocess_mode": mode, "ok": parts is not None, "n": None if parts is None else len(parts)})
        if parts is not None and len(parts) > 0:
            break
    if not parts:
        h = ch if ch is not None else convex_hull(solid)
        return [h], [], {"method": "convex_hull_fallback", "threshold": threshold, "max_hulls": max_hulls, "hollow": hollow,
                         "volume_ratio": hull_ratio, "coacd_attempts": attempts, "n_hulls": 1, "hull_faces": [int(len(h.faces))]}
    hulls = []
    for verts, faces in parts:
        h = trimesh.Trimesh(np.asarray(verts), np.asarray(faces), process=True)
        if len(h.faces) >= 4 and abs(h.volume) > 1e-9:
            if not h.is_watertight or h.volume < 0:
                h = convex_hull(h)         # CoACD pieces are convex; re-hull only the degenerate ones
            hulls.append(h)
    info = {"method": "coacd", "threshold": threshold, "max_hulls": max_hulls, "hollow": hollow,
            "volume_ratio": hull_ratio, "coacd_attempts": attempts, "n_hulls": len(hulls), "hull_faces": [int(len(h.faces)) for h in hulls],
            "hull_vertices_max": max((int(len(h.vertices)) for h in hulls), default=0)}
    return hulls, [], info


# --------------------------------------------------------------------------------------
# 6. Physics
# --------------------------------------------------------------------------------------
def _shell_inertia(mesh: trimesh.Trimesh, mass: float) -> Tuple[np.ndarray, np.ndarray]:
    """Thin-shell mass properties: mass spread over the surface by triangle area."""
    tri = mesh.triangles
    areas = mesh.area_faces
    cents = tri.mean(axis=1)
    w = areas / areas.sum()
    com = (cents * w[:, None]).sum(axis=0)
    d = cents - com
    I = np.zeros((3, 3))
    for wi, di in zip(w * mass, d):
        I += wi * (np.dot(di, di) * np.eye(3) - np.outer(di, di))
    return com, I


def _principal(I: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (diaginertia, quat_wxyz) with a right-handed principal frame."""
    w, V = np.linalg.eigh((I + I.T) / 2)
    if np.linalg.det(V) < 0:
        V[:, 2] = -V[:, 2]
    M = np.eye(4)
    M[:3, :3] = V
    q = trimesh.transformations.quaternion_from_matrix(M)
    return np.maximum(w, 1e-12), q


def physics(solid: trimesh.Trimesh, hulls: Sequence[trimesh.Trimesh], prims: Sequence[Primitive], mass_g: float,
            shell: bool = False, material: Optional[str] = None,
            friction: Optional[Sequence[float]] = None, mass_source: str = "measured") -> Dict[str, Any]:
    if mass_source not in MASS_SOURCES:
        raise ValueError(f"mass_source must be one of {MASS_SOURCES}")
    mass = mass_g / 1000.0
    if friction is not None:
        f = [float(x) for x in friction]
        if len(f) == 1:
            f = [f[0], 0.005, 0.0001]
        if len(f) != 3:
            raise ValueError("--friction takes one or three values")
        fr, fsrc = tuple(f), "explicit"
    else:
        mat = material or "ceramic"
        if mat not in MATERIALS:
            raise ValueError(f"unknown material {mat!r}; known: {sorted(MATERIALS)}")
        fr, fsrc = MATERIALS[mat], f"material:{mat}"
    src = ""
    if shell:
        com, I = _shell_inertia(solid, mass)
        src, volume = "thin_shell", float(solid.volume) if solid.is_watertight else None
    elif solid.is_watertight and solid.volume > 1e-9:
        volume = float(solid.volume)
        com = solid.center_mass
        I = solid.moment_inertia * (mass / volume)       # trimesh: density 1, about the centre of mass
        src = "watertight_mesh_uniform_density"
    else:
        bodies = list(hulls) or [p.to_mesh() for p in prims]
        if not bodies:
            raise ValueError("cannot compute inertia: mesh not watertight and no collision bodies")
        vols = np.array([b.volume for b in bodies])
        volume = float(vols.sum())
        com = sum(b.center_mass * b.volume for b in bodies) / volume
        I = np.zeros((3, 3))
        for b in bodies:
            m_b = mass * b.volume / volume
            d = b.center_mass - com
            I += b.moment_inertia * (m_b / b.volume) + m_b * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        src = "union_of_collision_bodies (mesh not watertight)"
    diag, quat = _principal(I)
    bb = solid.bounds
    return {"mass_kg": mass, "mass_source": mass_source, "volume_m3": volume,
            "density_kg_m3": (mass / volume) if volume else None,
            "com": [float(x) for x in com], "com_minus_bbox_center": [float(x) for x in (np.asarray(com) - (bb[0] + bb[1]) / 2)], "inertia_full": I.tolist(), "diaginertia": [float(x) for x in diag],
            "inertia_quat_wxyz": [float(x) for x in quat], "inertia_source": src,
            "friction": [float(x) for x in fr], "friction_source": fsrc}


# --------------------------------------------------------------------------------------
# 7. Emit
# --------------------------------------------------------------------------------------
def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


BASE_Z_TOL = 0.002   # m: how far the collision geometry's lowest point may sit from z = 0 (the base centre origin)


def collision_min_z(hulls: Sequence[trimesh.Trimesh], prims: Sequence[Primitive]) -> float:
    """Lowest z of the collision geometry in the body frame (hull vertices; primitives by their bounding extent)."""
    zs = [float(np.min(np.asarray(h.vertices)[:, 2])) for h in hulls if len(h.vertices)]
    for p in prims:
        size = np.asarray(p.size, dtype=float)
        if p.kind == "sphere":
            r = float(size[0])
        elif p.kind in ("capsule", "cylinder"):
            r = float(size[0]) + float(size[1])       # radius + half-length: an upper bound on the extent
        else:
            r = float(np.linalg.norm(size))            # box half-size diagonal: an upper bound for any orientation
        zs.append(float(p.pos[2]) - r)
    return min(zs) if zs else 0.0


def emit(out_dir: str, name: str, cl: Cleaned, hulls: Sequence[trimesh.Trimesh], prims: Sequence[Primitive],
         phys: Dict[str, Any], meta: Dict[str, Any], body_pos: Sequence[float] = DEFAULT_BODY_POS,
         texture_max: int = 2048) -> str:
    """Write sim/assets/<name>/{visual.obj,<texture>.png,collision_XX.obj,<name>.xml,meta.json}; return the XML path.

    MuJoCo loads PNG textures only, so the texture is written as PNG under the source's stem, downscaled so
    its longest edge is <= ``texture_max`` (phone scans ship 8k JPGs; 2k is plenty for a 15k-face visual)."""
    adir = os.path.join(out_dir, name)
    os.makedirs(adir, exist_ok=True)
    # visual mesh + texture (filenames relative to the fragment)
    vis_path = os.path.join(adir, "visual.obj")
    has_tex = cl.texture is not None and isinstance(cl.visual.visual, trimesh.visual.TextureVisuals) and cl.visual.visual.uv is not None
    if has_tex:
        tex_name = os.path.splitext(meta.get("texture_name") or "texture.png")[0] + ".png"
        img = cl.texture.convert("RGB")
        if max(img.size) > texture_max:
            f = texture_max / max(img.size)
            img = img.resize((max(1, round(img.size[0] * f)), max(1, round(img.size[1] * f))), Image.LANCZOS)
        img.save(os.path.join(adir, tex_name), optimize=True)
        meta["texture_name"] = tex_name
        meta["texture_size"] = list(img.size)
        v = cl.visual.copy()
        v.visual = trimesh.visual.TextureVisuals(uv=cl.visual.visual.uv.copy(), image=img)
        v.export(vis_path)
        # trimesh writes material.mtl + material_0.png; point the mtl at our texture file and drop the copy
        for fn in os.listdir(adir):
            if fn.startswith("material") and fn.endswith((".png", ".jpg", ".jpeg")) and fn != tex_name:
                os.remove(os.path.join(adir, fn))
        mtl = os.path.join(adir, "material.mtl")
        if os.path.exists(mtl):
            txt = re.sub(r"map_Kd .*", f"map_Kd {tex_name}", open(mtl).read())
            open(mtl, "w").write(txt)
    else:
        tex_name = None
        cl.visual.export(vis_path)
    for old in [f for f in os.listdir(adir) if re.fullmatch(r"collision_\d+\.obj", f)]:
        os.remove(os.path.join(adir, old))
    for i, h in enumerate(hulls):
        h.export(os.path.join(adir, f"collision_{i:02d}.obj"))
    # the body origin is the base centre: the lowest point of the COLLISION geometry (what the object rests on)
    # must be at z = 0, or the asset stands on a phantom step in every task that places it by its origin
    zmin = collision_min_z(hulls, prims)
    meta = dict(meta)
    meta["collision_min_z"] = zmin
    if abs(zmin) > BASE_Z_TOL:
        raise ValueError(f"collision geometry bottom is at z = {zmin * 1000:+.1f} mm, not 0: the body origin would not "
                         f"be the base centre (canonicalize puts the solid's base at z = 0; the hulls must agree)")

    fr = _fmt(phys["friction"])
    lines = [f'<mujoco model="{name}">', "  <!-- generated by real2sim/scan_to_mjcf.py; paths are relative to this file:",
             "       attach with sim.sim_robot.build_model(scene, extra_assets=[this file]) or include from a scene",
             "       without a <compiler meshdir> override (MuJoCo has one global meshdir). -->", "  <asset>"]
    if has_tex:
        lines += [f'    <texture name="{name}_tex" type="2d" file="{tex_name}"/>',
                  f'    <material name="{name}_mat" texture="{name}_tex" specular="0.3" shininess="0.3"/>']
    else:
        lines += [f'    <material name="{name}_mat" rgba="0.8 0.8 0.8 1"/>']
    lines += [f'    <mesh name="{name}_visual" file="visual.obj"/>']
    for i in range(len(hulls)):
        lines += [f'    <mesh name="{name}_c{i:02d}" file="collision_{i:02d}.obj"/>']
    lines += ["  </asset>", "  <worldbody>",
              f'    <body name="{name}" pos="{_fmt(body_pos)}">',
              f'      <freejoint name="{name}_free"/>',
              f'      <inertial pos="{_fmt(phys["com"])}" quat="{_fmt(phys["inertia_quat_wxyz"])}" '
              f'mass="{phys["mass_kg"]:.6g}" diaginertia="{_fmt(phys["diaginertia"])}"/>',
              f'      <geom name="{name}_visual" type="mesh" mesh="{name}_visual" material="{name}_mat" '
              f'contype="0" conaffinity="0" group="1"/>']
    for i in range(len(hulls)):
        lines += [f'      <geom name="{name}_c{i:02d}" type="mesh" mesh="{name}_c{i:02d}" group="3" '
                  f'friction="{fr}" condim="4" priority="1" rgba="0.6 0.6 0.9 0.4"/>']
    for i, p in enumerate(prims):
        lines += [f'      <geom name="{name}_p{i:02d}" type="{p.kind}" size="{_fmt(p.size)}" pos="{_fmt(p.pos)}" '
                  f'quat="{_fmt(p.quat)}" group="3" friction="{fr}" condim="4" priority="1" rgba="0.6 0.6 0.9 0.4"/>']
    lines += ["    </body>", "  </worldbody>", "</mujoco>", ""]
    xml_path = os.path.join(adir, f"{name}.xml")
    with open(xml_path, "w") as f:
        f.write("\n".join(lines))
    meta.update({"physics": phys, "files": sorted(os.listdir(adir)), "generated": dt.datetime.now().isoformat(timespec="seconds")})
    with open(os.path.join(adir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=_json_default)
    return xml_path


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


# --------------------------------------------------------------------------------------
# 8. Validate (MuJoCo)
# --------------------------------------------------------------------------------------
def validate(xml_path: str, name: str, grasp_width: Optional[float] = None, hollow: bool = False,
             log_dir: Optional[str] = None, object_height: Optional[float] = None) -> Dict[str, Any]:
    """Drop test, grasp-and-lift test, optional hollow test; two PNGs. Returns the results dict."""
    import mujoco

    from robot import WORKSPACE_YAW, rot_z
    from sim.sim_robot import SCENE_PATH, SimRobot, write_png

    log_dir = log_dir or os.path.join(DEFAULT_LOGS, f"scan_{name}")
    os.makedirs(log_dir, exist_ok=True)
    extra_bodies = []
    if hollow:
        extra_bodies.append(("sphere", 0.01, 0.02))   # kind, radius, mass_kg
    robot = SimRobot(verbose=False, extra_assets=[xml_path], extra_bodies=extra_bodies).connect(relative_dynamics_factor=1.0)
    m, d = robot.model, robot.data
    # the scene's own cup stands at the cube nominal, where an emitted body is placed by default: park it under
    # the table so the drop test lands on the tabletop (the tasks do the same)
    try:
        cj = m.joint("cup_free")
        ca = m.jnt_qposadr[cj.id]
        d.qpos[ca:ca + 3] = (0.35, 0.0, -0.5)
        d.qvel[m.jnt_dofadr[cj.id]:m.jnt_dofadr[cj.id] + 6] = 0.0
        mujoco.mj_forward(m, d)
    except KeyError:
        pass
    body = m.body(f"{name}/{name}")
    jnt = m.joint(f"{name}/{name}_free")
    qa, da = m.jnt_qposadr[jnt.id], m.jnt_dofadr[jnt.id]
    res: Dict[str, Any] = {}

    def body_pose():
        return d.xpos[body.id].copy(), d.xmat[body.id].reshape(3, 3).copy()

    def tilt_deg(R):
        return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))

    # --- drop from 5 cm
    p0 = d.qpos[qa:qa + 3].copy()
    d.qpos[qa + 2] = p0[2] + 0.05
    d.qvel[da:da + 6] = 0
    mujoco.mj_forward(m, d)
    robot.step(2.0)
    p1, R1 = body_pose()
    drift = float(np.linalg.norm(p1[:2] - p0[:2]))

    def collision_bounds():
        """World-frame extent of the collision geometry: exact mesh vertices for mesh geoms (MuJoCo's geom_aabb of
        a mesh is a conservative box in the mesh's principal frame, up to half a diagonal too big), AABB corners
        for primitives."""
        lo_all, hi_all = None, None
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == body.id and m.geom_contype[g]:
                Rg, pg = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = m.geom_dataid[g]
                    V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                    pts = (Rg @ V.T).T + pg
                else:
                    aabb = m.geom_aabb[g]
                    c, h = aabb[:3], aabb[3:]
                    pts = np.array([pg + Rg @ (c + h * np.array(sg)) for sg in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)])
                lo, hi = pts.min(0), pts.max(0)
                lo_all = lo if lo_all is None else np.minimum(lo_all, lo)
                hi_all = hi if hi_all is None else np.maximum(hi_all, hi)
        return lo_all, hi_all

    # the asset must rest with its base at the table top (z = 0) AND its body origin there: an origin that is not the
    # base centre makes every task that places the object by its origin put it on a phantom step
    lo_after, _ = collision_bounds()
    base_z = float(lo_after[2]) if lo_after is not None else float("nan")
    origin_z = float(p1[2])
    base_ok = abs(base_z) < BASE_Z_TOL + 0.001 and abs(origin_z) < BASE_Z_TOL + 0.001   # + contact penetration slack
    res["drop"] = {"tilt_deg": tilt_deg(R1), "drift_m": drift, "rest_z": origin_z, "origin_z": origin_z,
                   "base_z": base_z, "base_ok": base_ok,
                   "pass": tilt_deg(R1) < 2.0 and drift < 0.005 and base_ok}
    write_png(os.path.join(log_dir, "01_after_drop.png"), robot.render("scene_cam"))

    # --- grasp and lift 10 cm
    bounds_lo, bounds_hi = collision_bounds()
    top = float(bounds_hi[2]) if bounds_hi is not None else p1[2] + (object_height or 0.09)
    if grasp_width is None:   # expected width between the fingers: the object's y extent (fingers close along EE y)
        meta_path = os.path.join(os.path.dirname(xml_path), "meta.json")
        try:
            grasp_width = float(json.load(open(meta_path))["scale"]["bbox_size"][1])
        except Exception:  # noqa: BLE001
            grasp_width = float(bounds_hi[1] - bounds_lo[1]) if bounds_hi is not None else 0.06
    grasp_z = max(top - 0.025, 0.02)                # pads 1.5-3.5 cm below the top; palm (EE + 3.25 cm) clears the rim
    # fingers close along EE y and the expected width is the object's y extent, so grasp pointing down with EE y
    # along base y: the half turn nearest to the home yaw (HOME_POSE itself is yawed by WORKSPACE_YAW)
    T = np.eye(4)
    T[:3, :3] = rot_z(round(WORKSPACE_YAW / math.pi) * math.pi) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [p1[0], p1[1], grasp_z + 0.12]
    try:
        robot.move_ee(T)
        T[2, 3] = grasp_z
        robot.move_ee(T)
        # close with the force limit (width 0, like the agent skills do); --grasp-width is the EXPECTED width
        fut = robot.gripper_grasp(width=0.0, force=20.0, epsilon_outer=0.08)
        gripped = bool(fut.wait(3.0) and fut.get())
        width_ok = abs(float(robot.gripper_width) - float(grasp_width)) < 0.01
        z_before = body_pose()[0][2]
        T[2, 3] = grasp_z + 0.10
        robot.move_ee(T)
        robot.step(1.0)
        z_after, R2 = body_pose()[0][2], body_pose()[1]
        lifted = float(z_after - z_before)
        res["grasp"] = {"gripped": gripped, "gripper_width": float(robot.gripper_width), "expected_width": float(grasp_width),
                        "width_ok": width_ok, "lift_m": lifted, "tilt_deg": tilt_deg(R2),
                        "pass": gripped and width_ok and lifted > 0.08}
        write_png(os.path.join(log_dir, "02_lifted.png"), robot.render("scene_cam"))
        robot.gripper_move(0.08).wait(3.0)
        robot.step(1.0)
    except Exception as exc:  # noqa: BLE001
        res["grasp"] = {"pass": False, "error": str(exc)[:200]}

    # --- hollow: drop a 2 cm sphere into the object
    if hollow:
        sb = m.body("probe_sphere")
        sj = m.joint("probe_sphere_free")
        sa = m.jnt_qposadr[sj.id]
        p, _ = body_pose()
        d.qpos[sa:sa + 3] = [p[0], p[1], top + 0.03]
        d.qpos[sa + 3:sa + 7] = [1, 0, 0, 0]
        d.qvel[m.jnt_dofadr[sj.id]:m.jnt_dofadr[sj.id] + 6] = 0
        mujoco.mj_forward(m, d)
        robot.step(2.0)
        sz = float(d.xpos[sb.id][2])
        res["hollow"] = {"sphere_z": sz, "rim_z": top, "object_base_z": float(p[2]),
                         "pass": (sz + 0.01) < top and sz > p[2] - 0.005}
    robot.close()
    res["pngs"] = sorted(f for f in os.listdir(log_dir) if f.endswith(".png"))
    res["pass"] = all(v.get("pass", False) for k, v in res.items() if isinstance(v, dict))
    return res


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def report(name: str, meta: Dict[str, Any], phys: Dict[str, Any], val: Optional[Dict[str, Any]]) -> str:
    c, s, k = meta["clean"], meta["scale"], meta["collision"]
    comp = c.get("component", {})
    lines = [f"=== {name} ===",
             f"component: {comp.get('rule', 'largest')} of {comp.get('components', '?')}"
             + (f" (crop {c['crop']}, {c['faces_after_crop']} faces inside)" if 'crop' in c else ""),
             f"faces: in {c['faces_in']} -> solid {c['faces_solid']} (watertight={c['watertight']}) -> visual {c['faces_visual']} (uv={c['visual_has_uv']})",
             f"collision: {k['method']} " + (f"{k['n_primitives']} primitives {k['specs']}" if k['method'] == 'primitives'
                                              else f"{k['n_hulls']} hull(s) (faces {k['hull_faces']})"
                                              + (f", volume ratio {k['volume_ratio']:.2f}" if k.get('volume_ratio') else "")),
             f"bounds [m]: x {s['width_x_m']:.4f}  y {s['width_y_m']:.4f}  z {s['height_m']:.4f}  (scale factor {s['scale_factor']:.5f})"
             + (f"; width residual {s['width_residual_mm']:+.1f} mm" if 'width_residual_mm' in s else ""),
             f"canonical: up={meta['canonical'].get('up_source', 'scan z')} yaw={meta['canonical']['yaw_applied_deg']:.1f} deg ({meta['canonical']['yaw_source']})",
             f"mass {phys['mass_kg']:.4f} kg ({phys.get('mass_source', 'measured')}"
             + ("; RE-MEASURE before trusting the dynamics" if phys.get('mass_source') == 'estimated' else "")
             + f")  density {phys['density_kg_m3'] and round(phys['density_kg_m3'])} kg/m^3  com {np.round(phys['com'], 4).tolist()}",
             f"diaginertia {['%.3e' % x for x in phys['diaginertia']]}  ({phys['inertia_source']})",
             f"friction {phys['friction']} ({phys['friction_source']})"]
    if val:
        for k2 in ("drop", "grasp", "hollow"):
            if k2 in val:
                v = dict(val[k2])
                ok = v.pop("pass")
                lines.append(f"validate {k2:6s}: {'PASS' if ok else 'FAIL'} " + ", ".join(f"{a}={round(b, 4) if isinstance(b, float) else b}" for a, b in v.items()))
        lines.append(f"pngs: {val.get('pngs')}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan", help="OBJ/GLB/PLY scan (texture referenced by the file)")
    ap.add_argument("--name", required=True, help="asset name -> sim/assets/<name>/")
    ap.add_argument("--height-mm", type=float, required=True, help="measured height (caliper)")
    ap.add_argument("--mass-g", type=float, required=True, help="measured mass (kitchen scale)")
    ap.add_argument("--width-mm", type=float, default=None, help="measured width, for the residual report")
    ap.add_argument("--up-axis", choices=sorted(UP_AXES), default="z",
                    help="scan axis that points up; Scaniverse/Polycam/glTF exports are Y-up -> 'y' (rotated to +z at ingest)")
    ap.add_argument("--remove-floor", action="store_true", help="fit a plane to the lowest vertices and cut below it")
    ap.add_argument("--floor-margin-mm", type=float, default=None,
                    help="--remove-floor: cut everything within this height above the fitted plane (default max(3 %% of height, 3 mm))")
    ap.add_argument("--crop", type=float, nargs=6, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"), default=None,
                    help="scan-unit box applied before anything else; faces fully outside are dropped (uncropped scans)")
    ap.add_argument("--pick-near", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
                    help="keep the connected component whose centroid is nearest this scan-unit point instead of the largest")
    ap.add_argument("--mass-source", choices=MASS_SOURCES, default="measured",
                    help="where --mass-g came from; 'estimated' (spec sheet) is flagged for re-measurement")
    ap.add_argument("--visual-faces", type=int, default=15000)
    ap.add_argument("--upright", action="store_true", help="opt-in up-axis correction (floor normal or PCA)")
    ap.add_argument("--yaw-deg", type=float, default=None, help="override the handle-to-+x yaw")
    ap.add_argument("--coacd-threshold", type=float, default=0.02)
    ap.add_argument("--max-hulls", type=int, default=None, help="default 16, or 48 with --hollow")
    ap.add_argument("--hollow", action="store_true", help="open object: more hulls, shell inertia default, sphere test")
    ap.add_argument("--collision", action="append", default=None, metavar="SPEC",
                    help="primitive collision instead of CoACD, repeatable: cylinder:r=0.03,h=0.09 | box:x=,y=,z= | capsule:r=,h= | sphere:r=")
    ap.add_argument("--shell", action="store_true", help="thin-shell inertia (default for --hollow)")
    ap.add_argument("--material", choices=sorted(MATERIALS), default=None)
    ap.add_argument("--friction", type=float, nargs="+", default=None, help="one (sliding) or three values")
    ap.add_argument("--grasp-width", type=float, default=None,
                    help="validation: expected width [m] between the fingers after grasping (checked to +-1 cm; default: the object's y extent)")
    ap.add_argument("--body-pos", type=float, nargs=3, default=list(DEFAULT_BODY_POS),
                    help="body pos written into the fragment (default: the cube nominal on the cell table)")
    ap.add_argument("--texture-max", type=int, default=2048, help="longest texture edge in the emitted PNG")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="run every stage and print the report; write nothing")
    args = ap.parse_args(argv)
    if args.material and args.friction:
        ap.error("--material and --friction are exclusive")
    max_hulls = args.max_hulls if args.max_hulls is not None else (48 if args.hollow else 16)
    shell = args.shell or args.hollow

    ing = ingest(args.scan, up_axis=args.up_axis)
    log(f"ingest: {ing.info}")
    cl = clean(ing, remove_floor=args.remove_floor, visual_faces=args.visual_faces, crop=args.crop, pick_near=args.pick_near,
               floor_margin_m=None if args.floor_margin_mm is None else args.floor_margin_mm / 1000.0)
    log(f"clean: {cl.info}")
    T, can = canonicalize(cl, upright=args.upright, yaw_deg=args.yaw_deg)
    log(f"canonicalize: {can}")
    sc = scale_to_height(cl, args.height_mm, args.width_mm)
    log(f"scale: {sc}")
    hulls, prims, col = collision(cl.solid, args.coacd_threshold, max_hulls, args.hollow, args.collision)
    log(f"collision: {col}")
    phys = physics(cl.solid, hulls, prims, args.mass_g, shell=shell, material=args.material, friction=args.friction,
                   mass_source=args.mass_source)
    meta = {"name": args.name, "source": ing.source, "texture_name": ing.texture_name,
            "args": {k: v for k, v in vars(args).items() if k not in ("scan",)},
            "measurements": {"height_mm": args.height_mm, "width_mm": args.width_mm, "mass_g": args.mass_g,
                             "mass_source": args.mass_source},
            "ingest": ing.info, "clean": cl.info, "canonical": can, "canonical_transform": T.tolist(),
            "scale": sc, "collision": col}
    if args.dry_run:
        print(report(args.name, meta, phys, None))
        print("[dry-run] nothing written")
        return 0
    xml = emit(args.out, args.name, cl, hulls, prims, phys, meta, body_pos=args.body_pos, texture_max=args.texture_max)
    log(f"emitted {xml}")
    val = None
    if not args.no_validate:
        val = validate(xml, args.name, grasp_width=args.grasp_width, hollow=args.hollow,
                       log_dir=args.log_dir, object_height=sc["height_m"])
        with open(os.path.join(os.path.dirname(xml), "meta.json")) as f:
            m = json.load(f)
        m["validation"] = val
        with open(os.path.join(os.path.dirname(xml), "meta.json"), "w") as f:
            json.dump(m, f, indent=1, default=_json_default)
    print(report(args.name, meta, phys, val))
    return 0 if (val is None or val["pass"]) else 1


if __name__ == "__main__":
    sys.exit(main())
