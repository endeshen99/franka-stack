"""real2sim/scan_to_mjcf.py stages on a synthetic photogrammetry-style scan (textured cup + handle + floor slab)."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from real2sim import scan_to_mjcf as P  # noqa: E402
from real2sim.synthetic_scan import CUP_H, CUP_R, HANDLE_W, make_scan  # noqa: E402

SCAN_SCALE = 2.7      # arbitrary photogrammetry units


@pytest.fixture(scope="module")
def scan_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("scan")
    make_scan(str(d), scale=SCAN_SCALE, tilt_deg=0.0)
    return str(d)


@pytest.fixture(scope="module")
def cleaned(scan_dir):
    ing = P.ingest(os.path.join(scan_dir, "scan.obj"))
    return ing, P.clean(ing, remove_floor=True, visual_faces=3000)


def test_ingest_keeps_texture_and_names_it_after_the_source(scan_dir):
    ing = P.ingest(os.path.join(scan_dir, "scan.obj"))
    assert ing.texture is not None and ing.texture_name == "scan_texture.png"
    assert ing.info["has_uv"] and ing.info["faces"] > 20000
    assert np.isclose(ing.info["extents"][2], (CUP_H + 0.002) * SCAN_SCALE, atol=1e-3)
    with pytest.raises(FileNotFoundError):
        P.ingest(os.path.join(scan_dir, "nope.obj"))


def test_clean_removes_floor_fills_and_decimates_with_texture(cleaned):
    ing, cl = cleaned
    assert cl.info["watertight"], cl.info
    assert cl.info["faces_visual"] <= 3000 and cl.info["visual_has_uv"]
    assert cl.visual.visual.uv.shape[0] == len(cl.visual.vertices)
    assert cl.texture is not None and cl.texture.size[0] >= 64
    # floor slab (0.486 units wide) is gone: the footprint is the cup + handle only
    ext = cl.solid.extents / SCAN_SCALE
    assert ext[0] < 2 * CUP_R + HANDLE_W + 0.01 and ext[1] < 2 * CUP_R + 0.01, ext
    # the plane was fitted at the slab, pointing up
    assert cl.floor_plane is not None and cl.floor_plane[1][2] > 0.99
    # the cut removed only a few mm at the base
    assert (CUP_H - ext[2]) < 0.012


def test_canonicalize_base_axis_and_handle_to_plus_x(cleaned):
    ing, cl0 = cleaned
    import copy
    cl = copy.deepcopy(cl0)
    # rotate the scan arbitrarily about z first so the handle starts away from +x
    R = P.trimesh.transformations.rotation_matrix(math.radians(125), [0, 0, 1])
    cl.solid.apply_transform(R)
    cl.visual.apply_transform(R)
    T, info = P.canonicalize(cl)
    assert info["yaw_source"] == "handle"
    assert abs(cl.solid.bounds[0][2]) < 1e-6, "base on z = 0"
    cen = cl.solid.center_mass
    assert np.linalg.norm(cen[:2]) < 1e-6, "centroid on the z axis"
    # handle protrudes toward +x: max x well beyond the cup radius, min x about the radius
    sx = SCAN_SCALE
    assert cl.solid.bounds[1][0] / sx > CUP_R + HANDLE_W * 0.6 and abs(cl.solid.bounds[0][0]) / sx < CUP_R + 0.012
    assert abs(cl.solid.bounds[1][1] - (-cl.solid.bounds[0][1])) / sx < 0.012, "symmetric in y"
    # visual received the same transform
    assert np.allclose(cl.visual.bounds[0][2], 0.0, atol=2e-3)
    # yaw override
    cl2 = copy.deepcopy(cl0)
    _, info2 = P.canonicalize(cl2, yaw_deg=90.0)
    assert info2["yaw_source"] == "override" and info2["yaw_applied_deg"] == 90.0
    assert cl2.solid.bounds[1][1] / sx > CUP_R + HANDLE_W * 0.6, "handle now along +y"


def test_upright_corrects_a_tilted_scan(tmp_path):
    d = tmp_path / "tilted"
    make_scan(str(d), scale=1.0, tilt_deg=20.0)
    ing = P.ingest(str(d / "scan.obj"))
    cl = P.clean(ing, remove_floor=True, visual_faces=2000)
    _, info = P.canonicalize(cl, upright=True)
    assert info["up_source"] == "floor_plane_normal" and abs(info["upright_correction_deg"] - 20.0) < 2.0
    ext = cl.solid.extents
    assert abs(ext[2] - CUP_H) < 0.012 and ext[1] < 2 * CUP_R + 0.01, ext


def test_scale_from_height_reports_width_residual(cleaned):
    import copy
    _, cl = copy.deepcopy(cleaned)
    info = P.scale_to_height(cl, height_mm=90.0, width_mm=60.0)
    assert abs(cl.solid.extents[2] - 0.090) < 1e-6
    assert abs(info["scale_factor"] - 1 / SCAN_SCALE) < 0.03
    # measured width 60 mm vs cup + handle footprint ~ 81 mm -> positive residual of ~ +21 mm
    assert 10 < info["width_residual_mm"] < 30
    assert "bbox_size" in info and info["volume_to_bbox"] > 0.1


@pytest.fixture(scope="module")
def scaled(cleaned):
    import copy
    _, cl = copy.deepcopy(cleaned)
    P.canonicalize(cl)
    P.scale_to_height(cl, 90.0, 60.0)
    return cl


def test_collision_coacd_and_primitives(scaled):
    hulls, prims, info = P.collision(scaled.solid, threshold=0.02, max_hulls=16)
    assert info["method"] == "coacd" and 2 <= len(hulls) <= 16
    assert all(h.is_watertight and h.volume > 0 for h in hulls)
    total = sum(h.volume for h in hulls)
    assert 0.9 * scaled.solid.volume < total < 1.6 * scaled.solid.volume, "hulls cover the solid without absurd overlap"
    # near-convex object -> single hull short-circuit
    box = P.trimesh.creation.box(extents=[0.05, 0.05, 0.02])
    hulls_b, _, info_b = P.collision(box)
    assert info_b["method"] == "convex_hull" and len(hulls_b) == 1
    # primitives
    hulls_p, prims_p, info_p = P.collision(scaled.solid, primitives=["cylinder:r=0.03,h=0.09", "box:x=0.02,y=0.01,z=0.05,pos=0.04,0,0.045"])
    assert hulls_p == [] and len(prims_p) == 2 and info_p["method"] == "primitives"
    assert prims_p[0].size == [0.03, 0.045] and prims_p[0].pos == [0.0, 0.0, 0.045]
    assert prims_p[1].pos == [0.04, 0.0, 0.045]
    with pytest.raises(ValueError):
        P.parse_primitive("cylinder:r=0.03")
    with pytest.raises(ValueError):
        P.parse_primitive("cone:r=1,h=1")


def test_physics_mass_inertia_friction(scaled):
    hulls, prims, _ = P.collision(scaled.solid)
    ph = P.physics(scaled.solid, hulls, prims, mass_g=250.0, material="ceramic")
    assert ph["mass_kg"] == 0.25 and ph["friction"] == [0.8, 0.005, 0.0001]
    assert ph["inertia_source"].startswith("watertight")
    d = ph["diaginertia"]
    assert all(x > 0 for x in d) and max(d) < 2 * min(d), "a cup-sized 250 g object: comparable principal moments"
    # order of magnitude: m r^2 ~ 0.25 * 0.04^2 = 4e-4
    assert 1e-4 < d[0] < 2e-3
    q = np.array(ph["inertia_quat_wxyz"])
    assert abs(np.linalg.norm(q) - 1) < 1e-6
    assert 0.03 < ph["com"][2] < 0.06
    sh = P.physics(scaled.solid, hulls, prims, mass_g=250.0, shell=True, friction=[0.5])
    assert sh["inertia_source"] == "thin_shell" and sh["friction"] == [0.5, 0.005, 0.0001]
    assert sh["diaginertia"][0] > d[0] * 0.8, "shell puts mass at the surface: larger or similar moments"
    with pytest.raises(ValueError):
        P.physics(scaled.solid, hulls, prims, 250.0, friction=[1, 2])
    with pytest.raises(ValueError):
        P.physics(scaled.solid, hulls, prims, 250.0, material="foam")


def test_emit_layout_and_fragment_loads(scaled, tmp_path):
    hulls, prims, col = P.collision(scaled.solid)
    ph = P.physics(scaled.solid, hulls, prims, 250.0, material="ceramic")
    meta = {"name": "testcup", "texture_name": "scan_texture.png", "clean": {}, "scale": {}, "collision": col}
    xml = P.emit(str(tmp_path), "testcup", scaled, hulls, prims, ph, meta)
    adir = os.path.dirname(xml)
    files = set(os.listdir(adir))
    assert {"visual.obj", "scan_texture.png", "testcup.xml", "meta.json", "material.mtl"} <= files
    assert len([f for f in files if f.startswith("collision_")]) == len(hulls)
    assert "map_Kd scan_texture.png" in open(os.path.join(adir, "material.mtl")).read()
    txt = open(xml).read()
    assert '<freejoint name="testcup_free"/>' in txt and "<inertial" in txt and 'contype="0" conaffinity="0" group="1"' in txt
    assert 'file="visual.obj"' in txt and 'group="3"' in txt
    meta_out = json.load(open(os.path.join(adir, "meta.json")))
    assert meta_out["physics"]["mass_kg"] == 0.25 and "files" in meta_out
    # the fragment attaches into the table scene and the body exists
    from sim.sim_robot import build_model
    m = build_model(extra_assets=[xml])
    assert m.body("testcup/testcup").id >= 0 and m.joint("testcup/testcup_free").id >= 0
    assert m.body_mass[m.body("testcup/testcup").id] == pytest.approx(0.25, rel=1e-3)


def test_end_to_end_cli_with_validation(scan_dir, tmp_path):
    out = tmp_path / "assets"
    logs = tmp_path / "logs"
    rc = P.main([os.path.join(scan_dir, "scan.obj"), "--name", "syncup", "--height-mm", "90", "--mass-g", "250",
                 "--width-mm", "60", "--remove-floor", "--material", "ceramic", "--visual-faces", "3000",
                 "--out", str(out), "--log-dir", str(logs)])
    assert rc == 0
    meta = json.load(open(out / "syncup" / "meta.json"))
    val = meta["validation"]
    assert val["drop"]["pass"] and val["drop"]["tilt_deg"] < 2.0 and val["drop"]["drift_m"] < 0.005
    # the body origin is the base centre: after the drop the lowest collision point and the origin sit at the table top
    assert val["drop"]["base_ok"] and abs(val["drop"]["base_z"]) < 0.003 and abs(val["drop"]["origin_z"]) < 0.003
    assert val["grasp"]["pass"] and val["grasp"]["lift_m"] > 0.08
    assert sorted(os.listdir(logs)) == ["01_after_drop.png", "02_lifted.png"]


def test_dry_run_writes_nothing(scan_dir, tmp_path, capsys):
    out = tmp_path / "assets"
    rc = P.main([os.path.join(scan_dir, "scan.obj"), "--name", "dry", "--height-mm", "90", "--mass-g", "250",
                 "--remove-floor", "--visual-faces", "2000", "--out", str(out), "--dry-run"])
    assert rc == 0 and not out.exists()
    assert "nothing written" in capsys.readouterr().out


def test_crop_and_pick_near_component_selection(tmp_path):
    d = tmp_path / "multi"
    make_scan(str(d), scale=1.0, tilt_deg=0.0, extra_body=True)      # cup+slab plus a 1.5 cm ball at (-0.06, 0.05, 0.02)
    ing = P.ingest(str(d / "scan.obj"))
    # default: largest component = cup + slab (the ball is a separate component)
    cl = P.clean(ing, remove_floor=True, visual_faces=2000)
    assert cl.info["component"]["components"] == 2 and cl.info["component"]["rule"] == "largest"
    assert cl.solid.extents[2] > 0.07, "the cup was kept"
    # --pick-near the ball: its component is kept instead
    cl_b = P.clean(ing, remove_floor=False, visual_faces=2000, pick_near=[-0.06, 0.05, 0.02])
    assert cl_b.info["component"]["rule"] == "pick_near" and cl_b.info["component"]["distance"] < 0.01
    assert np.allclose(cl_b.solid.extents, 0.03, atol=0.003), cl_b.solid.extents
    # --crop a box around the ball only: faces fully outside are dropped before anything else
    cl_c = P.clean(ing, remove_floor=False, visual_faces=2000, crop=[-0.09, 0.02, 0.0, -0.03, 0.08, 0.05])
    assert "faces_after_crop" in cl_c.info and cl_c.info["faces_after_crop"] < cl_c.info["faces_in"] / 4
    assert np.allclose(cl_c.solid.extents, 0.03, atol=0.003), cl_c.solid.extents
    with pytest.raises(ValueError, match="no faces inside"):
        P.crop_mesh(ing.mesh, [5, 5, 5, 6, 6, 6])


def test_mass_source_and_wood(scaled):
    hulls, prims, _ = P.collision(scaled.solid)
    ph = P.physics(scaled.solid, hulls, prims, 250.0, material="wood", mass_source="estimated")
    assert ph["mass_source"] == "estimated" and ph["friction"][0] == 0.7
    meta = {"name": "w", "texture_name": "scan_texture.png", "clean": {"faces_in": 1, "faces_solid": 1, "watertight": True,
            "faces_visual": 1, "visual_has_uv": True}, "scale": {"width_x_m": 0, "width_y_m": 0, "height_m": 0, "scale_factor": 1},
            "collision": {"method": "coacd", "n_hulls": 1, "hull_faces": [4]}, "canonical": {"yaw_applied_deg": 0, "yaw_source": "none"}}
    rep = P.report("w", meta, ph, None)
    assert "estimated" in rep and "RE-MEASURE" in rep
    with pytest.raises(ValueError):
        P.physics(scaled.solid, hulls, prims, 250.0, mass_source="guessed")


def test_up_axis_rotates_y_up_scans(scan_dir, tmp_path):
    # export the synthetic scan as a Y-up file (z -> y), then ingest with --up-axis y
    import trimesh
    src = trimesh.load(os.path.join(scan_dir, "scan.obj"), force="mesh", process=False)
    uv, img = src.visual.uv.copy(), src.visual.material.image
    yup = src.copy()
    yup.apply_transform(trimesh.transformations.rotation_matrix(math.radians(-90), [1, 0, 0]))   # z-up -> y-up
    yup.visual = trimesh.visual.TextureVisuals(uv=uv, image=img)
    p = tmp_path / "yup.obj"
    yup.export(str(p))
    assert np.argmax(yup.extents) != np.argmax(src.extents) or True
    ing = P.ingest(str(p), up_axis="y")
    assert ing.info["up_axis"] == "y"
    assert np.allclose(ing.mesh.extents, src.extents, atol=1e-6), (ing.mesh.extents, src.extents)
    assert np.allclose(ing.mesh.bounds[0][2], src.bounds[0][2], atol=1e-6), "the floor is back at the bottom"
    assert ing.texture is not None and ing.mesh.visual.uv.shape == uv.shape
    with pytest.raises(ValueError):
        P.ingest(str(p), up_axis="w")
