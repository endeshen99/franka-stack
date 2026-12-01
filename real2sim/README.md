# real2sim: scanned objects into the MuJoCo scene

`scan_to_mjcf.py` turns a phone scan (or any textured mesh) into a simulation-ready asset under
`sim/assets/<name>/`, validated in the table scene. `NOTES.md` is the survey of SimFoundry and ACDC
that informed it; `cameras.md` is the cell's camera inventory; `measure.md` is the per-object
measurement template to fill in before scanning.

Phone scans live in `real2sim/scans/<object>/` and are **not tracked** (gitignored, tens of MB each);
only the generated `sim/assets/<name>/` is committed.

Station files (2026-11-30): `station_points.json` / `station_points_vertical.json` are the fingertip touches of the
table, its edges and the task marks (`scripts/touch_points.py`); `board_pose.json` is the touched calibration
board; `calibration.json` holds the ZED 2i `T_base_cam`, the D405 `T_ee_cam` and the `sim` block that
`calibrate.py --apply-to-sim` wrote into the scenes. `shoulder_real_vs_sim.jpg` is the real ZED left-eye frame
(top) over the sim shoulder render at the calibrated pose with the tilted table (bottom).

## Command

```bash
.venv/bin/python real2sim/scan_to_mjcf.py path/to/scan.obj --name cup_blue \
    --height-mm 92.5 --width-mm 112.0 --mass-g 312 --material ceramic --remove-floor \
    [--upright] [--yaw-deg 0] [--hollow] [--grasp-width 0.07] [--collision "cylinder:r=0.04,h=0.09"] [--dry-run]
```

Required: the scan, `--name`, `--height-mm`, `--mass-g`. Output: `sim/assets/<name>/{visual.obj,
<texture>, collision_XX.obj, <name>.xml, meta.json}` plus `logs/scan_<name>/{01_after_drop,02_lifted}.png`
and a printed report (face counts, hulls, bounds, mass, inertia, friction, validation). `meta.json`
records every input measurement and parameter, so an asset can be regenerated from the scan.
`--dry-run` runs all stages and prints the report without writing anything.

Stages: ingest (OBJ/GLB/PLY, texture kept and named after the source; `--up-axis y` for Y-up exports
such as Scaniverse, Polycam and glTF, rotated to +z) -> clean (largest connected
component by default; `--crop xmin ymin zmin xmax ymax zmax` in scan units first drops faces fully
outside the box, for uncropped scans of a whole table; `--pick-near x y z` keeps the component whose
centroid is nearest the point instead of the largest, to pull one object out of a multi-object scan;
`--remove-floor` fits a plane to the lowest vertices and cuts everything within 3 % of the
height above it, hole filling, watertight check, texture-preserving quadric decimation to
`--visual-faces` 15000) -> canonicalize (scan up axis trusted by default; `--upright` rotates the
fitted floor normal, or the largest PCA axis, to +z; base on z = 0; centroid on the z axis; a
handle-like protrusion is yawed to +x, `--yaw-deg` overrides) -> scale (uniform, from `--height-mm`;
the `--width-mm` residual is reported) -> collision (CoACD, `--coacd-threshold` 0.02, `--max-hulls`
16, 48 with `--hollow`; a near-convex object gets one hull; `--collision` primitive specs
`cylinder:r=,h=` `box:x=,y=,z=` `capsule:r=,h=` `sphere:r=` with optional `pos=`/`quat=` replace
CoACD for objects that scan badly) -> physics (`--mass-g`; inertia from the watertight mesh at uniform
density, `--shell` for thin-walled objects, default with `--hollow`; `--mass-source measured|estimated`
is recorded in `meta.json` and echoed in the report so spec-sheet masses are flagged for re-measurement;
friction triple from `--material` ceramic/glass/plastic/steel/silicone/paper/wood or `--friction` with
one or three values)
-> emit -> validate (drop from 5 cm: tilt < 2 deg and drift < 5 mm; grasp with the hand at
`--grasp-width` and lift 10 cm; `--hollow`: a 2 cm sphere dropped in must rest below the rim).

## Looking at an asset under the gripper

```bash
.venv/bin/mjpython examples/sim_demo.py --asset sim/assets/cup_blue/cup_blue.xml            # viewer (macOS)
.venv/bin/python   examples/sim_demo.py --asset sim/assets/cup_blue/cup_blue.xml --headless # PNG
```

The asset replaces the placeholder cylinder at the cup's position and the demo runs home -> above ->
descend -> grasp -> lift. The grasp height comes from the asset's bbox height and the expected grasp
width from its bbox y extent (`--grasp-width` overrides).

## Using an asset in a scene

The fragment's mesh and texture paths are plain filenames relative to the fragment. MuJoCo has one
global `meshdir`, and `sim/scenes/table_cup.xml` overrides it for the Menagerie robot include, so an
`<include>` of the fragment from that scene cannot find its meshes. Attach it instead:

```python
from sim.sim_robot import SimRobot
robot = SimRobot(extra_assets=["sim/assets/cup_blue/cup_blue.xml"])   # body "cup_blue/cup_blue", joint "cup_blue/cup_blue_free"
```

`<include file="../assets/cup_blue/cup_blue.xml"/>` works from a scene that does not set `meshdir`
(see the commented example in `table_cup.xml`). The body pos written into the fragment is set with
`--body-pos` (default 0.45 -0.25 0, on the table beside the placeholder cup).

## Scanning procedure

- App: any photogrammetry or LiDAR scanning app that exports OBJ/GLB with a texture (Polycam,
  Scaniverse, RealityScan, Luma). Export at full texture resolution; mesh density matters less, the
  pipeline decimates.
- Lighting: diffuse and even, no direct sun or spotlights; avoid shadows that move as you walk.
- Background: put the object on a textured, matte surface (newspaper, a patterned cloth) so the
  solver has features; a plain table gives drift. The surface will be captured as a slab fused to the
  object's base: that is what `--remove-floor` removes.
- Coverage: a full orbit at three heights (low, level, high), 60-100 photos, overlap > 60 %. Include
  the top. The base is never captured; the pipeline closes it with a flat cap.
- Scale: photogrammetry has no metric scale. Measure the height with calipers (`--height-mm`) and one
  width (`--width-mm`) for the residual check; a residual above a few millimetres means the scan is
  distorted or the wrong edge was measured. Fill in `measure.md`.
- Mass on a kitchen scale (`--mass-g`), material for friction. Hollow objects: `--hollow` (more hulls,
  shell inertia, sphere test).
- Objects that scan badly: glossy, transparent, dark or featureless surfaces (glass, polished steel,
  black plastic), thin parts (handles, rims under 5 mm), anything that moves. Fallbacks: coat with
  matte spray or chalk and rescan; or keep the scan for the visual and give `--collision` primitives
  for the physics; or skip the scan and model the object from primitives alone (a textured primitive
  visual can be generated by hand or with an image-to-3D model, then run through the same pipeline).

## Testing

`tests/test_scan_pipeline.py` runs every stage on `real2sim/synthetic_scan.py` (a textured cylinder
with a handle fused to a floor slab, with an arbitrary scale and optional tilt) and the full CLI with
validation. `.venv/bin/python -m pytest -q tests/test_scan_pipeline.py`.
