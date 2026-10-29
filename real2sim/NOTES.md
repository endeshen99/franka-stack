<!-- Survey written 2026-10-29 for real2sim/scan_to_mjcf.py; read-only, 20-minute budget. Repos were shallow-cloned
into a scratch directory, not the repo. No code was copied; paths are cited. -->

# Survey: per-object asset processing in SimFoundry and ACDC (digital-cousins)

Scope: only the per-object asset path (mesh cleanup / watertighting, canonical frame, scale recovery,
convex decomposition, physics estimation and storage, on-disk layout). Training, rendering, VLM
scene-understanding and policy code were not read. Paths are relative to each repo root.

PolaRiS: the real-to-sim release was searched for on GitHub and not found; it is not covered here.

## 1. Per-repo notes

### SimFoundry (NVlabs/SimFoundry)

SimFoundry's per-object path is: image-to-3D generation (stage 7) -> pose/scale fit against a depth
point cloud and canonical-frame baking (stage 8) -> URDF + CoACD + VLM mass/friction (stage 11) ->
PyBullet settle (stage 12) -> OmniGibson USD import (stage 13).
**Mesh cleanup / watertighting:** there is no explicit cleanup, hole-filling, largest-component
extraction or floor-cut step; meshes come from generators (`simfoundry/models/mesh_generator.py`:
`Hunyuan`, `Trellis2`, `Direct3D`, `Pixal3D`) and the only "cleanup" is the generator's own
post-process (`simplify=0.5` ratio for Trellis, `decimation_target=num_faces` default 300000 and
`remesh=True` for the o_voxel/TRELLIS.2 path, `use_remesh=True` for Hunyuan texturing).
Watertightness is only *checked*, never enforced: stage 11
(`scripts/pipeline/A_reconstruction/stages/11_make_objects_sim_ready.py`, `main`) uses
`tm.is_volume and tm.volume > 0.1*bbox_volume` to pick mesh volume, else falls back to
`0.65 * OBB volume`. `generate_collision_meshes` discards CoACD hulls that are not volumes and
re-hulls any non-volume hull (`simfoundry/utils/asset_conversion_utils.py`). The only
connected-component code is `_split_obj_file_into_connected_components` (same file), which splits
an OBJ into components for URDF link handling, not for cleanup. I could not find pymeshlab/trimesh
hole filling or manifold repair anywhere outside the convex-hull simplifier.
**Canonical frame:** generated meshes are glTF Y-up (`simfoundry/pipeline/upright_from_fit.py`,
`MESH_UP = [0,1,0]`). Stage 8 (`8_match_object_poses.py`) bakes into `canonical_mesh/<name>.glb`:
(a) an optional tilt (`upright_from_fit.decide_tilt`, only "auto"-enabled for pixel-aligned
backends; min 10 deg, max 80 deg, consensus 20 deg), (b) a VLM-chosen front yaw
(`simfoundry/pipeline/front_canonicalization.py`: `canonicalize_front` renders 8 yaw views at 45 deg,
asks Gemini which is the front, refines at 7.5 deg steps; front goes to glTF +Z,
`FRONT_TARGET_AZIMUTH_DEG = 90`), (c) `yaw_snap_to_axes` snapping to the 2D OBB if rectangular
enough (`min_rectangularity=0.80`), and (d) the pre-scale factor. The stored pose json keeps
`z_up`/`y_up` {trans, rot, scale} plus `pre_scale_factor` and `front_canonicalization`. Then
`generate_urdf_for_mesh` (`asset_conversion_utils.py`) applies a +90 deg rotation about X when
`up_axis="y"` (stage 11 always passes `up_axis="y"`), and bakes rotation+scale into the exported
meshes with zero URDF origins. **The origin is not re-centered or moved to the base:** the mesh keeps
the generator's origin (approximately the centroid); instead `record_obj_metadata_from_urdf` writes
`misc/metadata.json` with `base_link_offset` (root -> AABB centroid) and `bbox_size`, which is the
BEHAVIOR-1K convention OmniGibson's `DatasetObject` uses to place by bbox center. Stage 12 places
objects by compensating with PyBullet's inertia-frame offset and native AABB. There is no "handle to
+x" rule; the front-facing convention is semantic (VLM) and targets +Z in the Y-up glTF frame, which
the +90 deg X rotation maps to -Y in the Z-up URDF frame by the matrix algebra; I did not confirm which
sign downstream consumers (articulation "frontview" camera) assume.
**Scale recovery:** metric scale comes from depth. Stage 8 pre-scales the generated mesh by the ratio
of OBB diagonals of the depth point cloud vs the mesh (`pre_scale_factor`), then runs ICP-style
`sample_fits` with and without scale update, keeping fits whose scale is in (0.1, 10); stage 11
applies `tf_scale` (mean if a 3-vector) on top. The sanity-check path in `generate_urdf_for_mesh`
(`check_scale`/`rescale`) only guesses unit mistakes by bbox size (>5 m -> 0.1, >50 -> 0.01, etc.) and
is disabled by stage 11. The interactive editor (`scripts/interactive/light_editor/asset_import.py`,
`prepare_mesh`/`convert_mesh`) takes a user uniform `scale` and `up_axis='auto'` (glTF = Y-up, OBJ/PLY/
STL left alone).
**Convex decomposition:** CoACD via the `coacd` Python package in
`asset_conversion_utils.generate_collision_meshes`: `coacd.run_coacd(mesh, max_convex_hull=hull_count,
decimate=True, max_ch_vertex=60)` with **no threshold argument** (CoACD default 0.05).
`hull_count=32` (`scripts/cfg/real2sim_cfg.yaml` `s11_sim.hull_count`, also default in code).
Shortcuts: if the mesh is convex, or is a volume with volume/convex-hull-volume > 0.90, use a single
convex hull; if the summed CoACD hull volume is within 5% of the convex-hull volume, also fall back to
a single hull. Non-volume hulls are dropped. Every hull is then decimated with pymeshlab quadric edge
collapse to <= 60 vertices / ~128 faces (`simplify_convex_hull`) for PhysX GPU limits. CoACD runs in a
subprocess (`simfoundry/utils/_coacd_runner.py`) so its assertion crashes fall back to a convex hull.
Collision OBJs are exported scaled to a unit bbox and the inverse scale is written in the URDF
`<mesh scale>`. The editor path instead authors USD `physics:approximation` of `convexHull` or
`convexDecomposition` (PhysX does the decomposition) and warns that convex hull makes bowls/mugs solid.
**Physics estimation and storage:** mass and friction are **VLM-estimated**:
`simfoundry/utils/prompt_utils.prompt_object_mass_friction` gives Gemini the object image, OBB dims in
cm and volume in cm^3 and asks for `{"mass": kg, "friction": unitless}` (chain-of-thought,
temperature 0). Volume is the watertight mesh volume or 0.65 x OBB. Mass is written into the URDF
`<inertial>` by `import_custom_object`, then `generate_inertia_frames` recomputes inertia from the
**collision hulls** (trimesh density, rescaled so the union of hulls has the given mass), writes the
principal-axis frame as the inertial origin and the diagonal tensor. Friction is **not** in the URDF/
USD; it is stored in `s11_sim/scene_objects_info.json` per object (`"friction"`), applied in PyBullet
as `lateralFriction` (stage 12) and in OmniGibson as a `PhysicsMaterial(static_friction=...)`
(`simfoundry/utils/og_utils.set_obj_materials`). Fallbacks in the cousin path
(`scripts/pipeline/B_augmentation/stages/4_make_cousins_sim_ready.py`): `DEFAULT_MASS_KG = 1.0`,
`DEFAULT_FRICTION = 0.5`. The editor uses `DEFAULT_DENSITY = 500` kg/m^3, mass = volume x density
(or bbox/3 x density when not watertight), clamped to `MASS_BOUNDS = (0.01, 50.0)`,
`FRICTION_BOUNDS = (0.0, 2.0)` (`scripts/interactive/light_editor/scene_io.py`), and does not author
inertia (PhysX derives it). Stage 12 (`12_stabilize_physics.py`) is a **settle test**, not a validation:
drops each object 5 cm above its fitted pose and steps until pos/quat deltas < 1e-4 / 1e-3, writing
`pb_scene_poses.json`. No grasp test exists.
**On-disk layout:** BEHAVIOR-1K/OmniGibson dataset layout, `objects/<category>/<6-letter model>/`
with `urdf/<model>.urdf`, `shape/visual/<cat>_<model>_<link>.obj(+.mtl)`,
`shape/collision/<...>_collision_<i>.obj`, `material/<cat>_<model>_<link>_<map>.png`
(`emit_pbr_material_maps` also writes map_Pm/map_Pr), `misc/metadata.json`
(`meta_links`, `link_tags`, `base_link_offset`, `bbox_size`, `orientations`), and after stage 13
`usd/<model>.usd` (`copy_urdf_to_dataset`, `process_urdf`, `record_obj_metadata_from_urdf`,
`scripts/pipeline/A_reconstruction/stages/13_import_usd.py`). Scenes compose via
`scene_objects_info.json` (category/model/name/friction) plus per-object pose jsons.

### ACDC / digital-cousins (cremebrule/digital-cousins)

ACDC does **not process scanned or generated meshes at all**. Its per-object step
(`digital_cousins/pipeline/matching.py`, `DigitalCousinMatcher`) retrieves existing BEHAVIOR-1K
`DatasetObject` assets (CLIP category match, DINOv2 nearest-neighbor on pre-rendered snapshots at
`assets/objects/<category>/snapshot/<category>_<model>.png` and
`.../<category>/model/<model>/<model>_<angle>.png`), so **mesh cleanup, watertighting, decimation,
convex decomposition and texture handling are absent** (the assets already ship with OmniGibson
collision meshes). **Canonical frame:** inherited from BEHAVIOR-1K (Z-up, origin per the dataset,
bbox-centered placement via `obj.set_bbox_center_position_orientation`), with a per-model
reorientation table `assets/_tmp_reorientation_info.json` (loaded as `REORIENTATION_INFO` in
`digital_cousins/utils/dataset_utils.py`, used by `extract_info_from_model_snapshot`) that supplies
an xyz-euler offset so the asset is "upright with its front face facing the OG world +x axis". Yaw is
read from the snapshot filename angle; README limitation 2 states rotation is only about local z.
**Scale recovery:** `digital_cousins/utils/scene_utils.align_model_pose` computes the depth
point cloud's AABB in a tilt- and yaw-corrected frame (yaw refined by 2D oriented bounds within
15 deg rigid / 20 deg articulated), then sets **per-axis** `obj.scale = obj.scale * (input_aabb_extent /
obj.aabb_extent)` — non-uniform scaling to match the observed bbox — and places the bbox center;
`align_obj_with_wall` rescales one axis to meet a wall plane. Vertical placement is resolved by
`compute_object_z_offset` (`generation.py`, `SimulatedSceneGenerator`): objects are sorted by AABB
bottom z and dropped onto the floor or the object beneath, then depenetrated with OmniGibson's
`Touching` state. **Physics:** no estimation; mass/friction/inertia are whatever the BEHAVIOR assets
carry. The only overrides are in the task wrapper
(`digital_cousins/envs/omnigibson/cabinet_open_wrapper.py`: `standardize_density_and_friction(density=200.0,
friction=0.025)` on links/joints, and `static_friction=4.0, dynamic_friction=4.0` on a material),
which is per-task tuning, not asset processing. **On-disk layout:** the per-scene outputs are JSON
only: `<obj>_scene_info.json` with `{category, model, scale, bbox_extent, tf_from_cam, ...}` and
`scene_<k>_info.json` / `scene_<k>_graph.json` (support graph: `objBeneath`, `mount.floor`);
`load_cousin_scene` re-instantiates `DatasetObject(category, model, scale)` and sets the pose. No
per-object asset directory is written.

## 2. What we adopt / what we do differently and why

- **Adopt (SimFoundry):** CoACD with `decimate=True, max_ch_vertex=60` and a per-hull post-decimation
  cap (<= 60 verts) — cheap and keeps MuJoCo convex hulls small. Also adopt the "skip decomposition
  when convex or volume ratio > 0.9, and collapse to one hull when CoACD gains < 5%" shortcut; it
  avoids 16 near-identical hulls for boxes, cans, cups without handles.
- **Adopt (SimFoundry):** drop CoACD outputs that are not proper volumes and re-hull them
  (trimesh `is_volume` / `convex_hull`); CoACD does emit degenerate pieces on thin scan walls.
- **Adopt (SimFoundry):** run CoACD in a subprocess with a convex-hull fallback; the C++ asserts take
  the Python process down.
- **Adopt (SimFoundry):** a settle test with explicit position/orientation delta thresholds
  (1e-4 m, 1e-3 quat) and a step cap, writing the settled pose to a json — maps directly onto our
  drop test.
- **Adopt (both):** store a per-object `bbox_size` and the base->bbox-center offset in `meta.json`;
  both repos compose scenes by bbox center, and our scene code will want it even if our origin is
  the base.
- **Different: physics source.** Both repos estimate (SimFoundry: Gemini from image + bbox + volume,
  with 0.65 x OBB volume when not watertight; editor: 500 kg/m^3; ACDC: dataset defaults). We measure
  mass on a kitchen scale and height with calipers, so our `mass` and scale are ground truth and our
  inertia comes from the watertight visual mesh, not from the hull union as SimFoundry does
  (`generate_inertia_frames`). Hull-union inertia over-estimates for hollow objects; our shell option
  is the right fix for mugs/bowls.
- **Different: friction storage.** SimFoundry keeps friction outside the asset
  (`scene_objects_info.json`) and applies it at load time; ours lives in the MJCF `<geom friction>`
  triple from a material table. Keep it in the asset — MuJoCo combines pairwise by max, so per-geom
  is the natural place; also record `material` and the triple in `meta.json` so a scene can override.
- **Different: origin.** SimFoundry keeps the generator origin and compensates with
  `base_link_offset`; ACDC uses OmniGibson bbox-center placement. We put the base at z=0 and the
  centroid on z, which is simpler for tabletop spawning in MuJoCo (set body pos z = table height).
- **Different: canonical yaw.** SimFoundry's front comes from a VLM (8 views + refine) and a 2D-OBB
  yaw snap; ACDC from a hand-made per-model table. Our geometric "handle protrusion to +x" rule is
  deterministic and cheaper; keep the VLM out, but the 2D-OBB `yaw_snap_to_axes` idea
  (min_rectangularity 0.80) is a good fallback for handle-less boxy objects.
- **Different: cleanup.** Neither repo cleans meshes (generated meshes are already closed); our
  scan-specific steps (largest component, fitted floor-plane cut, hole fill, texture-preserving
  decimation to ~15k) have no counterpart to borrow from.
- **Different: target format.** Both target URDF -> USD/OmniGibson; we emit an MJCF fragment. Nothing
  in their URDF/USD authoring transfers beyond the layout ideas above.

## 3. Design implications

- **Consider adding SimFoundry's two short-circuits around CoACD** (single hull when the mesh is
  near-convex, volume ratio > 0.90; single hull when CoACD's hull-volume sum is within 5% of the convex
  hull). With our threshold 0.02 and 16 hulls we will otherwise over-decompose simple objects, which
  costs MuJoCo contact time for no fidelity gain.
- **Cap hull vertex count.** SimFoundry passes `max_ch_vertex=60` and post-decimates to 60 vertices.
  MuJoCo has no hard limit but convex-convex collision cost scales with vertex count; adopt a similar
  cap (store it in `meta.json`).
- **Decomposition threshold differs.** SimFoundry uses the CoACD default (0.05) with `hull_count=32`;
  our 0.02 / 16 (48 hollow) is stricter per hull but allows fewer hulls. Not a reason to change, but
  worth noting that their 32-hull budget at 0.05 worked for cups/bowls in OmniGibson; if our 16-hull
  cap truncates concavities on hollow objects, 32 is the precedent.
- **Record the bbox-center offset.** Both repos compose scenes by bbox center
  (`base_link_offset`/`bbox_size` in SimFoundry's `misc/metadata.json`; `set_bbox_center_position_orientation`
  in ACDC). Our base-at-z=0 origin is fine, but `meta.json` should carry `bbox_size`,
  `bbox_center_offset`, and `com_offset` so scene code can place by center or settle height without
  reloading the mesh.
- **Inertia must come from the visual (watertight) mesh, with hollow handling.** SimFoundry derives it
  from the hull union, which is the wrong thing for mugs/bowls; our plan (uniform density over the
  watertight mesh, or a shell) is better. Also write the principal-frame `<inertial pos quat
  diaginertia>` form as SimFoundry does, rather than `fullinertia`, so MuJoCo does not have to
  diagonalize and the asset is readable.
- **Keep a watertight-volume sanity check** like stage 11's `volume > 0.1 x bbox_volume`: a scan that
  passed watertighting but collapsed to a sliver should fail loudly before the mass/density step.
- **Settle test thresholds:** SimFoundry's 1e-4 m / 1e-3 quat per-step delta, drop height 5 cm,
  10000-step cap are reasonable defaults for our drop test; also compare the settled pose to the
  canonical one (should remain upright with base at z=0 for a correctly canonicalized object) — that
  doubles as a check of our up-axis/base choice. No grasp-test precedent exists in either repo.
- **Otherwise none:** neither repo gives a reason to change the base-at-origin convention, the
  measured-mass approach, the MJCF-embedded friction triple, or the scan cleanup steps.
