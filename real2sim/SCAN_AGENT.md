# Refining a scanned object (agent guide)

You are given a scan directory `data/scans/<name>/` (views, `cloud.npz`, `fuse.json`, `primitives.json`) made by
`scripts/scan_object.py`. Your job: edit `primitives.json` until the scores stop improving, then emit the asset.
Run everything from the repo root in `.venv` with `MUJOCO_GL=egl`.

## Loop

1. `scan_object.py summary --name <name>`: height from the table, footprint yaw and extents, radius profile by
   height band. A constant radius means a cylinder; radius shrinking with height means a cone (stack 2-3
   cylinders); a wider band at one height means a lip or a handle (add a box or capsule there).
2. Edit `primitives.json` (`parts`, in the object frame: origin on the table under the object, z up, yaw in `pose`).
   Sizes are MuJoCo half-sizes (box) or radius + half-length (cylinder, capsule). Keep each part standing on or
   above z = 0.
3. `scan_object.py score --name <name>`: point-to-surface distance (mean, p95, fraction within 5 mm), and per view
   the silhouette IoU and depth error of your candidate rendered from that view's camera. Lower distance and higher
   IoU are better; the point mask comes from the same depth as the cloud, so IoU measures consistency with the
   capture, not independent truth.
4. Stop when the mean distance is under 3 mm and the IoU no longer rises with an extra part, or when the next
   part would be smaller than the depth noise (about 2 mm at 30 cm). Fewer parts are better for physics.
5. `scan_object.py emit --name <name> --mass-g <measured>`: writes `sim/assets/<name>/<name>.xml` and runs the drop
   and tilt check in the bench scene; `stable` must be true.

## Hollow objects

A cup seen from outside fits a cylinder; that is enough to grasp it from outside. Something must go inside it
(a dripper on a mug) only when the interior matters: model the wall as a ring of 8-12 thin boxes and the bottom
as a short cylinder, or fall back to `real2sim/scan_to_mjcf.py` with a mesh and `--hollow`.

## What the numbers mean

- `consistency` in `fuse.json`: median distance from each view's points to the other views'. Exact camera poses
  give the voxel scale (about 4 mm); a hand-eye error shows as 1 cm or more on every wrist view. Report it; do not
  tune the shape to absorb it.
- Cube placement check: with the cube on its tape mark, `pose.pos` should land within 1 cm of the mark.
- `rgb` per part is the mean colour of the points nearest that part; it feeds the sim-gap colour tuning.
