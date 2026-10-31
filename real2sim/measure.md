# Per-object measurements (copy one block per object into real2sim/objects/<name>.md or keep here)

Measure before scanning, with the object dry and empty. Calipers for lengths (mm, 0.1 resolution),
kitchen scale for mass (g, 1 g resolution). Write what you measured, not what the pipeline reports.

```
object:          <name used for --name, e.g. cup_blue>
date:            YYYY-MM-DD
scanned with:    <app / phone>, scan file: <file.obj|.glb|.ply>, texture: <file>
height_mm:       <base to highest point, standing as it will stand on the table>      -> --height-mm (required)
width_mm:        <largest horizontal extent, including handle>                        -> --width-mm (residual check)
width2_mm:       <horizontal extent perpendicular to width>                           (record only)
mass_g:          <kitchen scale>                                                        -> --mass-g (required)
material:        <ceramic | glass | plastic | steel | silicone | paper>                 -> --material
hollow:          <yes/no; if yes: inner diameter mm, wall mm, inner depth mm>           -> --hollow (--shell inertia)
handle:          <yes/no; orientation note>                                             (pipeline yaws it to +x)
grasp_width_mm:  <where the gripper will close; outer width at that height>            -> --grasp-width (m)
notes:           <chips, transparency, reflective parts, anything that scanned badly>
```

Conventions: height is measured along the object's standing axis; width is the largest horizontal
extent with the handle included (the pipeline reports the residual against the scan after scaling by
height, so a handle makes the residual positive, which is expected). Mass is the empty object.

## Cell measurements (not per object)

```
date:            2026-10-30
tabletop:        usable rectangle in the robot base frame, x -0.20..0.38 m, y -0.10..0.60 m   -> robot.py TABLE_X, TABLE_Y
table_z:         0.000 (ASSUMED until measured; the tabletop the base is bolted to)             -> robot.py TABLE_Z
board:           ChArUco 4x3 (real2sim/calibrate.py --print-board) centred at base (0.15, 0.38), top surface 25 mm
                 above the table (the board is mounted on a backing)                            -> robot.py BOARD_XY, BOARD_TOP_Z
workspace yaw:   77.5 deg, nominal reach 0.405 m (scripts/workspace_layout.py from the numbers above) -> WORKSPACE_YAW, WORKSPACE_REACH
cameras:         serials, firmware and intrinsics in real2sim/cameras.md
```

Re-measure and re-run `scripts/workspace_layout.py` whenever the table or the base mount moves; the sim scene
(`sim/scenes/table_cup.xml`) is generated from these numbers and must be rebuilt to match.
