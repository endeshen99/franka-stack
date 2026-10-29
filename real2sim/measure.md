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
