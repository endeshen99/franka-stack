# DROID hand-camera mount (reference, not our hardware)

The two STL files from DROID's shopping list ("Camera Mount Files", Google Drive folder
1k56XVdlfrXCX4iOlFlTlkoTh-2Px6CyD), downloaded 2026-12-01. They mount a **ZED Mini** on a **Robotiq 2F-85** on the
Franka wrist flange (assembly guide: remove the back two wrist screws, 30 mm screws through the mount, USB port
facing the gripper's wiring side).

* `hand_camera_part_2.stl`: the bracket, 71 x 101 x 34 mm; two holes on an arc (flange side) and a camera cradle
  tilted roughly 30 degrees toward the fingers at the far end.
* `hand_camera_part_1.stl`: the cap that clamps the camera into the cradle, 49 x 45 x 34 mm.
* `views.png`: orthographic renders (top / front / side), 4 px per mm. The files sit in an assembly frame
  (y from -393 to -222 mm), i.e. offset from the robot model they were designed in.

What matters for us: the DROID wrist view looks along the fingers, tilted so the fingertips sit in the lower part
of the image with the object between them. Our D405 on the Franka Hand looks ~6 cm behind the fingertips. A D405
bracket for the Franka Hand (start from Franka's generic wrist-cam mount STL, franka.de 3D assets) should
reproduce that tilt; our calibration (`real2sim/calibration.json`, `wrist_T_ee_cam`) must be redone afterwards.

## Findings (2026-12-01 evening) and the plan for our bracket

* DROID's bracket (`bracket_oblique.png`): a flat tab with an arc-shaped edge and two 3 mm holes 30 mm apart that
  hugs the 2F-85's round body, rising to a wedge cradle. It is specific to the Robotiq; it will not fit the Franka
  Hand. The ZED Mini cradle geometry is the reusable part (the Mini is 124.5 x 30.5 x 26.5 mm, 1/4"-20 socket).
* Franka Hand envelope from `franka_description` `hand.dae` (hand frame: origin at the flange face, z = approach,
  y = finger axis): body 200 mm wide along y (+-0.100), 64 mm deep along x (+-0.032) at the base ring (z 0..0.01),
  tapering to 36 mm (+-0.018) at z 0.06-0.07; fingertips (TCP) at z = 0.1034. The cable connector sticks out at
  y -0.045..-0.103, z -0.026..0 (above the flange face). The hand mounts with 4 M6 screws on the flange's 50 mm
  pitch circle (ISO 9409-1-50-4-M6), two of them on the base-facing side: adjacent holes 35.4 mm apart, 25 mm from
  the axis. A bracket plate under those two screw heads (longer M6 screws, as DROID did) is the attachment.
* Design to make (CadQuery, before the next station session): plate under the two back screws -> arm down the
  hand's back face (x = -0.032 at the base, clearance 3 mm) -> ZED Mini cradle at about z 0.03-0.06 along the
  hand, camera upright (fingers at the image bottom), tilted so the fingertips sit in the lower quarter of the
  90 deg horizontal field of view and a 4 cm object between them at 10-15 cm is centred. The tilt is computed from
  the Hand's finger length, not copied from DROID's 2F-85 bracket; a slotted cradle gives +-10 deg on the robot.
* Our D405 bracket today: camera on the base-facing side, rolled 180 deg relative to DROID (reach direction goes
  down in the image), aimed ~6 cm behind the fingertips; no finger visible in any frame.
