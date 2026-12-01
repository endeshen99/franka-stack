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
