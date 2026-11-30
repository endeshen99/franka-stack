# Camera inventory (this cell)

Recorded on **nt-box** (Ubuntu 26.04, real-time kernel, RTX 5060 8 GB, user `ende`; `172.16.0.4` on the
robot subnet). nt-box drives the arm, holds both cameras and is the development
home since 2026-10-30 (see `notes/handover.md`); the Mac is a pull-only viewer and the NUC is out of the setup.

| Role | Model | Serial | Firmware | Mount | Interface | Software |
| --- | --- | --- | --- | --- | --- | --- |
| shoulder (tabletop) | Stereolabs ZED 2i | 38898172 | 1523 | fixed on the table, looking at the workspace; pose nominal in `sim/scenes/table_cup.xml` until calibrated | USB 3 | ZED SDK + `pyzed` (wheel built for the venv's Python 3.14) |
| wrist | Intel RealSense D405 | 412622272773 | 5.13.0.55 | under the hand, looking along the approach axis; pose pending calibration | USB 3 (check `usb_type_descriptor`: a USB 2 port silently limits it) | `pyrealsense2` in `.venv` |

ZED 2i left camera intrinsics at HD720 (1280x720), from the SDK's `calibration_parameters.left_cam`:
fx = fy = 534.636, cx = 636.004, cy = 365.374 (rectified, zero distortion). Other modes scale with the
resolution (HD2K 2208x1242 is what `calibrate.py` uses, fx about 922); read them from the SDK, do not
hard-code. D405 colour intrinsics come from `pyrealsense2` at run time.

Hand-eye poses: **`real2sim/calibrate.py`**, our own ChArUco board (4x3, 50 mm squares / 38 mm markers,
DICT_4X4_50, `--print-board`; `--squares` for a finer layout), result in `real2sim/calibration.json` in the
DROID format described below plus 4x4 matrices and history; `--apply-to-sim` writes the shoulder pose into the
scene and the wrist pose into the `sim` block that `SimRobot` reads. Neither camera has been calibrated on
the real rig yet (2026-10-30). See the README section "Camera hand-eye calibration".

Only one process may hold a camera at a time (`pgrep -af 'zed|cam_stream'`; `scripts/cam_stream.py` is the preview
server for both cameras and holds them while it runs; `scripts/zed_stream.py` is the older ZED-only one).

`pyzed` must match the installed ZED SDK: the SDK on nt-box went to 5.5.1 on 2026-11-09 and the 5.1 wheel built
on 2026-10-29 then failed to import (undefined symbol). Fixed 2026-11-30 with Stereolabs' prebuilt wheel for
Python 3.14, `https://download.stereolabs.com/zedsdk/5.5/whl/linux_x86_64/pyzed-5.5-cp314-cp314-linux_x86_64.whl`
(`pip install --no-deps --force-reinstall` into `.venv`); after the next SDK update, repeat with the matching
`<major>.<minor>` in the URL. `cam_stream.py` falls back to the UVC image (no depth) if the import fails again. The
D405 was on a USB 2 port that morning (`usb_type_descriptor` 2.1: 640x480 @ 30 max for colour + depth); it is on a
USB 3.2 link since, which gives the 848x480 and 1280x720 modes.

---

## DROID frame convention (reference for `calibration.json`)

`pose` is a 6-vector `[x, y, z, rx, ry, rz]`, metres and radians, rotation as scipy
`R.from_euler("xyz", pose[3:6])` (lowercase `xyz` = **extrinsic** rotations about fixed x, then y,
then z; equivalently intrinsic Z-Y-X). Two solvers, both `cv2.calibrateHandEye(..., method=4)`
(`CALIB_HAND_EYE_DANIILIDIS`):

* `ThirdPersonCameraCalibrator._calibrate_cam_to_base` (lines 296-331): feeds `calibrateHandEye`
  the *inverted* gripper poses (`R_base2gripper`, `t_base2gripper = -R^T t`), so OpenCV's returned
  "cam2gripper" is actually **cam -> base**: `T_base_cam`, the camera pose expressed in the robot
  base frame. `_calculate_gripper_to_base` (lines 393-404) confirms it by using
  `t_gripper2base = R_cam2base @ t_gripper2cam + t_cam2base`.
* `HandCameraCalibrator._calibrate_cam_to_gripper` (lines 464-497): feeds the gripper poses as-is,
  result is **cam -> gripper**: `T_gripper_cam`, camera pose in the end-effector frame.

So for a varied camera, `p_base = R_xyz(rx,ry,rz) @ p_cam + [x,y,z]`; for the hand camera, replace
`base` with `gripper`. The "camera" frame is the ZED SDK optical frame of the named eye.
Gripper poses come from polymetis as `[xyz, euler xyz]` in the same convention (lines 313-315).

Provenance: taken from the DROID container's `calibration_utils.py` during a read-only survey of the lab's NUC on
2026-10-27. That survey found no cameras and no calibration for this cell there; the cameras are on nt-box and
`real2sim/calibrate.py` writes the same convention.
