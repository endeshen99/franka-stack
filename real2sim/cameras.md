# Camera inventory (this cell)

Recorded on **nt-box** (Ubuntu 26.04, real-time kernel, RTX 5060 8 GB, user `ende`; `172.16.0.4` on the
robot subnet, `10.2.1.234` on the lab LAN). nt-box drives the arm, holds both cameras and is the development
home since 2026-10-30 (see `notes/handover.md`); the Mac is a pull-only viewer and the NUC is out of the setup.

| Role | Model | Serial | Firmware | Mount | Interface | Software |
| --- | --- | --- | --- | --- | --- | --- |
| shoulder (tabletop) | Stereolabs ZED 2i | 38898172 | 1523 | fixed on the table, looking at the workspace; pose nominal in `sim/scenes/table_cup.xml` until calibrated | USB 3 | ZED SDK + `pyzed` (wheel built for the venv's Python 3.14) |
| wrist | Intel RealSense D405 | 412622272773 | 5.13.0.55 | under the hand, looking along the approach axis; pose pending calibration | USB 3 | `pyrealsense2` in `.venv` |

ZED 2i left camera intrinsics at HD720 (1280x720), from the SDK's `calibration_parameters.left_cam`:
fx = fy = 534.636, cx = 636.004, cy = 365.374 (rectified, zero distortion). Other modes scale with the
resolution (HD2K 2208x1242 is what `calibrate.py` uses, fx about 922); read them from the SDK, do not
hard-code. D405 colour intrinsics come from `pyrealsense2` at run time.

Hand-eye poses: **`real2sim/calibrate.py`**, our own ChArUco board (4x3, 50 mm squares / 38 mm markers,
DICT_4X4_50, `--print-board`; `--squares` for a finer layout), result in `real2sim/calibration.json` in the
DROID format described below plus 4x4 matrices and history; `--apply-to-sim` writes the shoulder pose into the
scene and the wrist pose into the `sim` block that `SimRobot` reads. Neither camera has been calibrated on
the real rig yet (2026-10-30). See the README section "Camera hand-eye calibration".

Only one process may hold a camera at a time (`pgrep -af zed`; `scripts/zed_stream.py` is a preview server
that holds the ZED while it runs).

---

## History: NUC survey of 2026-10-27

Kept as the record of what the NUC did and did not have when the cameras were thought to be attached to it.
Everything below is historical; the "what is needed" list at the end was resolved by moving to nt-box.

Read-only survey taken 2026-10-27 on the NUC (`ende@nuc`, kernel 5.15.0-1111-realtime). No command
touched the robot (172.16.0.2) and nothing outside `/home/ende` was modified. Container reads were
`docker exec nuc-setup_nuc-1 cat/find/ls/grep` only.

## Summary

| Role (DROID) | Model | Serial | USB bus / speed | Pose | Frame convention | Source |
| --- | --- | --- | --- | --- | --- | --- |
| hand camera (`hand_camera_id`) | **unknown** (DROID reader supports ZED only) | **unknown** (`""` in parameters.py) | **not connected** at survey time | **none for this cell** | would be cam -> gripper, see below | `/home/missionrobotics/Desktop/droid/droid/misc/parameters.py` (bind-mounted into the container) |
| varied camera 1 (`varied_camera_1_id`) | **unknown** | **unknown** (`""`) | **not connected** | **none** | would be cam -> base | same |
| varied camera 2 (`varied_camera_2_id`) | **unknown** | **unknown** (`""`) | **not connected** | **none** | would be cam -> base | same |
| "one ZED on a USB 2 hub" (operator's statement) | ZED 2i per `cameras.py` design assumption | **unknown** | **not present on any bus** at survey time | **none** | n/a | not verifiable from this host today |

Bottom line (NUC survey): **no camera was attached to this NUC, and no calibration for this cell
exists anywhere readable on this machine.** (Resolved 2026-10-28: the cameras live on nt-box, see top.) The only calibration file found is the stock DROID
example shipped in the container image (four serials from the DROID authors' own rig, 2023
timestamps). DROID's architecture reads cameras on the *laptop* (`laptop_ip = 192.168.0.108`), not on
the NUC: the container runs only the polymetis server (`run_server.py`) and has no `pyzed`, no ZED SDK
and no RealSense SDK. The cell's camera serials and hand-eye poses, if they were ever produced, live
on that laptop.

## 1. USB / V4L2 enumeration (host)

`lsusb` showed only root hubs and the Intel AX201 Bluetooth adapter. `lsusb -t`:

```
/:  Bus 04.Port 1: Dev 1, Class=root_hub, Driver=xhci_hcd/4p, 10000M
/:  Bus 03.Port 1: Dev 1, Class=root_hub, Driver=xhci_hcd/12p, 480M
    |__ Port 10: Dev 2, If 0, Class=Wireless, Driver=btusb, 12M
    |__ Port 10: Dev 2, If 1, Class=Wireless, Driver=btusb, 12M
/:  Bus 02.Port 1: Dev 1, Class=root_hub, Driver=xhci_hcd/4p, 10000M
/:  Bus 01.Port 1: Dev 1, Class=root_hub, Driver=xhci_hcd/1p, 480M
```

* No `/dev/video*` nodes, no `/dev/v4l/by-id/`. `v4l2-ctl` is not installed.
* `uvcvideo` is loaded with 0 users, so a UVC device may have been plugged earlier this boot, but
  the kernel ring buffer (`dmesg`), `/var/log/kern.log` and `/var/log/syslog` are not readable by
  this user (group `adm` needed), so plug history could not be recovered.
* Bus topology: Bus 03 (480 Mbit, 12 ports) is the USB 2.0 side and Bus 04 (10 Gbit, 4 ports) the
  SuperSpeed side of one xHCI controller; Bus 01/02 are a second controller. A ZED that is plugged
  into a USB 2 port or hub enumerates on Bus 03 at 480M. The ZED SDK refuses to open a ZED on USB 2
  (it needs 5 Gbit); the camera still works as a plain UVC device at reduced modes (which is what
  `cameras.py` relies on).
* Vendor/product IDs to look for when the cameras are plugged back in (from memory, not verified
  here): Stereolabs ZED 2i `2b03:f880` (plus HID `2b03:f881`), ZED 2 `2b03:f780`, ZED Mini
  `2b03:f680`, ZED (gen 1) `2b03:f580`; Intel RealSense D435 `8086:0b07`, D435i `8086:0b3a`,
  D405 `8086:0b5b`, D455 `8086:0b5c`. Serials: ZED prints its S/N in `lsusb -v` `iSerial`;
  RealSense serials come from `rs-enumerate-devices` (not installed on the host).

## 2. DROID container `nuc-setup_nuc-1` (image `ghcr.io/droid-dataset/droid_nuc:fr3`, created 2026-07-25, privileged)

Bind mounts (from `docker inspect`):

```
/home/missionrobotics/Desktop/droid/config/fr3/franka_hardware.yaml -> /app/droid/fairo/polymetis/polymetis/conf/robot_client/franka_hardware.yaml
/home/missionrobotics/Desktop/droid/config/fr3/franka_panda.yaml    -> /app/droid/fairo/polymetis/polymetis/conf/robot_model/franka_panda.yaml
/home/missionrobotics/Desktop/droid/droid/misc/parameters.py        -> /app/droid/misc/parameters.py
```

`/app/droid/misc/parameters.py` (secrets redacted):

```python
nuc_ip = "192.168.0.143"
robot_ip = "172.16.0.2"
robot_control_ip = "172.16.0.1"
laptop_ip = "192.168.0.108"
sudo_password = "<REDACTED>"
robot_type = "fr3"
robot_serial_number = "309969-2626948"

# Camera ID's #
hand_camera_id = ""
varied_camera_1_id = ""
varied_camera_2_id = ""

CHARUCOBOARD_ROWCOUNT = 9
CHARUCOBOARD_COLCOUNT = 14
CHARUCOBOARD_CHECKER_SIZE = 0.020
CHARUCOBOARD_MARKER_SIZE = 0.015
ARUCO_DICT = aruco.Dictionary_get(aruco.DICT_5X5_100)

ubuntu_pro_token = "<REDACTED>"
droid_version = "1.3"
```

All three camera IDs are empty, so DROID has never been told which serial is the wrist camera on
this cell. Inside the container: no `/dev/video*`, `import pyzed` fails (`ModuleNotFoundError`),
no `/usr/local/zed`, no RealSense reader at all (`camera_utils/camera_readers/` contains only
`zed_camera.py`). Running processes: `launch_server.sh` -> `python run_server.py` (polymetis only).

### `/app/droid/calibration/`

```
__init__.py              0 B     Jul 18 20:59
calibration_info.json    1498 B  Jul 18 20:59
calibration_utils.py     23903 B Jul 18 20:59
```

`git -C /app log -- droid/calibration/calibration_info.json` -> `ba46d4a initial release`, working
tree clean: the file is byte-identical to the upstream `droid-dataset/droid` example, **not a
calibration of this cell**. Copied verbatim:

```json
{"26405488_left": {"pose": [0.1113325872574514, 0.8207481722451926, 0.04550905451430457, -1.64633974845365, -0.17857016318886476, -2.937663676632542], "timestamp": 1673597556.0704472},
 "26405488_right": {"pose": [-0.009417838799177, 0.7972668750161092, 0.0693151223699266, -1.6473025257925253, -0.18917295438381165, -2.942218897492042], "timestamp": 1673597557.3687217},
 "19824535_left": {"pose": [-0.07528310648512061, 0.02872136764193708, 0.023316565592628957, -0.3255773557130956, 0.006247432431090383, -1.562874530416053], "timestamp": 1680893804.7454631},
 "19824535_right": {"pose": [-0.06961440752114842, -0.035396599227355253, 0.020410786906711484, -0.31886273624702377, 0.007822018427507738, -1.552143062181081], "timestamp": 1680893807.0068362},
 "29838012_left": {"pose": [0.41548840480128696, 0.4775470950869088, 0.4114322255308952, -2.2160410202605263, -0.02257694787387754, -2.963723863071196], "timestamp": 1686263782.2506583},
 "29838012_right": {"pose": [0.294022371612491, 0.45672117609819446, 0.4111009411005134, -2.2079948175639927, -0.01940119744356439, -2.959776211707233], "timestamp": 1686263784.2242827},
 "23404442_left": {"pose": [0.25955495037528126, -0.5001018266363574, 0.436881899751338, -2.2773456296459424, 0.3361897716248827, -0.5369007045203406], "timestamp": 1686263149.2820735},
 "23404442_right": {"pose": [0.3520388119867355, -0.5577297192334658, 0.4018245547798702, -2.279806362246719, 0.34639742666205775, -0.5475215836690435], "timestamp": 1686263151.7758524}}
```

Timestamps are 2023-01-13 (26405488), 2023-04-07 (19824535) and 2023-06-08 (29838012, 23404442).
Keys are `<ZED serial>_left` / `<ZED serial>_right`, one entry per ZED eye (`zed_camera.py`
lines 143-144 build the same keys for intrinsics). Inference, not stated in the file: 19824535 is
the upstream rig's hand camera (translation ~7 cm, consistent with a wrist mount), the other three
are third-person cameras ~0.5-0.8 m from the base.

### Frame convention (`calibration_utils.py`)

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

## 3. Other calibration files on the host

`find / -iname '*handeye*' -o -iname '*hand_eye*' -o -iname '*calib*.json' -o -iname 'calibration_info*' -o -iname '*extrinsic*'`
(excluding `/proc`, `/sys`, `/run`, `/snap`, venvs) found only:

```
/home/ende/franka-stack/teleop_calib.json     # teleop axis map / yaw, not a camera file
/tmp/claude-1001/.../scratchpad/calib_yaw.json, calib_pass.json   # teleop test fixtures
```

* `/home/missionrobotics` is `drwxr-x---` and **not readable** by `ende` (permission denied), so the
  host copy of the DROID checkout, including any `calibration_info.json` written there, could not be
  inspected. The bind-mounted `parameters.py` above is the one readable file from it.
* `/home/ende` contains only `franka-stack/`, `libfranka/`, `snap/`.
* No udev rules for Stereolabs or RealSense in `/etc/udev/rules.d` or `/lib/udev/rules.d`; no ZED
  SDK (`/usr/local/zed`) and no `ZED_Explorer` / `rs-enumerate-devices` / `realsense-viewer` on the
  host. `pyrealsense2` is installed in `~/franka-stack/.venv` only.

## 4. Camera specs (from memory, flagged as unverified)

| Model | Sensors / resolution | FOV (H x V) | Depth range | Baseline | Interface |
| --- | --- | --- | --- | --- | --- |
| Stereolabs ZED 2i | 2x 4 MP; 2208x1242 @15, 1920x1080 @30, 1280x720 @60, 672x376 @100 fps | 2.1 mm lens: ~110 x 70 deg (120 diag); 4 mm lens: ~72 x 44 deg | ~0.3 to 20 m (SDK min can be set to 0.2 m) | 120 mm | USB 3.0 Type-C, 5 Gbit required by SDK; IMU + barometer + magnetometer; IP66 |
| Stereolabs ZED Mini | 2x 4 MP; same modes as above | ~90 x 60 deg (100 diag) | ~0.1 to 15 m | 63 mm | USB 3.0 Type-C; IMU |
| Intel RealSense D435 / D435i | depth 1280x720 @30 (848x480 @90); RGB 1920x1080 @30 | depth 87 x 58 deg; RGB 69 x 42 deg | ~0.3 to 3 m ideal, 10 m max | 50 mm | USB 3.1 Gen 1 (works degraded on USB 2); D435i adds BMI055 IMU |
| Intel RealSense D405 | depth and RGB from the same stereo pair, 1280x720 @30 | 87 x 58 deg | 7 to 50 cm ideal | 18 mm | USB 3.1 Gen 1 |

DROID's reader opens ZEDs at `HD720 @ 60 fps` (`standard_params`) for data collection and `HD2K @
15 fps` (`advanced_params`) for calibration, `depth_minimum_distance = 0.1`.

## 5. What is needed to fill the unknowns

1. Plug the cameras into this NUC (or run the survey on the laptop at 192.168.0.108) and record
   `lsusb -v -d 2b03: | grep -E "idProduct|iSerial"` and `lsusb -t`; `.venv/bin/python cameras.py --list`
   gives the `/dev/video*` mapping.
2. Ask the `missionrobotics` owner for `Desktop/droid/calibration/calibration_info.json` from the
   laptop-side checkout, where the cell's hand-eye results would have been written, plus the serials
   they entered in the laptop's `parameters.py`.
3. If none exists, hand-eye calibration has to be run (DROID GUI "Calibrate" with the 9x14 ChArUco
   board, 20 mm squares / 15 mm markers, DICT_5X5_100) or redone in this stack.
