"""cube_on_target (v0): the scanned red cube onto a flat 10 x 10 cm marker at a typed pose (tasks/TASKS.md).

Object: ``sim/assets/red_cube/red_cube.xml`` (Scaniverse scan, 29 mm edge, 16 g ESTIMATED, body origin at the
base centre). Target: ``sim/assets/target_marker/target_marker.xml``, a 2 mm blue plate whose pose is a task
parameter (on the real robot it is typed in, like every object pose). ``table_z`` is a task parameter too:
the sim scene's table top is at z = 0, the real one is wherever the operator measured it.
"""
from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import numpy as np

from robot import (HOME_Q, TABLE_X, TABLE_Y, TABLE_Z, WORKSPACE_REACH, WORKSPACE_YAW, base_to_workspace,
                   matrix_to_quat, workspace_to_base)
from tasks.base import Task

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUBE_ASSET = os.path.join(_REPO, "sim", "assets", "red_cube", "red_cube.xml")
TARGET_ASSET = os.path.join(_REPO, "sim", "assets", "target_marker", "target_marker.xml")

CUBE_EDGE = 0.029            # m, from the scan's calipers (meta.json height_mm)
CUBE_M = 0.016               # kg, estimated (flagged in meta.json)
TARGET_HALF = np.array([0.05, 0.05, 0.001])   # 10 x 10 cm plate, 2 mm thick; its top is at pos z + 0.002
# Layout in the WORKSPACE frame (robot.py: base frame yawed by WORKSPACE_YAW; forward along the yaw at
# WORKSPACE_REACH, lateral to its left); base-frame nominals come out of workspace_to_base().
TARGET_FL = (WORKSPACE_REACH, 0.15)    # marker centre: forward / lateral (to the arm's left); typed on the real robot
CUBE_FL = (WORKSPACE_REACH, -0.10)     # cube centre nominal; reset samples +-RESET_RANGE around it (workspace axes)
TARGET_XY = tuple(workspace_to_base(*TARGET_FL)[:2])   # base frame
CUBE_XY = tuple(workspace_to_base(*CUBE_FL)[:2])
RESET_RANGE = 0.08
TILT_MAX_DEG = 10.0
XY_TOL = 0.02
Z_TOL = 0.005
RELEASED_WIDTH = 0.06
DROP_SPEED_MAX = 0.3         # m/s downward while the cube is free (trajectory criterion a)
RELEASE_H_MAX = 0.010        # m, cube base above the marker top when release() is called (criterion b)
GRIPPER_MAX_WIDTH = 0.08     # TABLE_X / TABLE_Y (fell_off_table) come from robot.py: the real tabletop
# the scene (sim/scenes/table_cup.xml) also holds cup_on_scale's cup and scale; both are parked under the table
# top at every reset so they neither collide with the marker (the scale's default spot IS the marker's) nor show
# up as a red distractor in the cameras
PARK_CUP = (0.35, 0.0, -0.5)
PARK_SCALE = (0.35, 0.30, -0.5)


def _has(m, kind: str, name: str) -> bool:
    try:
        getattr(m, kind)(name)
        return True
    except KeyError:
        return False


class CubeOnTarget(Task):
    name = "cube_on_target"
    object_names = ["cube", "target"]
    time_limit_s = 60.0
    assets = [CUBE_ASSET, TARGET_ASSET]
    reference_skill = os.path.join(_REPO, "agent", "skills", "cube_on_target_sonnet_honest.py")
    failure_reasons = (
        "`cube_tilted_<deg>` (not upright), `cube_off_target_<m>` (cube centre too far from the marker centre in xy), "
        "`cube_not_on_target_dz<m>` (cube base height vs marker top; positive = hovering, negative = below), "
        "`still_grasped` (fingers still on the cube), `gripper_not_released`, `fell_off_table`, "
        "`dropped_from_<h>m` (the free cube fell faster than 0.3 m/s), `released_<h>m_above_target` (release() "
        "with the cube base more than 1 cm above the marker), `timeout` (60 s sim), `exception: ...` (the skill "
        "raised; unreachable targets raise)."
    )
    description = (
        "Pick up the small red cube and place it upright on the blue square marker.\n"
        "Success is checked 1 s after your skill returns, with the robot stopped: the cube must be upright (tilt "
        "from vertical < 10 deg), its centre within 2 cm (xy) of the marker's centre, resting on the marker (base "
        "z within 5 mm of the marker top), not held by the gripper (gripper width > 6 cm), and nothing may have "
        "fallen off the table. Two things are also checked during the trial: the cube must never fall freely "
        "(downward speed above 0.3 m/s while not held fails the trial), and when release() is called the cube "
        "base must be within 1 cm of the marker top. The skill must finish within 60 s of simulated time and must "
        "not raise."
    )

    def __init__(self, robot, table_z: float = TABLE_Z, target_xy: Tuple[float, float] = TARGET_XY,
                 cube_xy: Tuple[float, float] = CUBE_XY, reset_range: float = RESET_RANGE) -> None:
        super().__init__(robot)
        self.table_z = float(table_z)
        self.target_xy = (float(target_xy[0]), float(target_xy[1]))
        self.cube_xy = (float(cube_xy[0]), float(cube_xy[1]))
        self.reset_range = float(reset_range)
        m = robot.model
        self._cube_body = m.body("red_cube/red_cube").id
        self._target_body = m.body("target_marker/target").id
        self._cube_qadr = m.jnt_qposadr[m.joint("red_cube/red_cube_free").id]
        self._cube_dadr = m.jnt_dofadr[m.joint("red_cube/red_cube_free").id]
        self._cube_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] == self._cube_body and m.geom_contype[i]}
        self._scale_body = m.body("scale").id if _has(m, "body", "scale") else None
        self._cup_qadr = m.jnt_qposadr[m.joint("cup_free").id] if _has(m, "joint", "cup_free") else None
        self._finger_geoms = {i for i in range(m.ngeom)
                              if m.body(m.geom_bodyid[i]).name in ("hand/left_finger", "hand/right_finger")}
        self._traj_fail: str = ""
        self._was_grasped = False
        self._h_free: Optional[float] = None
        self.peak_fall_speed = 0.0

    # ----- episode -------------------------------------------------------------------
    def reset(self, rng: np.random.Generator) -> None:
        r, m, d = self.robot, self.robot.model, self.robot.data
        r.reset(HOME_Q, GRIPPER_MAX_WIDTH)
        if self._scale_body is not None:
            m.body_pos[self._scale_body] = PARK_SCALE
        if self._cup_qadr is not None:
            d.qpos[self._cup_qadr:self._cup_qadr + 3] = PARK_CUP
        m.body_pos[self._target_body] = [self.target_xy[0], self.target_xy[1], self.table_z]
        # the +-reset_range square is axis-aligned with the WORKSPACE frame (it is what fits the table), so sample
        # the offset there and rotate it into the base frame
        df, dl = rng.uniform(-self.reset_range, self.reset_range, size=2)
        off = workspace_to_base(df, dl, 0.0)
        x, y = self.cube_xy[0] + off[0], self.cube_xy[1] + off[1]
        yaw = rng.uniform(-math.pi, math.pi)
        a = self._cube_qadr
        d.qpos[a:a + 3] = [x, y, self.table_z + 0.001]                     # body origin = base centre, 1 mm up
        d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        d.qvel[self._cube_dadr:self._cube_dadr + 6] = 0.0
        import mujoco  # lazy: tasks/ must import without mujoco (real mode)
        mujoco.mj_forward(m, d)
        r.step(0.1)
        self._t0 = r.sim_time
        self._traj_fail, self._was_grasped, self._h_free, self.peak_fall_speed = "", False, None, 0.0

    # ----- privileged state ----------------------------------------------------------
    def get_object_pose(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        if name not in self.object_names:
            raise KeyError(f"unknown object {name!r}; known: {self.object_names}")
        d = self.robot.data
        if name == "cube":
            R = d.xmat[self._cube_body].reshape(3, 3)
            pos = d.xpos[self._cube_body] + R[:, 2] * (CUBE_EDGE / 2)       # centre, not the base origin
            return pos.copy(), matrix_to_quat(R)
        R = d.xmat[self._target_body].reshape(3, 3)
        pos = d.xpos[self._target_body] + np.array([0.0, 0.0, TARGET_HALF[2]])   # plate centre (top = +0.001)
        return pos.copy(), matrix_to_quat(R)

    def target_top_center(self) -> np.ndarray:
        return self.robot.data.xpos[self._target_body] + np.array([0.0, 0.0, 2 * TARGET_HALF[2]])

    def _cube_base_height_above_target(self) -> float:
        return float(self.robot.data.xpos[self._cube_body][2] - self.target_top_center()[2])

    def _cube_touches_fingers(self) -> bool:
        d = self.robot.data
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if (pair & self._cube_geoms) and (pair & self._finger_geoms):
                return True
        return False

    def _cube_grasped(self) -> bool:
        return self._cube_touches_fingers() and float(self.robot.gripper_width) < RELEASED_WIDTH

    # ----- trajectory criteria -------------------------------------------------------
    def observe(self, sim) -> None:
        if self._traj_fail:
            return
        grasped = self._cube_grasped()
        if self._was_grasped and not grasped:
            self._h_free = self._cube_base_height_above_target()
        self._was_grasped = grasped
        if not grasped:
            vz = float(self.robot.data.qvel[self._cube_dadr + 2])
            self.peak_fall_speed = max(self.peak_fall_speed, -vz)
            if -vz > DROP_SPEED_MAX:
                h = self._h_free if self._h_free is not None else self._cube_base_height_above_target()
                self._traj_fail = f"dropped_from_{h:.2f}m"

    def on_release(self) -> None:
        if self._traj_fail or not self._cube_grasped():
            return
        h = self._cube_base_height_above_target()
        if abs(h) > RELEASE_H_MAX:
            self._traj_fail = f"released_{h:.2f}m_above_target"

    # ----- predicate -----------------------------------------------------------------
    def success(self) -> Tuple[bool, str]:
        if self._traj_fail:
            return False, self._traj_fail
        d = self.robot.data
        base = d.xpos[self._cube_body]
        R = d.xmat[self._cube_body].reshape(3, 3)
        if base[2] < self.table_z - 0.05 or not (TABLE_X[0] < base[0] < TABLE_X[1]) or not (TABLE_Y[0] < base[1] < TABLE_Y[1]):
            return False, "fell_off_table"
        width = float(self.robot.gripper_width)
        if self._cube_touches_fingers() and width < RELEASED_WIDTH:
            return False, "still_grasped"
        if width <= RELEASED_WIDTH:
            return False, f"gripper_not_released_{width:.3f}m"
        # a cube has three body axes that can point up; "upright" = the one closest to vertical is within the tilt
        up = max(abs(float(R[2, k])) for k in range(3))
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up))))
        if tilt >= TILT_MAX_DEG:
            return False, f"cube_tilted_{tilt:.0f}deg"
        centre = base + R[:, 2] * (CUBE_EDGE / 2)
        top = self.target_top_center()
        dxy = float(np.linalg.norm(centre[:2] - top[:2]))
        if dxy > XY_TOL:
            return False, f"cube_off_target_{dxy:.2f}m"
        # resting: the lowest cube point sits on the marker top (the body origin is the base centre; when the cube
        # rests on another face the origin is up to one edge above it, hence the centre-based check below)
        dz = float(centre[2] - CUBE_EDGE / 2 - top[2])
        if abs(dz) > Z_TOL:
            return False, f"cube_not_on_target_dz{dz:+.3f}m"
        return True, ""

    # ----- prompt facts --------------------------------------------------------------
    def scene_facts(self) -> str:
        st = self.robot.get_state()
        home = np.round(st["ee_pos"], 3).tolist()
        tz = self.table_z
        return (
            "- Frames: robot base frame = world origin, +z up. Units: m, rad. The arm at home faces "
            f"{math.degrees(WORKSPACE_YAW):.1f} deg from +x, i.e. toward the objects.\n"
            f"- Table top is at z = {tz:.3f} (table_z); the usable tabletop is the rectangle x {TABLE_X[0]:.2f}..{TABLE_X[1]:.2f}, "
            f"y {TABLE_Y[0]:.2f}..{TABLE_Y[1]:.2f}. Objects rest on it.\n"
            f"- cube: wooden cube, edge {CUBE_EDGE:.3f} m, mass {CUBE_M:.3f} kg (light). get_object_pose('cube') "
            f"returns its CENTER (upright on the table: z = {tz + CUBE_EDGE / 2:.4f}); its top face is at center z + "
            f"{CUBE_EDGE / 2:.4f}. Its yaw is random; the gripper can grasp it across any pair of opposite faces, "
            "so match your yaw to the cube's (quat) or accept a slightly off-centre grasp. The cube is symmetric "
            "every 90 deg: fold its yaw into +-45 deg of the gripper's CURRENT yaw (get_ee_pose() at home), not of "
            "base +x; a yaw far from the home yaw winds the wrist joint toward its limit and move_ee fails.\n"
            f"- target: flat marker plate {2 * TARGET_HALF[0]:.2f} x {2 * TARGET_HALF[1]:.2f} x "
            f"{2 * TARGET_HALF[2]:.3f} m. get_object_pose('target') returns its CENTER; its top surface is at "
            f"center z + {TARGET_HALF[2]:.3f} (= {tz + 2 * TARGET_HALF[2]:.3f}). A cube resting on it has its "
            f"center at z = {tz + 2 * TARGET_HALF[2] + CUBE_EDGE / 2:.4f}.\n"
            f"- Robot starts at the home configuration with the EE at {home} pointing straight down; the gripper "
            "starts open.\n"
            "- Top-down orientation (fingers pointing down): the orientation at home; move_ee(pos) with quat=None "
            "keeps it. To align the fingers with the cube's faces, take the current EE quaternion from get_ee_pose() "
            "and rotate it about the vertical (base z) axis by the cube's yaw; that keeps the fingers pointing down.\n"
            "- Gripper: parallel jaw, max opening 0.080 m, fingers close along the EE y axis. The EE position is "
            "the point between the finger pads; the pads extend about 1 cm above and below it, and the palm's "
            f"lowest point is 3.3 cm above the EE position. The cube is only {CUBE_EDGE * 100:.1f} cm tall, so put "
            f"the EE about 2 cm above the surface it stands on (pads then span 1-3 cm above the surface and straddle "
            "the cube's upper part; the palm clears the cube).\n"
            "- grasp() closes until the fingers stall on an object (force limited) and returns True if something "
            f"was gripped; the width then reads about {CUBE_EDGE:.3f} m. release() opens fully (about 0.8 s).\n"
            f"- Workspace: keep targets over the table (x {TABLE_X[0]:.2f}..{TABLE_X[1]:.2f}, y {TABLE_Y[0]:.2f}..{TABLE_Y[1]:.2f}), "
            "between 0.30 and 0.55 m from the base axis, z in [0.02, 0.60], with the top-down orientation; "
            "unreachable targets raise an exception (which fails the trial).\n"
            f"- Time limit: {self.time_limit_s:.0f} s of simulated time per trial; dyn=0.2 moves at 20 % of the "
            "robot's velocity limits (a 20 cm move takes about 1 s).\n"
        )

    def implementor_facts(self) -> dict:
        st = self.robot.get_state()
        tz = self.table_z
        return {
            "frames": "robot base frame = world origin, +z up; metres, radians. The arm at home faces "
                      f"{math.degrees(WORKSPACE_YAW):.1f} deg from +x (the direction from the base to the objects)",
            "table": f"table top at z = {tz:.3f}, a rectangle x {TABLE_X[0]:.2f}..{TABLE_X[1]:.2f}, y {TABLE_Y[0]:.2f}..{TABLE_Y[1]:.2f} "
                     "(the base is at its lower-left area), light wood texture (beige/tan with grain); objects rest on it",
            "cube": f"small red wooden cube, edge ~{CUBE_EDGE:.3f} m (scanned texture: mostly saturated red, some "
                    f"darker patches), somewhere within +-{self.reset_range:.2f} m (along and across the arm's facing "
                    f"direction) of x = {self.cube_xy[0]:.2f}, y = {self.cube_xy[1]:.2f}, random yaw; its exact position "
                    "changes every trial. Its top face is a ~3 cm red square seen from above",
            "target": f"flat saturated blue square plate {2 * TARGET_HALF[0]:.2f} x {2 * TARGET_HALF[1]:.2f} m, "
                      f"{2 * TARGET_HALF[2]:.3f} m thick (top at z = {tz + 2 * TARGET_HALF[2]:.3f}); nominally at "
                      f"x = {self.target_xy[0]:.2f}, y = {self.target_xy[1]:.2f} (to the arm's left as it faces the "
                      "objects); confirm it from the cameras",
            "cameras": {
                "shoulder": "ZED 2i beyond the far edge of the table, ~0.55 m past the objects along the arm's facing "
                            "direction, 0.6 m up, looking back at them pitched ~47 deg down; 1280x720, fovy 67.9 deg "
                            "(real intrinsics). Sees the whole table, the cube, the marker and the robot behind them. "
                            "Nominal pose; T_cam_base comes with every frame",
                "wrist": "RealSense D405 under the hand, ~5 cm behind the flange and 6 cm to the side, looking along "
                         "the gripper approach axis (down when the hand points down); 1280x720, FOV 87 x 58 deg. The "
                         "hand itself occludes part of the image; valid depth 0.07-0.50 m (outside that range depth "
                         "is NaN on the real sensor). At home the table is ~0.64 m away",
            },
            "images": "get_rgbd returns rgb[v, u] uint8 RGB and depth[v, u] float32 metres along the optical axis "
                      "(NaN = invalid); pixel_to_base(cam, u, v) turns a pixel of the last frame into base-frame "
                      "xyz using the frame's K and T_cam_base. Depth at a surface pixel gives a point ON the surface, "
                      "not the object centre: the cube's top face is 0.029 m above the table",
            "robot": f"starts at home with the EE at {np.round(st['ee_pos'], 3).tolist()} pointing straight down, "
                     "gripper open. move_ee(pos) with quat=None keeps that top-down orientation; to align the fingers "
                     "with the cube's faces rotate the current EE quaternion (get_ee_pose) about the base z axis",
            "gripper": "parallel jaw, max opening 0.080 m, fingers close along the EE y axis. The EE position is "
                       "between the finger pads; the pads extend ~1 cm above and below it, the palm's lowest point "
                       f"is 3.3 cm above it. The cube is only {CUBE_EDGE * 100:.1f} cm tall: put the EE ~2 cm above "
                       "the surface the cube stands on so the pads straddle its upper part and the palm clears it. "
                       f"grasp() stalls at ~{CUBE_EDGE:.3f} m width on the cube; release() opens fully (~0.8 s)",
            "workspace": f"keep targets over the table (x {TABLE_X[0]:.2f}..{TABLE_X[1]:.2f}, y {TABLE_Y[0]:.2f}..{TABLE_Y[1]:.2f}) "
                         "and between 0.30 and 0.55 m from the base axis, z in [0.02, 0.60], top-down orientation; "
                         "unreachable targets raise (fails the trial)",
            "time": f"{self.time_limit_s:.0f} s of simulated time per trial; dyn=0.2 moves at 20 % of the limits "
                    "(a 20 cm move takes ~1 s); each get_rgbd costs no sim time",
        }
