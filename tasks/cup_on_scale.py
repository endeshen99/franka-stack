"""cup_on_scale (v0, placeholder cylinder) - implements tasks/TASKS.md exactly."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from robot import (HOME_Q, TABLE_X, TABLE_Y, TABLE_Z, WORKSPACE_REACH, WORKSPACE_YAW, base_to_workspace,
                   matrix_to_quat, workspace_to_base)
from tasks.base import Task

CUP_R, CUP_H, CUP_M = 0.03, 0.09, 0.25
SCALE_HALF = np.array([0.05, 0.05, 0.01])
# Layout in the WORKSPACE frame (robot.py: the base frame yawed by WORKSPACE_YAW; "forward" = along the yaw, at
# WORKSPACE_REACH; "lateral" = to its left). Base-frame positions come out of workspace_to_base().
CUP_F = (WORKSPACE_REACH - 0.05, WORKSPACE_REACH + 0.10)   # cup centre, forward (was x 0.40-0.55 at yaw 0 / reach 0.45)
CUP_L = (-0.15, -0.05)                                      # cup centre, lateral
SCALE_FL = (WORKSPACE_REACH, 0.15)                          # scale centre, forward / lateral
SCALE_CENTER = workspace_to_base(SCALE_FL[0], SCALE_FL[1], TABLE_Z + SCALE_HALF[2])   # base frame; top at table + 0.02
CUP_X, CUP_Y = CUP_F, CUP_L   # backwards-compatible names: WORKSPACE-frame forward / lateral ranges
TILT_MAX_DEG = 10.0
XY_TOL = 0.03
Z_TOL = 0.005
RELEASED_WIDTH = 0.06
DROP_SPEED_MAX = 0.3        # m/s downward, cup not grasped  (TASKS.md trajectory criterion a)
RELEASE_H_MAX = 0.015       # m, cup base above the scale top when release() is called (criterion b)
GRIPPER_MAX_WIDTH = 0.08    # TABLE_X / TABLE_Y (fell_off_table) come from robot.py: the real tabletop, the sim is built to it


class CupOnScale(Task):
    name = "cup_on_scale"
    object_names = ["cup", "scale"]
    time_limit_s = 60.0
    failure_reasons = (
        "`cup_tilted_<deg>` (not upright), `cup_off_target_<m>` (base center too far from the scale top center in "
        "xy), `cup_not_on_scale_dz<m>` (base height vs scale top; positive = hovering above, negative = below), "
        "`still_grasped` (fingers still on the cup), `gripper_not_released`, `fell_off_table`, `timeout` (60 s "
        "sim), `exception: ...` (the skill raised; unreachable targets raise)."
    )
    description = (
        "Pick up the cup and place it upright on the scale.\n"
        "Success is checked 1 s after your skill returns, with the robot stopped: the cup must be upright "
        "(tilt from vertical < 10 deg), its base center within 3 cm (xy) of the scale's top center, resting on "
        "the scale (base z within 5 mm of the scale top), not held by the gripper (gripper width > 6 cm), and "
        "nothing may have fallen off the table. Two things are also checked during the trial: the cup must "
        "never fall freely (downward speed above 0.3 m/s while not held fails the trial), and when release() "
        "is called the cup base must be within 1.5 cm of the scale top. The skill must finish within 60 s of "
        "simulated time and must not raise."
    )

    def __init__(self, robot) -> None:
        super().__init__(robot)
        m = robot.model
        self._cup_body = m.body("cup").id
        self._scale_body = m.body("scale").id
        self._cup_qadr = m.jnt_qposadr[m.joint("cup_free").id]
        self._cup_dadr = m.jnt_dofadr[m.joint("cup_free").id]
        self._cup_geom = m.geom("cup_geom").id
        self._finger_geoms = {i for i in range(m.ngeom)
                              if m.body(m.geom_bodyid[i]).name in ("hand/left_finger", "hand/right_finger")}
        self._traj_fail: str = ""        # first trajectory criterion violated during the trial
        self._was_grasped = False
        self._h_free: Optional[float] = None   # cup base height above the scale top when it last became free
        self.peak_fall_speed = 0.0

    # ----- episode -------------------------------------------------------------------
    def reset(self, rng: np.random.Generator) -> None:
        r, m, d = self.robot, self.robot.model, self.robot.data
        r.reset(HOME_Q, GRIPPER_MAX_WIDTH)                     # robot home, gripper open, free bodies at XML poses
        m.body_pos[self._scale_body] = SCALE_CENTER             # fixed for v0; "later randomized"
        f = rng.uniform(*CUP_F)                                 # sampled in the workspace frame, placed in the base frame
        lat = rng.uniform(*CUP_L)
        x, y, _ = workspace_to_base(f, lat, 0.0)
        yaw = rng.uniform(-math.pi, math.pi)
        a = self._cup_qadr
        d.qpos[a:a + 3] = [x, y, TABLE_Z + CUP_H / 2]
        d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]   # wxyz, upright
        d.qvel[self._cup_dadr:self._cup_dadr + 6] = 0.0
        import mujoco  # lazy: tasks/ must import on the NUC, which has no mujoco
        mujoco.mj_forward(m, d)
        r.step(0.1)                                             # let contacts settle
        self._t0 = r.sim_time
        self._traj_fail, self._was_grasped, self._h_free, self.peak_fall_speed = "", False, None, 0.0

    # ----- privileged state ----------------------------------------------------------
    def get_object_pose(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        if name not in self.object_names:
            raise KeyError(f"unknown object {name!r}; known: {self.object_names}")
        d = self.robot.data
        bid = self._cup_body if name == "cup" else self._scale_body
        pos = d.xpos[bid].copy()
        quat = matrix_to_quat(d.xmat[bid].reshape(3, 3))
        return pos, quat

    def scale_top_center(self) -> np.ndarray:
        return self.robot.data.xpos[self._scale_body] + np.array([0.0, 0.0, SCALE_HALF[2]])

    def _cup_base_height_above_scale(self) -> float:
        d = self.robot.data
        z_axis = d.xmat[self._cup_body].reshape(3, 3)[:, 2]
        base = d.xpos[self._cup_body] - z_axis * (CUP_H / 2)
        return float(base[2] - self.scale_top_center()[2])

    def _cup_grasped(self) -> bool:
        return self._cup_touches_fingers() and float(self.robot.gripper_width) < RELEASED_WIDTH

    # ----- trajectory criteria -------------------------------------------------------
    def observe(self, sim) -> None:
        """(a) while the cup is free its downward speed must stay below DROP_SPEED_MAX."""
        if self._traj_fail:
            return
        grasped = self._cup_grasped()
        if self._was_grasped and not grasped:
            self._h_free = self._cup_base_height_above_scale()
        self._was_grasped = grasped
        if not grasped:
            vz = float(self.robot.data.qvel[self._cup_dadr + 2])
            self.peak_fall_speed = max(self.peak_fall_speed, -vz)
            if -vz > DROP_SPEED_MAX:
                h = self._h_free if self._h_free is not None else self._cup_base_height_above_scale()
                self._traj_fail = f"dropped_from_{h:.2f}m"

    def on_release(self) -> None:
        """(b) when release() is called with the cup in hand, its base must be within RELEASE_H_MAX of the scale top."""
        if self._traj_fail or not self._cup_grasped():
            return
        h = self._cup_base_height_above_scale()
        if abs(h) > RELEASE_H_MAX:
            self._traj_fail = f"released_{h:.2f}m_above_scale"

    # ----- predicate -----------------------------------------------------------------
    def success(self) -> Tuple[bool, str]:
        if self._traj_fail:
            return False, self._traj_fail
        d = self.robot.data
        cup = d.xpos[self._cup_body]
        R = d.xmat[self._cup_body].reshape(3, 3)
        z_axis = R[:, 2]
        if cup[2] < -0.05 or not (TABLE_X[0] < cup[0] < TABLE_X[1]) or not (TABLE_Y[0] < cup[1] < TABLE_Y[1]):
            return False, "fell_off_table"
        width = float(self.robot.gripper_width)
        if self._cup_touches_fingers() and width < RELEASED_WIDTH:
            return False, "still_grasped"
        if width <= RELEASED_WIDTH:
            return False, f"gripper_not_released_{width:.3f}m"
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(z_axis[2])))))
        if tilt >= TILT_MAX_DEG:
            return False, f"cup_tilted_{tilt:.0f}deg"
        base = cup - z_axis * (CUP_H / 2)
        top = self.scale_top_center()
        dxy = float(np.linalg.norm(base[:2] - top[:2]))
        if dxy > XY_TOL:
            return False, f"cup_off_target_{dxy:.2f}m"
        dz = float(base[2] - top[2])
        if abs(dz) > Z_TOL:
            return False, f"cup_not_on_scale_dz{dz:+.3f}m"
        return True, ""

    def _cup_touches_fingers(self) -> bool:
        d = self.robot.data
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if self._cup_geom in pair and (pair & self._finger_geoms):
                return True
        return False

    # ----- prompt facts --------------------------------------------------------------
    def implementor_facts(self) -> dict:
        """Scene facts for implementor mode (no object poses; what the cameras see)."""
        st = self.robot.get_state()
        return {
            "frames": "robot base frame = world origin, +z up; metres, radians. The arm at home faces "
                      f"{math.degrees(WORKSPACE_YAW):.1f} deg from +x (the direction from the base to the objects)",
            "table": f"table top at z = {TABLE_Z:.3f}, a rectangle x {TABLE_X[0]:.2f}..{TABLE_X[1]:.2f}, "
                     f"y {TABLE_Y[0]:.2f}..{TABLE_Y[1]:.2f} (the base is at its lower-left area), light wood texture "
                     "(beige/tan with grain); objects rest on it",
            "cup": f"red cylinder (saturated red, RGB about (240, 15, 15)), diameter ~{2 * CUP_R:.2f} m, height "
                   f"~{CUP_H:.2f} m, upright somewhere in a box around {np.round(workspace_to_base((CUP_F[0] + CUP_F[1]) / 2, (CUP_L[0] + CUP_L[1]) / 2)[:2], 2).tolist()} "
                   "(+-0.08 m along the arm's facing direction, +-0.05 m across it); its exact position is unknown "
                   "and changes every trial",
            "scale": f"dark grey box {2 * SCALE_HALF[0]:.2f} x {2 * SCALE_HALF[1]:.2f} x {2 * SCALE_HALF[2]:.2f} m, "
                     f"top at z = {TABLE_Z + 2 * SCALE_HALF[2]:.2f}; nominally near x = {SCALE_CENTER[0]:.2f}, "
                     f"y = {SCALE_CENTER[1]:.2f} (to the arm's left as it faces the objects); confirm it from the cameras",
            "cameras": {
                "shoulder": "ZED 2i beyond the far edge of the table, ~0.55 m past the objects along the arm's facing "
                            "direction, 0.6 m up, looking back at them pitched ~47 deg down; 1280x720, fovy 67.9 deg "
                            "(real intrinsics). Sees the whole table, the cup, the scale and the robot behind them. "
                            "Nominal pose; T_cam_base comes with every frame",
                "wrist": "RealSense D405 under the hand, ~5 cm behind the flange and 6 cm to the side, looking along "
                         "the gripper approach axis (down when the hand points down); 1280x720, FOV 87 x 58 deg. The "
                         "hand itself occludes part of the image; valid depth 0.07-0.50 m (outside that range depth "
                         "is NaN on the real sensor). At home the table is ~0.64 m away",
            },
            "images": "get_rgbd returns rgb[v, u] uint8 RGB and depth[v, u] float32 metres along the optical axis "
                      "(NaN = invalid); pixel_to_base(cam, u, v) turns a pixel of the last frame into base-frame "
                      "xyz using the frame's K and T_cam_base. Depth at a surface pixel gives a point ON the surface, "
                      "not the object centre",
            "robot": f"starts at home with the EE at {np.round(st['ee_pos'], 3).tolist()} pointing straight down, "
                     "gripper open. Top-down orientation quat_xyzw = (1, 0, 0, 0); move_ee(pos) with quat=None "
                     "keeps the current orientation",
            "gripper": "parallel jaw, max opening 0.080 m, fingers close along the EE y axis. The EE position is "
                       "between the finger pads; the pads extend ~1 cm above and below it, the palm's lowest point "
                       "is 3.3 cm above it: to grasp, the EE must be >= 3.3 cm below the object's top and the pads "
                       ">= 1 cm above the table. grasp() closes until the fingers stall (force limited); release() "
                       "opens fully (~0.8 s)",
            "workspace": f"keep targets over the table (x {TABLE_X[0]:.2f}..{TABLE_X[1]:.2f}, y {TABLE_Y[0]:.2f}..{TABLE_Y[1]:.2f}) "
                         "and between 0.30 and 0.55 m from the base axis, z in [0.02, 0.60], top-down orientation; "
                         "unreachable targets raise (fails the trial)",
            "time": f"{self.time_limit_s:.0f} s of simulated time per trial; dyn=0.2 moves at 20 % of the limits "
                    "(a 20 cm move takes ~1 s); each get_rgbd costs no sim time",
        }

    def scene_facts(self) -> str:
        st = self.robot.get_state()
        home = np.round(st["ee_pos"], 3).tolist()
        return (
            "- Frames: robot base frame = world origin, +z up. Units: m, rad. The arm at home faces "
            f"{math.degrees(WORKSPACE_YAW):.1f} deg from +x, i.e. toward the objects.\n"
            f"- Table top is at z = {TABLE_Z:.3f} (the robot is bolted to it); the usable tabletop is the rectangle "
            f"x {TABLE_X[0]:.2f}..{TABLE_X[1]:.2f}, y {TABLE_Y[0]:.2f}..{TABLE_Y[1]:.2f}. Objects rest on it.\n"
            f"- cup: solid cylinder, radius {CUP_R} m, height {CUP_H} m, mass {CUP_M} kg. get_object_pose('cup') "
            f"returns its CENTER (upright: z = {CUP_H / 2}). Its top rim is at center z + {CUP_H / 2:.3f}.\n"
            f"- scale: fixed box {2 * SCALE_HALF[0]:.2f} x {2 * SCALE_HALF[1]:.2f} x {2 * SCALE_HALF[2]:.2f} m. "
            f"get_object_pose('scale') returns its CENTER; its top surface is at center z + {SCALE_HALF[2]:.2f} "
            f"(= {SCALE_CENTER[2] + SCALE_HALF[2]:.2f} above the table).\n"
            f"- Robot starts at the home configuration with the EE at {home} pointing straight down; "
            "the gripper starts open.\n"
            "- Top-down orientation (fingers pointing down): the orientation at home; move_ee(pos) with quat=None "
            "keeps it, which is all a pick-and-place needs. Rotating it about the vertical axis is allowed.\n"
            "- Gripper: parallel jaw, max opening 0.080 m, fingers close along the EE y axis. The EE position is "
            "the point between the finger pads; the pads extend about 1 cm above and below it, and the palm's "
            "lowest point is 3.3 cm above the EE position. So to grasp an object the EE must be at least "
            "3.3 cm below the object's top AND the pads must stay at least 1 cm above the table.\n"
            "- grasp() closes until the fingers stall on an object (force limited) and returns True if something "
            "was gripped; release() opens fully. Opening takes about 0.8 s.\n"
            f"- Workspace: keep targets over the table (x {TABLE_X[0]:.2f}..{TABLE_X[1]:.2f}, y {TABLE_Y[0]:.2f}..{TABLE_Y[1]:.2f}), "
            "between 0.30 and 0.55 m from the base axis, z in [0.02, 0.60], with the top-down orientation; "
            "unreachable targets raise an exception (which fails the trial).\n"
            f"- Time limit: {self.time_limit_s:.0f} s of simulated time per trial; dyn=0.2 moves at 20 % of "
            "the robot's velocity limits (a 20 cm move takes about 1 s).\n"
        )
