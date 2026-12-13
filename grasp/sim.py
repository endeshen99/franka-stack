"""Floating-gripper twin: table, a cube (randomised mass and friction), a target outline, and a 6-DoF parallel gripper.

No arm.  The gripper is a hand body on three slides (x, y, z) and three hinges (yaw, pitch, roll) with stiff position
actuators, carrying two finger pads on coupled slides whose actuators are force-limited: ``grip(width, force)`` closes
to a width with at most that force, like the Franka Hand's grasp command.  Zero pitch and roll is top-down (fingers
point at the table), which is all the cube task uses; the two hinges exist so tilting (pouring) is the same twin.

What the policy may see (mirrors what the real hand reports): tool pose, gripper width.  Pad forces are measured for
the force comparison and the slip/crush scoring, not offered as an observation.

    .venv/bin/python -m grasp.sim --trials 5 --video logs/grasp/teacher.mp4
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pusht import geometry as G  # noqa: E402  (pose helpers)
from pusht.sim import VideoRecorder, _draw_text  # noqa: E402,F401  (reused as is)

PHYSICS_DT = 0.001                  # 1 ms: a held object under rotation creeps out of the pads at 2 ms
CONTROL_DT = 1.0 / 60.0
TABLE_HALF = (0.35, 0.35)
CUBE = 0.038                        # real cube, 38 mm
CUBE_MASS_RANGE = (0.02, 0.20)      # kg, randomised per episode
CUBE_FRICTION_RANGE = (0.3, 1.0)    # pad/cube and cube/table sliding friction, randomised per episode
PAD = (0.010, 0.020, 0.020)         # pad full sizes: x (thickness), y (width), z (height)
MAX_WIDTH = 0.080                   # Franka Hand opening
MAX_FORCE = 70.0                    # N per pad, the hand's limit
CRUSH_FORCE = 40.0                  # N: above this the episode is scored as a crush
TRAVEL_Z = 0.12                     # tool height for carrying
TOOL_MIN = np.array([-0.4, -0.4, -0.02])   # slide joint ranges of the floating tool (gx, gy, gz)
TOOL_MAX = np.array([0.4, 0.4, 0.5])
GOAL_DEFAULT = (0.0, 0.12, 0.0)
START_DEFAULT = (0.0, -0.12, 0.0)
START_RANGE = 0.06


def scene_xml() -> str:
    px, py, pz = PAD
    half = CUBE / 2
    return f"""
<mujoco model="grasp">
  <compiler angle="radian"/>
  <option timestep="{PHYSICS_DT}" integrator="implicitfast" impratio="10" noslip_iterations="5" cone="elliptic"/>
  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.35 0.45 0.6" rgb2="0.1 0.1 0.15" width="256" height="1536"/>
    <texture type="2d" name="wood" builtin="checker" rgb1="0.80 0.68 0.50" rgb2="0.76 0.64 0.46" width="256" height="256" mark="none"/>
    <material name="table_mat" texture="wood" texrepeat="6 6" texuniform="true"/>
    <material name="cube_mat" rgba="0.85 0.2 0.15 1"/>
    <material name="goal_mat" rgba="0.1 0.8 0.2 1"/>
    <material name="hand_mat" rgba="0.25 0.25 0.28 1"/>
    <material name="pad_mat" rgba="0.9 0.75 0.2 1"/>
  </asset>
  <default>
    <geom condim="6" solref="0.002 1" solimp="0.95 0.99 0.001"/>
    <joint damping="2"/>
  </default>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <light pos="0.6 -0.6 1.0" dir="-0.5 0.5 -1" diffuse="0.4 0.4 0.4"/>
    <geom name="table" type="box" size="{TABLE_HALF[0]} {TABLE_HALF[1]} 0.02" pos="0 0 -0.02" material="table_mat" friction="0.6 0.005 0.0001"/>
    <body name="cube" pos="{START_DEFAULT[0]} {START_DEFAULT[1]} {half + 0.0005}">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="{half} {half} {half}" mass="0.05" material="cube_mat" friction="0.6 0.1 0.001"/>
    </body>
    <body name="goal" pos="{GOAL_DEFAULT[0]} {GOAL_DEFAULT[1]} 0">
      <geom type="box" size="{half + 0.004} 0.0015 0.0005" pos="0 {half + 0.004} 0.0006" material="goal_mat" contype="0" conaffinity="0"/>
      <geom type="box" size="{half + 0.004} 0.0015 0.0005" pos="0 {-half - 0.004} 0.0006" material="goal_mat" contype="0" conaffinity="0"/>
      <geom type="box" size="0.0015 {half + 0.004} 0.0005" pos="{half + 0.004} 0 0.0006" material="goal_mat" contype="0" conaffinity="0"/>
      <geom type="box" size="0.0015 {half + 0.004} 0.0005" pos="{-half - 0.004} 0 0.0006" material="goal_mat" contype="0" conaffinity="0"/>
    </body>
    <!-- floating gripper: slides x y z, hinges yaw pitch roll, then the hand -->
    <body name="g_x" pos="0 0 0">
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
      <joint name="gx" type="slide" axis="1 0 0" range="-0.4 0.4"/>
      <body name="g_y">
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
        <joint name="gy" type="slide" axis="0 1 0" range="-0.4 0.4"/>
        <body name="g_z">
          <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
          <joint name="gz" type="slide" axis="0 0 1" range="-0.02 0.5"/>
          <body name="g_yaw">
            <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
            <joint name="gyaw" type="hinge" axis="0 0 1" range="-3.2 3.2"/>
            <body name="g_pitch">
              <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
              <joint name="gpitch" type="hinge" axis="0 1 0" range="-1.6 1.6"/>
              <body name="hand">
                <joint name="groll" type="hinge" axis="1 0 0" range="-1.6 1.6"/>
                <!-- the TCP is the hand origin; the palm sits above it, the fingers hang down beside it -->
                <site name="tcp" pos="0 0 0" size="0.003" rgba="1 1 1 0.0"/>
                <geom name="palm" type="box" size="0.05 0.012 0.010" pos="0 0 {pz + 0.012}" material="hand_mat" mass="0.3" contype="0" conaffinity="0"/>
                <body name="finger_l" pos="0 0 0">
                  <joint name="fl" type="slide" axis="1 0 0" range="{-MAX_WIDTH/2 - px/2} 0"/>
                  <geom name="pad_l" type="box" size="{px/2} {py/2} {pz/2}" pos="{-px/2} 0 0" material="pad_mat" mass="0.03" friction="1.0 0.1 0.001"/>
                  <geom name="fing_l" type="box" size="{px/2} {py/2} 0.012" pos="{-px/2} 0 {pz/2 + 0.012}" material="hand_mat" mass="0.02" contype="0" conaffinity="0"/>
                </body>
                <body name="finger_r" pos="0 0 0">
                  <joint name="fr" type="slide" axis="1 0 0" range="0 {MAX_WIDTH/2 + px/2}"/>
                  <geom name="pad_r" type="box" size="{px/2} {py/2} {pz/2}" pos="{px/2} 0 0" material="pad_mat" mass="0.03" friction="1.0 0.1 0.001"/>
                  <geom name="fing_r" type="box" size="{px/2} {py/2} 0.012" pos="{px/2} 0 {pz/2 + 0.012}" material="hand_mat" mass="0.02" contype="0" conaffinity="0"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <camera name="top" pos="0 0 1.0" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <camera name="side" pos="0.75 -0.75 0.55" xyaxes="0.707 0.707 0 -0.4 0.4 0.82" fovy="40"/>
  </worldbody>
  <contact>
    <exclude body1="finger_l" body2="finger_r"/>
    <exclude body1="hand" body2="finger_l"/>
    <exclude body1="hand" body2="finger_r"/>
  </contact>
  <actuator>
    <position name="ax" joint="gx" kp="4000" kv="200" forcerange="-300 300"/>
    <position name="ay" joint="gy" kp="4000" kv="200" forcerange="-300 300"/>
    <position name="az" joint="gz" kp="4000" kv="200" forcerange="-300 300"/>
    <position name="ayaw" joint="gyaw" kp="200" kv="10" forcerange="-50 50"/>
    <position name="apitch" joint="gpitch" kp="200" kv="10" forcerange="-50 50"/>
    <position name="aroll" joint="groll" kp="200" kv="10" forcerange="-50 50"/>
    <position name="afl" joint="fl" kp="1500" kv="30" forcerange="-{MAX_FORCE} {MAX_FORCE}"/>
    <position name="afr" joint="fr" kp="1500" kv="30" forcerange="-{MAX_FORCE} {MAX_FORCE}"/>
  </actuator>
</mujoco>
"""


class GraspSim:
    """The twin.  Tool = the point between the pads (TCP).  Poses are (x, y, z, yaw, pitch, roll); zero tilt = top-down."""

    def __init__(self, step_callback: Optional[Callable[["GraspSim"], None]] = None) -> None:
        self.model = mujoco.MjModel.from_xml_string(scene_xml())
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.cube_body = m.body("cube").id
        self.cube_geom = m.geom("cube_geom").id
        cj = m.joint("cube_free").id
        self.qa, self.da = m.jnt_qposadr[cj], m.jnt_dofadr[cj]
        self.goal_body = m.body("goal").id
        self.hand_body = m.body("hand").id
        self.tcp_site = m.site("tcp").id
        self.pad_geoms = (m.geom("pad_l").id, m.geom("pad_r").id)
        self.table_geom = m.geom("table").id
        self.jq = [m.jnt_qposadr[m.joint(n).id] for n in ("gx", "gy", "gz", "gyaw", "gpitch", "groll")]
        self.jv = [m.jnt_dofadr[m.joint(n).id] for n in ("gx", "gy", "gz", "gyaw", "gpitch", "groll")]
        self.act = [m.actuator(n).id for n in ("ax", "ay", "az", "ayaw", "apitch", "aroll")]
        self.jfl, self.jfr = m.jnt_qposadr[m.joint("fl").id], m.jnt_qposadr[m.joint("fr").id]
        self.afl, self.afr = m.actuator("afl").id, m.actuator("afr").id
        self.goal: Tuple[float, float, float] = GOAL_DEFAULT
        self.cube_mass = 0.05
        self.cube_friction = 0.6
        self.step_callback = step_callback
        self._renderers: Dict[Tuple[int, int], mujoco.Renderer] = {}
        self.cmd = np.zeros(6)
        self.width_cmd = MAX_WIDTH
        self.force_cmd = 20.0
        self.max_pad_force = 0.0          # peak pad normal force in the episode (crush scoring)
        self.blew_up = False
        self.reset()

    # ----- state ---------------------------------------------------------------------
    @property
    def sim_time(self) -> float:
        return float(self.data.time)

    def cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body].copy()

    def cube_pose(self) -> Tuple[float, float, float]:
        """(x, y, yaw) of the cube; yaw of its body frame (the cube has 90-degree symmetry: see ``yaw_error``)."""
        p, R = self.data.xpos[self.cube_body], self.data.xmat[self.cube_body].reshape(3, 3)
        return float(p[0]), float(p[1]), float(math.atan2(R[1, 0], R[0, 0]))

    def cube_quat_wxyz(self) -> np.ndarray:
        return self.data.xquat[self.cube_body].copy()

    def cube_tilt_deg(self) -> float:
        R = self.data.xmat[self.cube_body].reshape(3, 3)
        up = np.abs(R[2, :]).max()          # the face normal closest to vertical
        return math.degrees(math.acos(max(-1.0, min(1.0, float(up)))))

    def tool_pose(self) -> np.ndarray:
        """(x, y, z, yaw, pitch, roll) of the TCP: the joint coordinates, which are the pose by construction."""
        return np.array([self.data.qpos[i] for i in self.jq], dtype=float)

    def tool_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    def width(self) -> float:
        return float(self.data.qpos[self.jfr] - self.data.qpos[self.jfl])

    def pad_forces(self) -> Tuple[float, float]:
        """Normal contact force on each pad from the cube [N] (sim-only diagnostic)."""
        out = [0.0, 0.0]
        f6 = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for k, g in enumerate(self.pad_geoms):
                if (c.geom1 == g and c.geom2 == self.cube_geom) or (c.geom2 == g and c.geom1 == self.cube_geom):
                    mujoco.mj_contactForce(self.model, self.data, i, f6)
                    out[k] += abs(float(f6[0]))
        return out[0], out[1]

    def pad_contacts(self) -> Tuple[bool, bool]:
        fl, fr = self.pad_forces()
        return fl > 0.05, fr > 0.05

    def cube_on_table(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if {c.geom1, c.geom2} == {self.cube_geom, self.table_geom}:
                return True
        return False

    def held(self) -> bool:
        """Both pads touch the cube and the width matches it: the grasp check the real hand can also make (width)."""
        l, r = self.pad_contacts()
        return l and r and abs(self.width() - CUBE) < 0.006

    # ----- skill-API shaped interface ---------------------------------------------------
    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        pose = self.tool_pose()
        return pose[:3].copy(), _rpy_to_quat_wxyz(pose[3], pose[4], pose[5])

    def move_tool(self, pos: Sequence[float], ypr: Optional[Sequence[float]] = None, dyn: float = 0.2,
                  tol: float = 0.0015, settle: float = 0.4) -> None:
        """Straight-line move of the TCP at dyn x 1.0 m/s (and the rotation interpolated alongside)."""
        start = self.cmd.copy()
        target = start.copy()
        target[:3] = np.asarray(pos, dtype=float).reshape(3)
        if ypr is not None:
            target[3:] = np.asarray(ypr, dtype=float).reshape(3)
            target[3] = start[3] + G.wrap(target[3] - start[3])
        bad = ~np.isfinite(target)
        target[bad] = start[bad]                                 # a NaN target (policy fed a blown-up state) holds the command
        target[:3] = np.clip(target[:3], TOOL_MIN, TOOL_MAX)     # inside the joint ranges: a wild target is a bounded move,
        target[2] = max(target[2], PAD[2] / 2 + 0.001)         # not hours of physics; pads stay above the table
        target[4:] = np.clip(target[4:], -1.5, 1.5)
        dist = float(np.linalg.norm(target[:3] - start[:3]))
        ang = float(np.abs(target[3:] - start[3:]).max())
        speed = max(0.01, float(dyn) * 1.0)
        n = max(1, int(math.ceil(max(dist / speed, ang / (speed * 10)) / CONTROL_DT)))
        for i in range(1, n + 1):
            self.step(CONTROL_DT, ramp_to=start + (target - start) * (i / n))     # command ramped every physics step
        for _ in range(int(settle / CONTROL_DT)):
            err = np.linalg.norm(self.tool_pos() - target[:3])
            v = np.linalg.norm(self.data.qvel[self.jv[:3]])
            if err < tol or v < 1e-3:
                break
            self.step(CONTROL_DT)

    def move_ee(self, pos: Sequence[float], quat=None, dyn: float = 0.2, tol: float = 0.0015) -> None:
        ypr = None if quat is None else _quat_wxyz_to_ypr(np.asarray(quat, float))
        self.move_tool(pos, ypr, dyn=dyn, tol=tol)

    def grip(self, width: float, force: Optional[float] = None, timeout: float = 1.0, speed: float = 0.1) -> float:
        """Command a width with a per-pad force limit (N).  Returns the width reached (blocked by the object or not)."""
        if force is not None:
            self.force_cmd = float(np.clip(force, 1.0, MAX_FORCE))
            self.model.actuator_forcerange[self.afl] = [-self.force_cmd, self.force_cmd]
            self.model.actuator_forcerange[self.afr] = [-self.force_cmd, self.force_cmd]
        w0, w1 = self.width_cmd, float(np.clip(width, 0.0, MAX_WIDTH))
        n = max(1, int(math.ceil(abs(w1 - w0) / speed / CONTROL_DT)))
        for i in range(1, n + 1):
            self.step(CONTROL_DT, width_to=w0 + (w1 - w0) * (i / n))
        last = self.width()
        for _ in range(int(timeout / CONTROL_DT)):
            self.step(CONTROL_DT)
            w = self.width()
            if abs(w - last) < 1e-4:
                break
            last = w
        return self.width()

    def lower_until_contact(self, z_min: float, dyn: float = 0.05, step_m: float = 0.002) -> bool:
        """Lower the tool in small steps until the cube touches the table (or z_min).  Sim stands in for the arm's
        contact detection (external force) here."""
        pose = self.cmd.copy()
        while pose[2] > z_min:
            pose[2] = max(z_min, pose[2] - step_m)
            self.move_tool(pose[:3], dyn=dyn, settle=0.1)
            if self.cube_on_table():
                return True
        return self.cube_on_table()

    def _set_cmd(self, c: np.ndarray) -> None:
        self.cmd = np.asarray(c, dtype=float).copy()
        self.data.ctrl[self.act] = self.cmd

    def _set_width(self, w: float) -> None:
        self.width_cmd = float(w)
        self.data.ctrl[self.afl] = -w / 2
        self.data.ctrl[self.afr] = w / 2

    def step(self, dt: float, ramp_to: Optional[np.ndarray] = None, width_to: Optional[float] = None) -> None:
        """Advance ``dt``.  ``ramp_to`` / ``width_to``: pose or width command reached at the end of ``dt`` by linear
        ramping at every physics step (jumps once per control step make a held object creep out of the pads)."""
        n = max(1, int(round(dt / PHYSICS_DT)))
        c0, w0 = self.cmd.copy(), self.width_cmd
        for k in range(1, n + 1):
            if ramp_to is not None:
                self._set_cmd(c0 + (np.asarray(ramp_to, float) - c0) * (k / n))
            if width_to is not None:
                self._set_width(w0 + (float(width_to) - w0) * (k / n))
            mujoco.mj_step(self.model, self.data)
        if int(self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number) > 0 and not self.blew_up:
            self.blew_up = True                                  # MuJoCo auto-reset the state; the episode is void
        f = self.pad_forces()
        self.max_pad_force = max(self.max_pad_force, f[0], f[1])
        if self.step_callback is not None:
            self.step_callback(self)

    # ----- episodes ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, start: Optional[Tuple[float, float, float]] = None,
              goal: Optional[Tuple[float, float, float]] = None, mass: Optional[float] = None,
              friction: Optional[float] = None) -> None:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.goal = tuple(goal) if goal is not None else GOAL_DEFAULT
        self.model.body_pos[self.goal_body] = [self.goal[0], self.goal[1], 0.0]
        self.model.body_quat[self.goal_body] = G.yaw_to_quat_wxyz(self.goal[2])
        self.cube_mass = float(mass) if mass is not None else float(rng.uniform(*CUBE_MASS_RANGE))
        self.cube_friction = float(friction) if friction is not None else float(rng.uniform(*CUBE_FRICTION_RANGE))
        self.model.body_mass[self.cube_body] = self.cube_mass
        self.model.body_inertia[self.cube_body] = np.full(3, self.cube_mass * CUBE ** 2 / 6)
        self.model.geom_friction[self.cube_geom, 0] = self.cube_friction
        if start is None:
            start = (START_DEFAULT[0] + rng.uniform(-START_RANGE, START_RANGE),
                     START_DEFAULT[1] + rng.uniform(-START_RANGE, START_RANGE),
                     float(rng.uniform(-math.pi, math.pi)))
        self.set_cube_pose(start)
        home = np.array([0.0, -0.30, TRAVEL_Z, 0.0, 0.0, 0.0])
        for i, q in zip(self.jq, home):
            self.data.qpos[i] = q
        self.data.qpos[self.jfl], self.data.qpos[self.jfr] = -MAX_WIDTH / 2, MAX_WIDTH / 2
        self._set_cmd(home)
        self._set_width(MAX_WIDTH)
        self.grip(MAX_WIDTH, force=20.0, timeout=0.0)
        self.max_pad_force = 0.0
        self.blew_up = False
        mujoco.mj_forward(self.model, self.data)
        self.step(0.1)

    def set_cube_pose(self, pose: Tuple[float, float, float], z: Optional[float] = None) -> None:
        self.data.qpos[self.qa:self.qa + 3] = [pose[0], pose[1], CUBE / 2 + 0.0005 if z is None else z]
        self.data.qpos[self.qa + 3:self.qa + 7] = G.yaw_to_quat_wxyz(pose[2])
        self.data.qvel[self.da:self.da + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def yaw_error(self) -> float:
        """Yaw error to the goal modulo the cube's 90-degree symmetry, radians in [0, pi/4]."""
        d = G.wrap(self.cube_pose()[2] - self.goal[2])
        d = (d + math.pi / 4) % (math.pi / 2) - math.pi / 4
        return abs(d)

    def success(self, pos_tol: float = 0.02, yaw_tol_deg: float = 10.0) -> Tuple[bool, str]:
        if self.blew_up:
            return False, "sim_blowup"
        if self.max_pad_force > CRUSH_FORCE:
            return False, f"crush_{self.max_pad_force:.0f}N"
        if self.cube_tilt_deg() > 10.0:
            return False, "cube_tipped"
        if not self.cube_on_table():
            return False, "cube_not_on_table"
        d = float(np.linalg.norm(self.cube_pos()[:2] - np.array(self.goal[:2])))
        dy = self.yaw_error()
        if d <= pos_tol and math.degrees(dy) <= yaw_tol_deg:
            return True, ""
        return False, f"pose_error_{d:.3f}m_{math.degrees(dy):.0f}deg"

    def metrics(self) -> Dict[str, float]:
        d = float(np.linalg.norm(self.cube_pos()[:2] - np.array(self.goal[:2])))
        return {"pos_err_m": d, "yaw_err_deg": math.degrees(self.yaw_error()), "max_pad_force_N": self.max_pad_force,
                "cube_mass_kg": self.cube_mass, "cube_friction": self.cube_friction}

    # ----- rendering -----------------------------------------------------------------
    def render(self, camera: str = "top", width: int = 640, height: int = 480) -> np.ndarray:
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=height, width=width)
        r = self._renderers[key]
        r.update_scene(self.data, camera=camera)
        return r.render().copy()


def _rpy_to_quat_wxyz(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return np.array([cy * cp * cr + sy * sp * sr, cy * cp * sr - sy * sp * cr,
                     cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr])


def _quat_wxyz_to_ypr(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    return np.array([yaw, pitch, roll])


def run_teacher_trials(n: int = 5, seed0: int = 0, video: Optional[str] = None, camera: str = "top",
                       verbose: bool = True) -> Dict[str, Any]:
    from grasp.teacher import GraspTeacher
    sim = GraspSim()
    rec = None
    if video:
        rec = VideoRecorder(video, camera=camera, overlay=lambda s: (
            f"teacher  t={s.sim_time:5.1f}s  w={s.width()*1000:4.1f} mm  pads {s.pad_forces()[0]:4.1f}/{s.pad_forces()[1]:4.1f} N"
            f"  m={s.cube_mass*1000:3.0f} g mu={s.cube_friction:.2f}"))
        sim.step_callback = rec
    results = []
    for i in range(n):
        sim.reset(seed=seed0 + i)
        teacher = GraspTeacher(sim)
        log = teacher.run()
        ok, reason = sim.success()
        m = sim.metrics()
        results.append({"seed": seed0 + i, "success": ok, "reason": reason, "stages": log.stages, "attempts": log.attempts,
                        "sim_time": round(sim.sim_time, 1), **{k: round(v, 4) for k, v in m.items()}})
        if verbose:
            print(f"  seed {seed0 + i} {'OK  ' if ok else 'FAIL'} {reason:24s} stages={','.join(log.stages):60s} "
                  f"attempts={log.attempts} t={sim.sim_time:5.1f}s m={m['cube_mass_kg']*1000:3.0f}g mu={m['cube_friction']:.2f} "
                  f"peak {m['max_pad_force_N']:4.1f}N")
        if rec is not None:
            for _ in range(15):
                rec(sim)
    out = {"n": n, "successes": sum(r["success"] for r in results), "trials": results}
    if rec is not None:
        out["video"] = rec.close()
    if verbose:
        print(f"{out['successes']}/{n} succeeded")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--camera", default="top", choices=["top", "side"])
    a = ap.parse_args(argv)
    run_teacher_trials(a.trials, a.seed, a.video, a.camera)
    return 0


if __name__ == "__main__":
    sys.exit(main())
