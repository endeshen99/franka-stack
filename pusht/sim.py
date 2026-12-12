"""Standalone Push-T twin: table, the T block (3D model), the goal outline, and a point pusher.

No arm.  The pusher mimics the closed gripper tip: a cylinder of radius PUSHER_RADIUS on three slide joints
(x, y, z) with stiff position actuators, so it executes motion and the contact force on it is readable
(``contact_force()``: cfrc_ext of the pusher body, plus a MuJoCo force sensor on its tip site).  The same
``get_ee_pose`` / ``move_ee`` interface the arm skills use drives it, so the teacher and the student run here
unchanged and later on the arm.

    .venv/bin/python -m pusht.sim --video logs/pusht/teacher.mp4 --trials 5
"""
from __future__ import annotations

import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pusht import geometry as G  # noqa: E402

PHYSICS_DT = 0.002
CONTROL_DT = 1.0 / 60.0
TABLE_HALF = (0.35, 0.35)           # the standalone table: 70 x 70 cm around the origin
PUSHER_H = 0.030                    # cylinder height
PUSHER_Z = 0.002 + PUSHER_H / 2     # resting height: bottom 2 mm above the table
TRAVEL_Z = PUSHER_Z + 0.06
MESH_PATH = os.path.join(REPO_ROOT, "sim", "assets", "tblock", "visual.obj")
GOAL_DEFAULT = (0.0, 0.10, 0.0)
START_DEFAULT = (0.0, -0.10, 0.0)
START_RANGE = 0.06


def scene_xml(use_mesh: bool = True) -> str:
    b, s, h = G.BAR, G.STEM, G.T_HEIGHT
    fr = f"{G.T_FRICTION} 0.005 0.0001"
    mesh_asset = f'<mesh name="t_visual" file="{MESH_PATH}"/>' if use_mesh and os.path.exists(MESH_PATH) else ""
    visual_geom = ('<geom name="t_visual" type="mesh" mesh="t_visual" material="t_mat" contype="0" conaffinity="0" group="1"/>'
                   if mesh_asset else "")
    coll_group = 3 if mesh_asset else 1
    return f"""
<mujoco model="pusht">
  <option timestep="{PHYSICS_DT}" integrator="implicitfast" impratio="10" noslip_iterations="5"/>
  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.35 0.45 0.6" rgb2="0.1 0.1 0.15" width="256" height="1536"/>
    <texture type="2d" name="wood" builtin="checker" rgb1="0.80 0.68 0.50" rgb2="0.76 0.64 0.46" width="256" height="256" mark="none"/>
    <material name="table_mat" texture="wood" texrepeat="6 6" texuniform="true"/>
    <material name="t_mat" rgba="0.15 0.35 0.85 1" specular="0.3" shininess="0.3"/>
    <material name="goal_mat" rgba="0.1 0.8 0.2 1"/>
    <material name="pusher_mat" rgba="0.9 0.5 0.1 1"/>
    {mesh_asset}
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <light pos="0.6 -0.6 1.0" dir="-0.5 0.5 -0.8" diffuse="0.4 0.4 0.4"/>
    <geom name="table" type="box" size="{TABLE_HALF[0]} {TABLE_HALF[1]} 0.02" pos="0 0 -0.02" material="table_mat" friction="0.8 0.005 0.0001"/>
    <camera name="top" pos="0 0 0.9" xyaxes="1 0 0 0 1 0" fovy="50"/>
    <camera name="side" pos="0.55 -0.55 0.45" xyaxes="0.7071 0.7071 0 -0.42 0.42 0.80" fovy="45"/>

    <body name="tblock" pos="{START_DEFAULT[0]} {START_DEFAULT[1]} 0.0005">
      <freejoint name="tblock_free"/>
      <inertial pos="0 0 {h/2}" mass="{G.T_MASS}" diaginertia="1.2e-4 7e-5 1.8e-4"/>
      {visual_geom}
      <geom name="t_bar" type="box" size="{b.w/2} {b.h/2} {h/2}" pos="{b.cx} {b.cy} {h/2}" material="t_mat" group="{coll_group}" friction="{fr}" condim="4" priority="1"/>
      <geom name="t_stem" type="box" size="{s.w/2} {s.h/2} {h/2}" pos="{s.cx} {s.cy} {h/2}" material="t_mat" group="{coll_group}" friction="{fr}" condim="4" priority="1"/>
    </body>

    <body name="goal" pos="{GOAL_DEFAULT[0]} {GOAL_DEFAULT[1]} 0">
      <geom type="box" size="{b.w/2} {b.h/2} 0.0005" pos="{b.cx} {b.cy} 0.0005" material="goal_mat" contype="0" conaffinity="0"/>
      <geom type="box" size="{s.w/2} {s.h/2} 0.0005" pos="{s.cx} {s.cy} 0.0005" material="goal_mat" contype="0" conaffinity="0"/>
    </body>

    <body name="pusher_x" pos="0 0 0">
      <joint name="px" type="slide" axis="1 0 0" range="-0.4 0.4" damping="20"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
      <body name="pusher_y">
        <joint name="py" type="slide" axis="0 1 0" range="-0.4 0.4" damping="20"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
        <body name="pusher" pos="0 0 {PUSHER_Z}">
          <joint name="pz" type="slide" axis="0 0 1" range="-0.01 0.15" damping="20"/>
          <inertial pos="0 0 0" mass="0.3" diaginertia="5e-5 5e-5 2e-5"/>
          <geom name="pusher_geom" type="cylinder" size="{G.PUSHER_RADIUS} {PUSHER_H/2}" material="pusher_mat" friction="0.6 0.005 0.0001" condim="4"/>
          <site name="tip" pos="0 0 0" size="0.004"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="px" kp="3000" kv="150" ctrlrange="-0.4 0.4"/>
    <position name="ay" joint="py" kp="3000" kv="150" ctrlrange="-0.4 0.4"/>
    <position name="az" joint="pz" kp="3000" kv="150" ctrlrange="-0.01 0.15"/>
  </actuator>
  <sensor>
    <force name="tip_force" site="tip"/>
  </sensor>
</mujoco>
"""


class PushTSim:
    """The twin. ``move_ee`` / ``get_ee_pose`` mirror the skill API so the teacher is backend-agnostic."""

    def __init__(self, use_mesh: bool = True, step_callback: Optional[Callable[["PushTSim"], None]] = None) -> None:
        self.model = mujoco.MjModel.from_xml_string(scene_xml(use_mesh))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.tb = m.body("tblock").id
        self.tj = m.joint("tblock_free").id
        self.qa, self.da = m.jnt_qposadr[self.tj], m.jnt_dofadr[self.tj]
        self.goal_body = m.body("goal").id
        self.pusher_body = m.body("pusher").id
        self.jx, self.jy, self.jz = (m.jnt_qposadr[m.joint(n).id] for n in ("px", "py", "pz"))
        self.ax, self.ay, self.az = (m.actuator(n).id for n in ("ax", "ay", "az"))
        self.sensor_adr = m.sensor_adr[m.sensor("tip_force").id]
        self.goal: Tuple[float, float, float] = GOAL_DEFAULT
        self.step_callback = step_callback
        self._renderers: Dict[Tuple[int, int], mujoco.Renderer] = {}
        self.cmd = np.array([0.0, -0.25, 0.0])        # commanded pusher (x, y, z - PUSHER_Z)
        self.reset()

    # ----- state ---------------------------------------------------------------------
    @property
    def sim_time(self) -> float:
        return float(self.data.time)

    def block_pose(self) -> Tuple[float, float, float]:
        p, R = self.data.xpos[self.tb], self.data.xmat[self.tb].reshape(3, 3)
        return float(p[0]), float(p[1]), float(math.atan2(R[1, 0], R[0, 0]))

    def block_tilt_deg(self) -> float:
        R = self.data.xmat[self.tb].reshape(3, 3)
        return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))

    def pusher_pos(self) -> np.ndarray:
        return self.data.xpos[self.pusher_body].copy()

    def contact_force(self) -> np.ndarray:
        """External force on the pusher [N], world frame (cfrc_ext; the tip site sensor is in ``tip_force``)."""
        mujoco.mj_rnePostConstraint(self.model, self.data)
        return self.data.cfrc_ext[self.pusher_body][3:6].copy()

    def tip_force(self) -> np.ndarray:
        return self.data.sensordata[self.sensor_adr:self.sensor_adr + 3].copy()

    # ----- skill-API shaped motion interface ----------------------------------------------
    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.pusher_pos(), np.array([1.0, 0.0, 0.0, 0.0])

    def move_ee(self, pos: Sequence[float], quat=None, dyn: float = 0.2, tol: float = 0.0015) -> None:
        """Straight-line move of the pusher at speed dyn x 1.0 m/s (dyn 0.05 -> 5 cm/s, the pushing speed)."""
        target = np.asarray(pos, dtype=float).reshape(3)
        start = self.cmd.copy() + np.array([0.0, 0.0, PUSHER_Z])
        dist = float(np.linalg.norm(target - start))
        speed = max(0.01, float(dyn) * 1.0)
        n = max(1, int(math.ceil(dist / speed / CONTROL_DT)))
        for i in range(1, n + 1):
            p = start + (target - start) * (i / n)
            self._set_cmd(p)
            self.step(CONTROL_DT)
        # settle: wait until the pusher is at its command or blocked (contact), bounded
        for _ in range(int(0.5 / CONTROL_DT)):
            err = np.linalg.norm(self.pusher_pos() - target)
            v = np.linalg.norm(self.data.qvel[[self.model.jnt_dofadr[self.model.joint(n).id] for n in ("px", "py", "pz")]])
            if err < tol or v < 1e-3:
                break
            self.step(CONTROL_DT)

    def _set_cmd(self, p: np.ndarray) -> None:
        self.cmd = np.array([p[0], p[1], p[2] - PUSHER_Z])
        self.data.ctrl[[self.ax, self.ay, self.az]] = self.cmd

    def step(self, dt: float) -> None:
        n = max(1, int(round(dt / PHYSICS_DT)))
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
        if self.step_callback is not None:
            self.step_callback(self)

    # ----- episodes ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, start: Optional[Tuple[float, float, float]] = None,
              goal: Optional[Tuple[float, float, float]] = None) -> None:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.goal = tuple(goal) if goal is not None else GOAL_DEFAULT
        self.model.body_pos[self.goal_body] = [self.goal[0], self.goal[1], 0.0]
        self.model.body_quat[self.goal_body] = G.yaw_to_quat_wxyz(self.goal[2])
        if start is None:
            start = (START_DEFAULT[0] + rng.uniform(-START_RANGE, START_RANGE),
                     START_DEFAULT[1] + rng.uniform(-START_RANGE, START_RANGE),
                     float(rng.uniform(-math.pi, math.pi)))
        self.set_block_pose(start)
        # pusher parked away from the block, at travel height
        p0 = np.array([0.0, -0.30, TRAVEL_Z])
        self.data.qpos[self.jx], self.data.qpos[self.jy], self.data.qpos[self.jz] = p0[0], p0[1], p0[2] - PUSHER_Z
        self._set_cmd(p0)
        mujoco.mj_forward(self.model, self.data)
        self.step(0.1)

    def set_block_pose(self, pose: Tuple[float, float, float]) -> None:
        self.data.qpos[self.qa:self.qa + 3] = [pose[0], pose[1], 0.0005]
        self.data.qpos[self.qa + 3:self.qa + 7] = G.yaw_to_quat_wxyz(pose[2])
        self.data.qvel[self.da:self.da + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def success(self, pos_tol: float = 0.02, yaw_tol_deg: float = 10.0) -> Tuple[bool, str]:
        if self.block_tilt_deg() > 10.0:
            return False, "t_tipped"
        d, dy = G.pose_error(self.block_pose(), self.goal)
        if d <= pos_tol and math.degrees(dy) <= yaw_tol_deg:
            return True, ""
        return False, f"pose_error_{d:.3f}m_{math.degrees(dy):.0f}deg"

    def metrics(self) -> Dict[str, float]:
        d, dy = G.pose_error(self.block_pose(), self.goal)
        return {"pos_err_m": d, "yaw_err_deg": math.degrees(dy), "iou": G.footprint_iou(self.block_pose(), self.goal)}

    # ----- rendering -----------------------------------------------------------------
    def render(self, camera: str = "top", width: int = 640, height: int = 480) -> np.ndarray:
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=height, width=width)
        r = self._renderers[key]
        r.update_scene(self.data, camera=camera)
        return r.render().copy()


class VideoRecorder:
    """Grabs a frame every ``every`` control ticks; writes MP4 (OpenCV) and falls back to GIF (Pillow)."""

    def __init__(self, path: str, camera: str = "top", fps: int = 30, every: int = 2, size=(640, 480),
                 overlay: Optional[Callable[["PushTSim"], str]] = None,
                 side_panel: Optional[Callable[["PushTSim"], np.ndarray]] = None) -> None:
        self.path, self.camera, self.fps, self.every, self.size, self.overlay = path, camera, fps, every, size, overlay
        self.side_panel = side_panel                    # optional (H, W, 3) image composited to the right of the frame
        self.frames: List[np.ndarray] = []
        self._n = 0

    def __call__(self, sim: PushTSim) -> None:
        self._n += 1
        if self._n % self.every:
            return
        f = sim.render(self.camera, *self.size)
        if self.overlay is not None:
            f = _draw_text(f, self.overlay(sim))
        if self.side_panel is not None:
            panel = self.side_panel(sim)
            if panel.shape[0] != f.shape[0]:
                import cv2
                panel = cv2.resize(panel, (int(panel.shape[1] * f.shape[0] / panel.shape[0]), f.shape[0]))
            f = np.concatenate([f, panel], axis=1)
        self.frames.append(f)

    def close(self) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
        if not self.frames:
            return self.path
        try:
            import cv2
            h, w = self.frames[0].shape[:2]
            vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            if not vw.isOpened():
                raise RuntimeError("VideoWriter not opened")
            for f in self.frames:
                vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            vw.release()
            return self.path
        except Exception:
            from PIL import Image
            gif = os.path.splitext(self.path)[0] + ".gif"
            ims = [Image.fromarray(f) for f in self.frames]
            ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(1000 / self.fps), loop=0)
            return gif


def _draw_text(frame: np.ndarray, text: str) -> np.ndarray:
    try:
        import cv2
        out = frame.copy()
        y = 22
        for line in text.split("\n"):
            cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            y += 22
        return out
    except Exception:
        return frame


def run_teacher_trials(n: int = 5, seed0: int = 0, video: Optional[str] = None, camera: str = "top",
                       verbose: bool = True, cfg=None) -> Dict[str, Any]:
    from pusht.teacher import Teacher, TeacherConfig

    sim = PushTSim()
    rec = None
    results = []
    state = {"trial": 0}
    if video:
        rec = VideoRecorder(video, camera=camera, overlay=lambda s: (
            f"trial {state['trial']}  t={s.sim_time:5.1f}s  pos err {s.metrics()['pos_err_m']*100:4.1f} cm  "
            f"yaw err {s.metrics()['yaw_err_deg']:4.0f} deg  |F| {np.linalg.norm(s.contact_force()):4.1f} N"))
        sim.step_callback = rec
    tcfg = cfg or TeacherConfig(pusher_z=PUSHER_Z, reach_xy=((-0.32, 0.32), (-0.32, 0.32)))
    for i in range(n):
        state["trial"] = seed0 + i
        sim.reset(seed=seed0 + i)
        t0 = sim.sim_time
        teacher = Teacher(sim, sim.block_pose, sim.goal, cfg=tcfg)
        log = teacher.run(time_left=lambda: 60.0 - (sim.sim_time - t0))
        sim.step(0.5)
        ok, reason = sim.success()
        m = sim.metrics()
        results.append({"seed": seed0 + i, "success": ok, "reason": reason, "pushes": len(log.pushes),
                        "sim_time": round(sim.sim_time - t0, 1), **{k: round(v, 4) for k, v in m.items()}})
        if verbose:
            print(f"  seed {seed0 + i:2d} {'OK  ' if ok else 'FAIL'} {reason:26s} pushes={len(log.pushes):2d} "
                  f"t={sim.sim_time - t0:5.1f}s  pos {m['pos_err_m']*100:4.1f} cm  yaw {m['yaw_err_deg']:4.1f} deg  iou {m['iou']:.2f}")
        if rec is not None:
            for _ in range(15):      # hold the final frame
                rec(sim)
    out = {"n": n, "successes": sum(r["success"] for r in results), "trials": results}
    if rec is not None:
        out["video"] = rec.close()
    return out


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None, help="write an MP4 (or GIF fallback) of the trials")
    ap.add_argument("--camera", default="top", choices=["top", "side"])
    a = ap.parse_args()
    t0 = time.time()
    res = run_teacher_trials(a.trials, a.seed, a.video, a.camera)
    print(f"{res['successes']}/{res['n']} succeeded in {time.time() - t0:.0f} s wall" + (f"; video -> {res.get('video')}" if a.video else ""))


def draw_point_cloud(points: np.ndarray, goal, ee=None, size=(480, 480), azim_deg: float = 35.0, elev_deg: float = 40.0,
                     half_extent: float = 0.30, title: str = "policy input: tracked point cloud") -> np.ndarray:
    """Oblique orthographic drawing of a block point cloud (world frame, metres): what the student policy sees.

    Points are coloured by height, the goal outline is drawn in green on the table plane, the pusher (``ee``) as a
    yellow disc. Pure numpy + OpenCV; no GL needed."""
    import cv2
    from pusht import geometry as G

    W, Hh = size
    img = np.full((Hh, W, 3), 28, np.uint8)
    az, el = math.radians(azim_deg), math.radians(elev_deg)
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)

    def proj(p):                                           # (N, 3) world -> (N, 2) pixels
        p = np.asarray(p, float).reshape(-1, 3)
        x = p[:, 0] * ca + p[:, 1] * sa
        yv = -p[:, 0] * sa + p[:, 1] * ca
        u = x
        v = yv * se + p[:, 2] * ce
        scale = (W * 0.5) / (half_extent * 1.6)
        return np.column_stack([W / 2 + u * scale, Hh * 0.62 - v * scale]).astype(int)

    # table grid
    for g in np.linspace(-half_extent, half_extent, 7):
        a, b = proj([[g, -half_extent, 0], [g, half_extent, 0]])
        cv2.line(img, tuple(a), tuple(b), (55, 55, 55), 1, cv2.LINE_AA)
        a, b = proj([[-half_extent, g, 0], [half_extent, g, 0]])
        cv2.line(img, tuple(a), tuple(b), (55, 55, 55), 1, cv2.LINE_AA)
    # goal outline on the table
    op, _ = G.outline(0.004)
    ow = G.transform_xy(G.pose_matrix(*goal), op)
    for q in proj(np.column_stack([ow, np.zeros(len(ow))])):
        cv2.circle(img, tuple(q), 1, (80, 220, 120), -1, cv2.LINE_AA)
    # the cloud, far points first, coloured by z
    pts = np.asarray(points, float)
    depth = -pts[:, 0] * sa + pts[:, 1] * ca
    order = np.argsort(-depth)
    zmax = max(1e-6, float(pts[:, 2].max()))
    px = proj(pts[order])
    for q, z in zip(px, pts[order, 2]):
        t = float(np.clip(z / zmax, 0, 1))
        col = (int(60 + 180 * t), int(140 + 100 * t), 255)
        cv2.circle(img, tuple(q), 3, col, -1, cv2.LINE_AA)
    if ee is not None:
        e = proj(np.asarray(ee, float))[0]
        cv2.circle(img, tuple(e), 7, (250, 220, 60), -1, cv2.LINE_AA)
        foot = proj([[ee[0], ee[1], 0.0]])[0]
        cv2.line(img, tuple(foot), tuple(e), (250, 220, 60), 1, cv2.LINE_AA)
    cv2.putText(img, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(img, f"{len(pts)} points  colour = height", (10, Hh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
    return img
