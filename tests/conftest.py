"""Shared pytest setup: skip MuJoCo rendering tests cleanly when no OpenGL context is available.

Rendering (mujoco.Renderer) needs a GL context: GLFW with a display on macOS/desktop Linux, or
MUJOCO_GL=egl / MUJOCO_GL=osmesa on a headless Linux box. Without one the renderer raises at
construction; we probe once per session and skip the modules that render.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RENDERING_MODULES = {"test_sim_cameras.py", "test_implementor.py", "test_trace_jitter.py", "test_scan_pipeline.py",
                     "test_calibrate_mujoco.py"}
_gl_state = {"ok": None, "error": ""}

# Headless Linux (no X/Wayland display): MuJoCo's default GLFW backend cannot work, but EGL on the GPU can
# (nt-box: NVIDIA EGL renders fine). Pick it before mujoco is imported anywhere unless the user chose a backend.
if (sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ
        and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")):
    os.environ["MUJOCO_GL"] = "egl"


def gl_available() -> bool:
    if _gl_state["ok"] is None:
        if os.environ.get("FRANKA_TESTS_NO_GL"):          # force the no-GL path (to test the skip itself)
            _gl_state["ok"], _gl_state["error"] = False, "FRANKA_TESTS_NO_GL set"
            return False
        try:
            import mujoco
            m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size="0.1"/></worldbody></mujoco>')
            r = mujoco.Renderer(m, height=16, width=16)
            r.update_scene(mujoco.MjData(m))
            r.render()
            try:
                r.close()
            except Exception:  # noqa: BLE001 - context teardown errors (seen with NVIDIA EGL) do not mean "no GL"
                pass
            _gl_state["ok"] = True
        except Exception as exc:  # noqa: BLE001 - any GL/GLFW/EGL failure means: no rendering here
            _gl_state["ok"], _gl_state["error"] = False, f"{type(exc).__name__}: {str(exc)[:160]}"
    return bool(_gl_state["ok"])


def pytest_ignore_collect(collection_path, config):
    """Without a GL context the rendering modules are not even imported (a bad MUJOCO_GL can make
    `import mujoco` fail at collection time); the header line below says why."""
    if os.path.basename(str(collection_path)) in RENDERING_MODULES and not gl_available():
        return True
    return None


def pytest_report_header(config):
    if gl_available():
        return "mujoco rendering: available"
    return (f"mujoco rendering: UNAVAILABLE ({_gl_state['error']}) -> skipping {sorted(RENDERING_MODULES)}; "
            "set MUJOCO_GL=egl (or osmesa) on headless Linux")
