"""PipelinedPolicy: one inference in flight, chunks served from the wall-clock row; JPEG transport round trip."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.spaces import Box
from inspect_robots.types import Action, ActionChunk, Observation

from franka_bench.pipelined import PipelinedPolicy, decode_jpeg, encode_jpeg

HZ = 15.0
H = 15


class RampPolicy:
    """A fake VLA: each chunk is a ramp q0 + k * step over H rows, starting from the observed state; ``latency`` of
    wall time per inference; counts calls and remembers the observation it was asked about."""

    def __init__(self, latency: float, step: float = 0.01, fail_after: int | None = None):
        self.latency, self.step, self.fail_after = latency, step, fail_after
        self.calls = 0
        self.observed: list[float] = []
        self.info = PolicyInfo(name="ramp", action_space=Box(shape=(8,), low=np.full(8, -10.0), high=np.full(8, 10.0)), control_hz=HZ)
        self.config = PolicyConfig(action_horizon=H, replan_interval=8)
        self.resets = 0

    def reset(self, scene):
        self.resets += 1

    def act(self, observation: Observation) -> ActionChunk:
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("server went away")
        time.sleep(self.latency)
        q = np.asarray(observation.state["joint_pos"], float)
        self.observed.append(float(q[0]))
        rows = [Action(data=q + self.step * (k + 1) * np.r_[1, np.zeros(7)]) for k in range(H)]
        return ActionChunk(actions=rows, control_hz=HZ, inference_latency_s=self.latency)


def obs(q0: float) -> Observation:
    return Observation(images={}, state={"joint_pos": np.r_[q0, np.zeros(7)]}, instruction="pick")


def test_first_chunk_blocks_then_the_arm_never_waits_and_rows_follow_the_clock():
    inner = RampPolicy(latency=0.3)
    pol = PipelinedPolicy(inner, replan_interval=2)
    assert pol.config.replan_interval == 2 and pol.config.action_horizon == H and pol.info.name == "ramp+pipelined"
    pol.reset(None)
    t0 = time.monotonic()
    c = pol.act(obs(0.0))
    assert time.monotonic() - t0 >= 0.3, "the first chunk has to be waited for"
    assert len(c) == H and c.meta["offset"] == 0 and c.inference_latency_s == pytest.approx(0.3, abs=0.05)
    assert inner.calls == 2 and pol.inferences == 1, "the second inference is already in flight"
    # while the second inference is in flight, calls return instantly from the first chunk at the elapsed row
    time.sleep(2.5 / HZ)
    t1 = time.monotonic()
    c2 = pol.act(obs(0.05))
    assert time.monotonic() - t1 < 0.05, "no waiting while a chunk is still playable"
    assert c2.inference_latency_s is None and c2.meta["offset"] in (2, 3) and len(c2) == H - c2.meta["offset"]
    assert c2.actions[0].data[0] == pytest.approx(0.01 * (c2.meta["offset"] + 1))
    # once the background chunk has landed it is swapped in at the row matching the time since ITS observation
    # (taken at the first act() call, about 0.52 s ago here: latency 0.3 s plus the two sleeps)
    time.sleep(0.35)
    c3 = pol.act(obs(0.10))
    assert c3.inference_latency_s is not None and pol.inferences == 2
    assert 7 <= c3.meta["offset"] <= 9 and c3.actions[0].data[0] == pytest.approx(0.0 + 0.01 * (c3.meta["offset"] + 1))
    assert inner.observed[1] == 0.0, "the second inference was started from the observation of the first act() call"
    pol.close()


def test_starvation_holds_the_last_row_and_counts_it():
    inner = RampPolicy(latency=1.4)                 # slower than a whole chunk (1 s)
    pol = PipelinedPolicy(inner, replan_interval=2)
    pol.reset(None)
    pol.act(obs(0.0))                               # chunk 1 planned at t0, inference 2 in flight
    time.sleep(1.1)                                 # past the end of chunk 1, chunk 2 not yet there
    t1 = time.monotonic()
    c = pol.act(obs(0.0))
    waited = time.monotonic() - t1
    assert waited >= 0.2, "out of rows: the only option is to wait for the chunk in flight"
    assert pol.inferences == 2 and c.meta["offset"] >= 13 and c.meta["starved"] in (True, False)
    # a chunk that arrives already fully in the past is served at its last row and counted as starved
    time.sleep(1.1)
    c = pol.act(obs(0.0))
    assert c.meta["offset"] == H - 1 and len(c) == 1 and c.meta["starved"] is True and pol.starved >= 1
    pol.close()


def test_background_failure_surfaces_on_the_next_act_and_reset_clears_it():
    inner = RampPolicy(latency=0.05, fail_after=1)
    pol = PipelinedPolicy(inner, replan_interval=1)
    pol.reset(None)
    pol.act(obs(0.0))                               # ok; the second inference fails in the background
    time.sleep(0.15)
    with pytest.raises(RuntimeError, match="server went away"):
        pol.act(obs(0.0))
    inner.fail_after = None
    pol.reset(None)
    assert inner.resets == 2 and pol.inferences == 0
    c = pol.act(obs(1.0))
    assert c.actions[0].data[0] == pytest.approx(1.01)
    pol.close()


def test_jpeg_round_trip_is_small_and_close():
    rgb = np.zeros((224, 224, 3), np.uint8)
    rgb[:, :, 0] = np.linspace(0, 255, 224, dtype=np.uint8)[None, :]
    rgb[100:140, 60:160] = (20, 200, 90)
    data = encode_jpeg(rgb)
    assert len(data) < 30_000, f"{len(data)} bytes; raw is {rgb.nbytes}"
    back = decode_jpeg(data)
    assert back.shape == rgb.shape and back.dtype == np.uint8 and np.abs(back.astype(int) - rgb).mean() < 3
    # the server-side decoder passes everything else through
    import importlib.util
    spec = importlib.util.spec_from_file_location("serve_jpeg", Path(__file__).resolve().parents[2] / "training" / "openpi" / "serve_jpeg.py")
    sj = importlib.util.module_from_spec(spec); spec.loader.exec_module(sj)
    out = sj.decode_observation({"observation/wrist_image_left": data, "observation/joint_position": np.zeros(7), "prompt": "pick"})
    assert out["observation/wrist_image_left"].shape == (224, 224, 3) and out["prompt"] == "pick" and out["observation/joint_position"].shape == (7,)


def test_registry_sees_the_new_policies_and_the_factory_wraps_by_name():
    from inspect_robots.registry import registered, resolve
    names = registered("policy")
    assert {"pipelined", "openpi_jpeg"} <= set(names), sorted(names)
    pol = resolve("policy", "pipelined", inner="openpi", host="127.0.0.1", port=8000, replan_interval=3)
    assert isinstance(pol, PipelinedPolicy) and pol.config.replan_interval == 3 and pol.info.name == "openpi+pipelined"
    assert pol.config.action_horizon == 15
