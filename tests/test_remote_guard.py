"""FrankaArm.connect() refuses from a remote-network (REMOTE_NET, default 10.168.0.0/16) SSH session unless FRANKA_AT_STATION=1.

The refusal must happen before franky is imported and before any network call: a sentinel `franky` module
that raises on any attribute access stands in for the real one, so a connect() that gets past the guard
is visible, and a stub franky records the calls when the guard lets it through."""
from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot as R  # noqa: E402

REMOTE = "10.168.3.17 51234 10.168.0.2 22"
LAN = "10.2.1.196 60741 10.2.1.50 22"


class _Tripwire(types.ModuleType):
    """A `franky` that fails loudly if anything touches it."""

    def __getattr__(self, name):
        raise AssertionError(f"franky.{name} was touched although connect() should have refused first")


class _StubFranky(types.ModuleType):
    """A `franky` that records construction and never opens a socket."""

    def __init__(self):
        super().__init__("franky")
        self.calls = []
        stub = self

        class Robot:
            def __init__(self, ip, **kw):
                stub.calls.append(("Robot", ip, kw))

            def set_collision_behavior(self, *a):
                stub.calls.append(("set_collision_behavior", a))

        self.Robot = Robot


@pytest.fixture
def no_franky(monkeypatch):
    monkeypatch.setitem(sys.modules, "franky", _Tripwire("franky"))


@pytest.fixture
def stub_franky(monkeypatch):
    stub = _StubFranky()
    monkeypatch.setitem(sys.modules, "franky", stub)
    return stub


def test_remote_session_without_flag_refuses_before_any_network(monkeypatch, no_franky):
    monkeypatch.setenv("SSH_CONNECTION", REMOTE)
    monkeypatch.delenv(R.AT_STATION_ENV, raising=False)
    arm = R.FrankaArm()
    with pytest.raises(R.RemoteSessionError) as ei:
        arm.connect()
    msg = str(ei.value)
    assert "10.168.3.17" in msg and "FRANKA_AT_STATION=1" in msg and "Nothing was sent" in msg
    assert not arm.connected and arm._ip is None


def test_remote_session_with_flag_connects(monkeypatch, stub_franky):
    monkeypatch.setenv("SSH_CONNECTION", REMOTE)
    monkeypatch.setenv(R.AT_STATION_ENV, "1")
    arm = R.FrankaArm().connect(with_gripper=False)
    assert arm.connected and arm._ip == R.ROBOT_IP
    assert stub_franky.calls[0][:2] == ("Robot", R.ROBOT_IP)


@pytest.mark.parametrize("value", ["0", "", "yes", "true", " 1 x"])
def test_flag_must_be_exactly_one(monkeypatch, no_franky, value):
    monkeypatch.setenv("SSH_CONNECTION", REMOTE)
    monkeypatch.setenv(R.AT_STATION_ENV, value)
    with pytest.raises(R.RemoteSessionError):
        R.FrankaArm().connect()


def test_lan_session_connects_without_flag(monkeypatch, stub_franky):
    monkeypatch.setenv("SSH_CONNECTION", LAN)
    monkeypatch.delenv(R.AT_STATION_ENV, raising=False)
    arm = R.FrankaArm().connect(with_gripper=False)
    assert arm.connected and stub_franky.calls[0][0] == "Robot"


def test_local_console_connects_without_flag(monkeypatch, stub_franky):
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.delenv(R.AT_STATION_ENV, raising=False)
    assert R.FrankaArm().connect(with_gripper=False).connected


def test_check_at_station_is_pure_and_parses_the_source_field():
    assert R.ssh_source_address({"SSH_CONNECTION": REMOTE}) == R.ipaddress.ip_address("10.168.3.17")
    assert R.ssh_source_address({}) is None
    assert R.ssh_source_address({"SSH_CONNECTION": "garbage"}) is None
    assert R.ssh_source_address({"SSH_CONNECTION": ""}) is None
    # the remote network is matched on the SOURCE, not the destination
    assert R.check_at_station({"SSH_CONNECTION": "10.2.1.196 1 10.168.0.2 22"}) is None
    with pytest.raises(R.RemoteSessionError):
        R.check_at_station({"SSH_CONNECTION": "10.168.255.254 1 10.2.1.50 22"})
    assert R.check_at_station({"SSH_CONNECTION": "10.168.255.254 1 10.2.1.50 22", R.AT_STATION_ENV: "1"}) is None
    assert R.check_at_station({"SSH_CONNECTION": "10.169.0.1 1 10.2.1.50 22"}) is None   # just outside /16


def test_fake_and_sim_robots_are_not_gated(monkeypatch):
    monkeypatch.setenv("SSH_CONNECTION", REMOTE)
    monkeypatch.delenv(R.AT_STATION_ENV, raising=False)
    assert R.FakeRobot(verbose=False).connect().connected
