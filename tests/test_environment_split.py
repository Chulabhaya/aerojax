"""Environment-class split and shared-base invariants."""

from __future__ import annotations

import pytest

from aerojax import AeroJAXBVR, AeroJAXBVRCaptureFlag, AeroJAXWaypoint, AeroJAXWVR
from aerojax.base_env import AeroJAXBase


def test_base_environment_is_abstract_and_not_a_trainable_env():
    """Verify the shared base stays abstract rather than becoming a trainable env."""
    assert {"reset", "step", "get_observation"}.issubset(AeroJAXBase.__abstractmethods__)
    assert "_build_aircraft_observation_rows" not in AeroJAXBase.__dict__
    assert "_append_observation_tail" not in AeroJAXBase.__dict__
    with pytest.raises(TypeError):
        AeroJAXBase()


def test_concrete_envs_own_their_rl_interfaces():
    """Verify WVR, BVR, and Waypoint own separate RL hot paths."""
    for env_cls in (AeroJAXWVR, AeroJAXBVR, AeroJAXBVRCaptureFlag, AeroJAXWaypoint):
        assert "reset" in env_cls.__dict__
        assert "step" in env_cls.__dict__
        assert "get_observation" in env_cls.__dict__

    assert AeroJAXWVR.__dict__["step"] is not AeroJAXBVR.__dict__["step"]
    assert AeroJAXWVR.__dict__["step"] is not AeroJAXWaypoint.__dict__["step"]
    assert AeroJAXBVR.__dict__["step"] is not AeroJAXBVRCaptureFlag.__dict__["step"]
    assert AeroJAXBVRCaptureFlag.__dict__["step"] is not AeroJAXWaypoint.__dict__["step"]
    assert AeroJAXBVR.__dict__["step"] is not AeroJAXWaypoint.__dict__["step"]
    assert AeroJAXWVR.__dict__["get_observation"] is not AeroJAXBVR.__dict__["get_observation"]
    assert (
        AeroJAXBVR.__dict__["get_observation"]
        is not AeroJAXBVRCaptureFlag.__dict__["get_observation"]
    )
    assert AeroJAXWVR.__dict__["get_observation"] is not AeroJAXWaypoint.__dict__["get_observation"]
