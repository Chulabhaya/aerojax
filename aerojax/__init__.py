"""AeroJAX: JAX-based multi-agent aerial reinforcement-learning environments.

This package provides a low-fidelity, aerial-platform-based, multi-agent reinforcement
learning environment with simplified 3D physics for tactical scenarios including
within-visual-range (WVR) combat, beyond-visual-range (BVR) combat,
waypoint navigation, and BVR capture-the-flag tasks.

Based on Gigastep: https://github.com/mlech26l/gigastep
"""

from .action_spec import ActionBlock, ActionSpec
from .bvr_ctf_env import AeroJAXBVRCaptureFlag
from .bvr_env import AeroJAXBVR
from .scenarios import ScenarioBuilder, list_scenarios, make_scenario
from .waypoint_env import AeroJAXWaypoint
from .wvr_env import AeroJAXWVR

__all__ = [
    "ActionBlock",
    "ActionSpec",
    "AeroJAXWVR",
    "AeroJAXBVR",
    "AeroJAXBVRCaptureFlag",
    "AeroJAXWaypoint",
    "ScenarioBuilder",
    "make_scenario",
    "list_scenarios",
]

from aerojax.match import (
    OpponentEnv,
    PolicyMatch,
    make_heuristic_match,
    with_heuristic_opponent,
)
from aerojax.policies import (
    AircraftControlMode,
    BVRHeuristicPolicy,
    CTFHeuristicPolicy,
    TeamPolicy,
    WVRHeuristicPolicy,
    make_heuristic_policy,
)

__all__ += [
    "AircraftControlMode",
    "BVRHeuristicPolicy",
    "CTFHeuristicPolicy",
    "OpponentEnv",
    "PolicyMatch",
    "TeamPolicy",
    "WVRHeuristicPolicy",
    "make_heuristic_match",
    "make_heuristic_policy",
    "with_heuristic_opponent",
]
