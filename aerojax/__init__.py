"""JAX aerial MARL tasks: visual combat, missile combat, capture-the-flag and waypoints."""

from .action_spec import ActionBlock, ActionSpec
from .bvr_ctf_env import AeroJAXBVRCaptureFlag
from .bvr_env import AeroJAXBVR
from .match import OpponentEnv, PolicyMatch, make_heuristic_match, with_heuristic_opponent
from .policies import (
    AircraftControlMode,
    BVRHeuristicPolicy,
    CTFHeuristicPolicy,
    TeamPolicy,
    WVRHeuristicPolicy,
    make_heuristic_policy,
)
from .scenarios import ScenarioBuilder, list_scenarios, make_scenario
from .waypoint_env import AeroJAXWaypoint
from .wvr_env import AeroJAXWVR

__all__ = [
    "ActionBlock",
    "ActionSpec",
    "AeroJAXBVR",
    "AeroJAXBVRCaptureFlag",
    "AeroJAXWVR",
    "AeroJAXWaypoint",
    "AircraftControlMode",
    "BVRHeuristicPolicy",
    "CTFHeuristicPolicy",
    "OpponentEnv",
    "PolicyMatch",
    "ScenarioBuilder",
    "TeamPolicy",
    "WVRHeuristicPolicy",
    "list_scenarios",
    "make_heuristic_match",
    "make_heuristic_policy",
    "make_scenario",
    "with_heuristic_opponent",
]
