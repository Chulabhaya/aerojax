"""AeroJAX: JAX-based multi-agent aerial reinforcement-learning environments.

This package provides a low-fidelity, aerial-platform-based, multi-agent reinforcement
learning environment with simplified 3D physics for tactical scenarios including
within-visual-range (WVR) combat, beyond-visual-range (BVR) combat,
waypoint navigation, and BVR capture-the-flag tasks.

Based on Gigastep: https://github.com/mlech26l/gigastep
"""

from .action_spec import ActionBlock, ActionSpec
from .benchmark import BENCHMARK_PROTOCOL, BenchmarkProtocol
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
    "BENCHMARK_PROTOCOL",
    "BenchmarkProtocol",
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
