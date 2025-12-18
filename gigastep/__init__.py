"""Gigastep: A JAX-based multi-agent aerial combat reinforcement learning environment.

This package provides a low-fidelity, aerial-platform-based, multi-agent reinforcement
learning environment with simplified 3D physics for tactical scenarios including
within-visual-range (WVR) combat, beyond-visual-range (BVR) combat, hide-and-seek,
and waypoint following.
"""

from .gigastep_env import GigastepEnv
from .scenarios import ScenarioBuilder, make_scenario

__all__ = [
    "GigastepEnv",
    "ScenarioBuilder",
    "make_scenario",
]
