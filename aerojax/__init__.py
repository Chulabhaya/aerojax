"""AeroJAX: A JAX-based multi-agent aerial combat reinforcement learning environment.

This package provides a low-fidelity, aerial-platform-based, multi-agent reinforcement
learning environment with simplified 3D physics for tactical scenarios including
within-visual-range (WVR) combat, beyond-visual-range (BVR) combat, hide-and-seek,
and waypoint following.

Based on Gigastep: https://github.com/mlech26l/gigastep
"""

from .aerojax_env import AeroJAX
from .scenarios import ScenarioBuilder, list_scenarios, make_scenario

__all__ = [
    "AeroJAX",
    "ScenarioBuilder",
    "make_scenario",
    "list_scenarios",
]
