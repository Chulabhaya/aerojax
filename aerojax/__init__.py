"""JAX environments and scripted policies for multi-agent aerial combat."""

from .aerojax_env import AeroJAX
from .match import OpponentState, ScriptedOpponent, with_heuristic_opponent
from .policies import HeuristicPolicy
from .scenarios import ScenarioBuilder, list_scenarios, make_dogfight, make_scenario

__all__ = [
    "AeroJAX",
    "OpponentState",
    "HeuristicPolicy",
    "ScenarioBuilder",
    "ScriptedOpponent",
    "list_scenarios",
    "make_scenario",
    "make_dogfight",
    "with_heuristic_opponent",
]
