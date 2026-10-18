"""The original NeurIPS 2026 MARS-paper aerial combat benchmark."""

from .aerojax_env import AeroJAX
from .benchmark import make_paper_scenario
from .match import OpponentState, ScriptedOpponent, with_heuristic_opponent
from .policies import PaperHeuristic
from .scenarios import ScenarioBuilder, list_scenarios, make_scenario

__all__ = [
    "AeroJAX",
    "OpponentState",
    "PaperHeuristic",
    "ScenarioBuilder",
    "ScriptedOpponent",
    "list_scenarios",
    "make_scenario",
    "make_paper_scenario",
    "with_heuristic_opponent",
]
