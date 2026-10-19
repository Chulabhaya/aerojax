"""JAX environments and scripted policies for multi-agent aerial combat."""

from .action_spec import ActionBlock, ActionSpec
from .aerojax_env import AeroJAX
from .match import (
    MatchState,
    MatchTransition,
    OpponentEnv,
    OpponentState,
    PolicyMatch,
    ScriptedOpponent,
    make_heuristic_match,
    with_heuristic_opponent,
)
from .policies import (
    AircraftControlMode,
    HeuristicPolicy,
    HeuristicTeamPolicy,
    PrivilegedHeuristicTeamPolicy,
    PrivilegedTeamPolicy,
    TeamPolicy,
    make_heuristic_policy,
)
from .scenarios import ScenarioBuilder, list_scenarios, make_dogfight, make_scenario

__all__ = [
    "ActionBlock",
    "ActionSpec",
    "AircraftControlMode",
    "AeroJAX",
    "MatchState",
    "MatchTransition",
    "OpponentEnv",
    "OpponentState",
    "PolicyMatch",
    "HeuristicPolicy",
    "HeuristicTeamPolicy",
    "PrivilegedHeuristicTeamPolicy",
    "PrivilegedTeamPolicy",
    "ScenarioBuilder",
    "ScriptedOpponent",
    "TeamPolicy",
    "list_scenarios",
    "make_scenario",
    "make_dogfight",
    "make_heuristic_match",
    "make_heuristic_policy",
    "with_heuristic_opponent",
]
