"""Scenario construction and named configurations."""

import copy
from typing import Any

import jax.numpy as jnp

from aerojax.aerojax_env import AeroJAX

_AGENT_PRESETS = {
    "default": {
        "type": 1,
        "max_health": 1,
        "range": 1,
        "damage_range": 1,
        "idle_reward": 0,
        "thrust": 1,
    },
    "more_health": {
        "type": 7,
        "max_health": 3,
        "range": 1,
        "damage_range": 1,
        "idle_reward": 0,
        "thrust": 1,
    },
    "more_range": {
        "type": 3,
        "max_health": 0.5,
        "range": 2,
        "damage_range": 1,
        "idle_reward": 0,
        "thrust": 1,
    },
    "faster": {
        "type": 5,
        "max_health": 1,
        "range": 1,
        "damage_range": 1,
        "idle_reward": 0,
        "thrust": 2,
    },
    "super": {
        "type": 6,
        "max_health": 3,
        "range": 1,
        "damage_range": 1,
        "idle_reward": 0,
        "thrust": 0.8,
    },
    "seeker": {
        "type": 2,
        "max_health": 1,
        "range": 1,
        "damage_range": 1,
        "idle_reward": 0,
        "thrust": 1,
    },
    "hider": {
        "type": 4,
        "max_health": 1,
        "range": 1,
        "damage_range": 0,
        "idle_reward": 1,
        "thrust": 1,
    },
}


def make_dogfight(team_size: int = 8, **kwargs) -> AeroJAX:
    """Build equal teams on an empty map with a 5,000-step horizon.

    Both teams use continuous aircraft controls. Use ``with_heuristic_opponent``
    to let a scripted policy control team 1. Constructor keyword arguments
    override the environment defaults.
    """
    if isinstance(team_size, bool) or not isinstance(team_size, int) or team_size < 1:
        raise ValueError("team_size must be a positive integer.")
    builder = ScenarioBuilder.from_config(
        {
            "team_0": {"default": team_size},
            "team_1": {"default": team_size},
            "kwargs": {"maps": "empty"},
        }
    )
    return builder.make(**({"max_episode_length": 5000} | kwargs))


# Scenario Builder Class


class ScenarioBuilder:
    """Collect aircraft parameters and map settings before constructing AeroJAX.

    Aircraft retain insertion order. Type IDs are remapped to dense zero-based
    indices when constructor arguments are generated. Mutator methods return
    ``None``; call ``make`` to create an environment.
    """

    def __init__(self) -> None:
        """Start with no aircraft and an empty map."""
        self._per_agent_team: list[int] = []
        self._per_agent_type: list[int] = []
        self._per_agent_max_health: list[float] = []
        self._per_agent_range: list[float] = []
        self._per_agent_damage_range: list[float] = []
        self._per_agent_thrust: list[float] = []
        self._per_agent_idle_reward: list[float] = []
        self._map: str = "empty"
        self._map_size: tuple[float, float] | None = None
        self._kwargs: dict[str, Any] = {}

    def add_kwarg(self, k: str, v: Any) -> None:
        """Store a constructor override, applied after generated scenario arguments."""
        self._kwargs[k] = v

    def set_map(self, map: str, map_size: tuple[float, float] | None = None) -> None:
        """Choose a map and optionally set its horizontal extent in kilometres.

        Accepted names are ``all``, ``empty``, ``two_rooms1``, ``four_rooms``, and
        ``center_block``. Omitting ``map_size`` retains any previously set extent.
        """
        if map not in ("all", "empty", "two_rooms1", "four_rooms", "center_block"):
            raise ValueError(f"Unknown map {map}")
        self._map = map
        if map_size is not None:
            self._map_size = map_size

    def _remap_arbitrary_types_to_contiguous_types(self) -> tuple[list[int], int]:
        """Map sorted unique type IDs to dense indices and retain the mapping.

        For example, ``[1, 7, 3, 7]`` becomes ``[0, 2, 1, 2]`` with three types.
        """
        unique = sorted(set(self._per_agent_type))
        mapping = {old: i for i, old in enumerate(unique)}
        remapped = [mapping[t] for t in self._per_agent_type]
        num_types = len(unique)

        self._type_id_map = mapping
        return remapped, num_types

    def add(
        self,
        team: int = 0,
        type: int = 1,
        max_health: float = 1.0,
        range: float = 1.0,
        damage_range: float = 1.0,
        idle_reward: float = 0.0,
        thrust: float = 1.0,
    ) -> None:
        """Add a single agent with custom parameters to the scenario.

        Args:
            team: Team ID (0 or 1).
            type: Agent type ID (arbitrary integer, will be remapped).
            max_health: Health multiplier (1.0 = default health).
            range: Detection range multiplier (1.0 = default range).
            damage_range: Weapon range multiplier (1.0 = default range).
            idle_reward: Constant reward per timestep for this agent.
            thrust: Thrust/acceleration multiplier (1.0 = default thrust).
        """
        self._per_agent_team.append(team)
        self._per_agent_type.append(type)
        self._per_agent_max_health.append(max_health)
        self._per_agent_range.append(range)
        self._per_agent_damage_range.append(damage_range)
        self._per_agent_thrust.append(thrust)
        self._per_agent_idle_reward.append(idle_reward)

    def add_type(self, team: int, agent_type: str) -> None:
        """Append one aircraft using a named parameter preset.

        ``default`` and ``seeker`` use unit multipliers. ``more_health`` has triple
        health; ``more_range`` has double sensing range and half health; ``faster``
        has double thrust; ``super`` has triple health and 0.8 thrust. ``hider`` has
        zero damage range and an idle reward of one. Types have distinct IDs.
        """
        if agent_type not in _AGENT_PRESETS:
            raise ValueError(f"Unknown agent type {agent_type}")
        self.add(team=team, **_AGENT_PRESETS[agent_type])

    def make(self, **kwargs) -> AeroJAX:
        """Construct an environment, applying stored overrides then call-time overrides."""
        scenario_args = self.get_kwargs()
        scenario_args.update(self._kwargs)
        scenario_args.update(kwargs)
        return AeroJAX(**scenario_args)

    def get_kwargs(self) -> dict[str, Any]:
        """Generate constructor arguments without applying stored overrides."""
        remapped_types, num_types = self._remap_arbitrary_types_to_contiguous_types()

        kwargs = {
            "n_agents": len(self._per_agent_team),
            "per_agent_team": jnp.array(self._per_agent_team),
            "per_agent_type": jnp.array(remapped_types),
            "per_agent_max_health": jnp.array(self._per_agent_max_health),
            "per_agent_range": jnp.array(self._per_agent_range),
            "per_agent_damage_range": jnp.array(self._per_agent_damage_range),
            "per_agent_thrust": jnp.array(self._per_agent_thrust),
            "per_agent_idle_reward": jnp.array(self._per_agent_idle_reward),
            "num_agent_types": num_types,
            "maps": self._map,
        }
        if self._map_size is not None:
            kwargs["limit_x"] = self._map_size[0]
            kwargs["limit_y"] = self._map_size[1]
        return kwargs

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ScenarioBuilder":
        """Build aircraft in team order from a configuration dictionary.

        ``team_0`` and ``team_1`` map preset names to counts. Optional ``map`` defaults
        to ``all``; ``map_size`` sets horizontal extent in kilometres. Entries in
        ``kwargs`` are stored as constructor overrides and take precedence over the
        generated map and aircraft arguments.
        """
        builder = cls()
        for agents_type, num in config["team_0"].items():
            for _ in range(num):
                builder.add_type(0, agents_type)
        for agents_type, num in config["team_1"].items():
            for _ in range(num):
                builder.add_type(1, agents_type)

        map = config.get("map", "all")
        map_size = config.get("map_size")
        builder.set_map(map, map_size)
        kwargs = config.get("kwargs", {})
        for k, v in kwargs.items():
            builder.add_kwarg(k, v)
        return builder


# Built-in Base Scenarios


_builtin_base_scenarios = {
    # --- Hide and Seek Scenarios --- #
    "hide_and_seek_5_vs_5": {
        "team_0": {"seeker": 5},
        "team_1": {"hider": 5},
        "kwargs": {
            "damage_per_second": 10,
            "damage_cone_depth": 1.0,
            "damage_cone_angle": jnp.pi,  # 360 degrees total
            "collision_range": 0.0,  # No collision
            "max_episode_length": 500,
            "reward_game_won": 50,
            "reward_defeat_one_opponent": 5,
            "reward_detection": 0,
            "reward_damage": 10,
            "reward_idle": 0,
            "reward_agent_disabled": 10,
            "reward_collision_agent": 0,
            "reward_collision_obstacle": 10,
        },
    },
    "hide_and_seek_10_vs_5": {
        "team_0": {"seeker": 5},
        "team_1": {"hider": 10},
        "kwargs": {
            "damage_per_second": 10,
            "damage_cone_depth": 1.0,
            "damage_cone_angle": jnp.pi,
            "collision_range": 0.0,
            "max_episode_length": 500,
            "reward_game_won": 50,
            "reward_defeat_one_opponent": 5,
            "reward_detection": 0,
            "reward_damage": 10,
            "reward_idle": 0,
            "reward_agent_disabled": 10,
            "reward_collision_agent": 0,
            "reward_collision_obstacle": 10,
        },
    },
    # --- Waypoint Scenarios --- #
    "waypoint_5_vs_5": {
        "team_0": {"default": 5},
        "team_1": {"default": 5},
        "kwargs": {
            "damage_cone_depth": 0.0,
            "episode_ends_one_team_dead": False,
            "max_episode_length": 500,
            "enable_waypoints": True,
            "reward_game_won": 0,
            "reward_defeat_one_opponent": 0,
            "reward_detection": 0,
            "reward_damage": 0,
            "reward_idle": 0,
            "reward_agent_disabled": 0,
            "reward_collision_agent": 0,
            "reward_collision_obstacle": 0,
            "reward_hit_waypoint": 50,
        },
    },
    "waypoint_5_vs_3": {
        "team_0": {"default": 5},
        "team_1": {"faster": 3},
        "kwargs": {
            "damage_cone_depth": 0.0,
            "episode_ends_one_team_dead": False,
            "max_episode_length": 500,
            "enable_waypoints": True,
            "reward_game_won": 0,
            "reward_defeat_one_opponent": 0,
            "reward_detection": 0,
            "reward_damage": 0,
            "reward_idle": 0,
            "reward_agent_disabled": 0,
            "reward_collision_agent": 0,
            "reward_collision_obstacle": 0,
            "reward_hit_waypoint": 50,
        },
    },
    # --- Combat Scenarios: 20 vs 20 --- #
    "identical_20_vs_20": {
        "team_0": {"default": 20},
        "team_1": {"default": 20},
        "map_size": (20, 20),
    },
    "special_20_vs_20": {
        "team_0": {"more_health": 5, "more_range": 5, "faster": 5, "default": 5},
        "team_1": {"more_health": 5, "more_range": 5, "faster": 5, "default": 5},
        "map_size": (20, 20),
    },
    # --- Combat Scenarios: 10 vs 10 --- #
    "identical_10_vs_10": {
        "team_0": {"default": 10},
        "team_1": {"default": 10},
    },
    "special_10_vs_10": {
        "team_0": {"more_health": 3, "more_range": 3, "faster": 3, "default": 1},
        "team_1": {"more_health": 3, "more_range": 3, "faster": 3, "default": 1},
    },
    # --- Combat Scenarios: 5 vs 5 --- #
    "identical_5_vs_5": {
        "team_0": {"default": 5},
        "team_1": {"default": 5},
    },
    "special_5_vs_5": {
        "team_0": {
            "more_health": 1,
            "more_range": 1,
            "faster": 1,
            "super": 1,
            "default": 1,
        },
        "team_1": {
            "more_health": 1,
            "more_range": 1,
            "faster": 1,
            "super": 1,
            "default": 1,
        },
    },
    # --- Combat Scenarios: Small Teams --- #
    "identical_1_vs_1": {
        "team_0": {"default": 1},
        "team_1": {"default": 1},
    },
    "identical_2_vs_2": {
        "team_0": {"default": 2},
        "team_1": {"default": 2},
    },
    # --- Combat Scenarios: Asymmetric --- #
    "identical_5_vs_1": {
        "team_0": {"default": 5},
        "team_1": {"super": 1},
    },
    "special_5_vs_1": {
        "team_0": {"more_health": 1, "more_range": 1, "faster": 1, "default": 2},
        "team_1": {"super": 1},
    },
    "identical_10_vs_3": {
        "team_0": {"default": 10},
        "team_1": {"super": 3},
    },
    "special_10_vs_3": {
        "team_0": {"more_health": 3, "more_range": 3, "faster": 3, "default": 1},
        "team_1": {"super": 3},
    },
    "identical_20_vs_5": {
        "team_0": {"default": 20},
        "team_1": {"super": 5},
    },
    "special_20_vs_5": {
        "team_0": {"more_health": 5, "more_range": 5, "faster": 5, "default": 5},
        "team_1": {"super": 5},
    },
}


# Scenario Variant Generators


def _make_action_space(scenarios: dict[str, Any]) -> dict[str, Any]:
    """Copy configurations under names with the ``_cont`` suffix."""
    return {name + "_cont": copy.deepcopy(scenario) for name, scenario in scenarios.items()}


def _make_with_and_without_maps(scenarios: dict[str, Any]) -> dict[str, Any]:
    """Copy configurations with ``_maps`` and ``_void`` names and ``maps`` fields."""
    modified_scenarios = {}
    for name, scenario in scenarios.items():
        map_name = name + "_maps"
        map_scenario = copy.deepcopy(scenario)
        map_scenario["maps"] = "all"
        modified_scenarios[map_name] = map_scenario

        void_name = name + "_void"
        void_scenario = copy.deepcopy(scenario)
        void_scenario["maps"] = "empty"
        modified_scenarios[void_name] = void_scenario

    return modified_scenarios


def _make_obs(scenarios: dict[str, Any]) -> dict[str, Any]:
    """Copy configurations under names with the ``_vec`` suffix."""
    return {name + "_vec": copy.deepcopy(scenario) for name, scenario in scenarios.items()}


def _make_partially_and_fully_observable(scenarios: dict[str, Any]) -> dict[str, Any]:
    """Copy configurations with ``_pobs`` and ``_fobs`` observation overrides."""
    modified_scenarios = {}

    for name, scenario in scenarios.items():
        # Fully observable variant
        fully_obs_name = name + "_fobs"
        fully_obs_scenario = copy.deepcopy(scenario)
        if "kwargs" not in fully_obs_scenario:
            fully_obs_scenario["kwargs"] = {}
        fully_obs_scenario["kwargs"]["use_stochastic_obs"] = False
        fully_obs_scenario["kwargs"]["use_stochastic_comm"] = False
        fully_obs_scenario["kwargs"]["cone_depth"] = 100
        fully_obs_scenario["kwargs"]["cone_angle"] = 2 * jnp.pi
        fully_obs_scenario["kwargs"]["reward_detection"] = 0

        # Partially observable variant
        partially_obs_name = name + "_pobs"
        partially_obs_scenario = copy.deepcopy(scenario)
        if "kwargs" not in partially_obs_scenario:
            partially_obs_scenario["kwargs"] = {}

        modified_scenarios[fully_obs_name] = fully_obs_scenario
        modified_scenarios[partially_obs_name] = partially_obs_scenario

    return modified_scenarios


# Scenario Registry


# Generate all scenario variants
_builtin_scenarios = _make_action_space(
    _make_with_and_without_maps(
        _make_obs(_make_partially_and_fully_observable(_builtin_base_scenarios))
    )
)


# Public API Functions


def make_scenario(name: str, **kwargs) -> AeroJAX:
    """Instantiate AeroJAX by the name of a built-in scenario.

    Args:
        name: Scenario name. Use ``aerojax.list_scenarios()`` to see all
            available options.
        **kwargs: Additional keyword arguments passed to AeroJAX constructor,
            overriding scenario defaults.

    Returns:
        Configured AeroJAX instance.

    Raises:
        ValueError: If scenario name is not found.

    Example:
        >>> import jax
        >>> from aerojax import make_scenario
        >>> env = make_scenario("identical_2_vs_2_pobs_vec_void_cont")
        >>> obs, state = env.reset(jax.random.PRNGKey(0))
    """
    if name not in _builtin_scenarios and name not in _builtin_base_scenarios:
        raise ValueError(f"Scenario {name} not found.")

    if name in _builtin_scenarios:
        scenario = _builtin_scenarios[name]
    else:
        scenario = _builtin_base_scenarios[name]
    scenario = ScenarioBuilder.from_config(scenario)
    return scenario.make(**kwargs)


def list_scenarios() -> list[str]:
    """List generated scenario names in registry order."""
    return list(_builtin_scenarios.keys())


# Script Entry Point


if __name__ == "__main__":
    print("| Scenario | Map |")
    print("| --- | --- |")
    for scenario in list_scenarios():
        print(f"| {scenario} | {_builtin_scenarios[scenario].get('maps', '-')} |")
    print(f"Total: {len(list_scenarios())} scenarios")
