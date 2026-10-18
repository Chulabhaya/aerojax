"""Scenario builder and pre-configured scenarios for AeroJAX environment.

This module provides a flexible ScenarioBuilder class for creating custom
multi-agent scenarios, as well as a collection of pre-configured scenarios
for common use cases like hide-and-seek, waypoint following, and team combat.
"""

import copy
from typing import Any

import jax.numpy as jnp

from aerojax.aerojax_env import AeroJAX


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


# ============================================================================ #
# --- Scenario Builder Class --- #
# ============================================================================ #


class ScenarioBuilder:
    """Builder class for constructing multi-agent scenarios with heterogeneous agents.

    This class provides a fluent interface for configuring teams, agent types,
    and scenario parameters before instantiating a AeroJAX.

    Example:
        >>> builder = ScenarioBuilder()
        >>> builder.add_type(team=0, agent_type="default")
        >>> builder.add_type(team=1, agent_type="faster")
        >>> env = builder.make()
    """

    def __init__(self) -> None:
        """Initialize an empty scenario builder."""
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
        """Add a custom keyword argument to pass to AeroJAX constructor.

        Args:
            k: Keyword argument name.
            v: Keyword argument value.
        """
        self._kwargs[k] = v

    def set_map(self, map: str, map_size: tuple[float, float] | None = None) -> None:
        """Set the map type for the scenario.

        Args:
            map: Map name. Options: "all", "empty", "two_rooms1", "four_rooms",
                "center_block".
            map_size: Optional custom map size as (width, height) tuple in km.

        Raises:
            ValueError: If unknown map name is specified.
        """
        if map not in ("all", "empty", "two_rooms1", "four_rooms", "center_block"):
            raise ValueError(f"Unknown map {map}")
        self._map = map
        if map_size is not None:
            self._map_size = map_size

    def _remap_arbitrary_types_to_contiguous_types(self) -> tuple[list[int], int]:
        """Remap arbitrary type IDs to contiguous 0..K-1 range.

        This ensures type IDs are dense and start from 0, which is required
        for one-hot encoding in observations.

        Returns:
            Tuple of (remapped_types, num_unique_types).

        Example:
            [1, 7, 3, 7] -> [0, 2, 1, 2] with 3 unique types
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
        """Add a pre-configured agent type to the scenario.

        Args:
            team: Team ID (0 or 1).
            agent_type: Agent type name. Options:
                - "default": Standard balanced agent
                - "more_health": 3x health, reduced range
                - "more_range": 2x range, reduced health
                - "faster": 2x thrust, standard stats
                - "super": Powerful agent with high health and reduced thrust
                - "seeker": Standard agent (for hide-and-seek scenarios)
                - "hider": Cannot deal damage, gets idle reward

        Raises:
            ValueError: If unknown agent type is specified.
        """
        if agent_type == "default":
            self.add(
                team=team,
                type=1,
                max_health=1,
                range=1,
                damage_range=1,
                idle_reward=0,
                thrust=1,
            )
        elif agent_type == "more_health":
            self.add(
                team=team,
                type=7,
                max_health=3,
                range=1,
                damage_range=1,
                idle_reward=0,
                thrust=1,
            )
        elif agent_type == "more_range":
            self.add(
                team=team,
                type=3,
                max_health=0.5,
                range=2,
                damage_range=1,
                idle_reward=0,
                thrust=1,
            )
        elif agent_type == "faster":
            self.add(
                team=team,
                type=5,
                max_health=1,
                range=1,
                damage_range=1,
                idle_reward=0,
                thrust=2,
            )
        elif agent_type == "super":
            self.add(
                team=team,
                type=6,
                max_health=3,
                range=1,
                damage_range=1,
                idle_reward=0,
                thrust=0.8,
            )
        elif agent_type == "seeker":
            self.add(
                team=team,
                type=2,
                max_health=1,
                range=1,
                damage_range=1,
                idle_reward=0,
                thrust=1,
            )
        elif agent_type == "hider":
            self.add(
                team=team,
                type=4,
                max_health=1,
                range=1,
                damage_range=0,
                idle_reward=1,
                thrust=1,
            )
        else:
            raise ValueError(f"Unknown agent type {agent_type}")

    def make(self, **kwargs) -> AeroJAX:
        """Instantiate a AeroJAX based on the configured scenario.

        Args:
            **kwargs: Additional keyword arguments passed to AeroJAX constructor.
                These override any conflicting arguments from the scenario config.

        Returns:
            Configured AeroJAX instance ready for training.
        """
        scenario_args = self.get_kwargs()
        for k, v in self._kwargs.items():
            scenario_args[k] = v

        # Override with make() arguments
        for k, v in kwargs.items():
            scenario_args[k] = v
        return AeroJAX(**scenario_args)

    def get_kwargs(self) -> dict[str, Any]:
        """Get the keyword arguments dictionary for AeroJAX construction.

        Returns:
            Dictionary of parameters to pass to AeroJAX.__init__().
        """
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
        """Create a ScenarioBuilder from a configuration dictionary.

        Args:
            config: Dictionary with keys:
                - "team_0": Dict mapping agent_type -> count
                - "team_1": Dict mapping agent_type -> count
                - "map": Optional map name
                - "map_size": Optional (width, height) tuple
                - "kwargs": Optional dict of additional AeroJAX parameters

        Returns:
            Configured ScenarioBuilder instance.

        Example:
            >>> config = {
            ...     "team_0": {"default": 3, "faster": 2},
            ...     "team_1": {"default": 5},
            ...     "map": "empty",
            ... }
            >>> builder = ScenarioBuilder.from_config(config)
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


# ============================================================================ #
# --- Built-in Base Scenarios --- #
# ============================================================================ #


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


# ============================================================================ #
# --- Scenario Variant Generators --- #
# ============================================================================ #


def _make_action_space(scenarios: dict[str, Any]) -> dict[str, Any]:
    """Generate continuous action space variants of scenarios.

    Args:
        scenarios: Dictionary of base scenarios.

    Returns:
        Dictionary with "_cont" suffix variants added.
    """
    modified_scenarios = {}
    for name, scenario in scenarios.items():
        cont_name = name + "_cont"
        cont_scenario = copy.deepcopy(scenario)
        modified_scenarios[cont_name] = cont_scenario

    return modified_scenarios


def _make_with_and_without_maps(scenarios: dict[str, Any]) -> dict[str, Any]:
    """Generate map variants (with obstacles vs empty) of scenarios.

    Args:
        scenarios: Dictionary of base scenarios.

    Returns:
        Dictionary with "_maps" and "_void" suffix variants added.
    """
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
    """Generate vector observation variants of scenarios.

    Args:
        scenarios: Dictionary of base scenarios.

    Returns:
        Dictionary with "_vec" suffix variants added.
    """
    modified_scenarios = {}
    for name, scenario in scenarios.items():
        vec_name = name + "_vec"
        vec_scenario = copy.deepcopy(scenario)
        modified_scenarios[vec_name] = vec_scenario

    return modified_scenarios


def _make_partially_and_fully_observable(scenarios: dict[str, Any]) -> dict[str, Any]:
    """Generate observability variants (partial vs full) of scenarios.

    Args:
        scenarios: Dictionary of base scenarios.

    Returns:
        Dictionary with "_pobs" (partial) and "_fobs" (full) suffix variants.
    """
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


# ============================================================================ #
# --- Scenario Registry --- #
# ============================================================================ #


# Generate all scenario variants
_builtin_scenarios = _make_action_space(
    _make_with_and_without_maps(
        _make_obs(_make_partially_and_fully_observable(_builtin_base_scenarios))
    )
)


# ============================================================================ #
# --- Public API Functions --- #
# ============================================================================ #


def make_scenario(name: str, **kwargs) -> AeroJAX:
    """Instantiate a AeroJAX by the name of a built-in scenario.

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
        >>> from aerojax import make_scenario
        >>> env = make_scenario("identical_2_vs_2_cont_void_vec_pobs")
        >>> obs, state = env.reset(rng_key)
    """
    if name not in _builtin_scenarios.keys() and name not in _builtin_base_scenarios:
        raise ValueError(f"Scenario {name} not found.")

    if name in _builtin_scenarios.keys():
        scenario = _builtin_scenarios[name]
    else:
        scenario = _builtin_base_scenarios[name]
    scenario = ScenarioBuilder.from_config(scenario)
    return scenario.make(**kwargs)


def list_scenarios() -> list[str]:
    """Get list of all available built-in scenario names.

    Returns:
        List of scenario name strings.

    Example:
        >>> from aerojax import list_scenarios
        >>> scenarios = list_scenarios()
        >>> print(f"Available scenarios: {len(scenarios)}")
    """
    return list(_builtin_scenarios.keys())


# ============================================================================ #
# --- Script Entry Point --- #
# ============================================================================ #


if __name__ == "__main__":
    print("| Scenario | Map |")
    print("| --- | --- |")
    for scenario in list_scenarios():
        print(f"| {scenario} | {_builtin_scenarios[scenario].get('maps', '-')} |")
    print(f"Total: {len(list_scenarios())} scenarios")
