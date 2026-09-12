"""Scenario builder and built-in task registry for AeroJAX.

The registry intentionally exposes only task-explicit scenarios. WVR, BVR, and
Waypoint environments are separate classes with different observations, rewards,
and state schemas, so scenario names should make the task family unambiguous.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from aerojax.bvr_ctf_env import AeroJAXBVRCaptureFlag
from aerojax.bvr_env import AeroJAXBVR
from aerojax.waypoint_env import AeroJAXWaypoint
from aerojax.wvr_env import AeroJAXWVR

_ENVIRONMENT_CLASSES = {
    "wvr": AeroJAXWVR,
    "bvr": AeroJAXBVR,
    "bvr_ctf": AeroJAXBVRCaptureFlag,
    "waypoint": AeroJAXWaypoint,
}


class ScenarioBuilder:
    """Build an AeroJAX task from typed agents, teams, maps, and env kwargs."""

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
        self._environment: str = "wvr"
        self._kwargs: dict[str, Any] = {}

    def add_kwarg(self, k: str, v: Any) -> None:
        """Add a constructor keyword argument that scenario defaults may override."""
        self._kwargs[k] = v

    def set_environment(self, environment: str) -> None:
        """Select the concrete environment class for this scenario."""
        if environment not in _ENVIRONMENT_CLASSES:
            raise ValueError(f"Unknown environment {environment}")
        self._environment = environment

    def set_map(self, map: str, map_size: tuple[float, float] | None = None) -> None:
        """Set the map family and optional x/y size in km."""
        if map not in ("all", "empty", "two_rooms1", "four_rooms", "center_block"):
            raise ValueError(f"Unknown map {map}")
        self._map = map
        self._map_size = map_size

    def _remap_arbitrary_types_to_contiguous_types(self) -> tuple[list[int], int]:
        """Map arbitrary scenario type IDs to dense one-hot observation indices."""
        unique = sorted(set(self._per_agent_type))
        mapping = {old: i for i, old in enumerate(unique)}
        remapped = [mapping[t] for t in self._per_agent_type]
        self._type_id_map = mapping
        return remapped, len(unique)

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
        """Add one aircraft to the scenario."""
        self._per_agent_team.append(team)
        self._per_agent_type.append(type)
        self._per_agent_max_health.append(max_health)
        self._per_agent_range.append(range)
        self._per_agent_damage_range.append(damage_range)
        self._per_agent_thrust.append(thrust)
        self._per_agent_idle_reward.append(idle_reward)

    def add_type(self, team: int, agent_type: str) -> None:
        """Add one preconfigured aircraft type to a team."""
        presets = {
            "default": dict(type=1, max_health=1, range=1, damage_range=1, thrust=1),
            "more_health": dict(type=7, max_health=3, range=1, damage_range=1, thrust=1),
            "more_range": dict(type=3, max_health=0.5, range=2, damage_range=1, thrust=1),
            "faster": dict(type=5, max_health=1, range=1, damage_range=1, thrust=2),
            "super": dict(type=6, max_health=3, range=1, damage_range=1, thrust=0.8),
        }
        if agent_type not in presets:
            raise ValueError(f"Unknown agent type {agent_type}")
        self.add(team=team, idle_reward=0.0, **presets[agent_type])

    def make(self, **kwargs) -> AeroJAXWVR | AeroJAXBVR | AeroJAXBVRCaptureFlag | AeroJAXWaypoint:
        """Instantiate the selected environment class from this builder."""
        scenario_args = self.get_kwargs()
        scenario_args.update(self._kwargs)
        scenario_args.update(kwargs)
        environment = scenario_args.pop("environment", self._environment)
        env_cls = _ENVIRONMENT_CLASSES[environment]
        return env_cls(**scenario_args)

    def get_kwargs(self) -> dict[str, Any]:
        """Return dense JAX arrays suitable for an AeroJAX constructor."""
        remapped_types, num_types = self._remap_arbitrary_types_to_contiguous_types()
        kwargs = {
            "n_agents": len(self._per_agent_team),
            "per_agent_team": jnp.array(self._per_agent_team, dtype=jnp.int32),
            "per_agent_type": jnp.array(remapped_types, dtype=jnp.int32),
            "per_agent_max_health": jnp.array(self._per_agent_max_health, dtype=jnp.float32),
            "per_agent_range": jnp.array(self._per_agent_range, dtype=jnp.float32),
            "per_agent_damage_range": jnp.array(self._per_agent_damage_range, dtype=jnp.float32),
            "per_agent_thrust": jnp.array(self._per_agent_thrust, dtype=jnp.float32),
            "per_agent_idle_reward": jnp.array(self._per_agent_idle_reward, dtype=jnp.float32),
            "num_agent_types": num_types,
            "maps": self._map,
        }
        if self._map_size is not None:
            kwargs["limit_x"] = self._map_size[0]
            kwargs["limit_y"] = self._map_size[1]
        return kwargs

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ScenarioBuilder:
        """Create a builder from a built-in or user-provided scenario config."""
        builder = cls()
        builder.set_environment(config.get("environment", "wvr"))
        for agent_type, count in config.get("team_0", {}).items():
            for _ in range(count):
                builder.add_type(0, agent_type)
        for agent_type, count in config.get("team_1", {}).items():
            for _ in range(count):
                builder.add_type(1, agent_type)
        builder.set_map(config.get("map", "empty"), config.get("map_size"))
        for k, v in config.get("kwargs", {}).items():
            builder.add_kwarg(k, v)
        return builder


def _team(count: int) -> dict[str, int]:
    """Return a compact homogeneous default-team config."""
    return {"default": count}


_BUILTIN_SCENARIOS: dict[str, dict[str, Any]] = {
    "wvr_1_vs_1": {
        "environment": "wvr",
        "team_0": _team(1),
        "team_1": _team(1),
        "map": "empty",
        "map_size": (20, 20),
        "kwargs": {"max_episode_length": 5000},
    },
    "wvr_2_vs_2": {
        "environment": "wvr",
        "team_0": _team(2),
        "team_1": _team(2),
        "map": "empty",
        "map_size": (20, 20),
        "kwargs": {"max_episode_length": 5000},
    },
    "wvr_4_vs_4": {
        "environment": "wvr",
        "team_0": _team(4),
        "team_1": _team(4),
        "map": "empty",
        "map_size": (20, 20),
        "kwargs": {"max_episode_length": 5000},
    },
    "wvr_8_vs_8": {
        "environment": "wvr",
        "team_0": _team(8),
        "team_1": _team(8),
        "map": "empty",
        "map_size": (30, 30),
        "kwargs": {"max_episode_length": 10000},
    },
    "wvr_12_vs_12": {
        "environment": "wvr",
        "team_0": _team(12),
        "team_1": _team(12),
        "map": "empty",
        "map_size": (30, 30),
        "kwargs": {"max_episode_length": 10000},
    },
    "bvr_1_vs_1": {
        "environment": "bvr",
        "team_0": _team(1),
        "team_1": _team(1),
        "map": "empty",
        "map_size": (100, 100),
        "kwargs": {"max_episode_length": 5000},
    },
    "bvr_2_vs_2": {
        "environment": "bvr",
        "team_0": _team(2),
        "team_1": _team(2),
        "map": "empty",
        "map_size": (100, 100),
        "kwargs": {"max_episode_length": 5000},
    },
    "bvr_4_vs_4": {
        "environment": "bvr",
        "team_0": _team(4),
        "team_1": _team(4),
        "map": "empty",
        "map_size": (100, 100),
        "kwargs": {"max_episode_length": 5000},
    },
    "bvr_8_vs_8": {
        "environment": "bvr",
        "team_0": _team(8),
        "team_1": _team(8),
        "map": "empty",
        "map_size": (100, 100),
        "kwargs": {"max_episode_length": 10000},
    },
    "bvr_12_vs_12": {
        "environment": "bvr",
        "team_0": _team(12),
        "team_1": _team(12),
        "map": "empty",
        "map_size": (100, 100),
        "kwargs": {"max_episode_length": 10000},
    },
    "bvr_ctf_1_vs_1": {
        "environment": "bvr_ctf",
        "team_0": _team(1),
        "team_1": _team(1),
        "map": "empty",
        "map_size": (100, 100),
        "kwargs": {"max_episode_length": 5000},
    },
    "bvr_ctf_2_vs_2": {
        "environment": "bvr_ctf",
        "team_0": _team(2),
        "team_1": _team(2),
        "map": "empty",
        "map_size": (100, 100),
        "kwargs": {"max_episode_length": 5000},
    },
    "bvr_ctf_4_vs_4": {
        "environment": "bvr_ctf",
        "team_0": _team(4),
        "team_1": _team(4),
        "map": "empty",
        "map_size": (100, 100),
        "kwargs": {"max_episode_length": 5000},
    },
    "bvr_ctf_8_vs_8": {
        "environment": "bvr_ctf",
        "team_0": _team(8),
        "team_1": _team(8),
        "map": "empty",
        "map_size": (100, 100),
        "kwargs": {"max_episode_length": 10000},
    },
    "bvr_ctf_12_vs_12": {
        "environment": "bvr_ctf",
        "team_0": _team(12),
        "team_1": _team(12),
        "map": "empty",
        "map_size": (100, 100),
        "kwargs": {"max_episode_length": 10000},
    },
    "waypoint_single_agent": {
        "environment": "waypoint",
        "team_0": _team(1),
        "team_1": {},
        "map": "empty",
        "map_size": (20, 20),
        "kwargs": {"max_episode_length": 5000, "reward_hit_waypoint": 10.0},
    },
    "waypoint_formation": {
        "environment": "waypoint",
        "team_0": _team(4),
        "team_1": {},
        "map": "empty",
        "map_size": (20, 20),
        "kwargs": {"max_episode_length": 5000, "reward_hit_waypoint": 10.0},
    },
    "waypoint_multi_agent": {
        "environment": "waypoint",
        "team_0": _team(8),
        "team_1": {},
        "map": "empty",
        "map_size": (30, 30),
        "kwargs": {"max_episode_length": 10000, "reward_hit_waypoint": 10.0},
    },
    "waypoint_large_team": {
        "environment": "waypoint",
        "team_0": _team(12),
        "team_1": {},
        "map": "empty",
        "map_size": (30, 30),
        "kwargs": {"max_episode_length": 10000, "reward_hit_waypoint": 10.0},
    },
    "wvr_32_vs_32": {
        "environment": "wvr",
        "team_0": _team(32),
        "team_1": _team(32),
        "map": "empty",
        "map_size": (50, 50),
        "kwargs": {"max_episode_length": 15000},
    },
    "wvr_100_vs_100": {
        "environment": "wvr",
        "team_0": _team(100),
        "team_1": _team(100),
        "map": "empty",
        "map_size": (90, 90),
        "kwargs": {"max_episode_length": 20000},
    },
    "bvr_32_vs_32": {
        "environment": "bvr",
        "team_0": _team(32),
        "team_1": _team(32),
        "map": "empty",
        "map_size": (165, 165),
        "kwargs": {"max_episode_length": 15000},
    },
    "bvr_100_vs_100": {
        "environment": "bvr",
        "team_0": _team(100),
        "team_1": _team(100),
        "map": "empty",
        "map_size": (290, 290),
        "kwargs": {"max_episode_length": 20000},
    },
    "bvr_ctf_32_vs_32": {
        "environment": "bvr_ctf",
        "team_0": _team(32),
        "team_1": _team(32),
        "map": "empty",
        "map_size": (165, 165),
        "kwargs": {"max_episode_length": 15000},
    },
    "bvr_ctf_100_vs_100": {
        "environment": "bvr_ctf",
        "team_0": _team(100),
        "team_1": _team(100),
        "map": "empty",
        "map_size": (290, 290),
        "kwargs": {"max_episode_length": 20000},
    },
    "waypoint_64_agent": {
        "environment": "waypoint",
        "team_0": _team(64),
        "team_1": {},
        "map": "empty",
        "map_size": (70, 70),
        "kwargs": {"max_episode_length": 15000, "reward_hit_waypoint": 10.0},
    },
    "waypoint_200_agent": {
        "environment": "waypoint",
        "team_0": _team(200),
        "team_1": {},
        "map": "empty",
        "map_size": (125, 125),
        "kwargs": {"max_episode_length": 20000, "reward_hit_waypoint": 10.0},
    },
}


def make_scenario(
    name: str, **kwargs
) -> AeroJAXWVR | AeroJAXBVR | AeroJAXBVRCaptureFlag | AeroJAXWaypoint:
    """Instantiate one of the built-in task-explicit scenarios."""
    if name not in _BUILTIN_SCENARIOS:
        raise ValueError(f"Scenario {name} not found.")
    return ScenarioBuilder.from_config(_BUILTIN_SCENARIOS[name]).make(**kwargs)


def list_scenarios() -> list[str]:
    """Return the built-in scenario names in registry order."""
    return list(_BUILTIN_SCENARIOS.keys())


if __name__ == "__main__":
    print("| Scenario | Environment |")
    print("| --- | --- |")
    for scenario_name, config in _BUILTIN_SCENARIOS.items():
        print(f"| {scenario_name} | {config['environment']} |")
    print(f"Total: {len(list_scenarios())} scenarios")
