"""Scenario registry and ScenarioBuilder tests."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from aerojax import (
    AeroJAXBVR,
    AeroJAXBVRCaptureFlag,
    AeroJAXWaypoint,
    AeroJAXWVR,
    ScenarioBuilder,
    list_scenarios,
    make_scenario,
)
from aerojax.builtin_maps import BUILTIN_MAP_NAMES

EXPECTED_SCENARIOS = [
    *[f"wvr_{size}_vs_{size}" for size in (8, 16, 32, 64, 128)],
    *[f"bvr_{size}_vs_{size}" for size in (4, 8, 16, 32, 64, 128)],
    *[f"bvr_ctf_{size}_vs_{size}" for size in (4, 8, 16, 32, 64, 128)],
    *[f"waypoint_{size}_agent" for size in (8, 16, 32, 64, 128)],
]


def test_builtin_scenario_registry_is_explicit_and_unique():
    scenarios = list_scenarios()
    assert scenarios == EXPECTED_SCENARIOS
    assert len(scenarios) == len(set(scenarios))


def test_scenario_builder_remaps_arbitrary_type_ids_to_dense_one_hot_indices():
    builder = ScenarioBuilder()
    builder.add(team=0, type=7)
    builder.add(team=0, type=42)
    builder.add(team=1, type=7)
    env = builder.make(use_stochastic_obs=False, use_stochastic_comm=False)

    assert env._num_agent_types == 2
    assert jnp.array_equal(env._per_agent_type, jnp.array([0, 1, 0], dtype=jnp.int32))


def test_scenario_builder_can_select_waypoint_environment():
    builder = ScenarioBuilder()
    builder.set_environment("waypoint")
    builder.add_type(0, "default")
    env = builder.make()

    assert isinstance(env, AeroJAXWaypoint)
    assert env.n_agents == 1


def test_builtin_reward_defaults_are_sparse_and_event_driven():
    """Canonical tasks avoid dense per-step shaping by default."""
    wvr = make_scenario("wvr_8_vs_8")
    bvr = make_scenario("bvr_8_vs_8")
    ctf = make_scenario("bvr_ctf_8_vs_8")
    waypoint = make_scenario("waypoint_8_agent")

    for env in (wvr, bvr, ctf):
        assert env.reward_detection == 0
        assert env.reward_damage == 0
        assert env.reward_idle == 0
    assert bvr.reward_missile_fire == 0
    assert bvr.reward_missile_miss == 0
    assert ctf.reward_missile_fire == 0
    assert ctf.reward_missile_miss == 0
    assert waypoint.reward_step == 0


def test_builtin_scenario_arena_and_horizon_ladders_are_canonical():
    """Freeze the audited arena/horizon ladder for every built-in task family."""
    wvr_waypoint = {
        8: (30, 10_000),
        16: (40, 12_000),
        32: (50, 15_000),
        64: (70, 18_000),
        128: (100, 20_000),
    }
    bvr = {
        4: (100, 10_000),
        8: (100, 10_000),
        16: (120, 12_000),
        32: (165, 15_000),
        64: (230, 18_000),
        128: (330, 20_000),
    }

    families = (
        ("wvr", AeroJAXWVR, wvr_waypoint),
        ("waypoint", AeroJAXWaypoint, wvr_waypoint),
        ("bvr", AeroJAXBVR, bvr),
        ("bvr_ctf", AeroJAXBVRCaptureFlag, bvr),
    )
    for family, env_cls, specs in families:
        for size, (arena, horizon) in specs.items():
            single_team = family == "waypoint"
            name = f"waypoint_{size}_agent" if single_team else f"{family}_{size}_vs_{size}"
            env = make_scenario(name)
            assert isinstance(env, env_cls)
            assert tuple(env.limits[:2]) == (arena, arena)
            assert env.max_episode_length == horizon
            assert env.n_agents == (size if single_team else 2 * size)
            assert env.divide_reward_by_team_size
            assert env.local_aircraft_capacity == 8
            assert env.max_agent_in_vec_obs == min(env.n_agents, 9)
            if family == "bvr_ctf":
                assert 1 <= env.capture_quorum <= env.capture_quorum_max == 8
            if single_team:
                assert (env.reward_hit_waypoint, env.reward_team_failure, env.reward_step) == (
                    10,
                    5,
                    0,
                )


def test_builder_accepts_all_registered_maps_and_rejects_invalid_rosters():
    builder = ScenarioBuilder()
    builder.add_type(0, "default")
    builder.add_type(1, "default")
    for name in BUILTIN_MAP_NAMES:
        builder.set_map(name)
        assert builder.make()._maps_names == name
    with pytest.raises(ValueError, match="Unknown map"):
        builder.set_map("missing")
    for team, type_id in ((0.5, 1), (0, 1.5)):
        with pytest.raises(ValueError):
            builder.add(team=team, type=type_id)
    for count in (-1, 1.5):
        with pytest.raises(ValueError, match="team counts"):
            ScenarioBuilder.from_config({"team_0": {"default": count}})
