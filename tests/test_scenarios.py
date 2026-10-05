"""Scenario registry and ScenarioBuilder tests."""

from __future__ import annotations

import jax.numpy as jnp

from aerojax import (
    AeroJAXBVR,
    AeroJAXBVRCaptureFlag,
    AeroJAXWaypoint,
    AeroJAXWVR,
    ScenarioBuilder,
    list_scenarios,
    make_scenario,
)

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

    for size, (arena, horizon) in wvr_waypoint.items():
        for name in (f"wvr_{size}_vs_{size}", f"waypoint_{size}_agent"):
            env = make_scenario(name)
            assert tuple(float(v) for v in env.limits[:2]) == (float(arena), float(arena))
            assert env.max_episode_length == horizon
            expected_cls = (
                AeroJAXWVR
                if name.startswith("wvr_")
                else AeroJAXWaypoint
                if name.startswith("waypoint_")
                else AeroJAXBVRCaptureFlag
                if name.startswith("bvr_ctf_")
                else AeroJAXBVR
            )
            assert isinstance(env, expected_cls)
            expected_agents = size if name.startswith("waypoint_") else 2 * size
            assert env.n_agents == expected_agents
            assert env.local_aircraft_capacity == 8
            assert env.max_agent_in_vec_obs == min(expected_agents, 9)

    for size, (arena, horizon) in bvr.items():
        for name in (f"bvr_{size}_vs_{size}", f"bvr_ctf_{size}_vs_{size}"):
            env = make_scenario(name)
            assert tuple(float(v) for v in env.limits[:2]) == (float(arena), float(arena))
            assert env.max_episode_length == horizon
            expected_cls = (
                AeroJAXWVR
                if name.startswith("wvr_")
                else AeroJAXWaypoint
                if name.startswith("waypoint_")
                else AeroJAXBVRCaptureFlag
                if name.startswith("bvr_ctf_")
                else AeroJAXBVR
            )
            assert isinstance(env, expected_cls)
            expected_agents = size if name.startswith("waypoint_") else 2 * size
            assert env.n_agents == expected_agents
            assert env.local_aircraft_capacity == 8
            assert env.max_agent_in_vec_obs == min(expected_agents, 9)
