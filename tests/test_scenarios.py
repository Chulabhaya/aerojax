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

EXPECTED_SCENARIOS = [
    "wvr_1_vs_1",
    "wvr_2_vs_2",
    "wvr_4_vs_4",
    "wvr_8_vs_8",
    "wvr_12_vs_12",
    "bvr_1_vs_1",
    "bvr_2_vs_2",
    "bvr_4_vs_4",
    "bvr_8_vs_8",
    "bvr_12_vs_12",
    "bvr_ctf_1_vs_1",
    "bvr_ctf_2_vs_2",
    "bvr_ctf_4_vs_4",
    "bvr_ctf_8_vs_8",
    "bvr_ctf_12_vs_12",
    "waypoint_single_agent",
    "waypoint_formation",
    "waypoint_multi_agent",
    "waypoint_large_team",
    "wvr_32_vs_32",
    "wvr_100_vs_100",
    "bvr_32_vs_32",
    "bvr_100_vs_100",
    "bvr_ctf_32_vs_32",
    "bvr_ctf_100_vs_100",
    "waypoint_64_agent",
    "waypoint_200_agent",
]


def test_builtin_scenario_registry_is_explicit_and_unique():
    """Verify the built-in registry contains only task-explicit scenarios."""
    scenarios = list_scenarios()
    assert scenarios == EXPECTED_SCENARIOS
    assert len(scenarios) == len(set(scenarios))


def test_representative_builtin_scenarios_construct_expected_env_classes():
    """Verify representative built-in scenarios construct the requested env class."""
    expected_types = {
        "wvr_2_vs_2": AeroJAXWVR,
        "bvr_2_vs_2": AeroJAXBVR,
        "bvr_ctf_2_vs_2": AeroJAXBVRCaptureFlag,
        "waypoint_formation": AeroJAXWaypoint,
    }

    for name, env_cls in expected_types.items():
        env = make_scenario(name)
        assert isinstance(env, env_cls)
        assert env.n_agents == env._per_agent_team.shape[0]
        assert env.obs_var_count == env.observation_space.shape[0]
        assert env.n_agents_team0 + env.n_agents_team1 == env.n_agents


def test_removed_legacy_variant_scenarios_are_not_registered():
    """Verify old generated suffix scenarios are intentionally removed."""
    with pytest.raises(ValueError):
        make_scenario("identical_2_vs_2_pobs_vec_void_cont")


def test_scenario_builder_remaps_arbitrary_type_ids_to_dense_one_hot_indices():
    """Verify arbitrary type IDs remap to dense one-hot indices."""
    builder = ScenarioBuilder()
    builder.add(team=0, type=7)
    builder.add(team=0, type=42)
    builder.add(team=1, type=7)
    env = builder.make(use_stochastic_obs=False, use_stochastic_comm=False)

    assert env._num_agent_types == 2
    assert jnp.array_equal(env._per_agent_type, jnp.array([0, 1, 0], dtype=jnp.int32))


def test_scenario_builder_can_select_waypoint_environment():
    """Verify custom builders can explicitly select the waypoint environment."""
    builder = ScenarioBuilder()
    builder.set_environment("waypoint")
    builder.add_type(0, "default")
    env = builder.make()

    assert isinstance(env, AeroJAXWaypoint)
    assert env.n_agents == 1


def test_large_builtin_scenarios_use_one_bounded_local_aircraft_schema():
    """Large built-ins keep ego plus at most eight other aircraft rows."""
    cases = [
        ("wvr_8_vs_8", 16),
        ("wvr_12_vs_12", 24),
        ("wvr_32_vs_32", 64),
        ("wvr_100_vs_100", 200),
        ("bvr_8_vs_8", 16),
        ("bvr_12_vs_12", 24),
        ("bvr_32_vs_32", 64),
        ("bvr_100_vs_100", 200),
        ("bvr_ctf_8_vs_8", 16),
        ("bvr_ctf_12_vs_12", 24),
        ("bvr_ctf_32_vs_32", 64),
        ("bvr_ctf_100_vs_100", 200),
        ("waypoint_64_agent", 64),
        ("waypoint_200_agent", 200),
    ]
    for name, expected_agents in cases:
        env = make_scenario(name)
        assert env.n_agents == expected_agents
        assert env.local_aircraft_capacity == 8
        assert env.max_agent_in_vec_obs == min(expected_agents, 9)


def test_builtin_reward_defaults_are_sparse_and_event_driven():
    """Canonical tasks avoid dense per-step shaping by default."""
    wvr = make_scenario("wvr_4_vs_4")
    bvr = make_scenario("bvr_4_vs_4")
    ctf = make_scenario("bvr_ctf_4_vs_4")
    waypoint = make_scenario("waypoint_formation")

    for env in (wvr, bvr, ctf):
        assert env.reward_detection == 0
        assert env.reward_damage == 0
        assert env.reward_idle == 0
    assert bvr.reward_missile_fire == 0
    assert bvr.reward_missile_miss == 0
    assert ctf.reward_missile_fire == 0
    assert ctf.reward_missile_miss == 0
    assert waypoint.reward_step == 0
