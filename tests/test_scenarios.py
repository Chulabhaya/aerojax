"""Scenario registry and ScenarioBuilder tests."""

from __future__ import annotations

import jax.numpy as jnp

from aerojax import ScenarioBuilder, list_scenarios, make_scenario


def test_builtin_scenario_registry_is_populated_and_unique():
    scenarios = list_scenarios()
    assert scenarios
    assert len(scenarios) == len(set(scenarios))


def test_representative_builtin_scenarios_construct_successfully():
    representative_names = [
        "identical_1_vs_1_fobs_vec_maps_cont",
        "waypoint_5_vs_3_pobs_vec_void_cont",
        "special_5_vs_1_pobs_vec_maps_cont",
    ]

    for name in representative_names:
        env = make_scenario(name)
        assert env.n_agents == env._per_agent_team.shape[0]
        assert env.obs_var_count == env.observation_space.shape[0]
        assert env.n_agents_team0 + env.n_agents_team1 == env.n_agents


def test_scenario_map_suffixes_select_expected_map_sets():
    void_env = make_scenario("identical_2_vs_2_pobs_vec_void_cont")
    maps_env = make_scenario("identical_2_vs_2_pobs_vec_maps_cont")

    assert void_env._maps_names == "empty"
    assert maps_env._maps_names == "all"
    assert void_env.obs_var_obstacle_count == 0
    assert maps_env.obs_var_obstacle_count > 0


def test_scenario_builder_remaps_arbitrary_type_ids_to_dense_one_hot_indices():
    builder = ScenarioBuilder()
    builder.add(team=0, type=7)
    builder.add(team=0, type=42)
    builder.add(team=1, type=7)
    env = builder.make(use_stochastic_obs=False, use_stochastic_comm=False)

    assert env._num_agent_types == 2
    assert jnp.array_equal(env._per_agent_type, jnp.array([0, 1, 0], dtype=jnp.int32))

