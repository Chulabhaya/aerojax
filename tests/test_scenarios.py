"""Scenario composition, constructor precedence, and map coordinates."""

import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import ScenarioBuilder
from aerojax.builtin_maps import flip_start_pos, get_builtin_maps


def test_heterogeneous_aircraft_retain_order_and_dense_type_encoding():
    builder = ScenarioBuilder()
    builder.add_type(0, "more_health")
    builder.add_type(0, "more_range")
    builder.add_type(1, "faster")
    builder.add_type(1, "more_health")
    env = builder.make()

    np.testing.assert_array_equal(env.teams, [0, 0, 1, 1])
    np.testing.assert_array_equal(env._per_agent_type, [2, 0, 1, 2])
    np.testing.assert_array_equal(env._per_agent_max_health, [3, 0.5, 1, 3])
    np.testing.assert_array_equal(env._per_agent_range, [1, 2, 1, 1])
    np.testing.assert_array_equal(env._per_agent_thrust, [1, 1, 2, 1])
    assert env._num_agent_types == 3
    assert env._per_agent_max_health.dtype == jnp.float32
    assert env._per_agent_thrust.dtype == jnp.int32


def test_constructor_override_precedence_and_builder_reuse():
    builder = ScenarioBuilder.from_config(
        {
            "team_0": {"default": 2},
            "team_1": {"hider": 1},
            "map": "four_rooms",
            "map_size": (30, 40),
            "kwargs": {"maps": "empty", "limit_x": 25, "max_episode_length": 100},
        }
    )
    generated = builder.get_kwargs()
    assert generated["maps"] == "four_rooms"
    assert generated["limit_x"] == 30

    env = builder.make(max_episode_length=50, limit_y=35)
    assert env.limits == (25, 35, 15)
    assert env._maps_names == "empty"
    assert env.max_episode_length == 50
    np.testing.assert_array_equal(env.teams, [0, 0, 1])
    np.testing.assert_array_equal(env._per_agent_damage_range, [1, 1, 0])
    np.testing.assert_array_equal(env._per_agent_idle_reward, [0, 0, 1])

    repeated = builder.make()
    assert repeated.limits == (25, 40, 15)
    assert repeated.max_episode_length == 100


def test_unknown_aircraft_preset_is_rejected_without_adding_an_aircraft():
    builder = ScenarioBuilder()
    with pytest.raises(ValueError, match="Unknown agent type"):
        builder.add_type(0, "unknown")
    assert builder.get_kwargs()["n_agents"] == 0


def test_map_scaling_changes_xy_without_scaling_altitude_or_heading():
    reference = get_builtin_maps("all", (10, 10, 15))
    resized = get_builtin_maps("all", (20, 30, 25))
    scale = jnp.array([2, 3, 2, 3])
    for name in ("boxes", "start_pos_team_a", "start_pos_team_b"):
        np.testing.assert_allclose(resized[name], reference[name] * scale, rtol=1e-6)
    for name in (
        "start_height_team_a",
        "start_height_team_b",
        "start_heading_a",
        "start_heading_b",
    ):
        np.testing.assert_array_equal(resized[name], reference[name])
    assert resized["boxes"].shape == (8, 4, 4)


def test_flipped_spawn_swaps_xy_and_heading_without_mutating_the_input():
    source = {
        "start_pos_team_a": jnp.array([1, 2, 3, 4]),
        "start_pos_team_b": jnp.array([5, 6, 7, 8]),
        "start_heading_team_a": jnp.array([0, 1]),
        "start_heading_team_b": jnp.array([2, 3]),
        "start_height_team_a": jnp.array([7, 8]),
        "start_height_team_b": jnp.array([9, 10]),
    }
    flipped = flip_start_pos(source)
    assert flipped is not source
    np.testing.assert_array_equal(source["start_pos_team_a"], [1, 2, 3, 4])
    for field in ("start_pos", "start_heading"):
        np.testing.assert_array_equal(flipped[f"{field}_team_a"], source[f"{field}_team_b"])
        np.testing.assert_array_equal(flipped[f"{field}_team_b"], source[f"{field}_team_a"])
    for team in ("a", "b"):
        np.testing.assert_array_equal(
            flipped[f"start_height_team_{team}"], source[f"start_height_team_{team}"]
        )
