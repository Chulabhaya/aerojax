"""Regression tests for semantics-preserving hot-path optimizations."""

import jax.numpy as jnp
import numpy as np

from aerojax.base_env import _pairwise_agent_geometry
from tests.bvr_helpers import make_bvr_env, make_bvr_state
from tests.helpers import make_env, make_state


def test_wvr_pairwise_geometry_reuses_legacy_collision_deltas_exactly() -> None:
    """The shared geometry deltas must match the former inline collision calculation."""
    env = make_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
    )
    agent_state, _ = make_state(
        env,
        x=[1.0, 2.25, 4.5, 8.0],
        y=[3.0, 3.75, 2.0, 9.0],
        z=[4.0, 4.1, 5.2, 6.3],
        heading=[0.1, -0.4, 1.1, -2.0],
        pitch=[0.05, -0.07, 0.2, -0.15],
    )

    x, y, z = agent_state["x"], agent_state["y"], agent_state["z"]
    legacy_dx = x[:, None] - x[None, :]
    legacy_dy = y[:, None] - y[None, :]
    legacy_dz = z[:, None] - z[None, :]
    legacy_distance = jnp.sqrt(
        jnp.maximum(legacy_dx * legacy_dx + legacy_dy * legacy_dy + legacy_dz * legacy_dz, 0.0)
    )

    geometry = _pairwise_agent_geometry(agent_state)

    np.testing.assert_array_equal(np.asarray(geometry["dx"]), np.asarray(legacy_dx))
    np.testing.assert_array_equal(np.asarray(geometry["dy"]), np.asarray(legacy_dy))
    np.testing.assert_array_equal(np.asarray(geometry["dz"]), np.asarray(legacy_dz))
    np.testing.assert_array_equal(np.asarray(geometry["distance"]), np.asarray(legacy_distance))


def test_bvr_cached_geometry_radar_track_is_bitwise_equivalent() -> None:
    """Supplying already-computed LOS geometry must not change radar-track values."""
    env = make_bvr_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        radar_range=100.0,
    )
    agent_state, _, bvr_state = make_bvr_state(
        env,
        x=[10.0, 16.0, 45.0, 62.0],
        y=[12.0, 25.0, 14.0, 38.0],
        z=[5.0, 6.0, 7.0, 4.0],
        heading=[0.2, -0.8, 2.4, -2.0],
        pitch=[0.02, -0.04, 0.08, -0.1],
        radar_track=jnp.array(
            [
                [0.0, 0.0, 0.3, 0.7],
                [0.0, 0.0, 0.5, 0.1],
                [0.4, 0.8, 0.0, 0.0],
                [0.2, 0.6, 0.0, 0.0],
            ],
            dtype=jnp.float32,
        ),
    )

    legacy = env._compute_radar_track(agent_state, bvr_state["radar_track"])
    geometry = _pairwise_agent_geometry(agent_state)
    optimized = env._compute_radar_track(agent_state, bvr_state["radar_track"], geometry)

    np.testing.assert_array_equal(np.asarray(optimized), np.asarray(legacy))


def test_bvr_has_target_matches_legacy_target_selection_predicate() -> None:
    """Cheap has-target reduction must equal the predicate returned by full sorting."""
    env = make_bvr_env(
        n_agents=6,
        per_agent_team=jnp.array([0, 0, 0, 1, 1, 1], dtype=jnp.int32),
        radar_range=100.0,
        missile_launch_max_range=55.0,
    )
    radar_track = jnp.array(
        [
            [0.0, 0.0, 0.0, 0.8, 0.2, 0.9],
            [0.0, 0.0, 0.0, 0.7, 0.6, 0.1],
            [0.0, 0.0, 0.0, 0.3, 0.9, 0.4],
            [0.8, 0.2, 0.9, 0.0, 0.0, 0.0],
            [0.7, 0.6, 0.1, 0.0, 0.0, 0.0],
            [0.3, 0.9, 0.4, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    agent_state, _, _ = make_bvr_state(
        env,
        x=[5.0, 10.0, 18.0, 35.0, 52.0, 78.0],
        y=[10.0, 20.0, 30.0, 12.0, 24.0, 36.0],
        z=[5.0] * 6,
        alive=[1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        radar_track=radar_track,
    )

    _, legacy_has_target, _ = env._select_auto_targets(agent_state, radar_track)
    optimized_has_target = env._has_auto_target(agent_state, radar_track)

    np.testing.assert_array_equal(np.asarray(optimized_has_target), np.asarray(legacy_has_target))


def test_bvr_target_validity_matches_pre_refactor_formula() -> None:
    """Factored validity helper must preserve the old launch-validity expression exactly."""
    env = make_bvr_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        missile_launch_max_range=50.0,
        min_launch_track_quality=0.25,
    )
    radar_track = jnp.array(
        [
            [0.0, 0.0, 0.2, 0.9],
            [0.0, 0.0, 0.6, 0.8],
            [0.4, 0.7, 0.0, 0.0],
            [0.3, 0.1, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    agent_state, _, _ = make_bvr_state(
        env,
        x=[5.0, 12.0, 42.0, 75.0],
        y=[10.0, 18.0, 10.0, 18.0],
        z=[5.0, 5.0, 5.0, 5.0],
        alive=[1.0, 1.0, 1.0, 0.0],
    )

    dx = agent_state["x"][:, None] - agent_state["x"][None, :]
    dy = agent_state["y"][:, None] - agent_state["y"][None, :]
    dz = agent_state["z"][:, None] - agent_state["z"][None, :]
    legacy_dist_sq = dx * dx + dy * dy + dz * dz
    alive = agent_state["alive"]
    legacy_valid = (
        env._enemy_matrix
        & (alive[:, None] == 1)
        & (alive[None, :] == 1)
        & (radar_track >= env.min_launch_track_quality)
        & (legacy_dist_sq <= env.missile_launch_max_range_sq)
    )

    valid, dist_sq = env._target_validity(agent_state, radar_track)

    np.testing.assert_array_equal(np.asarray(dist_sq), np.asarray(legacy_dist_sq))
    np.testing.assert_array_equal(np.asarray(valid), np.asarray(legacy_valid))
