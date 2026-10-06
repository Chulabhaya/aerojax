"""Exactness and capacity regressions for AeroJAX locality primitives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import make_scenario
from aerojax.locality import (
    aircraft_body_basis,
    compose_local_slots,
    merge_nearest,
    merge_nearest_disjoint,
    observer_target_geometry,
    tiled_collision_mask,
    tiled_nearest_agents,
)
from tests.bvr_helpers import (
    dense_radar_track_from_file,
    dense_radar_track_step_reference,
    make_bvr_env,
    make_bvr_state,
)
from tests.helpers import dense_pairwise_agent_geometry, make_env, make_state


def test_body_basis_cardinal_axes_bank_sign_and_vertical_pitch():
    heading = jnp.array([0.0, 0.0, jnp.pi / 2.0, 0.0])
    pitch = jnp.array([0.0, 0.0, 0.0, jnp.pi / 2.0])
    roll = jnp.array([0.0, jnp.pi / 2.0, 0.0, 0.0])
    forward, left, up = aircraft_body_basis(heading, pitch, roll)
    np.testing.assert_allclose(forward, [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], atol=1e-6)
    np.testing.assert_allclose(left, [[0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, 1, 0]], atol=1e-6)
    np.testing.assert_allclose(up, [[0, 0, 1], [0, -1, 0], [0, 0, 1], [-1, 0, 0]], atol=1e-6)
    axes = jnp.stack([forward, left, up], axis=-1)
    np.testing.assert_allclose(
        jnp.swapaxes(axes, -1, -2) @ axes, jnp.broadcast_to(jnp.eye(3), (4, 3, 3)), atol=1e-6
    )
    np.testing.assert_allclose(jnp.linalg.det(axes), 1.0, atol=1e-6)


def _teams(n: int) -> jax.Array:
    half = n // 2
    return jnp.concatenate([jnp.zeros(half, dtype=jnp.int32), jnp.ones(n - half, dtype=jnp.int32)])


def test_tiled_collision_mask_matches_dense_reference_across_tile_sizes() -> None:
    """Tiling must change memory shape only, never physical collision semantics."""
    n = 17
    env = make_env(
        n_agents=n,
        per_agent_team=_teams(n),
        collision_range=0.45,
        collision_altitude=0.25,
        episode_ends_one_team_dead=False,
    )
    x = jnp.array([1.0 + 0.77 * i for i in range(n)], dtype=jnp.float32)
    y = jnp.array([2.0 + 0.31 * (i % 5) for i in range(n)], dtype=jnp.float32)
    z = jnp.array([4.0 + 0.13 * (i % 4) for i in range(n)], dtype=jnp.float32)
    x = x.at[1].set(x[0] + 0.2).at[6].set(x[5] + 0.1)
    y = y.at[1].set(y[0] + 0.1).at[6].set(y[5] + 0.1)
    z = z.at[1].set(z[0] + 0.1).at[6].set(z[5] + 0.1)
    alive = jnp.ones((n,), dtype=jnp.float32).at[6].set(0.0)
    state = make_state(env, x=x, y=y, z=z, alive=alive)[0]

    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    dz = z[:, None] - z[None, :]
    pair_valid = (alive[:, None] > 0) & (alive[None, :] > 0) & (~jnp.eye(n, dtype=bool))
    dense = jnp.any(
        (dx * dx + dy * dy < env.collision_range)
        & (jnp.abs(dz) < env.collision_altitude)
        & pair_valid,
        axis=1,
    )

    for tile_size in (1, 3, 8, 32):
        tiled = tiled_collision_mask(
            state,
            alive,
            collision_range_sq=env.collision_range,
            collision_altitude=env.collision_altitude,
            block_size=tile_size,
        )
        np.testing.assert_array_equal(np.asarray(tiled), np.asarray(dense))


def test_observer_target_geometry_matches_dense_pairwise_gathers() -> None:
    """Bounded selected-contact geometry must equal the dense pairwise oracle."""
    n = 7
    env = make_env(n_agents=n, per_agent_team=_teams(n))
    state = make_state(
        env,
        x=jnp.array([1.0, 2.1, 4.3, 7.0, 11.2, 13.7, 17.4]),
        y=jnp.array([2.0, 5.4, 1.2, 9.1, 4.8, 12.3, 6.7]),
        z=jnp.array([3.0, 4.2, 5.1, 6.4, 7.8, 8.3, 9.6]),
        heading=jnp.linspace(-1.1, 1.2, n),
        pitch=jnp.linspace(-0.35, 0.4, n),
    )[0]
    state = {**state, "roll": jnp.linspace(-0.6, 0.7, n)}
    selected = jnp.array(
        [
            [1, 3, 6],
            [0, 4, 5],
            [6, 1, 3],
            [2, 5, 0],
            [3, 6, 1],
            [4, 0, 2],
            [5, 2, 4],
        ],
        dtype=jnp.int32,
    )
    valid = jnp.ones_like(selected, dtype=bool)
    local = observer_target_geometry(state, selected, valid)
    dense = dense_pairwise_agent_geometry(state)

    for key in (
        "dx",
        "dy",
        "dz",
        "dist_sq",
        "body_x",
        "body_y",
        "body_z",
        "yaw_error",
        "pitch_error",
    ):
        expected = jnp.take_along_axis(dense[key].T, selected, axis=1)
        np.testing.assert_allclose(
            np.asarray(local[key]), np.asarray(expected), rtol=2e-5, atol=2e-7
        )


@pytest.mark.parametrize("relation", ["friendly", "hostile"])
@pytest.mark.parametrize("tile_size", [1, 4, 32])
def test_tiled_nearest_agents_matches_dense_reference(relation: str, tile_size: int) -> None:
    """Nearest-contact tiling must equal dense stable ranking."""
    n = 13
    teams = jnp.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1], dtype=jnp.int32)
    env = make_env(n_agents=n, per_agent_team=teams)
    state = make_state(
        env,
        x=jnp.array([0.4 + 0.91 * i for i in range(n)]),
        y=jnp.array([0.2 + 0.17 * (i * i % 11) for i in range(n)]),
        z=jnp.array([3.0 + 0.07 * i for i in range(n)]),
        alive=jnp.ones(n).at[8].set(0.0),
    )[0]
    capacity = 4
    max_range = 7.5

    ids, distances, valid = tiled_nearest_agents(
        state,
        teams,
        capacity=capacity,
        block_size=tile_size,
        relation=relation,
        max_range=max_range,
    )

    x, y, z = state["x"], state["y"], state["z"]
    dist_sq = (
        (x[:, None] - x[None, :]) ** 2
        + (y[:, None] - y[None, :]) ** 2
        + (z[:, None] - z[None, :]) ** 2
    )
    alive = state["alive"] > 0
    relation_ok = (
        teams[:, None] == teams[None, :]
        if relation == "friendly"
        else teams[:, None] != teams[None, :]
    )
    dense_valid = (
        relation_ok
        & alive[:, None]
        & alive[None, :]
        & (~jnp.eye(n, dtype=bool))
        & (dist_sq <= max_range * max_range)
    )
    rank = jnp.where(dense_valid, dist_sq, jnp.inf)
    order = jnp.argsort(rank, axis=1, stable=True)[:, :capacity]
    expected_valid = jnp.take_along_axis(dense_valid, order, axis=1)
    expected_dist = jnp.take_along_axis(rank, order, axis=1)
    expected_ids = jnp.where(expected_valid, order, -1)

    np.testing.assert_array_equal(np.asarray(ids), np.asarray(expected_ids))
    np.testing.assert_array_equal(np.asarray(valid), np.asarray(expected_valid))
    np.testing.assert_allclose(
        np.asarray(distances), np.asarray(expected_dist), rtol=2e-5, atol=2e-7
    )


@pytest.mark.parametrize("capacity", [0, 1, 4, 8])
def test_disjoint_merge_matches_generic_stable_merge(capacity: int) -> None:
    """Disjoint tile fast path preserves nearest-contact tie semantics."""
    n, block = 5, 17
    for seed in range(4):
        key = jax.random.PRNGKey(seed)
        k1, k2 = jax.random.split(key)
        ids = jnp.tile(jnp.arange(capacity, dtype=jnp.int32), (n, 1))
        dist = jax.random.randint(key, (n, capacity), 0, 5).astype(jnp.float32)
        valid = jnp.ones((n, capacity), dtype=bool)
        new_ids = jnp.tile(jnp.arange(100, 100 + block, dtype=jnp.int32), (n, 1))
        new_dist = jax.random.randint(k1, (n, block), 0, 5).astype(jnp.float32)
        new_valid = jax.random.bernoulli(k2, 0.7, (n, block))
        reference = merge_nearest(ids, dist, valid, new_ids, new_dist, new_valid, capacity)
        actual = merge_nearest_disjoint(ids, dist, valid, new_ids, new_dist, new_valid, capacity)
        for expected, observed in zip(reference, actual, strict=True):
            np.testing.assert_array_equal(np.asarray(observed), np.asarray(expected))


@pytest.mark.parametrize("capacity", [0, 1, 4, 8])
def test_generic_merge_linear_dedup_matches_pairwise_reference(capacity: int) -> None:
    """Linear-memory dedup keeps the deterministic first-valid-ID rule exactly."""

    def reference(ids, dist, valid, new_ids, new_dist, new_valid):
        if capacity <= 0:
            return ids[:, :0], dist[:, :0], valid[:, :0]
        all_ids = jnp.concatenate([ids, new_ids], axis=1)
        all_dist = jnp.concatenate([dist, new_dist], axis=1)
        all_valid = jnp.concatenate([valid, new_valid], axis=1)
        width = all_ids.shape[1]
        positions = jnp.arange(width)
        same = all_ids[:, :, None] == all_ids[:, None, :]
        earlier = positions[None, None, :] < positions[None, :, None]
        duplicate = jnp.any(same & earlier & all_valid[:, None, :], axis=2)
        all_valid = all_valid & (~duplicate) & (all_ids >= 0)
        rank = jnp.where(all_valid, all_dist, jnp.inf)
        order = jnp.argsort(rank, axis=1, stable=True)[:, :capacity]
        out_valid = jnp.take_along_axis(all_valid, order, axis=1)
        return (
            jnp.where(out_valid, jnp.take_along_axis(all_ids, order, axis=1), -1),
            jnp.take_along_axis(rank, order, axis=1),
            out_valid,
        )

    n, width = 6, 64
    for seed in range(6):
        key = jax.random.PRNGKey(seed)
        k0, k1, k2, k3 = jax.random.split(key, 4)
        ids = jax.random.randint(k0, (n, capacity), 0, 16, dtype=jnp.int32)
        dist = jax.random.randint(k1, (n, capacity), 0, 7).astype(jnp.float32)
        valid = jax.random.bernoulli(k2, 0.8, (n, capacity))
        new_ids = jax.random.randint(k1, (n, width), 0, 16, dtype=jnp.int32)
        new_dist = jax.random.randint(k2, (n, width), 0, 7).astype(jnp.float32)
        new_valid = jax.random.bernoulli(k3, 0.7, (n, width))
        expected = reference(ids, dist, valid, new_ids, new_dist, new_valid)
        observed = merge_nearest(ids, dist, valid, new_ids, new_dist, new_valid, capacity)
        for expected_array, observed_array in zip(expected, observed, strict=True):
            np.testing.assert_array_equal(np.asarray(observed_array), np.asarray(expected_array))


def test_compose_local_slots_balances_and_backfills_capacity() -> None:
    """The 8-other schema prefers 4+4 and backfills when a category is scarce."""
    ego = jnp.array([0], dtype=jnp.int32)
    hostile_ids = jnp.array([[10, 11, 12, 13, 14, 15, 16, 17]], dtype=jnp.int32)
    friendly_ids = jnp.array([[20, 21, 22, 23, 24, 25, 26, 27]], dtype=jnp.int32)
    full = jnp.ones((1, 8), dtype=bool)

    ids, valid = compose_local_slots(
        ego,
        hostile_ids,
        full,
        friendly_ids,
        full,
        other_capacity=8,
        total_slots=9,
    )
    np.testing.assert_array_equal(np.asarray(ids[0]), np.array([0, 10, 11, 12, 13, 20, 21, 22, 23]))
    assert np.all(np.asarray(valid[0]))

    scarce_friends = jnp.array([[True, False, False, False, False, False, False, False]])
    ids, valid = compose_local_slots(
        ego,
        hostile_ids,
        full,
        friendly_ids,
        scarce_friends,
        other_capacity=8,
        total_slots=9,
    )
    selected = np.asarray(ids[0, 1:])[np.asarray(valid[0, 1:])]
    assert len(selected) == 8
    assert 20 in selected
    assert len(set(selected.tolist())) == 8
    assert sum(int(v) in set(range(10, 18)) for v in selected) == 7


def test_bvr_finite_radar_matches_dense_oracle_when_capacity_does_not_bind() -> None:
    """Finite radar integration must equal dense radar while all hostile tracks fit."""
    n = 6
    teams = jnp.array([0, 0, 0, 1, 1, 1], dtype=jnp.int32)
    env = make_bvr_env(
        n_agents=n,
        per_agent_team=teams,
        max_radar_tracks=8,
        radar_range=100.0,
        radar_horizontal_angle=jnp.pi,
        radar_vertical_angle=0.5 * jnp.pi,
        radar_track_gain=1.7,
        radar_track_decay=0.4,
    )
    agent_state, _, bvr_state = make_bvr_state(
        env,
        x=[10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
        y=[10.0] * n,
        z=[5.0] * n,
        heading=[0.0, 0.0, 0.0, jnp.pi, jnp.pi, jnp.pi],
    )

    dense1 = dense_radar_track_step_reference(
        env, agent_state, jnp.zeros((n, n), dtype=jnp.float32)
    )
    finite1 = env._update_radar_track_file(agent_state, bvr_state)
    reconstructed1 = dense_radar_track_from_file(env, finite1)
    np.testing.assert_allclose(np.asarray(reconstructed1), np.asarray(dense1), rtol=2e-5, atol=2e-7)

    dense2 = dense_radar_track_step_reference(env, agent_state, dense1)
    finite2 = env._update_radar_track_file(agent_state, finite1)
    reconstructed2 = dense_radar_track_from_file(env, finite2)
    np.testing.assert_allclose(np.asarray(reconstructed2), np.asarray(dense2), rtol=2e-5, atol=2e-7)


def test_bvr_radar_capacity_retains_nearest_eight_simultaneous_contacts() -> None:
    """When >8 contacts are visible, the finite track file enforces its cap."""
    n = 12
    teams = jnp.array([0] + [1] * 11, dtype=jnp.int32)
    env = make_bvr_env(
        n_agents=n,
        per_agent_team=teams,
        max_radar_tracks=8,
        radar_range=100.0,
        radar_horizontal_angle=jnp.pi,
        radar_vertical_angle=0.5 * jnp.pi,
        radar_track_gain=10.0,
    )
    agent_state, _, bvr_state = make_bvr_state(
        env,
        x=[5.0] + [6.0 + i for i in range(11)],
        y=[10.0] * n,
        z=[5.0] * n,
        heading=[0.0] + [jnp.pi] * 11,
    )
    updated = env._update_radar_track_file(agent_state, bvr_state)
    valid = updated["radar_track_ids"][0] >= 0
    ids = np.asarray(updated["radar_track_ids"][0])[np.asarray(valid)]
    np.testing.assert_array_equal(ids, np.arange(1, 9))
    assert int(np.sum(np.asarray(valid))) == 8


def test_inbound_missile_file_matches_nearest_hostile_reference() -> None:
    """Inbound selection must retain the nearest hostile missiles only."""
    env = make_bvr_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        missiles_per_agent=2,
        max_inbound_missiles_in_obs=4,
    )
    agent_state, _, bvr_state = make_bvr_state(
        env,
        x=[10.0, 20.0, 30.0, 40.0],
        y=[10.0] * 4,
        z=[5.0] * 4,
    )
    hostile_ids = jnp.array([4, 5, 6, 7], dtype=jnp.int32)
    hostile_ranges = jnp.array([4.0, 1.0, 3.0, 2.0], dtype=jnp.float32)
    missile_alive = bvr_state["missile_alive"].at[hostile_ids].set(True).at[0].set(True)
    missile_target = bvr_state["missile_target"].at[hostile_ids].set(0).at[0].set(0)
    missile_x = (
        bvr_state["missile_x"]
        .at[hostile_ids]
        .set(agent_state["x"][0] + hostile_ranges)
        .at[0]
        .set(agent_state["x"][0] + 0.1)
    )
    missile_y = (
        bvr_state["missile_y"]
        .at[hostile_ids]
        .set(agent_state["y"][0])
        .at[0]
        .set(agent_state["y"][0])
    )
    missile_z = (
        bvr_state["missile_z"]
        .at[hostile_ids]
        .set(agent_state["z"][0])
        .at[0]
        .set(agent_state["z"][0])
    )
    bvr_state = {
        **bvr_state,
        "missile_alive": missile_alive,
        "missile_target": missile_target,
        "missile_x": missile_x,
        "missile_y": missile_y,
        "missile_z": missile_z,
    }

    ids, range_sq, valid = env._inbound_missile_file(agent_state, bvr_state)
    selected = np.asarray(ids[0])[np.asarray(valid[0])]
    selected_range_sq = np.asarray(range_sq[0])[np.asarray(valid[0])]
    np.testing.assert_array_equal(selected, np.array([5, 7, 6, 4]))
    np.testing.assert_allclose(selected_range_sq, np.array([1.0, 4.0, 9.0, 16.0]))
    assert 0 not in selected


def test_inbound_missile_file_preserves_stable_equal_range_ordering() -> None:
    """Equal-range inbound missiles retain ascending missile-ID tie semantics."""
    env = make_bvr_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        missiles_per_agent=3,
        max_inbound_missiles_in_obs=4,
    )
    agent_state, _, bvr_state = make_bvr_state(
        env,
        x=[10.0, 20.0, 30.0, 40.0],
        y=[10.0] * 4,
        z=[5.0] * 4,
    )

    # Team-1 missile slots 6..11 are hostile to aircraft 0. Give five of them
    # identical ranges so the retained four must use the historical stable ID order.
    hostile_ids = jnp.array([6, 7, 8, 9, 10], dtype=jnp.int32)
    missile_alive = bvr_state["missile_alive"].at[hostile_ids].set(True)
    missile_target = bvr_state["missile_target"].at[hostile_ids].set(0)
    missile_x = bvr_state["missile_x"].at[hostile_ids].set(agent_state["x"][0] + 2.0)
    missile_y = bvr_state["missile_y"].at[hostile_ids].set(agent_state["y"][0])
    missile_z = bvr_state["missile_z"].at[hostile_ids].set(agent_state["z"][0])
    bvr_state = {
        **bvr_state,
        "missile_alive": missile_alive,
        "missile_target": missile_target,
        "missile_x": missile_x,
        "missile_y": missile_y,
        "missile_z": missile_z,
    }

    ids, range_sq, valid = env._inbound_missile_file(agent_state, bvr_state)
    np.testing.assert_array_equal(np.asarray(ids[0]), np.array([6, 7, 8, 9]))
    np.testing.assert_allclose(np.asarray(range_sq[0]), np.full(4, 4.0))
    np.testing.assert_array_equal(np.asarray(valid[0]), np.ones(4, dtype=bool))


def test_wvr_scans_all_hostiles_while_persisting_only_eight_files() -> None:
    """Physical sensing counts all targets even when contact/lock files are full."""
    n = 12
    teams = jnp.array([0] + [1] * 11, dtype=jnp.int32)
    env = make_env(
        n_agents=n,
        per_agent_team=teams,
        local_aircraft_capacity=8,
        local_track_capacity=8,
        cone_depth=20.0,
        damage_cone_depth=20.0,
        cone_horizontal_angle=jnp.pi,
        cone_vertical_angle=0.5 * jnp.pi,
        damage_cone_horizontal_angle=jnp.pi,
        damage_cone_vertical_angle=0.5 * jnp.pi,
        use_stochastic_obs=False,
        collision_range=0.01,
    )
    state = make_state(
        env,
        x=[5.0] + [6.0 + i for i in range(11)],
        y=[10.0] * n,
        z=[5.0] * n,
        heading=[0.0] + [jnp.pi] * 11,
    )[0]
    result = env._scan_combat_interactions(
        state,
        state["tracked_ids"],
        state["tracked"],
        jax.random.key(9),
    )
    direct_ids, direct_valid, track_ids, track_time, detected_count, *_ = result

    assert float(detected_count[0]) == 11.0
    assert int(jnp.sum(direct_valid[0])) == 8
    np.testing.assert_array_equal(
        np.asarray(direct_ids[0])[np.asarray(direct_valid[0])], np.arange(1, 9)
    )
    track_valid = track_ids[0] >= 0
    assert int(jnp.sum(track_valid)) == 8
    np.testing.assert_array_equal(
        np.asarray(track_ids[0])[np.asarray(track_valid)], np.arange(1, 9)
    )
    assert np.all(np.asarray(track_time[0])[np.asarray(track_valid)] > 0.0)


def test_large_environments_do_not_cache_dense_agent_pair_arrays() -> None:
    """Large task objects must not retain static N x N aircraft-pair arrays."""
    for name in (
        "wvr_128_vs_128",
        "bvr_128_vs_128",
        "bvr_ctf_128_vs_128",
        "waypoint_128_agent",
    ):
        env = make_scenario(name, use_stochastic_obs=False, use_stochastic_comm=False)
        n = env.n_agents
        dense_attrs = [
            attr
            for attr, value in vars(env).items()
            if getattr(value, "shape", None) is not None and tuple(value.shape) == (n, n)
        ]
        assert dense_attrs == [], (name, dense_attrs)


def test_bvr_track_count_normalization_preserves_small_n_semantics() -> None:
    """A full finite radar file keeps the expected all-other-aircraft fraction."""
    n = 4
    teams = jnp.array([0, 1, 1, 1], dtype=jnp.int32)
    env = make_bvr_env(
        n_agents=n,
        per_agent_team=teams,
        max_radar_tracks=8,
        radar_range=100.0,
        radar_horizontal_angle=jnp.pi,
        radar_vertical_angle=0.5 * jnp.pi,
    )
    agent_state, map_state, bvr_state = make_bvr_state(
        env,
        x=[10.0, 20.0, 21.0, 22.0],
        y=[10.0] * n,
        z=[5.0] * n,
        heading=[0.0, jnp.pi, jnp.pi, jnp.pi],
    )
    ids = bvr_state["radar_track_ids"].at[0, :3].set(jnp.array([1, 2, 3]))
    quality = bvr_state["radar_track"].at[0, :3].set(1.0)
    bvr_state = {
        **bvr_state,
        "radar_track_ids": ids,
        "radar_track": quality,
        "radar_fresh": ids >= 0,
    }
    obs = env._build_observations((agent_state, map_state, bvr_state))
    row_width = 8 + env._num_agent_types
    bvr_ego_start = env.max_agent_in_vec_obs * row_width + env.obs_var_ego_count
    np.testing.assert_allclose(
        np.asarray(obs[0, bvr_ego_start + 2]),
        np.asarray(1.0),
        rtol=2e-5,
        atol=2e-7,
    )
