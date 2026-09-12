"""Independent behavioral oracles for finite-capacity combat paths."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from aerojax.base_env import _pairwise_agent_geometry
from tests.bvr_helpers import make_bvr_env, make_bvr_state
from tests.helpers import make_env, make_state


def _dense_wvr_track(ids: jax.Array, quality: jax.Array, n_agents: int) -> jax.Array:
    """Expand observer-major finite WVR lock files to legacy target/observer form."""
    out = np.zeros((n_agents, n_agents), dtype=np.float32)
    ids_np = np.asarray(ids)
    quality_np = np.asarray(quality)
    for observer in range(n_agents):
        for slot, target in enumerate(ids_np[observer]):
            if target >= 0:
                out[target, observer] = quality_np[observer, slot]
    return jnp.asarray(out)


def _dense_wvr_oracle(
    env,
    agent_state: dict,
    previous_track: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Reproduce the original dense deterministic WVR sensing/lock equations."""
    geometry = _pairwise_agent_geometry(agent_state)
    dist_sq = geometry["dist_sq"]
    alive = agent_state["alive"] > 0
    teams = env._per_agent_team
    pair_valid = (
        (teams[:, None] != teams[None, :])
        & alive[:, None]
        & alive[None, :]
    )
    in_view = (
        (jnp.abs(geometry["yaw_error"]) <= env.cone_horizontal_angle / 2)
        & (jnp.abs(geometry["pitch_error"]) <= env.cone_vertical_angle / 2)
    )
    in_damage = (
        (jnp.abs(geometry["yaw_error"]) <= env.damage_cone_horizontal_angle / 2)
        & (jnp.abs(geometry["pitch_error"]) <= env.damage_cone_vertical_angle / 2)
    )
    detected = pair_valid & (
        (dist_sq < env.very_close_cone_depth)
        | ((dist_sq / env.view_range_sq <= 1.0) & in_view)
    )
    locked = detected & (dist_sq / env.damage_range_sq <= 1.0) & in_damage
    track = jnp.where(locked, previous_track + env.time_delta, 0.0)
    damage_multiplier = jnp.where(
        locked,
        jnp.clip(track, env.min_tracking_time, env.max_tracking_time)
        - env.min_tracking_time,
        0.0,
    )
    detected_count = jnp.sum(detected, axis=0).astype(jnp.float32)
    detected_by = jnp.sum(detected, axis=1).astype(jnp.float32)
    damage_received = jnp.sum(damage_multiplier, axis=1)
    damage_dealt = jnp.sum(damage_multiplier, axis=0)
    return track, detected_count, detected_by, damage_received, damage_dealt


def test_wvr_finite_scan_matches_dense_combat_oracle_when_capacity_does_not_bind() -> None:
    """Tiled finite WVR files must preserve exact small-N sensing and damage semantics."""
    teams = jnp.asarray([0, 0, 0, 1, 1, 1], dtype=jnp.int32)
    env = make_env(
        n_agents=6,
        per_agent_team=teams,
        local_aircraft_capacity=8,
        local_track_capacity=8,
        interaction_tile_size=2,
        cone_depth=20.0,
        damage_cone_depth=20.0,
        cone_horizontal_angle=jnp.pi,
        cone_vertical_angle=0.5 * jnp.pi,
        damage_cone_horizontal_angle=jnp.pi,
        damage_cone_vertical_angle=0.5 * jnp.pi,
        healing_per_second=0.0,
    )
    agent_state = make_state(
        env,
        x=[10.0, 11.0, 12.0, 18.0, 19.0, 20.0],
        y=[10.0, 10.3, 9.7, 10.0, 10.2, 9.8],
        z=[5.0, 5.1, 4.9, 5.0, 5.1, 4.9],
        heading=[0.0, 0.0, 0.0, jnp.pi, jnp.pi, jnp.pi],
        alive=[1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        health=[1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
    )[0]

    track_ids = agent_state["tracked_ids"]
    track_file = agent_state["tracked"]
    dense_track = jnp.zeros((env.n_agents, env.n_agents), dtype=jnp.float32)
    for iteration in range(5):
        expected = _dense_wvr_oracle(env, agent_state, dense_track)
        result = env._scan_combat_interactions(
            agent_state,
            track_ids,
            track_file,
            jax.random.key(100 + iteration),
        )
        _, _, track_ids, track_file, detected_count, detected_by, damage_received, damage_dealt = (
            result
        )
        actual_dense_track = _dense_wvr_track(track_ids, track_file, env.n_agents)
        np.testing.assert_allclose(
            np.asarray(actual_dense_track), np.asarray(expected[0]), rtol=2e-5, atol=2e-7
        )
        np.testing.assert_array_equal(np.asarray(detected_count), np.asarray(expected[1]))
        np.testing.assert_array_equal(np.asarray(detected_by), np.asarray(expected[2]))
        np.testing.assert_allclose(
            np.asarray(damage_received), np.asarray(expected[3]), rtol=2e-5, atol=2e-7
        )
        np.testing.assert_allclose(
            np.asarray(damage_dealt), np.asarray(expected[4]), rtol=2e-5, atol=2e-7
        )
        dense_track = expected[0]


def test_bvr_fused_datalink_matches_dense_teammate_union_when_capacity_does_not_bind() -> None:
    """Finite BVR fusion must equal direct plus in-range teammate tracks at small N."""
    teams = jnp.asarray([0, 0, 0, 1, 1, 1], dtype=jnp.int32)
    env = make_bvr_env(
        n_agents=6,
        per_agent_team=teams,
        max_radar_tracks=8,
        max_fused_contacts=8,
        datalink_range=10.0,
        interaction_tile_size=2,
    )
    track_ids = jnp.full((6, env.max_radar_tracks), -1, dtype=jnp.int32)
    quality = jnp.zeros((6, env.max_radar_tracks), dtype=jnp.float32)
    assignments = ((0, 3), (1, 4), (2, 5), (3, 0), (4, 1), (5, 2))
    for observer, target in assignments:
        track_ids = track_ids.at[observer, 0].set(target)
        quality = quality.at[observer, 0].set(0.9)

    agent_state, _, bvr_state = make_bvr_state(
        env,
        x=[10.0, 14.0, 35.0, 70.0, 74.0, 95.0],
        y=[10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
        z=[5.0] * 6,
        heading=[0.0, 0.0, 0.0, jnp.pi, jnp.pi, jnp.pi],
        bvr_overrides={"radar_track_ids": track_ids, "radar_track": quality},
    )
    fused_ids, _, fused_valid = env._fused_contact_file(agent_state, bvr_state)

    x = np.asarray(agent_state["x"])
    y = np.asarray(agent_state["y"])
    z = np.asarray(agent_state["z"])
    alive = np.asarray(agent_state["alive"]) > 0
    ids_np = np.asarray(track_ids)
    quality_np = np.asarray(quality)
    fused_ids_np = np.asarray(fused_ids)
    fused_valid_np = np.asarray(fused_valid)
    teams_np = np.asarray(teams)

    for observer in range(env.n_agents):
        expected: set[int] = set()
        contributors = [observer]
        for friend in range(env.n_agents):
            if friend == observer or teams_np[friend] != teams_np[observer] or not alive[friend]:
                continue
            distance = np.sqrt(
                (x[friend] - x[observer]) ** 2
                + (y[friend] - y[observer]) ** 2
                + (z[friend] - z[observer]) ** 2
            )
            if distance <= env.datalink_range:
                contributors.append(friend)
        for contributor in contributors:
            for slot, target in enumerate(ids_np[contributor]):
                if target >= 0 and quality_np[contributor, slot] >= env.min_launch_track_quality:
                    expected.add(int(target))

        actual = set(fused_ids_np[observer][fused_valid_np[observer]].tolist())
        assert actual == expected
