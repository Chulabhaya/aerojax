"""Detailed tests for 3D sensor, observation, damage, and collision geometry."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax.policies import WVRHeuristicPolicy
from tests.helpers import agent_feature_rows, make_env, make_state, wvr_track_quality


@pytest.mark.parametrize("tile_size", [1, 3])
def test_heterogeneous_sensor_and_weapon_ranges_belong_to_the_observer(tile_size):
    """Asymmetric reciprocal ranges catch observer/target-axis mixups, including padding."""
    for sensor, weapon, expected_seen, expected_locked in [
        ([2.0, 1.0], [1.0, 1.0], [True, False], [False, False]),
        ([2.0, 2.0], [1.0, 2.0], [True, True], [False, True]),
    ]:
        env = make_env(
            cone_depth=2.0,
            damage_cone_depth=2.0,
            per_agent_range=jnp.asarray(sensor),
            per_agent_damage_range=jnp.asarray(weapon),
            interaction_tile_size=tile_size,
        )
        agents = make_state(env, x=[5.0, 8.0], y=[5.0, 5.0], z=[5.0, 5.0], heading=[0.0, jnp.pi])[0]
        result = jax.jit(env._scan_combat_interactions)(
            agents, agents["tracked_ids"], agents["tracked"], jax.random.PRNGKey(0)
        )
        np.testing.assert_array_equal(jnp.any(result[1], axis=1), expected_seen)
        np.testing.assert_array_equal(jnp.any(result[2] >= 0, axis=1), expected_locked)


def test_simultaneous_damage_clears_dead_contacts_and_locks_before_communication():
    """Mutual kills resolve simultaneously, then surviving teammates see no dead hostile."""
    env = make_env(
        n_agents=3,
        per_agent_team=jnp.array([0, 1, 0]),
        cone_depth=6.0,
        cone_horizontal_angle=jnp.deg2rad(20.0),
        damage_cone_depth=6.0,
        damage_cone_horizontal_angle=jnp.deg2rad(20.0),
        min_tracking_time=0.0,
        max_tracking_time=1.0,
        damage_per_second=200.0,
        healing_per_second=0.0,
        collision_range=0.01,
        communication_range=10.0,
    )
    state = make_state(
        env,
        x=[5.0, 7.0, 5.0],
        y=[5.0, 5.0, 7.0],
        z=[5.0, 5.0, 5.0],
        heading=[0.0, jnp.pi, 0.0],
    )
    obs, next_state, _, dones, _ = jax.jit(env.step)(
        state, jnp.zeros((3, 3)), jax.random.PRNGKey(0)
    )
    agents = next_state[0]
    np.testing.assert_array_equal(dones, [True, True, False])
    assert not bool(jnp.any(agents["contact_valid"]))
    assert bool(jnp.all(agents["contact_ids"] == -1))
    assert bool(jnp.all(agents["tracked_ids"] == -1))
    assert bool(jnp.all(agents["tracked"] == 0.0))
    rows = agent_feature_rows(env, obs[2])
    assert not bool(jnp.any((rows[:, 0] > 0) & (rows[:, 1] == 0)))


def _visible_to_agent0(env, state):
    """Return whether agent 0 observes agent 1 after one deterministic WVR step."""
    obs, next_state, reward, dones, done = env.step(
        state, jnp.zeros((env.n_agents, 3), dtype=jnp.float32), jax.random.PRNGKey(123)
    )
    rows = agent_feature_rows(env, obs[0])
    return bool(rows[1, 0]), obs, next_state, reward, dones, done


def test_view_cone_horizontal_boundary_uses_inclusive_half_angle():
    half_angle = jnp.deg2rad(20.0)
    eps = jnp.deg2rad(0.25)
    env = make_env(
        cone_depth=6.0,
        cone_horizontal_angle=2.0 * half_angle,
        cone_vertical_angle=jnp.deg2rad(60.0),
        damage_cone_depth=0.01,
        collision_range=0.05,
    )
    env.time_delta = 0.0
    r = 3.0

    inside = make_state(
        env,
        x=[5.0, 5.0 + r * jnp.cos(half_angle - eps)],
        y=[5.0, 5.0 + r * jnp.sin(half_angle - eps)],
        z=[5.0, 5.0],
        heading=[0.0, 0.0],
    )
    outside = make_state(
        env,
        x=[5.0, 5.0 + r * jnp.cos(half_angle + eps)],
        y=[5.0, 5.0 + r * jnp.sin(half_angle + eps)],
        z=[5.0, 5.0],
        heading=[0.0, 0.0],
    )

    assert _visible_to_agent0(env, inside)[0]
    assert not _visible_to_agent0(env, outside)[0]


def test_view_cone_vertical_boundary_uses_inclusive_half_angle():
    half_angle = jnp.deg2rad(15.0)
    eps = jnp.deg2rad(0.25)
    env = make_env(
        cone_depth=6.0,
        cone_horizontal_angle=jnp.deg2rad(80.0),
        cone_vertical_angle=2.0 * half_angle,
        damage_cone_depth=0.01,
        collision_range=0.05,
    )
    env.time_delta = 0.0
    r = 3.0

    inside = make_state(
        env,
        x=[5.0, 5.0 + r * jnp.cos(half_angle - eps)],
        y=[5.0, 5.0],
        z=[5.0, 5.0 + r * jnp.sin(half_angle - eps)],
        heading=[0.0, 0.0],
    )
    outside = make_state(
        env,
        x=[5.0, 5.0 + r * jnp.cos(half_angle + eps)],
        y=[5.0, 5.0],
        z=[5.0, 5.0 + r * jnp.sin(half_angle + eps)],
        heading=[0.0, 0.0],
    )

    assert _visible_to_agent0(env, inside)[0]
    assert not _visible_to_agent0(env, outside)[0]


def test_damage_cone_boundary_controls_lock_even_when_view_cone_is_wider():
    half_angle = jnp.deg2rad(10.0)
    eps = jnp.deg2rad(0.25)
    env = make_env(
        cone_depth=6.0,
        cone_horizontal_angle=jnp.deg2rad(90.0),
        cone_vertical_angle=jnp.deg2rad(90.0),
        damage_cone_depth=6.0,
        damage_cone_horizontal_angle=2.0 * half_angle,
        damage_cone_vertical_angle=jnp.deg2rad(90.0),
        min_tracking_time=0.0,
        max_tracking_time=1.0,
        damage_per_second=1.0,
        healing_per_second=0.0,
        collision_range=0.05,
    )
    env.time_delta = 0.1
    r = 3.0

    locked_state = make_state(
        env,
        x=[5.0, 5.0 + r * jnp.cos(half_angle - eps)],
        y=[5.0, 5.0 + r * jnp.sin(half_angle - eps)],
        z=[5.0, 5.0],
        heading=[0.0, 0.0],
    )
    view_only_state = make_state(
        env,
        x=[5.0, 5.0 + r * jnp.cos(half_angle + eps)],
        y=[5.0, 5.0 + r * jnp.sin(half_angle + eps)],
        z=[5.0, 5.0],
        heading=[0.0, 0.0],
    )

    _, locked_next, _, _, _ = env.step(
        locked_state, jnp.zeros((2, 3), dtype=jnp.float32), jax.random.PRNGKey(1)
    )
    _, view_only_next, _, _, _ = env.step(
        view_only_state, jnp.zeros((2, 3), dtype=jnp.float32), jax.random.PRNGKey(1)
    )

    assert wvr_track_quality(locked_next[0], observer=0, target=1) > 0.0
    assert wvr_track_quality(view_only_next[0], observer=0, target=1) == 0.0


def test_roll_rotates_sensor_frame_for_vertical_cone_geometry():
    env = make_env(
        cone_depth=6.0,
        cone_horizontal_angle=jnp.deg2rad(30.0),
        cone_vertical_angle=jnp.deg2rad(160.0),
        damage_cone_depth=0.01,
        collision_range=0.05,
    )
    env.time_delta = 0.0

    unrolled = make_state(
        env,
        x=[5.0, 7.0],
        y=[5.0, 6.5],
        z=[5.0, 5.0],
        heading=[0.0, 0.0],
    )
    rolled_agent_state, map_state = make_state(
        env,
        x=[5.0, 7.0],
        y=[5.0, 6.5],
        z=[5.0, 5.0],
        heading=[0.0, 0.0],
    )
    rolled_agent_state = {
        **rolled_agent_state,
        "roll": jnp.array([jnp.pi / 2.0, 0.0], dtype=jnp.float32),
    }

    assert not _visible_to_agent0(env, unrolled)[0]
    assert _visible_to_agent0(env, (rolled_agent_state, map_state))[0]


def test_detection_and_damage_are_global_yaw_rotation_invariant():
    env = make_env(
        cone_depth=6.0,
        cone_horizontal_angle=jnp.deg2rad(70.0),
        cone_vertical_angle=jnp.deg2rad(60.0),
        damage_cone_depth=6.0,
        damage_cone_horizontal_angle=jnp.deg2rad(70.0),
        damage_cone_vertical_angle=jnp.deg2rad(60.0),
        min_tracking_time=0.0,
        max_tracking_time=1.0,
        damage_per_second=1.0,
        healing_per_second=0.0,
        collision_range=0.05,
    )
    env.time_delta = 0.1
    base = make_state(
        env,
        x=[5.0, 8.0],
        y=[5.0, 6.0],
        z=[5.0, 5.2],
        heading=[0.0, 0.0],
    )
    # Rotate positions 90 degrees around center (5, 5) and rotate headings by +90 degrees.
    rotated = make_state(
        env,
        x=[5.0, 4.0],
        y=[5.0, 8.0],
        z=[5.0, 5.2],
        heading=[jnp.pi / 2.0, jnp.pi / 2.0],
    )

    base_visible, _, base_next, _, _, _ = _visible_to_agent0(env, base)
    rotated_visible, _, rotated_next, _, _, _ = _visible_to_agent0(env, rotated)

    assert base_visible == rotated_visible
    np.testing.assert_allclose(
        np.asarray(base_next[0]["health"]), np.asarray(rotated_next[0]["health"]), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(base_next[0]["tracked"]), np.asarray(rotated_next[0]["tracked"]), atol=1e-6
    )


def test_damage_tracking_has_min_time_reset_and_max_saturation():
    env = make_env(
        cone_depth=6.0,
        cone_horizontal_angle=jnp.deg2rad(90.0),
        cone_vertical_angle=jnp.deg2rad(90.0),
        damage_cone_depth=6.0,
        damage_cone_horizontal_angle=jnp.deg2rad(90.0),
        damage_cone_vertical_angle=jnp.deg2rad(90.0),
        min_tracking_time=0.3,
        max_tracking_time=0.5,
        damage_per_second=2.0,
        healing_per_second=0.0,
        collision_range=0.05,
    )
    state = make_state(env, x=[5.0, 7.0], y=[5.0, 5.0], z=[5.0, 5.0], heading=[0.0, 0.0])
    actions = jnp.zeros((2, 3), dtype=jnp.float32)

    health_history = []
    for i in range(4):
        _, state, _, _, _ = env.step(state, actions, jax.random.PRNGKey(i))
        health_history.append(float(state[0]["health"][1]))

    assert health_history[0] == 1.0
    assert health_history[1] == 1.0
    assert health_history[2] == 1.0
    assert health_history[3] < 1.0

    # Break lock by moving target behind observer; the corresponding tracking cell resets.
    agent_state, map_state = state
    broken_agent_state = {
        **agent_state,
        "x": agent_state["x"].at[1].set(3.0),
        "y": agent_state["y"].at[1].set(5.0),
        "z": agent_state["z"].at[1].set(5.0),
    }
    _, broken_state, _, _, _ = env.step(
        (broken_agent_state, map_state), actions, jax.random.PRNGKey(99)
    )
    assert wvr_track_quality(broken_state[0], observer=0, target=1) == 0.0

    # At/above max tracking time, damage multiplier saturates at max-min.
    saturated_tracked = jnp.zeros((2, 2), dtype=jnp.float32).at[1, 0].set(env.max_tracking_time)
    saturated = make_state(
        env,
        x=[5.0, 7.0],
        y=[5.0, 5.0],
        z=[5.0, 5.0],
        heading=[0.0, 0.0],
        tracked=saturated_tracked,
    )
    _, saturated_next, _, _, _ = env.step(saturated, actions, jax.random.PRNGKey(100))
    expected_drop = (
        (env.max_tracking_time - env.min_tracking_time) * env.damage_per_second * env.time_delta
    )
    np.testing.assert_allclose(
        float(saturated_next[0]["health"][1]), 1.0 - expected_drop, atol=1e-6
    )


@pytest.mark.parametrize("roll", [0.0, jnp.pi / 2.0])
def test_observation_body_frame_forward_left_up_and_policy_decode(roll):
    env = make_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 1, 1, 1], dtype=jnp.int32),
        max_agent_in_vec_obs=4,
        collision_range=0.05,
    )
    state = make_state(
        env,
        x=[5.0, 7.0, 5.0, 5.0],
        y=[5.0, 5.0, 8.0, 5.0],
        z=[5.0, 5.0, 5.0, 9.0],
        heading=[0.0, 0.0, 0.0, 0.0],
        speed=[300.0, 310.0, 320.0, 330.0],
    )
    agent_state, map_state = state
    agent_state = {**agent_state, "roll": agent_state["roll"].at[0].set(roll)}
    contact_ids = agent_state["contact_ids"].at[0, :3].set(jnp.array([1, 2, 3]))
    contact_valid = agent_state["contact_valid"].at[0, :3].set(True)
    state = (
        {**agent_state, "contact_ids": contact_ids, "contact_valid": contact_valid},
        map_state,
    )
    obs0 = env.get_observation(state, None, None, jax.random.PRNGKey(0), agent_id=0)
    rows = agent_feature_rows(env, obs0)

    assert jnp.all(rows[:, 0] == 1.0)
    # Ego row uses absolute normalized position, heading, and speed.
    np.testing.assert_allclose(float(rows[0, 2]), 5.0 / env.limits[0], atol=1e-6)
    np.testing.assert_allclose(float(rows[0, 5]), 0.0, atol=1e-6)
    np.testing.assert_allclose(
        float(rows[0, 6]), (300.0 - env.v_min) / (env.v_max - env.v_min), atol=1e-6
    )
    # Sorted by distance after ego: +x (2 km), +y (3 km), +z (4 km).
    assert rows[1, 2] > 0.0 and abs(float(rows[1, 3])) < 1e-6 and abs(float(rows[1, 4])) < 1e-6
    np.testing.assert_allclose(
        rows[2, 2:5] * jnp.asarray(env.limits),
        [0.0, 3.0 * jnp.cos(roll), -3.0 * jnp.sin(roll)],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        rows[3, 2:5] * jnp.asarray(env.limits),
        [0.0, 4.0 * jnp.sin(roll), 4.0 * jnp.cos(roll)],
        atol=1e-6,
    )
    decoded = WVRHeuristicPolicy(env, team_id=0)._decode_observation(obs0[None, :])
    np.testing.assert_allclose(decoded.world_dx[0], [2.0, 0.0, 0.0], atol=2e-6)
    np.testing.assert_allclose(decoded.world_dy[0], [0.0, 3.0, 0.0], atol=2e-6)
    np.testing.assert_allclose(decoded.world_dz[0], [0.0, 0.0, 4.0], atol=2e-6)


def test_collision_cylinder_edges_require_xy_and_altitude_overlap():
    env = make_env(
        collision_range=1.0,
        collision_altitude=0.5,
        reward_collision_agent=1.0,
        episode_ends_one_team_dead=False,
    )
    env.time_delta = 0.0
    actions = jnp.zeros((2, 3), dtype=jnp.float32)

    inside = make_state(env, x=[5.0, 5.99], y=[5.0, 5.0], z=[5.0, 5.49])
    at_xy_boundary = make_state(env, x=[5.0, 6.0], y=[5.0, 5.0], z=[5.0, 5.0])
    at_z_boundary = make_state(env, x=[5.0, 5.5], y=[5.0, 5.0], z=[5.0, 5.5])
    high_separation = make_state(env, x=[5.0, 5.5], y=[5.0, 5.0], z=[5.0, 5.6])

    _, next_inside, _, dones_inside, _ = env.step(inside, actions, jax.random.PRNGKey(1))
    _, next_xy, _, dones_xy, _ = env.step(at_xy_boundary, actions, jax.random.PRNGKey(1))
    _, next_z, _, dones_z, _ = env.step(at_z_boundary, actions, jax.random.PRNGKey(1))
    _, next_high, _, dones_high, _ = env.step(high_separation, actions, jax.random.PRNGKey(1))

    assert jnp.all(next_inside[0]["alive"] == 0.0)
    assert jnp.all(dones_inside)
    assert jnp.all(next_xy[0]["alive"] == 1.0)
    assert not jnp.any(dones_xy)
    assert jnp.all(next_z[0]["alive"] == 1.0)
    assert not jnp.any(dones_z)
    assert jnp.all(next_high[0]["alive"] == 1.0)
    assert not jnp.any(dones_high)
