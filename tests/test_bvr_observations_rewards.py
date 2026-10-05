"""BVR observation feature and reward-accounting tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from tests.bvr_helpers import (
    bvr_ego_features,
    inbound_missile_rows,
    make_bvr_env,
    make_bvr_state,
    set_head_on_state,
)
from tests.helpers import agent_feature_rows


def test_bvr_ego_observation_reports_ammo_track_inbound_range_and_energy():
    """Verify BVR ego features report ammo, tracks, inbound range, and energy."""
    env = make_bvr_env(max_inbound_missiles_in_obs=2, min_launch_track_quality=0.5)
    radar_track = jnp.array([[0.0, 0.0], [0.9, 0.0]], dtype=jnp.float32)
    bvr_overrides = {
        "missile_alive": jnp.array([False, False, True, False]),
        "missile_spent": jnp.array([True, False, True, False]),
        "missile_target": jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        "missile_x": jnp.array([0.0, 0.0, 12.0, 0.0], dtype=jnp.float32),
        "missile_y": jnp.array([0.0, 0.0, 10.0, 0.0], dtype=jnp.float32),
        "missile_z": jnp.array([0.0, 0.0, 5.0, 0.0], dtype=jnp.float32),
        "missile_vx": jnp.array([0.0, 0.0, -700.0, 0.0], dtype=jnp.float32),
    }
    state = make_bvr_state(
        env,
        x=[10.0, 30.0],
        y=[10.0, 10.0],
        z=[5.0, 5.0],
        heading=[0.0, jnp.pi],
        speed=[300.0, 300.0],
        radar_track=radar_track,
        bvr_overrides=bvr_overrides,
    )

    obs0 = env.get_observation(
        state,
        radar_track,
        jnp.zeros(env.n_agents, dtype=jnp.float32),
        jax.random.PRNGKey(0),
        0,
    )
    bvr_features = bvr_ego_features(env, obs0)
    inbound_rows = inbound_missile_rows(env, obs0)

    np.testing.assert_allclose(float(bvr_features[0]), 0.5, atol=1e-6)  # One of two shots left.
    assert bvr_features[1] == 1.0  # Valid launch target exists.
    assert bvr_features[2] > 0.0  # Enemy track count.
    assert bvr_features[3] == 1.0  # Inbound missile warning.
    np.testing.assert_allclose(float(bvr_features[4]), 2.0 / 100.0, atol=1e-6)
    assert bvr_features[5] > 0.0  # Own energy proxy.
    assert inbound_rows[0, 0] == 1.0
    assert inbound_rows[0, 1] > 0.0


def test_inbound_missile_observation_uses_nearest_inbound_slots_and_masks_non_inbound():
    """Verify inbound missile rows keep nearest inbound slots and mask non-inbound slots."""
    env = make_bvr_env(max_inbound_missiles_in_obs=2, missiles_per_agent=3)
    radar_track = jnp.array([[0.0, 0.0], [0.9, 0.0]], dtype=jnp.float32)
    bvr_overrides = {
        "missile_alive": jnp.array([True, False, False, True, True, True]),
        "missile_spent": jnp.array([True, False, False, True, True, True]),
        "missile_target": jnp.array([1, 0, 0, 0, 0, 1], dtype=jnp.int32),
        "missile_x": jnp.array([11.0, 99.0, 99.0, 40.0, 15.0, 12.0], dtype=jnp.float32),
        "missile_y": jnp.array([10.0, 99.0, 99.0, 10.0, 10.0, 10.0], dtype=jnp.float32),
        "missile_z": jnp.array([5.0, 99.0, 99.0, 5.0, 5.0, 5.0], dtype=jnp.float32),
        "missile_vx": jnp.array([700.0, 0.0, 0.0, -700.0, -700.0, 700.0], dtype=jnp.float32),
    }
    state = make_bvr_state(
        env,
        x=[10.0, 30.0],
        y=[10.0, 10.0],
        z=[5.0, 5.0],
        radar_track=radar_track,
        bvr_overrides=bvr_overrides,
    )

    obs0 = env.get_observation(
        state,
        radar_track,
        jnp.zeros(env.n_agents, dtype=jnp.float32),
        jax.random.PRNGKey(0),
        0,
    )
    rows = inbound_missile_rows(env, obs0)

    assert jnp.all(rows[:, 0] == 1.0)
    np.testing.assert_allclose(float(rows[0, 1]), 5.0 / env.limits[0], atol=1e-6)
    np.testing.assert_allclose(float(rows[1, 1]), 30.0 / env.limits[0], atol=1e-6)


def test_observation_does_not_leak_untracked_enemy_aircraft_rows():
    """Verify BVR observations do not leak untracked enemy aircraft rows."""
    env = make_bvr_env(max_agent_in_vec_obs=2, min_launch_track_quality=0.5)
    state = make_bvr_state(
        env,
        x=[10.0, 30.0],
        y=[10.0, 10.0],
        z=[5.0, 5.0],
        radar_track=jnp.zeros((2, 2), dtype=jnp.float32),
    )

    obs0 = env.get_observation(
        state,
        state[2]["radar_track"],
        jnp.zeros(env.n_agents, dtype=jnp.float32),
        jax.random.PRNGKey(0),
        0,
    )
    rows = agent_feature_rows(env, obs0)

    assert rows[0, 0] == 1.0  # Ego row.
    assert rows[1, 0] == 0.0  # Enemy row is masked without radar/datalink track.
    assert jnp.all(rows[1, 2:8] == 0.0)


def test_fire_and_timeout_miss_penalties_are_charged_to_owner(key):
    """Verify fire and timeout-miss penalties are charged to the missile owner."""
    env = make_bvr_env(
        reward_missile_fire=0.5,
        reward_missile_miss=0.7,
        missile_max_flight_time=10.0,
        reward_game_won=0.0,
    )
    _, state = env.reset(key)
    state = set_head_on_state(state)
    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    actions = actions.at[0, env.action_spec.slot("fire")].set(1.0)

    _, next_state, reward, _, _ = env.step(state, actions, jax.random.PRNGKey(1))
    assert reward[0] == -0.5
    assert reward[1] == 0.0

    agent_state, map_state, bvr_state = next_state
    bvr_state = {
        **bvr_state,
        "missile_age": bvr_state["missile_age"].at[0].set(env.missile_max_flight_time),
    }
    no_fire = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    _, _, miss_reward, _, _ = env.step(
        (agent_state, map_state, bvr_state), no_fire, jax.random.PRNGKey(2)
    )

    assert miss_reward[0] == -0.7
    assert miss_reward[1] == 0.0


def test_missile_hit_kills_target_and_sets_done_flag():
    """Verify missile hits kill targets and set the per-agent done flag."""
    env = make_bvr_env(
        missile_kill_radius=0.5,
        reward_game_won=0.0,
        reward_defeat_one_opponent=0.0,
        episode_ends_one_team_dead=True,
    )
    env.time_delta = 0.0
    state = make_bvr_state(
        env,
        x=[10.0, 20.0],
        y=[10.0, 10.0],
        z=[5.0, 5.0],
        radar_track=jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32),
        bvr_overrides={
            "missile_x": jnp.array([20.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
            "missile_y": jnp.array([10.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
            "missile_z": jnp.array([5.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
            "missile_alive": jnp.array([True, False, False, False]),
            "missile_spent": jnp.array([True, False, False, False]),
            "missile_target": jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        },
    )

    _, next_state, _, dones, episode_done = env.step(
        state,
        jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32),
        jax.random.PRNGKey(3),
    )

    assert next_state[0]["alive"][1] == 0.0
    assert next_state[0]["health"][1] == 0.0
    assert bool(dones[1])
    assert bool(episode_done)


def test_bvr_game_win_reward_is_paid_to_surviving_team_after_final_missile_kill():
    """Verify final missile kills produce BVR game-win reward and termination."""
    env = make_bvr_env(
        missile_kill_radius=0.5,
        reward_game_won=10.0,
        reward_defeat_one_opponent=0.0,
        episode_ends_one_team_dead=True,
    )
    env.time_delta = 0.0
    state = make_bvr_state(
        env,
        x=[10.0, 20.0],
        y=[10.0, 10.0],
        z=[5.0, 5.0],
        radar_track=jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32),
        bvr_overrides={
            "missile_x": jnp.array([20.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
            "missile_y": jnp.array([10.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
            "missile_z": jnp.array([5.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
            "missile_alive": jnp.array([True, False, False, False]),
            "missile_spent": jnp.array([True, False, False, False]),
            "missile_target": jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        },
    )

    _, _, reward, dones, episode_done = env.step(
        state,
        jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32),
        jax.random.PRNGKey(7),
    )

    assert reward[0] == 10.0
    assert reward[1] == -10.0
    assert bool(dones[1])
    assert bool(episode_done)


def test_bvr_timeout_with_survivor_advantage_is_a_draw():
    """A timeout attrition lead is partial success, not the terminal game-win reward."""
    env = make_bvr_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        missiles_per_agent=1,
        reward_game_won=10.0,
        reward_defeat_one_opponent=0.0,
        max_episode_length=1,
        end_on_missiles_exhausted=False,
    )
    state = make_bvr_state(
        env,
        x=[10.0, 20.0, 70.0, 80.0],
        y=[10.0, 20.0, 70.0, 80.0],
        z=[5.0, 6.0, 7.0, 8.0],
        alive=[1.0, 1.0, 1.0, 0.0],
        health=[1.0, 1.0, 1.0, 0.0],
    )

    _, _, reward, _, episode_done = env.step(
        state,
        jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32),
        jax.random.PRNGKey(8),
    )

    assert bool(episode_done)
    assert jnp.all(reward == 0.0)


def test_bvr_missile_exhaustion_with_survivor_advantage_is_a_draw():
    """Missile exhaustion may end an episode early but does not redefine victory."""
    env = make_bvr_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        missiles_per_agent=1,
        reward_game_won=10.0,
        reward_defeat_one_opponent=0.0,
        max_episode_length=50,
        end_on_missiles_exhausted=True,
    )
    state = make_bvr_state(
        env,
        x=[10.0, 20.0, 70.0, 80.0],
        y=[10.0, 20.0, 70.0, 80.0],
        z=[5.0, 6.0, 7.0, 8.0],
        alive=[1.0, 1.0, 1.0, 0.0],
        health=[1.0, 1.0, 1.0, 0.0],
        bvr_overrides={
            "missile_spent": jnp.ones((env.n_missiles,), dtype=jnp.bool_),
            "missile_alive": jnp.zeros((env.n_missiles,), dtype=jnp.bool_),
        },
    )

    _, _, reward, _, episode_done = env.step(
        state,
        jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32),
        jax.random.PRNGKey(9),
    )

    assert bool(episode_done)
    assert jnp.all(reward == 0.0)


def test_bvr_reset_clears_radar_tracks_missile_slots_and_ammo(key):
    """Verify reset starts BVR episodes with empty radar tracks and full ammo."""
    env = make_bvr_env(missiles_per_agent=3)

    obs, state = env.reset(key)
    _, _, bvr_state = state
    bvr_features = bvr_ego_features(env, obs[0])

    assert jnp.all(bvr_state["radar_track"] == 0.0)
    assert not bool(jnp.any(bvr_state["missile_alive"]))
    assert not bool(jnp.any(bvr_state["missile_spent"]))
    assert bvr_features[0] == 1.0
    assert bvr_features[1] == 0.0


def test_bvr_optional_fire_cost_is_common_payoff_within_the_active_team():
    """Optional sparse missile costs retain common-payoff team semantics."""
    env = make_bvr_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        missiles_per_agent=1,
        reward_missile_fire=0.6,
        divide_reward_by_team_size=True,
        reward_missile_miss=0.0,
        reward_game_won=0.0,
        reward_defeat_one_opponent=0.0,
        end_on_missiles_exhausted=False,
    )
    radar_track = jnp.zeros((4, 4), dtype=jnp.float32)
    radar_track = radar_track.at[2, 0].set(1.0).at[2, 1].set(1.0)
    state = make_bvr_state(
        env,
        x=[10.0, 11.0, 20.0, 22.0],
        y=[10.0, 12.0, 10.0, 12.0],
        z=[5.0] * 4,
        radar_track=radar_track,
    )
    actions = jnp.zeros((4, env.action_dim), dtype=jnp.float32)
    actions = actions.at[0, env.action_spec.slot("fire")].set(1.0)
    _, _, reward, _, _ = env.step(state, actions, jax.random.PRNGKey(32))

    # One launch / initial team size 2 -> -0.3 for both active team-0 aircraft.
    assert jnp.allclose(reward[:2], -0.3)
    assert jnp.all(reward[2:] == 0.0)
