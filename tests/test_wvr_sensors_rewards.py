"""WVR sensor, damage, collision, and reward tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from tests.helpers import agent_feature_rows, make_env, make_state, wvr_track_quality


def test_forward_cone_detection_populates_enemy_observation():
    """Verify forward-cone detection populates enemy observations."""
    env = make_env(
        cone_depth=5.0,
        cone_horizontal_angle=jnp.pi / 4,
        cone_vertical_angle=jnp.pi / 4,
        damage_cone_depth=0.0,
        collision_range=0.05,
    )
    env.time_delta = 0.0  # Isolate sensor geometry from physics motion.
    state = make_state(
        env,
        x=[5.0, 7.0],
        y=[5.0, 5.0],
        z=[5.0, 5.0],
        heading=[0.0, jnp.pi],
    )

    obs, next_state, _, _, _ = env.step(
        state, jnp.zeros((2, 3), dtype=jnp.float32), jax.random.PRNGKey(1)
    )

    rows_agent0 = agent_feature_rows(env, obs[0])
    rows_agent1 = agent_feature_rows(env, obs[1])
    assert rows_agent0[0, 0] == 1.0  # Ego row is always visible.
    assert rows_agent0[1, 0] == 1.0  # Enemy is in front of agent 0.
    assert rows_agent0[1, 1] == 0.0  # Enemy is not same-team.
    assert rows_agent0[1, 2] > 0.0  # Enemy is forward in body-frame x.
    assert rows_agent1[1, 0] == 1.0  # Agent 1 also faces agent 0.
    assert jnp.allclose(next_state[0]["health"], jnp.ones(2))


def test_enemy_behind_view_cone_is_not_detected_without_ally_comm():
    """Verify enemies behind the view cone remain hidden without ally comms."""
    env = make_env(
        cone_depth=5.0,
        cone_horizontal_angle=jnp.pi / 4,
        cone_vertical_angle=jnp.pi / 4,
        damage_cone_depth=0.0,
        collision_range=0.05,
    )
    env.time_delta = 0.0
    state = make_state(
        env,
        x=[5.0, 3.0],
        y=[5.0, 5.0],
        z=[5.0, 5.0],
        heading=[0.0, 0.0],
    )

    obs, _, _, _, _ = env.step(state, jnp.zeros((2, 3), dtype=jnp.float32), jax.random.PRNGKey(2))

    rows_agent0 = agent_feature_rows(env, obs[0])
    rows_agent1 = agent_feature_rows(env, obs[1])
    assert rows_agent0[1, 0] == 0.0  # Enemy is behind agent 0.
    assert rows_agent1[1, 0] == 1.0  # Agent 0 is in front of agent 1.


def test_deterministic_comm_does_not_leak_enemy_observer_detections():
    """Verify deterministic comms do not leak enemy observer detections."""
    env = make_env(
        n_agents=3,
        per_agent_team=jnp.array([0, 0, 1], dtype=jnp.int32),
        max_agent_in_vec_obs=3,
    )
    state = make_state(
        env,
        x=[1.0, 2.0, 10.0],
        y=[1.0, 1.0, 1.0],
        z=[5.0, 5.0, 5.0],
    )
    # Only enemy observer 2 has a contact, and that contact is ally 1. Agent 0 may
    # communicate with ally 1, but must never consume observer 2's enemy-team file.
    agent_state, map_state = state
    contact_ids = agent_state["contact_ids"].at[2, 0].set(1)
    contact_valid = agent_state["contact_valid"].at[2, 0].set(True)
    state = ({**agent_state, "contact_ids": contact_ids, "contact_valid": contact_valid}, map_state)

    obs = env._build_local_observations(
        state, jax.random.split(jax.random.PRNGKey(3), env.n_agents)
    )
    rows = agent_feature_rows(env, obs[0])
    seen = np.asarray(rows[:, 0]) > 0.5
    same_team = np.asarray(rows[:, 1]) > 0.5

    assert np.sum(seen & same_team) == 2  # ego + communicating ally
    assert np.sum(seen & ~same_team) == 0  # enemy observer's file cannot leak across teams


def test_damage_reduces_health_when_lock_is_in_weapon_cone():
    """Verify WVR lock-on damage reduces health inside the weapon cone."""
    env = make_env(
        cone_depth=5.0,
        cone_horizontal_angle=jnp.pi,
        cone_vertical_angle=jnp.pi / 2,
        damage_cone_depth=5.0,
        damage_cone_horizontal_angle=jnp.pi,
        damage_cone_vertical_angle=jnp.pi / 2,
        min_tracking_time=0.0,
        max_tracking_time=1.0,
        damage_per_second=10.0,
        healing_per_second=0.0,
        collision_range=0.05,
    )
    state = make_state(
        env,
        x=[5.0, 7.0],
        y=[5.0, 5.0],
        z=[5.0, 5.0],
        heading=[0.0, jnp.pi],
    )

    _, next_state, _, _, _ = env.step(
        state, jnp.zeros((2, 3), dtype=jnp.float32), jax.random.PRNGKey(4)
    )

    assert wvr_track_quality(next_state[0], observer=0, target=1) > 0.0
    assert wvr_track_quality(next_state[0], observer=1, target=0) > 0.0
    assert jnp.all(next_state[0]["health"] < state[0]["health"])


def test_collision_kills_overlapping_agents_and_applies_collision_penalty():
    """Verify overlapping agents die and receive collision penalties."""
    env = make_env(
        collision_range=1.0,
        collision_altitude=1.0,
        reward_collision_agent=4.0,
        episode_ends_one_team_dead=False,
    )
    state = make_state(env, x=[5.0, 5.0], y=[5.0, 5.0], z=[5.0, 5.0])

    _, next_state, reward, dones, _ = env.step(
        state, jnp.zeros((2, 3), dtype=jnp.float32), jax.random.PRNGKey(5)
    )

    assert jnp.all(next_state[0]["alive"] == 0.0)
    assert jnp.all(dones)
    assert jnp.all(reward == -4.0)


def test_out_of_bounds_penalty_uses_pre_step_alive_status():
    """Verify out-of-bounds penalties use pre-step alive status."""
    env = make_env(
        reward_collision_obstacle=6.0,
        divide_reward_by_team_size=True,
        episode_ends_one_team_dead=False,
        collision_range=0.05,
    )
    state = make_state(env, x=[-0.1, 10.0], y=[5.0, 10.0], z=[5.0, 5.0])

    _, next_state, reward, dones, _ = env.step(
        state, jnp.zeros((2, 3), dtype=jnp.float32), jax.random.PRNGKey(6)
    )

    assert next_state[0]["alive"][0] == 0.0
    assert bool(dones[0])
    assert reward[0] == -6.0
    assert reward[1] == 0.0


def test_wvr_game_win_reward_and_episode_done_after_final_kill():
    """Verify eliminating the last WVR opponent pays win reward and ends episode."""
    env = make_env(
        cone_depth=6.0,
        cone_horizontal_angle=jnp.deg2rad(90.0),
        cone_vertical_angle=jnp.deg2rad(90.0),
        damage_cone_depth=6.0,
        damage_cone_horizontal_angle=jnp.deg2rad(90.0),
        damage_cone_vertical_angle=jnp.deg2rad(90.0),
        min_tracking_time=0.0,
        max_tracking_time=1.0,
        damage_per_second=200.0,
        healing_per_second=0.0,
        reward_game_won=10.0,
        reward_defeat_one_opponent=0.0,
        episode_ends_one_team_dead=True,
        collision_range=0.05,
    )
    state = make_state(
        env,
        x=[5.0, 7.0],
        y=[5.0, 5.0],
        z=[5.0, 5.0],
        heading=[0.0, 0.0],
    )

    observation, next_state, reward, dones, episode_done = env.step(
        state,
        jnp.zeros((env.n_agents, 3), dtype=jnp.float32),
        jax.random.PRNGKey(11),
    )

    assert next_state[0]["alive"][1] == 0.0
    assert reward[0] == 10.0
    assert reward[1] == -10.0
    assert not bool(jnp.any(next_state[0]["contact_valid"]))
    assert bool(jnp.all(next_state[0]["tracked_ids"] == -1))
    assert bool(jnp.all(next_state[0]["tracked"] == 0.0))
    assert agent_feature_rows(env, observation[0])[1, 0] == 0.0
    assert bool(dones[1])
    assert bool(episode_done)


def test_wvr_healing_is_capped_at_agent_max_health_without_combat_damage():
    """Verify passive healing cannot exceed each agent's configured max health."""
    env = make_env(
        cone_depth=0.01,
        damage_cone_depth=0.01,
        healing_per_second=5.0,
        collision_range=0.05,
    )
    state = make_state(
        env,
        x=[5.0, 15.0],
        y=[5.0, 15.0],
        z=[5.0, 5.0],
        health=[0.99, 1.0],
    )

    _, next_state, _, _, _ = env.step(
        state,
        jnp.zeros((env.n_agents, 3), dtype=jnp.float32),
        jax.random.PRNGKey(12),
    )

    assert next_state[0]["health"][0] == env._per_agent_max_health[0]
    assert next_state[0]["health"][1] == env._per_agent_max_health[1]


def test_wvr_max_episode_length_sets_episode_done_on_limit():
    """Verify WVR episodes terminate exactly when the configured time limit is reached."""
    env = make_env(max_episode_length=1, collision_range=0.05)
    state = make_state(
        env,
        x=[5.0, 15.0],
        y=[5.0, 15.0],
        z=[5.0, 5.0],
    )

    _, next_state, _, _, episode_done = env.step(
        state,
        jnp.zeros((env.n_agents, 3), dtype=jnp.float32),
        jax.random.PRNGKey(13),
    )

    assert next_state[1]["episode_length"] == 1
    assert bool(episode_done)


def test_wvr_sparse_safety_event_is_common_payoff_and_dead_agents_are_inert():
    """A discrete failure is shared by the initial team, including inactive aircraft."""
    env = make_env(
        n_agents=5,
        per_agent_team=jnp.array([0, 0, 0, 1, 1], dtype=jnp.int32),
        reward_game_won=0.0,
        reward_defeat_one_opponent=0.0,
        reward_collision_obstacle=6.0,
        divide_reward_by_team_size=True,
        episode_ends_one_team_dead=False,
        collision_range=0.01,
    )
    state = make_state(
        env,
        x=[-0.1, 8.0, 9.0, 14.0, 16.0],
        y=[5.0, 6.0, 7.0, 12.0, 14.0],
        z=[5.0] * 5,
        alive=[1.0, 1.0, 0.0, 1.0, 1.0],
        health=[1.0, 1.0, 0.0, 1.0, 1.0],
    )

    _, _, reward, _, _ = env.step(
        state, jnp.zeros((5, 3), dtype=jnp.float32), jax.random.PRNGKey(31)
    )

    # One team-0 obstacle event / initial team size 3 -> -2 for every teammate.
    assert reward[0] == -2.0
    assert reward[1] == -2.0
    assert reward[2] == -2.0
    assert reward[3] == 0.0
    assert reward[4] == 0.0
