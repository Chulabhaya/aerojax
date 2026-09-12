"""Core environment API and state-management tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from aerojax import AeroJAXWVR
from tests.helpers import assert_tree_allclose, make_env


def test_reset_is_deterministic_and_within_declared_bounds(key):
    """Verify reset is deterministic and stays within declared bounds."""
    env = AeroJAXWVR(
        n_agents=4,
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        max_episode_length=50,
    )

    obs_a, state_a = env.reset(key)
    obs_b, state_b = env.reset(key)

    assert obs_a.shape == (env.n_agents, env.obs_var_count)
    assert env.observation_space.shape == (env.obs_var_count,)
    assert env.action_space.shape == (3,)
    assert_tree_allclose(obs_a, obs_b)
    assert_tree_allclose(state_a, state_b)

    agent_state, map_state = state_a
    assert int(map_state["episode_length"]) == 0
    assert agent_state["tracked_ids"].shape == (env.n_agents, env.local_track_capacity)
    assert agent_state["tracked"].shape == (env.n_agents, env.local_track_capacity)
    assert agent_state["contact_ids"].shape == (env.n_agents, max(env.local_aircraft_capacity, 1))
    assert agent_state["contact_valid"].shape == agent_state["contact_ids"].shape
    assert jnp.all(agent_state["x"] >= 0.0)
    assert jnp.all(agent_state["x"] <= env.limits[0])
    assert jnp.all(agent_state["y"] >= 0.0)
    assert jnp.all(agent_state["y"] <= env.limits[1])
    assert jnp.all(agent_state["z"] >= env.spawn_altitude_min_km)
    assert jnp.all(agent_state["z"] <= env.spawn_altitude_max_km)
    assert jnp.all(agent_state["health"] == env._per_agent_max_health)
    assert jnp.all(agent_state["alive"] == 1.0)


def test_zero_action_step_is_finite_and_increments_episode_length(key):
    """Verify zero-action stepping remains finite and increments episode length."""
    env = make_env(n_agents=4, per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32))
    obs, state = env.reset(key)
    actions = jnp.zeros((env.n_agents, 3), dtype=jnp.float32)

    next_obs, next_state, reward, dones, episode_done = env.step(
        state, actions, jax.random.PRNGKey(1)
    )

    assert next_obs.shape == obs.shape
    assert reward.shape == (env.n_agents,)
    assert dones.shape == (env.n_agents,)
    assert dones.dtype == jnp.bool_
    assert np.asarray(episode_done).shape == ()
    assert int(next_state[1]["episode_length"]) == 1
    assert jnp.all(jnp.isfinite(next_obs))
    assert jnp.all(jnp.isfinite(reward))


def test_reset_done_episodes_only_replaces_marked_batch_entries(key):
    """Verify reset-done replaces only the marked batch entries."""
    env = make_env()
    keys = jax.random.split(key, 2)
    obs_batch, state_batch = env.v_reset(keys)

    updated_obs, updated_state = env.reset_done_episodes(
        obs_batch,
        state_batch,
        jnp.array([True, False]),
        jax.random.PRNGKey(42),
    )

    # Undone slot is preserved exactly.
    np.testing.assert_allclose(np.asarray(updated_obs[1]), np.asarray(obs_batch[1]))
    assert_tree_allclose(
        jax.tree_util.tree_map(lambda x: x[1], updated_state),
        jax.tree_util.tree_map(lambda x: x[1], state_batch),
    )

    # Done slot is reset to a valid fresh episode.
    assert int(updated_state[1]["episode_length"][0]) == 0
    assert jnp.all(updated_state[0]["alive"][0] == 1.0)
