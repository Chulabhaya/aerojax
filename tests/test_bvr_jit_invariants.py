"""BVR JIT, vectorization, reset-done, and render-data invariants."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from tests.bvr_helpers import make_bvr_env
from tests.helpers import assert_tree_allclose


def test_bvr_step_is_jittable_with_fixed_state_shapes(key):
    """Verify BVR step compiles with fixed state and observation shapes."""
    env = make_bvr_env(n_agents=4, per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32))
    _, state = env.reset(key)
    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)

    obs, next_state, reward, dones, episode_done = jax.jit(env.step)(
        state, actions, jax.random.PRNGKey(1)
    )

    assert obs.shape == (env.n_agents, env.obs_var_count)
    assert reward.shape == (env.n_agents,)
    assert dones.shape == (env.n_agents,)
    assert np.asarray(episode_done).shape == ()
    assert next_state[2]["missile_alive"].shape == (env.n_missiles,)
    assert jnp.all(jnp.isfinite(obs))
    assert jnp.all(jnp.isfinite(reward))


def test_bvr_vectorized_reset_and_step_have_stable_shapes(key):
    """Verify vectorized BVR reset and step keep stable batch shapes."""
    env = make_bvr_env(n_agents=4, per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32))
    keys = jax.random.split(key, 3)
    obs, state = env.v_reset(keys)
    actions = jnp.zeros((3, env.n_agents, env.action_dim), dtype=jnp.float32)

    next_obs, next_state, reward, dones, episode_done = env.v_step(
        state, actions, jax.random.split(jax.random.PRNGKey(2), 3)
    )

    assert obs.shape == (3, env.n_agents, env.obs_var_count)
    assert next_obs.shape == obs.shape
    assert reward.shape == (3, env.n_agents)
    assert dones.shape == (3, env.n_agents)
    assert episode_done.shape == (3,)
    assert next_state[2]["missile_x"].shape == (3, env.n_missiles)


def test_bvr_reset_done_episodes_handles_three_part_state(key):
    """Verify reset-done handling preserves the BVR three-part state schema."""
    env = make_bvr_env()
    keys = jax.random.split(key, 2)
    obs_batch, state_batch = env.v_reset(keys)
    updated_obs, updated_state = env.reset_done_episodes(
        obs_batch,
        state_batch,
        jnp.array([True, False]),
        jax.random.PRNGKey(42),
    )

    np.testing.assert_allclose(np.asarray(updated_obs[1]), np.asarray(obs_batch[1]))
    assert_tree_allclose(
        jax.tree_util.tree_map(lambda x: x[1], updated_state),
        jax.tree_util.tree_map(lambda x: x[1], state_batch),
    )
    assert int(updated_state[1]["episode_length"][0]) == 0
    assert updated_state[2]["missile_alive"].shape == state_batch[2]["missile_alive"].shape
    assert jnp.all(updated_state[2]["missile_alive"][0] == 0)


def test_bvr_render_data_includes_fixed_shape_missile_arrays(key):
    """Verify render metadata includes fixed-shape missile arrays."""
    env = make_bvr_env()
    _, state = env.reset(key)
    render_data = env.get_render_data(state)

    assert render_data["x"].shape == (env.n_agents,)
    assert render_data["missile_x"].shape == (env.n_missiles,)
    assert render_data["missile_alive"].shape == (env.n_missiles,)
    assert render_data["missile_team"].shape == (env.n_missiles,)


def test_bvr_radar_capacity_does_not_change_shared_aircraft_state_shape(key):
    """BVR-specific radar widths must stay isolated from WVR sensor leaves."""
    env = make_bvr_env(max_radar_tracks=3, local_track_capacity=8)
    _, state = env.reset(key)
    assert state[0]["tracked_ids"].shape == (env.n_agents, 8)
    assert state[2]["radar_track_ids"].shape == (env.n_agents, 3)

    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    _, next_state, *_ = env.step(state, actions, jax.random.PRNGKey(99))
    assert next_state[0]["tracked_ids"].shape == (env.n_agents, 8)
    assert next_state[2]["radar_track_ids"].shape == (env.n_agents, 3)
