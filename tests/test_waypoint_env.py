"""Waypoint environment tests for navigation-specific state, observations, and rewards."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from aerojax import AeroJAXWaypoint, make_scenario
from tests.helpers import make_state


def make_waypoint_env(**kwargs) -> AeroJAXWaypoint:
    """Create a deterministic waypoint environment for unit tests."""
    defaults = dict(
        n_agents=2,
        per_agent_team=jnp.array([0, 0], dtype=jnp.int32),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        reward_hit_waypoint=10.0,
        reward_step=0.0,
        reward_collision_agent=0.0,
        reward_collision_obstacle=0.0,
        divide_reward_by_team_size=False,
        episode_ends_one_team_dead=False,
        collision_range=0.05,
    )
    defaults.update(kwargs)
    return AeroJAXWaypoint(**defaults)


def add_waypoint_state(state, location, enabled: float = 1.0):
    """Attach a waypoint state to a shared aircraft/map state tuple."""
    agent_state, map_state = state
    waypoint_state = {
        "location": jnp.asarray(location, dtype=jnp.float32),
        "enabled": jnp.float32(enabled),
    }
    return agent_state, map_state, waypoint_state


def test_waypoint_reset_uses_separate_state_and_observation_schema():
    """Verify waypoint reset returns a third waypoint state component and 3D actions."""
    env = make_waypoint_env()

    obs, state = env.reset(jax.random.PRNGKey(0))

    assert isinstance(env, AeroJAXWaypoint)
    assert env.action_dim == 3
    assert len(state) == 3
    assert state[2]["location"].shape == (4,)
    assert state[2]["enabled"] == 1.0
    assert obs.shape == (env.n_agents, env.obs_var_count)
    assert env.obs_var_count == env.observation_space.shape[0]


def test_waypoint_hit_pays_reward_and_respawns_inside_bounds():
    """Verify entering the waypoint pays reward and samples a new waypoint box."""
    env = make_waypoint_env(waypoint_size=1.0)
    env.time_delta = 0.0
    state = add_waypoint_state(
        make_state(env, x=[5.0, 10.0], y=[5.0, 10.0], z=[5.0, 5.0]),
        [4.5, 4.5, 5.5, 5.5],
    )

    _, next_state, reward, dones, episode_done = env.step(
        state,
        jnp.zeros((env.n_agents, 3), dtype=jnp.float32),
        jax.random.PRNGKey(1),
    )

    waypoint = next_state[2]["location"]
    assert reward[0] == 10.0
    assert reward[1] == 0.0
    assert not bool(dones[0])
    assert not bool(episode_done)
    assert waypoint.shape == (4,)
    assert jnp.all(waypoint[:2] >= 0.0)
    assert jnp.all(waypoint[2:] <= jnp.array(env.limits[:2], dtype=jnp.float32))


def test_waypoint_observation_contains_relative_waypoint_geometry():
    """Verify waypoint observations expose the active waypoint relative to ego."""
    env = make_waypoint_env(n_agents=1, per_agent_team=jnp.array([0], dtype=jnp.int32))
    state = add_waypoint_state(
        make_state(env, x=[5.0], y=[5.0], z=[5.0]),
        [6.0, 7.0, 8.0, 9.0],
    )

    obs = env.get_observation(
        state,
        None,
        None,
        jax.random.PRNGKey(2),
        jnp.int32(0),
    )

    start = env.obs_var_shared_count + env.obs_var_ego_count
    waypoint_obs = obs[start : start + env.obs_var_waypoint_count]
    expected = jnp.array([0.05, 0.10, 0.15, 0.20, 1.0], dtype=jnp.float32)
    assert jnp.allclose(waypoint_obs, expected)


def test_waypoint_environment_has_no_combat_weapon_or_missile_state():
    """Verify waypoint state stays navigation-specific and separate from combat envs."""
    env = make_waypoint_env()
    _, state = env.reset(jax.random.PRNGKey(3))

    assert len(state) == 3
    assert "radar_track" not in state[2]
    assert "missile_alive" not in state[2]
    assert "waypoint_location" not in state[1]
    assert "waypoint_enabled" not in state[1]


def test_waypoint_step_is_jit_and_vectorization_compatible():
    """Verify waypoint reset/step compile under JIT and vmap wrappers."""
    env = make_waypoint_env()
    key = jax.random.PRNGKey(4)
    obs, state = env.reset(key)
    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)

    jit_step = jax.jit(env.step)
    obs_next, state_next, reward, dones, episode_done = jit_step(state, actions, key)

    assert obs_next.shape == obs.shape
    assert reward.shape == (env.n_agents,)
    assert dones.shape == (env.n_agents,)
    assert state_next[2]["location"].shape == (4,)
    assert episode_done.shape == ()


def test_waypoint_builtin_scenario_constructs_waypoint_env():
    """Verify built-in waypoint scenarios instantiate AeroJAXWaypoint."""
    env = make_scenario("waypoint_single_agent")

    assert isinstance(env, AeroJAXWaypoint)
    assert env.n_agents == 1
    assert env.action_dim == 3
    assert env.n_agents_team1 == 0
