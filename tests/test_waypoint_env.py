"""Waypoint environment tests for navigation-specific state, observations, and rewards."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from aerojax import AeroJAXWaypoint, make_scenario
from tests.helpers import make_state


def test_waypoint_samples_and_resets_avoid_every_selected_map_obstacle_under_jit_vmap():
    """Check the whole checkpoint square against obstacle columns across every map."""
    env = make_waypoint_env(maps="all", waypoint_size=2.0)
    n_maps = env._maps["boxes"].shape[0]
    keys = jax.random.split(jax.random.PRNGKey(100), 256 * n_maps)
    map_indices = jnp.tile(jnp.arange(n_maps), 256)
    samples = jax.jit(jax.vmap(env._sample_waypoint_state))(keys, map_indices)

    def assert_clear(locations, indices):
        boxes = env._maps["boxes"][indices]
        active = (boxes[:, :, 2] > boxes[:, :, 0]) & (boxes[:, :, 3] > boxes[:, :, 1])
        overlaps = (
            (locations[:, None, 0] < boxes[:, :, 2])
            & (locations[:, None, 2] > boxes[:, :, 0])
            & (locations[:, None, 1] < boxes[:, :, 3])
            & (locations[:, None, 3] > boxes[:, :, 1])
            & active
        )
        assert not bool(jnp.any(overlaps))
        assert bool(jnp.all(locations[:, :2] >= 0.0))
        assert bool(jnp.all(locations[:, 2:] <= jnp.asarray(env.limits[:2])))

    assert_clear(samples["location"], map_indices)
    _, states = jax.jit(jax.vmap(env.reset))(keys[:32])
    assert_clear(states[2]["location"], states[1]["map_idx"])


def test_waypoint_completion_resamples_outside_obstacles_on_the_current_map():
    env = make_waypoint_env(maps="center_block", waypoint_size=2.0)
    env.time_delta = 0.0
    state = add_waypoint_state(
        make_state(env, x=[2.0, 2.0], y=[2.0, 2.0], z=[5.0, 6.0]),
        [1.0, 1.0, 3.0, 3.0],
    )
    _, state, reward, _, _ = jax.jit(env.step)(state, jnp.zeros((2, 3)), jax.random.PRNGKey(101))
    assert bool(jnp.all(reward == env.reward_hit_waypoint))
    wp = state[2]["location"]
    box = env._maps["boxes"][state[1]["map_idx"], 0]
    assert not bool((wp[0] < box[2]) & (wp[2] > box[0]) & (wp[1] < box[3]) & (wp[3] > box[1]))


@pytest.mark.parametrize("size", [0.0, -1.0, 20.0])
def test_waypoint_rejects_sizes_that_do_not_fit_inside_the_map(size):
    with pytest.raises(ValueError, match="waypoint_size"):
        make_waypoint_env(waypoint_size=size)


def test_waypoint_rejects_maps_without_any_obstacle_free_placement():
    with pytest.raises(ValueError, match="obstacle-free"):
        make_waypoint_env(maps="center_block", waypoint_size=19.0)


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
        "reached": jnp.zeros_like(agent_state["alive"], dtype=jnp.bool_),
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


def test_waypoint_team_checkpoint_pays_shared_reward_and_respawns_inside_bounds():
    """A waypoint pays only when the whole team has safely checked in."""
    env = make_waypoint_env(waypoint_size=1.0)
    env.time_delta = 0.0
    state = add_waypoint_state(
        make_state(env, x=[5.0, 5.0], y=[5.0, 5.0], z=[5.0, 6.0]),
        [4.5, 4.5, 5.5, 5.5],
    )

    _, next_state, reward, dones, episode_done = env.step(
        state,
        jnp.zeros((env.n_agents, 3), dtype=jnp.float32),
        jax.random.PRNGKey(1),
    )

    waypoint = next_state[2]["location"]
    assert jnp.all(reward == 10.0)
    assert not bool(jnp.any(dones))
    assert not bool(episode_done)
    assert not bool(jnp.any(next_state[2]["reached"]))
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
    expected = jnp.array([0.05, 0.10, 0.15, 0.20, 1.0, 0.0], dtype=jnp.float32)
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
    env = make_scenario("waypoint_8_agent")

    assert isinstance(env, AeroJAXWaypoint)
    assert env.n_agents == 8
    assert env.action_dim == 3
    assert env.n_agents_team1 == 0


def test_cooperative_waypoint_requires_every_aircraft_before_shared_reward():
    """Default team checkpoints only pay after every aircraft has checked in."""
    env = make_waypoint_env(waypoint_size=1.0)
    env.time_delta = 0.0
    state = add_waypoint_state(
        make_state(env, x=[5.0, 10.0], y=[5.0, 10.0], z=[5.0, 5.0]),
        [4.5, 4.5, 5.5, 5.5],
    )
    _, state1, reward1, _, done1 = env.step(
        state, jnp.zeros((2, 3), dtype=jnp.float32), jax.random.PRNGKey(10)
    )
    assert jnp.all(reward1 == 0.0)
    assert bool(state1[2]["reached"][0])
    assert not bool(state1[2]["reached"][1])
    assert not bool(done1)

    # Move the second aircraft into the still-active checkpoint; both active agents
    # receive exactly the same sparse team reward and the check-in mask resets.
    agents = {
        **state1[0],
        "x": state1[0]["x"].at[1].set(5.0),
        "y": state1[0]["y"].at[1].set(5.0),
        # Waypoint check-in is XY-only; keep vertical separation so this fixture
        # tests cooperative checkpoint logic rather than the collision model.
        "z": state1[0]["z"].at[1].set(6.0),
    }
    _, state2, reward2, _, _ = env.step(
        (agents, state1[1], state1[2]),
        jnp.zeros((2, 3), dtype=jnp.float32),
        jax.random.PRNGKey(11),
    )
    assert jnp.all(reward2 == env.reward_hit_waypoint)
    assert not bool(jnp.any(state2[2]["reached"]))


def test_waypoint_team_failure_is_shared_only_by_agents_active_at_decision_time():
    """A loss transition is shared, while already-dead agents stay reward-inert."""
    env = make_waypoint_env(
        n_agents=3,
        per_agent_team=jnp.array([0, 0, 0], dtype=jnp.int32),
        reward_team_failure=5.0,
    )
    state = add_waypoint_state(
        make_state(
            env,
            x=[-0.1, 10.0, 12.0],
            y=[5.0, 10.0, 12.0],
            z=[5.0, 5.0, 5.0],
            alive=[1.0, 1.0, 0.0],
            health=[1.0, 1.0, 0.0],
        ),
        [15.0, 15.0, 16.0, 16.0],
    )
    _, _, reward, _, done = env.step(
        state, jnp.zeros((3, 3), dtype=jnp.float32), jax.random.PRNGKey(12)
    )
    assert reward[0] == -5.0
    assert reward[1] == -5.0
    assert reward[2] == 0.0
    assert bool(done)


def test_waypoint_rejects_opponent_team_configuration():
    """Waypoint is defined as one cooperative team, not a mixed-reward two-team mode."""
    try:
        make_waypoint_env(per_agent_team=jnp.array([0, 1], dtype=jnp.int32))
    except ValueError as exc:
        assert "single-team cooperative" in str(exc)
    else:  # pragma: no cover - failure path
        raise AssertionError("Waypoint accepted a team-1 aircraft")


def test_waypoint_aircraft_observations_are_range_limited():
    """Waypoint exposes local teammates only, leaving the joint state partially observed."""
    env = make_waypoint_env(
        n_agents=3,
        per_agent_team=jnp.array([0, 0, 0], dtype=jnp.int32),
        communication_range=2.0,
        use_stochastic_comm=False,
    )
    state = add_waypoint_state(
        make_state(
            env,
            x=[5.0, 6.0, 15.0],
            y=[5.0, 5.0, 15.0],
            z=[5.0, 5.0, 5.0],
        ),
        [10.0, 10.0, 11.0, 11.0],
    )
    obs = env.get_observation(state, None, None, jax.random.PRNGKey(13), jnp.int32(0))
    row_width = 8 + env._num_agent_types
    rows = obs[: env.max_agent_in_vec_obs * row_width].reshape(env.max_agent_in_vec_obs, row_width)
    assert rows[0, 0] == 1.0  # ego
    assert rows[1, 0] == 1.0  # nearby teammate
    assert rows[2, 0] == 0.0  # distant teammate is hidden
