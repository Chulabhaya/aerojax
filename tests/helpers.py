"""Shared pytest helpers for AeroJAX environment tests."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from aerojax import AeroJAX


def make_env(**kwargs) -> AeroJAX:
    """Create a small deterministic environment with test-friendly defaults."""
    defaults = dict(
        n_agents=2,
        per_agent_team=jnp.array([0, 1], dtype=jnp.int32),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        reward_game_won=0.0,
        reward_defeat_one_opponent=0.0,
        reward_detection=0.0,
        reward_damage=0.0,
        reward_idle=0.0,
        reward_agent_disabled=0.0,
        reward_collision_agent=0.0,
        reward_collision_obstacle=0.0,
        reward_hit_waypoint=0.0,
        divide_reward_by_team_size=False,
    )
    defaults.update(kwargs)
    return AeroJAX(**defaults)


def make_state(
    env: AeroJAX,
    *,
    x,
    y,
    z,
    heading=None,
    pitch=None,
    flight_path_angle=None,
    angle_of_attack=None,
    speed=None,
    health=None,
    alive=None,
    tracked=None,
    episode_length: int = 0,
):
    """Build a minimal valid AeroJAX state tuple for hand-checkable tests."""
    x = jnp.asarray(x, dtype=jnp.float32)
    y = jnp.asarray(y, dtype=jnp.float32)
    z = jnp.asarray(z, dtype=jnp.float32)
    n = x.shape[0]

    if speed is None:
        speed = jnp.full((n,), 300.0, dtype=jnp.float32)
    else:
        speed = jnp.asarray(speed, dtype=jnp.float32)
    if heading is None:
        heading = jnp.zeros((n,), dtype=jnp.float32)
    else:
        heading = jnp.asarray(heading, dtype=jnp.float32)
    if flight_path_angle is None:
        flight_path_angle = jnp.zeros((n,), dtype=jnp.float32)
    else:
        flight_path_angle = jnp.asarray(flight_path_angle, dtype=jnp.float32)
    if angle_of_attack is None:
        angle_of_attack = jnp.zeros((n,), dtype=jnp.float32)
    else:
        angle_of_attack = jnp.asarray(angle_of_attack, dtype=jnp.float32)
    if pitch is None:
        pitch = flight_path_angle + angle_of_attack
    else:
        pitch = jnp.asarray(pitch, dtype=jnp.float32)
    if health is None:
        health = jnp.ones((n,), dtype=jnp.float32)
    else:
        health = jnp.asarray(health, dtype=jnp.float32)
    if alive is None:
        alive = jnp.ones((n,), dtype=jnp.float32)
    else:
        alive = jnp.asarray(alive, dtype=jnp.float32)
    if tracked is None:
        tracked = jnp.zeros((n, n), dtype=jnp.float32)
    else:
        tracked = jnp.asarray(tracked, dtype=jnp.float32)

    vxy = speed * jnp.cos(flight_path_angle)
    agent_state = {
        "x": x,
        "y": y,
        "z": z,
        "v": speed,
        "vx": vxy * jnp.cos(heading),
        "vy": vxy * jnp.sin(heading),
        "vz": speed * jnp.sin(flight_path_angle),
        "heading": heading,
        "roll": jnp.zeros((n,), dtype=jnp.float32),
        "pitch": pitch,
        "flight_path_angle": flight_path_angle,
        "angle_of_attack": angle_of_attack,
        "ail_cmd": jnp.zeros((n,), dtype=jnp.float32),
        "ele_cmd": jnp.zeros((n,), dtype=jnp.float32),
        "thr_cmd": jnp.zeros((n,), dtype=jnp.float32),
        "n": jnp.ones((n,), dtype=jnp.float32),
        "health": health,
        "alive": alive,
        "type": env._per_agent_type,
        "tracked": tracked,
    }
    map_state = {
        "map_idx": jnp.int32(0),
        "waypoint_location": jnp.zeros(4, dtype=jnp.float32),
        "waypoint_enabled": jnp.float32(0.0),
        "aux_rewards_factor": jnp.float32(1.0),
        "episode_length": jnp.int32(episode_length),
    }
    return agent_state, map_state


def agent_feature_rows(env: AeroJAX, obs: jax.Array) -> jax.Array:
    """Return the repeated per-agent portion of one observation as rows.

    Row layout is:
        seen, same_team, x, y, z, heading, speed, health, type_one_hot...
    """
    row_width = 8 + env._num_agent_types
    return obs[: env.max_agent_in_vec_obs * row_width].reshape(
        env.max_agent_in_vec_obs, row_width
    )


def assert_tree_allclose(a, b, *, atol: float = 1e-6) -> None:
    """Assert that two JAX pytrees have numerically equal leaves."""
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    assert len(leaves_a) == len(leaves_b)
    for left, right in zip(leaves_a, leaves_b):
        np.testing.assert_allclose(np.asarray(left), np.asarray(right), atol=atol)
