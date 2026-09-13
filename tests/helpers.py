"""Shared pytest helpers for AeroJAX environment tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from aerojax import AeroJAXWVR


def dense_pairwise_agent_geometry(agent_states: dict) -> dict[str, jax.Array]:
    """Independent dense geometry oracle used only by small-N regression tests."""
    dx = agent_states["x"][:, None] - agent_states["x"][None, :]
    dy = agent_states["y"][:, None] - agent_states["y"][None, :]
    dz = agent_states["z"][:, None] - agent_states["z"][None, :]
    dist_sq = dx * dx + dy * dy + dz * dz

    cos_pitch = jnp.cos(agent_states["pitch"])
    sin_pitch = jnp.sin(agent_states["pitch"])
    cos_heading = jnp.cos(agent_states["heading"])
    sin_heading = jnp.sin(agent_states["heading"])
    forward_x = cos_pitch * cos_heading
    forward_y = cos_pitch * sin_heading
    forward_z = sin_pitch

    right_norm = jnp.sqrt(forward_x * forward_x + forward_y * forward_y)
    right_x_raw = -forward_y / jnp.maximum(right_norm, 1e-6)
    right_y_raw = forward_x / jnp.maximum(right_norm, 1e-6)
    right_x = jnp.where(right_norm > 1e-6, right_x_raw, 1.0)
    right_y = jnp.where(right_norm > 1e-6, right_y_raw, 0.0)
    right_z = jnp.zeros_like(right_x)

    up_x = -forward_z * right_y
    up_y = forward_z * right_x
    up_z = forward_x * right_y - forward_y * right_x

    roll = agent_states["roll"]
    cos_roll = jnp.cos(roll)
    sin_roll = jnp.sin(roll)
    body_right_x = cos_roll * right_x - sin_roll * up_x
    body_right_y = cos_roll * right_y - sin_roll * up_y
    body_right_z = cos_roll * right_z - sin_roll * up_z
    body_up_x = sin_roll * right_x + cos_roll * up_x
    body_up_y = sin_roll * right_y + cos_roll * up_y
    body_up_z = sin_roll * right_z + cos_roll * up_z

    los_forward = dx * forward_x[None, :] + dy * forward_y[None, :] + dz * forward_z[None, :]
    los_right = dx * body_right_x[None, :] + dy * body_right_y[None, :] + dz * body_right_z[None, :]
    los_up = dx * body_up_x[None, :] + dy * body_up_y[None, :] + dz * body_up_z[None, :]
    yaw_error = jnp.arctan2(los_right, los_forward)
    pitch_error = jnp.arctan2(
        los_up,
        jnp.maximum(jnp.sqrt(jnp.maximum(0.0, los_forward**2 + los_right**2)), 1e-6),
    )
    return {
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "dist_sq": dist_sq,
        "distance": jnp.sqrt(jnp.maximum(dist_sq, 0.0)),
        "body_x": los_forward,
        "body_y": los_right,
        "body_z": los_up,
        "yaw_error": yaw_error,
        "pitch_error": pitch_error,
    }


def make_env(**kwargs) -> AeroJAXWVR:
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
        divide_reward_by_team_size=False,
    )
    defaults.update(kwargs)
    return AeroJAXWVR(**defaults)


def _dense_wvr_tracks_to_file(env: AeroJAXWVR, tracked) -> tuple[jax.Array, jax.Array]:
    """Convert dense ``tracked[target, observer]`` test fixtures to finite track files."""
    dense = np.asarray(tracked, dtype=np.float32)
    n = dense.shape[0]
    ids = np.full((n, env.local_track_capacity), -1, dtype=np.int32)
    quality = np.zeros((n, env.local_track_capacity), dtype=np.float32)
    for observer in range(n):
        targets = np.flatnonzero(dense[:, observer] > 0.0)
        count = min(targets.size, env.local_track_capacity)
        if count:
            selected = targets[:count]
            ids[observer, :count] = selected
            quality[observer, :count] = dense[selected, observer]
    return jnp.asarray(ids), jnp.asarray(quality)


def wvr_track_quality(agent_state: dict, observer: int, target: int) -> jax.Array:
    """Return one observer-target lock quality from the finite WVR track file."""
    ids = agent_state["tracked_ids"][observer]
    quality = agent_state["tracked"][observer]
    return jnp.max(jnp.where(ids == target, quality, 0.0))


def make_state(
    env: AeroJAXWVR,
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
        tracked_ids = jnp.full((n, env.local_track_capacity), -1, dtype=jnp.int32)
        tracked_file = jnp.zeros((n, env.local_track_capacity), dtype=jnp.float32)
    else:
        tracked_ids, tracked_file = _dense_wvr_tracks_to_file(env, tracked)

    vxy = speed * jnp.cos(flight_path_angle)
    contact_width = max(env.local_aircraft_capacity, 1)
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
        "tracked_ids": tracked_ids,
        "tracked": tracked_file,
        "contact_ids": jnp.full((n, contact_width), -1, dtype=jnp.int32),
        "contact_valid": jnp.zeros((n, contact_width), dtype=jnp.bool_),
    }
    map_state = {
        "map_idx": jnp.int32(0),
        "aux_rewards_factor": jnp.float32(1.0),
        "episode_length": jnp.int32(episode_length),
    }
    return agent_state, map_state


def agent_feature_rows(env: AeroJAXWVR, obs: jax.Array) -> jax.Array:
    """Return the repeated per-agent portion of one observation as rows.

    Row layout is:
        seen, same_team, x, y, z, heading, speed, health, type_one_hot...
    """
    row_width = 8 + env._num_agent_types
    return obs[: env.max_agent_in_vec_obs * row_width].reshape(env.max_agent_in_vec_obs, row_width)


def assert_tree_allclose(a, b, *, atol: float = 1e-6) -> None:
    """Assert that two JAX pytrees have numerically equal leaves."""
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    assert len(leaves_a) == len(leaves_b)
    for left, right in zip(leaves_a, leaves_b, strict=False):
        np.testing.assert_allclose(np.asarray(left), np.asarray(right), atol=atol)
