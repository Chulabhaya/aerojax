"""Shared pytest helpers for AeroJAX environment tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from aerojax import AeroJAXWVR


def dense_pairwise_agent_geometry(agent_states: dict) -> dict[str, jax.Array]:
    """Small-N oracle using independent NumPy Euler rotation matrices."""
    xyz = np.stack([np.asarray(agent_states[k]) for k in ("x", "y", "z")], axis=-1)
    delta = xyz[:, None, :] - xyz[None, :, :]
    rotations = []
    for h, p, r in zip(
        *(np.asarray(agent_states[k]) for k in ("heading", "pitch", "roll")), strict=True
    ):
        ch, sh, cp, sp, cr, sr = np.cos(h), np.sin(h), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
        yaw = np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1]])
        pitch = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
        bank = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        rotations.append(yaw @ pitch @ bank)
    body = np.einsum("toi,oij->toj", delta, np.stack(rotations))
    dist_sq = np.sum(delta**2, axis=-1)
    bx, by, bz = (body[..., i] for i in range(3))
    return {
        name: jnp.asarray(value, dtype=jnp.float32)
        for name, value in {
            "dx": delta[..., 0],
            "dy": delta[..., 1],
            "dz": delta[..., 2],
            "dist_sq": dist_sq,
            "distance": np.sqrt(dist_sq),
            "body_x": bx,
            "body_y": by,
            "body_z": bz,
            "yaw_error": np.arctan2(by, bx),
            "pitch_error": np.arctan2(bz, np.maximum(np.hypot(bx, by), 1e-6)),
        }.items()
    }


def make_env(env_cls=AeroJAXWVR, **kwargs):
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
    return env_cls(**defaults)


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
