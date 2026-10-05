"""Shared helpers for BVR-specific AeroJAX tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from aerojax import AeroJAXBVR
from tests.helpers import dense_pairwise_agent_geometry


def make_bvr_env(**kwargs) -> AeroJAXBVR:
    """Create a deterministic small BVR environment with test-friendly defaults."""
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
        collision_range=0.05,
        missiles_per_agent=2,
        radar_range=100.0,
        missile_launch_max_range=100.0,
        episode_ends_one_team_dead=False,
    )
    defaults.update(kwargs)
    return AeroJAXBVR(**defaults)


def dense_radar_to_file(env: AeroJAXBVR, radar_track) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Convert dense ``radar_track[target, observer]`` test fixtures to finite files."""
    dense = np.asarray(radar_track, dtype=np.float32)
    n = dense.shape[0]
    ids = np.full((n, env.max_radar_tracks), -1, dtype=np.int32)
    quality = np.zeros((n, env.max_radar_tracks), dtype=np.float32)
    for observer in range(n):
        targets = np.flatnonzero(dense[:, observer] > 0.0)
        # Dense tests are small/nonbinding. Target-ID order gives deterministic files;
        # downstream fire control ranks by actual range rather than slot position.
        count = min(targets.size, env.max_radar_tracks)
        if count:
            selected = targets[:count]
            ids[observer, :count] = selected
            quality[observer, :count] = dense[selected, observer]
    return jnp.asarray(ids), jnp.asarray(quality)


def radar_score_matrix(env: AeroJAXBVR, agent_state: dict) -> jax.Array:
    """Evaluate the production finite radar scorer for every observer-target pair."""
    ids = jnp.broadcast_to(
        jnp.arange(env.n_agents, dtype=jnp.int32)[None, :],
        (env.n_agents, env.n_agents),
    )
    valid = jnp.ones_like(ids, dtype=bool)
    return env._radar_score_for_ids(agent_state, ids, valid).T


def dense_radar_track_from_file(env: AeroJAXBVR, bvr_state: dict) -> jax.Array:
    """Expand a finite radar file into target-major dense form for assertions only."""
    ids = np.asarray(bvr_state["radar_track_ids"])
    quality = np.asarray(bvr_state["radar_track"])
    dense = np.zeros((env.n_agents, env.n_agents), dtype=np.float32)
    for observer in range(env.n_agents):
        for slot, target in enumerate(ids[observer]):
            if target >= 0:
                dense[target, observer] = quality[observer, slot]
    return jnp.asarray(dense)


def dense_radar_track_step_reference(
    env: AeroJAXBVR, agent_state: dict, previous_track: jax.Array
) -> jax.Array:
    """Independent dense small-N oracle for radar integration and decay."""
    geometry = dense_pairwise_agent_geometry(agent_state)
    distance = jnp.sqrt(jnp.maximum(geometry["dist_sq"], 1e-6))
    range_score = jnp.clip(1.0 - distance / jnp.maximum(env.radar_range, 1e-6), 0.0, 1.0)
    az_limit = jnp.maximum(env.radar_half_horizontal_angle, 1e-6)
    el_limit = jnp.maximum(env.radar_half_vertical_angle, 1e-6)
    az_score = jnp.clip(1.0 - jnp.abs(geometry["yaw_error"]) / az_limit, 0.0, 1.0)
    el_score = jnp.clip(1.0 - jnp.abs(geometry["pitch_error"]) / el_limit, 0.0, 1.0)
    alive = agent_state["alive"]
    enemy_pairs = (env._per_agent_team[:, None] != env._per_agent_team[None, :]).astype(jnp.float32)
    can_track = enemy_pairs * alive[:, None] * alive[None, :]
    radar_score = range_score * az_score * el_score * can_track
    no_evidence = (radar_score <= 0.0).astype(jnp.float32)
    delta = radar_score * env.radar_track_gain - no_evidence * env.radar_track_decay
    return jnp.clip(previous_track + env.time_delta * delta, 0.0, 1.0) * can_track


def make_bvr_state(
    env: AeroJAXBVR,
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
    radar_track=None,
    bvr_overrides=None,
    episode_length: int = 0,
):
    """Build a valid BVR state tuple with hand-checkable aircraft/missile values."""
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

    bvr_state = env._empty_bvr_state()
    if radar_track is not None:
        ids, quality = dense_radar_to_file(env, radar_track)
        bvr_state = {
            **bvr_state,
            "radar_track_ids": ids,
            "radar_track": quality,
            "radar_fresh": ids >= 0,
        }
    if bvr_overrides is not None:
        bvr_state = {**bvr_state, **bvr_overrides}
        if "radar_track_ids" in bvr_overrides and "radar_fresh" not in bvr_overrides:
            bvr_state = {**bvr_state, "radar_fresh": bvr_state["radar_track_ids"] >= 0}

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
        "tracked_ids": jnp.full((n, env.local_track_capacity), -1, dtype=jnp.int32),
        "tracked": jnp.zeros((n, env.local_track_capacity), dtype=jnp.float32),
        "contact_ids": jnp.full((n, contact_width), -1, dtype=jnp.int32),
        "contact_valid": jnp.zeros((n, contact_width), dtype=jnp.bool_),
    }
    bvr_state = env._update_fused_contacts(agent_state, bvr_state)
    map_state = {
        "map_idx": jnp.int32(0),
        "aux_rewards_factor": jnp.float32(1.0),
        "episode_length": jnp.int32(episode_length),
    }
    return agent_state, map_state, bvr_state


def set_head_on_state(state):
    """Put a 1v1 BVR state in a symmetric head-on launch geometry."""
    agent_state, map_state, bvr_state = state
    x = jnp.array([10.0, 30.0], dtype=jnp.float32)
    y = jnp.array([10.0, 10.0], dtype=jnp.float32)
    z = jnp.array([5.0, 5.0], dtype=jnp.float32)
    heading = jnp.array([0.0, jnp.pi], dtype=jnp.float32)
    speed = jnp.array([300.0, 300.0], dtype=jnp.float32)
    vx = speed * jnp.cos(heading)
    vy = speed * jnp.sin(heading)
    agent_state = {
        **agent_state,
        "x": x,
        "y": y,
        "z": z,
        "heading": heading,
        "pitch": jnp.zeros(2, dtype=jnp.float32),
        "flight_path_angle": jnp.zeros(2, dtype=jnp.float32),
        "angle_of_attack": jnp.zeros(2, dtype=jnp.float32),
        "v": speed,
        "vx": vx,
        "vy": vy,
        "vz": jnp.zeros(2, dtype=jnp.float32),
        "alive": jnp.ones(2, dtype=jnp.float32),
        "health": jnp.ones(2, dtype=jnp.float32),
    }
    ids = jnp.full_like(bvr_state["radar_track_ids"], -1)
    quality = jnp.zeros_like(bvr_state["radar_track"])
    ids = ids.at[0, 0].set(1).at[1, 0].set(0)
    quality = quality.at[0, 0].set(1.0).at[1, 0].set(1.0)
    fused_ids = jnp.full_like(bvr_state["fused_contact_ids"], -1)
    fused_valid = jnp.zeros_like(bvr_state["fused_contact_valid"])
    fused_ids = fused_ids.at[0, 0].set(1).at[1, 0].set(0)
    fused_valid = fused_valid.at[0, 0].set(True).at[1, 0].set(True)
    bvr_state = {
        **bvr_state,
        "radar_track_ids": ids,
        "radar_track": quality,
        "radar_fresh": ids >= 0,
        "fused_contact_ids": fused_ids,
        "fused_contact_valid": fused_valid,
    }
    return agent_state, map_state, bvr_state


def bvr_ego_features(env: AeroJAXBVR, obs):
    """Return the BVR-specific ego feature block from one observation vector."""
    start = env.obs_var_shared_count + env.obs_var_ego_count
    return obs[start : start + env.obs_var_bvr_ego_count]


def inbound_missile_rows(env: AeroJAXBVR, obs):
    """Return the fixed inbound-missile observation rows from one observation vector."""
    start = env.obs_var_shared_count + env.obs_var_ego_count + env.obs_var_bvr_ego_count
    end = start + env.obs_var_inbound_missile_count
    return obs[start:end].reshape(env.max_inbound_missiles_in_obs, 7)
