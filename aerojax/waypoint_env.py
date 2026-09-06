"""Waypoint-navigation AeroJAX environment.

Waypoint training is a navigation/control task rather than a combat task. This
module keeps waypoint state, waypoint rewards, and waypoint observations separate
from WVR and BVR so those combat environments do not carry unrelated branches in
their hot paths.
"""

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionBlock, ActionSpec
from aerojax.base_env import AeroJAXBase, _wrap_pi


class AeroJAXWaypoint(AeroJAXBase):
    """Navigation environment where aircraft fly through randomly sampled waypoints."""

    def __init__(
        self,
        *args,
        waypoint_size: float = 1.2,
        reward_hit_waypoint: float = 10.0,
        reward_step: float = 0.0,
        **kwargs,
    ):
        """Initialize the 3D aircraft-control waypoint environment.

        Args:
            *args: Positional arguments forwarded to :class:`AeroJAXBase`.
            waypoint_size: Width/height of each square waypoint in km.
            reward_hit_waypoint: Per-agent reward for entering the active waypoint.
            reward_step: Optional per-step reward added to living agents.
            **kwargs: Shared aircraft/map/reward arguments forwarded to the base class.
        """
        kwargs.setdefault("episode_ends_one_team_dead", False)
        super().__init__(*args, **kwargs)
        self.waypoint_size = waypoint_size
        self.reward_hit_waypoint = reward_hit_waypoint
        self.reward_step = reward_step
        self.obs_var_waypoint_count = 5
        self._waypoint_normalizer = jnp.array(
            [self.limits[0], self.limits[1], self.limits[0], self.limits[1]],
            dtype=jnp.float32,
        )
        observation_dim = (
            self.obs_var_shared_count
            + self.obs_var_ego_count
            + self.obs_var_waypoint_count
            + self.obs_var_obstacle_count
        )
        self._configure_environment_api(
            action_spec=ActionSpec.of(ActionBlock.continuous("flight_controls", 3)),
            observation_dim=observation_dim,
            observation_vmap_in_axes=(None, None, None, 0, 0),
        )

    def _sample_waypoint_state(self, key: jax.Array) -> dict:
        """Sample an always-active square waypoint inside map bounds."""
        lower_left = jax.random.uniform(
            key,
            shape=(2,),
            minval=jnp.zeros(2, dtype=jnp.float32),
            maxval=self._limits_xy - self.waypoint_size,
            dtype=jnp.float32,
        )
        return {
            "location": jnp.array(
                [
                    lower_left[0],
                    lower_left[1],
                    lower_left[0] + self.waypoint_size,
                    lower_left[1] + self.waypoint_size,
                ],
                dtype=jnp.float32,
            ),
            "enabled": jnp.float32(1.0),
        }

    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict, dict]]:
        """Reset aircraft, map, and waypoint state, then build observations."""
        key, waypoint_key = jax.random.split(key)
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        waypoint_state = self._sample_waypoint_state(waypoint_key)
        state = (agent_state, map_state, waypoint_state)
        obs_keys = jax.random.split(key, self.n_agents)
        obs = self.v_get_observation(
            state,
            jnp.zeros((self.n_agents, self.n_agents), dtype=jnp.float32),
            jnp.zeros((self.n_agents,), dtype=jnp.float32),
            obs_keys,
            self._agent_indices,
        )
        return obs, state

    def step(self, states: tuple[dict, dict, dict], actions: jax.Array, key: jax.Array):
        """Advance aircraft, score waypoint hits, and respawn the waypoint after a hit."""
        actions = self.action_spec.sanitize(actions)
        agent_states, map_state, waypoint_state = states
        agent_states = self._step_agent_models(agent_states, actions)

        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive_pre = agent_states["alive"]
        alive = alive_pre

        out_of_bounds = (
            (x < 0)
            | (x > self.limits[0])
            | (y < 0)
            | (y > self.limits[1])
            | (z < 0)
            | (z > self.limits[2])
        )
        alive = alive * (1.0 - out_of_bounds.astype(jnp.float32))

        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dz = z[:, None] - z[None, :]
        collided = (
            (dx * dx + dy * dy < self.collision_range)
            & (jnp.abs(dz) < self.collision_altitude)
            & (alive[:, None] == 1)
            & (alive[None, :] == 1)
            & self._non_self_mask
        )
        collided = jnp.any(collided, axis=1)
        alive = alive * (1.0 - collided.astype(jnp.float32))

        if self._maps_names != "empty":
            boxes = self._maps["boxes"][map_state["map_idx"]]
            hit_box = (
                (x[:, None] > boxes[None, :, 0])
                & (x[:, None] < boxes[None, :, 2])
                & (y[:, None] > boxes[None, :, 1])
                & (y[:, None] < boxes[None, :, 3])
            )
            hit_box = jnp.any(hit_box, axis=1).astype(jnp.float32)
        else:
            hit_box = jnp.zeros_like(alive)
        alive = alive * (1.0 - hit_box)

        wp = waypoint_state["location"]
        hit_waypoint = (
            (waypoint_state["enabled"] > 0)
            & (alive_pre == 1)
            & (alive == 1)
            & (x >= wp[0])
            & (x <= wp[2])
            & (y >= wp[1])
            & (y <= wp[3])
        )
        any_hit = jnp.any(hit_waypoint)
        key, waypoint_key = jax.random.split(key)
        sampled_waypoint = self._sample_waypoint_state(waypoint_key)
        waypoint_state = {
            "location": jnp.where(any_hit, sampled_waypoint["location"], wp),
            "enabled": jnp.float32(1.0),
        }

        reward = self.reward_step * alive + self.reward_hit_waypoint * hit_waypoint.astype(
            jnp.float32
        )
        if self.reward_collision_agent > 0:
            reward = reward - self.reward_collision_agent * collided.astype(jnp.float32)
        if self.reward_collision_obstacle > 0:
            reward = reward - self.reward_collision_obstacle * (out_of_bounds + hit_box) * alive_pre
        if self.divide_reward_by_team_size:
            reward = reward / self.n_agents
        reward = reward * alive_pre

        map_state = {
            "map_idx": map_state["map_idx"],
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }
        health = agent_states["health"] * alive
        agent_states = {**agent_states, "alive": alive, "health": health}
        next_states = (agent_states, map_state, waypoint_state)

        obs_keys = jax.random.split(key, self.n_agents)
        obs = self.v_get_observation(
            next_states,
            jnp.zeros((self.n_agents, self.n_agents), dtype=jnp.float32),
            hit_waypoint.astype(jnp.float32),
            obs_keys,
            self._agent_indices,
        )
        dones = (1.0 - alive).astype(jnp.bool_)
        episode_done = jnp.all(dones)
        episode_done = episode_done | (map_state["episode_length"] >= self.max_episode_length)
        return obs, next_states, reward, dones, episode_done

    def _observation_tail(
        self,
        agent_states: dict,
        map_state: dict,
        waypoint_state: dict,
        agent_id: int | jax.Array,
    ) -> list[jax.Array]:
        """Return waypoint and optional obstacle features for one agent."""
        waypoint_origin = jnp.array(
            [
                agent_states["x"][agent_id],
                agent_states["y"][agent_id],
                agent_states["x"][agent_id],
                agent_states["y"][agent_id],
            ],
            dtype=jnp.float32,
        )
        waypoint_obs = (waypoint_state["location"] - waypoint_origin) / self._waypoint_normalizer
        additional_obs = [waypoint_obs, jnp.array([waypoint_state["enabled"]], dtype=jnp.float32)]
        if self._maps_names != "empty":
            boxes = self._maps["boxes"][map_state["map_idx"]]
            additional_obs.append((boxes / self._box_normalizer).flatten())
        return additional_obs

    def _build_aircraft_observation_rows(
        self,
        agent_states: dict,
        seen: jax.Array,
        sorted_indices: jax.Array,
        agent_id: int | jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Build aircraft rows and ego-attitude features for navigation observations."""
        sorted_indices = sorted_indices[: self.max_agent_in_vec_obs]
        same_team = (self._per_agent_team == self._per_agent_team[agent_id]).astype(jnp.float32)
        relative_x = agent_states["x"] - agent_states["x"][agent_id]
        relative_y = agent_states["y"] - agent_states["y"][agent_id]
        relative_z = agent_states["z"] - agent_states["z"][agent_id]

        pitch_ego = agent_states["pitch"][agent_id]
        heading_ego = agent_states["heading"][agent_id]
        roll_ego = agent_states["roll"][agent_id]
        forward = jnp.array(
            [
                jnp.cos(pitch_ego) * jnp.cos(heading_ego),
                jnp.cos(pitch_ego) * jnp.sin(heading_ego),
                jnp.sin(pitch_ego),
            ],
            dtype=jnp.float32,
        )
        right_horizontal = jnp.cross(self._world_up, forward)
        right_horizontal_norm = jnp.linalg.norm(right_horizontal)
        right_horizontal = jnp.where(
            right_horizontal_norm > 1e-6,
            right_horizontal / right_horizontal_norm,
            self._right_fallback,
        )
        up_horizontal = jnp.cross(forward, right_horizontal)
        right = jnp.cos(roll_ego) * right_horizontal - jnp.sin(roll_ego) * up_horizontal
        up = jnp.sin(roll_ego) * right_horizontal + jnp.cos(roll_ego) * up_horizontal

        relative_position_world = jnp.stack([relative_x, relative_y, relative_z], axis=-1)
        relative_x_body = jnp.sum(relative_position_world * forward[None, :], axis=-1)
        relative_y_body = jnp.sum(relative_position_world * right[None, :], axis=-1)
        relative_z_body = jnp.sum(relative_position_world * up[None, :], axis=-1)
        relative_heading = _wrap_pi(agent_states["heading"] - agent_states["heading"][agent_id])
        relative_v = agent_states["v"] - agent_states["v"][agent_id]

        relative_x_body = relative_x_body.at[agent_id].set(agent_states["x"][agent_id])
        relative_y_body = relative_y_body.at[agent_id].set(agent_states["y"][agent_id])
        relative_z_body = relative_z_body.at[agent_id].set(agent_states["z"][agent_id])
        relative_heading = relative_heading.at[agent_id].set(agent_states["heading"][agent_id])
        relative_v = relative_v.at[agent_id].set(agent_states["v"][agent_id])

        selected_seen = seen[sorted_indices].astype(jnp.float32)
        selected_indices = sorted_indices
        selected_max_health = self._per_agent_max_health[selected_indices]
        speed_denominator = jnp.maximum(self.v_max - self.v_min, 1e-6)
        speed_values = selected_seen * relative_v[selected_indices] / speed_denominator
        speed_values = speed_values.at[0].set(
            (selected_seen[0] * relative_v[selected_indices][0] - self.v_min) / speed_denominator
        )
        aircraft_rows = jnp.concatenate(
            [
                selected_seen[..., None],
                (selected_seen * same_team[selected_indices])[..., None],
                (selected_seen * relative_x_body[selected_indices])[..., None] / self.limits[0],
                (selected_seen * relative_y_body[selected_indices])[..., None] / self.limits[1],
                (selected_seen * relative_z_body[selected_indices])[..., None] / self.limits[2],
                (selected_seen * relative_heading[selected_indices] / jnp.pi)[..., None],
                speed_values[..., None],
                (selected_seen * agent_states["health"][selected_indices])[..., None]
                / jnp.maximum(selected_max_health[..., None], 1e-6),
                selected_seen[..., None] * self._agent_type_one_hot[selected_indices],
            ],
            axis=1,
        ).flatten()
        ego_attitude = jnp.array(
            [
                (agent_states["angle_of_attack"][agent_id] - self.angle_of_attack_min)
                / (self.angle_of_attack_max - self.angle_of_attack_min),
                (agent_states["flight_path_angle"][agent_id] - self.flight_path_angle_min)
                / (self.flight_path_angle_max - self.flight_path_angle_min),
                (agent_states["pitch"][agent_id] - self.pitch_angle_min)
                / (self.pitch_angle_max - self.pitch_angle_min),
                (agent_states["roll"][agent_id] - self.roll_min) / (self.roll_max - self.roll_min),
            ],
            dtype=jnp.float32,
        )
        return aircraft_rows, ego_attitude

    def get_observation(
        self, states: tuple[dict, dict, dict], sensor_state, auxiliary_state, rng, agent_id
    ):
        """Generate one waypoint observation with aircraft rows and waypoint geometry."""
        del sensor_state, auxiliary_state, rng
        agent_states, map_state, waypoint_state = states
        distance = jnp.sqrt(
            jnp.square(agent_states["x"][agent_id] - agent_states["x"])
            + jnp.square(agent_states["y"][agent_id] - agent_states["y"])
            + jnp.square(agent_states["z"][agent_id] - agent_states["z"])
        )
        seen = agent_states["alive"] == 1
        ranking = jnp.where(seen, distance, self._far_distance)
        ranking = jnp.where(self._agent_indices == agent_id, -1.0, ranking)
        ranking = ranking + self._agent_indices.astype(jnp.float32) * jnp.finfo(jnp.float32).eps
        sorted_indices = jnp.argsort(ranking)[: self.max_agent_in_vec_obs]
        aircraft_rows, ego_attitude = self._build_aircraft_observation_rows(
            agent_states, seen, sorted_indices, agent_id
        )
        vector_obs = jnp.concatenate([aircraft_rows, ego_attitude])
        return jnp.concatenate(
            [vector_obs] + self._observation_tail(agent_states, map_state, waypoint_state, agent_id)
        )

    def get_render_data(self, states: tuple[dict, dict, dict]):
        """Return aircraft render metadata plus the active waypoint box."""
        agent_states, map_state, waypoint_state = states
        meta = super().get_render_data((agent_states, map_state))
        meta["waypoint_location"] = waypoint_state["location"].astype(jnp.float32)
        meta["waypoint_enabled"] = waypoint_state["enabled"].astype(jnp.float32)
        return meta
