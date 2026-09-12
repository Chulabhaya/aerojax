"""Within-visual-range AeroJAX environment."""

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionBlock, ActionSpec
from aerojax.base_env import AeroJAXBase, _pairwise_agent_geometry, _wrap_pi


class AeroJAXWVR(AeroJAXBase):
    """WVR environment with visual/cone sensing and direct lock-on damage."""

    def __init__(self, *args, **kwargs):
        """Initialize the WVR action/observation schema around shared aircraft physics."""
        super().__init__(*args, **kwargs)
        observation_dim = (
            self.obs_var_shared_count + self.obs_var_ego_count + self.obs_var_obstacle_count
        )
        self._configure_environment_api(
            action_spec=ActionSpec.of(ActionBlock.continuous("flight_controls", 3)),
            observation_dim=observation_dim,
            observation_vmap_in_axes=(None, None, 0, 0, 0),
        )

    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict]]:
        """Reset aircraft/map state and build initial direct-visibility observations."""
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        state = (agent_state, map_state)
        geometry = _pairwise_agent_geometry(agent_state)
        if self.use_stochastic_comm:
            obs_keys = jax.random.split(key, self.n_agents)
        else:
            obs_keys = jnp.broadcast_to(key, (self.n_agents, 2))
        obs = self._build_observations(
            state,
            jnp.zeros((self.n_agents, self.n_agents), dtype=jnp.float32),
            geometry,
            obs_keys,
        )
        return obs, state

    def step(self, states: tuple[dict, dict], actions: jax.Array | int, key: jax.Array):
        """Execute one timestep of the environment dynamics.

        This method advances the environment by one timestep, updating agent physics,
        checking for detections/damage/collisions, computing rewards, and generating
        new observations.

        Args:
            states: Tuple of (agent_states, map_state) dictionaries containing full
                environment state.
            actions: Action array of shape (n_agents, 3) with values in [-1, 1].
            key: JAX random key for stochastic elements.

        Returns:
            Tuple of (obs, next_states, reward, dones, episode_done):
                - obs: Observation array of shape (n_agents, obs_dim)
                - next_states: Updated (agent_states, map_state) tuple
                - reward: Reward array of shape (n_agents,)
                - dones: Boolean array of shape (n_agents,) indicating dead agents
                - episode_done: Boolean scalar indicating episode termination
        """
        actions = self.action_spec.sanitize(actions)
        agent_states, map_state = states
        alive_pre = agent_states["alive"]
        agent_states = self._step_agent_models(agent_states, actions)

        num_agents = agent_states["x"].shape[0]
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        teams = self._per_agent_team
        tracked = agent_states["tracked"]

        alive_team0_pre = jnp.sum(alive_pre * (teams == 0))
        alive_team1_pre = jnp.sum(alive_pre * (teams == 1))

        out_of_bounds = (
            (x < 0)
            | (x > self.limits[0])
            | (y < 0)
            | (y > self.limits[1])
            | (z < 0)
            | (z > self.limits[2])
        )
        alive = alive * (1 - out_of_bounds)

        geometry = _pairwise_agent_geometry(agent_states)
        dx = geometry["dx"]
        dy = geometry["dy"]
        dz = geometry["dz"]
        collided = (
            (jnp.square(dx) + jnp.square(dy) < self.collision_range)
            & (jnp.abs(dz) < self.collision_altitude)
            & (alive[:, None] == 1)
            & (alive[None, :] == 1)
            & self._non_self_mask
        )
        collided = jnp.any(collided, axis=1)
        alive = alive * (1 - collided)

        dist_3d = geometry["dist_sq"]
        very_close = dist_3d < self.very_close_cone_depth
        yaw_error = geometry["yaw_error"]
        pitch_error = geometry["pitch_error"]
        view_cone = (
            (dist_3d < self.view_range_sq)
            & (jnp.abs(yaw_error) < self.cone_horizontal_angle * 0.5)
            & (jnp.abs(pitch_error) < self.cone_vertical_angle * 0.5)
        )
        can_detect = (
            (very_close | view_cone)
            & self._enemy_mask
            & (alive[:, None] == 1)
            & (alive[None, :] == 1)
        )

        if self.use_stochastic_obs:
            key, detect_key = jax.random.split(key)
            detection_probability = jnp.clip(
                1.0 - dist_3d / jnp.maximum(self.view_range_sq, 1e-6), 0.0, 1.0
            )
            detection_probability = jnp.where(very_close, 1.0, detection_probability)
            detected_now = can_detect & (
                jax.random.uniform(detect_key, shape=dist_3d.shape) <= detection_probability
            )
        else:
            detected_now = can_detect

        has_detected = detected_now.astype(jnp.float32)
        damage_cone = (
            (dist_3d < self.damage_range_sq)
            & (jnp.abs(yaw_error) < self.damage_cone_horizontal_angle * 0.5)
            & (jnp.abs(pitch_error) < self.damage_cone_vertical_angle * 0.5)
            & self._enemy_mask
            & (alive[:, None] == 1)
            & (alive[None, :] == 1)
        )
        tracked = jnp.where(damage_cone, tracked + self.time_delta, 0.0)
        damage_scale = jnp.clip(
            (tracked - self.min_tracking_time)
            / jnp.maximum(self.max_tracking_time - self.min_tracking_time, 1e-6),
            0.0,
            1.0,
        )
        damage = self.damage_per_second * self.time_delta * damage_scale * damage_cone
        damage_taken = jnp.sum(damage, axis=1)
        health_pre = agent_states["health"]
        health = jnp.maximum(health_pre - damage_taken, 0.0)
        alive = alive * (health > 0)

        if self.healing_per_second > 0:
            being_damaged = damage_taken > 0
            health = jnp.where(
                (alive > 0) & (~being_damaged),
                jnp.minimum(health + self.healing_per_second * self.time_delta, 1.0),
                health,
            )

        took_damage = (damage_taken > 0).astype(jnp.float32)
        dealt_damage = jnp.sum(damage, axis=0)
        alive_team0 = jnp.sum(alive * (teams == 0))
        alive_team1 = jnp.sum(alive * (teams == 1))

        map_state = dict(map_state)
        map_state["step"] = map_state["step"] + 1
        team_dead = (alive_team0 == 0) | (alive_team1 == 0)
        timeout = map_state["step"] >= self.max_episode_length
        episode_done = timeout | (self.episode_ends_one_team_dead & team_dead)

        reward_info = {}
        reward = jnp.zeros(num_agents, dtype=jnp.float32)
        if self.reward_detection != 0:
            reward_detection = self.reward_detection * jnp.sum(has_detected, axis=0)
            reward = reward + reward_detection
            reward_info["reward_detection"] = reward_detection
        if self.reward_damage != 0:
            reward_damage = self.reward_damage * dealt_damage
            reward = reward + reward_damage
            reward_info["reward_damage"] = reward_damage
        if self.reward_idle != 0:
            reward_idle = self.reward_idle * alive_pre
            reward = reward + reward_idle
            reward_info["reward_idle"] = reward_idle
        if self.reward_agent_disabled != 0:
            disabled = (alive_pre > 0) & (alive == 0)
            reward_agent_disabled = self.reward_agent_disabled * disabled.astype(jnp.float32)
            reward = reward + reward_agent_disabled
            reward_info["reward_agent_disabled"] = reward_agent_disabled
        if self.reward_collision_agent != 0:
            reward_collision_agent = self.reward_collision_agent * collided.astype(jnp.float32)
            reward = reward + reward_collision_agent
            reward_info["reward_collision_agent"] = reward_collision_agent
        if self.reward_collision_obstacle != 0:
            reward_collision_obstacle = self.reward_collision_obstacle * out_of_bounds.astype(jnp.float32)
            reward = reward + reward_collision_obstacle
            reward_info["reward_collision_obstacle"] = reward_collision_obstacle

        kill_delta_team0 = jnp.maximum(alive_team1_pre - alive_team1, 0.0)
        kill_delta_team1 = jnp.maximum(alive_team0_pre - alive_team0, 0.0)
        if self.divide_reward_by_team_size:
            kill_delta_team0 = kill_delta_team0 / jnp.maximum(self.n_agents_team1, 1)
            kill_delta_team1 = kill_delta_team1 / jnp.maximum(self.n_agents_team0, 1)
        attrition = self._share_team_scalars(kill_delta_team0, kill_delta_team1, alive_pre)
        reward_attrition = self.reward_defeat_one_opponent * attrition
        reward = reward + reward_attrition
        reward_info["reward_defeat_one_opponent"] = reward_attrition

        team0_won = (alive_team1 == 0) & (alive_team0 > 0)
        team1_won = (alive_team0 == 0) & (alive_team1 > 0)
        team0_terminal = self.reward_game_won * (
            team0_won.astype(jnp.float32) - team1_won.astype(jnp.float32)
        )
        team1_terminal = -team0_terminal
        terminal_reward = self._share_team_scalars(team0_terminal, team1_terminal, alive_pre)
        reward_info["reward_game_won"] = terminal_reward

        auxiliary_reward = reward
        reward = map_state["aux_rewards_factor"] * auxiliary_reward + terminal_reward

        agent_states = {
            "x": x,
            "y": y,
            "z": z,
            "v": agent_states["v"],
            "vx": agent_states["vx"],
            "vy": agent_states["vy"],
            "vz": agent_states["vz"],
            "heading": agent_states["heading"],
            "roll": agent_states["roll"],
            "pitch": agent_states["pitch"],
            "flight_path_angle": agent_states["flight_path_angle"],
            "angle_of_attack": agent_states["angle_of_attack"],
            "health": health,
            "alive": alive,
            "type": agent_states["type"],
            "tracked": tracked,
            "ail_cmd": agent_states["ail_cmd"],
            "ele_cmd": agent_states["ele_cmd"],
            "thr_cmd": agent_states["thr_cmd"],
            "n": agent_states["n"],
        }
        if self.debug_reward:
            for k, v in reward_info.items():
                agent_states[k] = v

        next_states = (agent_states, map_state)
        if self.use_stochastic_comm:
            obs_keys = jax.random.split(key, num_agents)
        else:
            obs_keys = jnp.broadcast_to(key, (num_agents, 2))
        obs = self._build_observations(next_states, has_detected, geometry, obs_keys)

        dones = (1 - alive).astype(jnp.bool_)
        return obs, next_states, reward, dones, episode_done

    def _get_seen_masks_all(
        self,
        has_detected: jax.Array,
        alive: jax.Array,
        distance: jax.Array,
        obs_keys: jax.Array,
    ) -> jax.Array:
        """Return the observer-major visibility matrix for every aircraft at once."""
        teams = self._per_agent_team
        same_team = teams[:, None] == teams[None, :]
        eye = self._agent_indices[:, None] == self._agent_indices[None, :]
        allied_observer = same_team & (alive[None, :] > 0) & (~eye)

        if self.use_stochastic_comm:
            safe_range = jnp.maximum(self.max_communication_range, 1e-6)
            comm_probability = jnp.clip(1.0 - distance / safe_range, 0.0, 1.0)
            comm_probability = jnp.where(self.max_communication_range > 0, comm_probability, 0.0)
            random_values = jax.vmap(
                lambda rng: jax.random.uniform(rng, shape=(self.n_agents,), dtype=jnp.float32)
            )(obs_keys)
            communicate = allied_observer & (random_values <= comm_probability)
        else:
            communicate = allied_observer & (distance <= self.max_communication_range)

        direct_seen = has_detected.T > 0
        shared_seen = jnp.any((has_detected[None, :, :] > 0) & communicate[:, None, :], axis=2)
        return direct_seen | shared_seen | communicate | eye

    def _build_observations(
        self,
        states: tuple[dict, dict],
        has_detected: jax.Array,
        geometry: dict[str, jax.Array],
        obs_keys: jax.Array,
    ) -> jax.Array:
        """Build every WVR observation from one shared interaction cache."""
        agent_states, map_state = states
        distance = geometry["distance"].T
        seen = self._get_seen_masks_all(has_detected, agent_states["alive"], distance, obs_keys)

        ranking = jnp.where(seen, distance, self._far_distance)
        eye = self._agent_indices[:, None] == self._agent_indices[None, :]
        ranking = jnp.where(eye, -1.0, ranking)
        ranking = (
            ranking + self._agent_indices[None, :].astype(jnp.float32) * jnp.finfo(jnp.float32).eps
        )
        selected_indices = jnp.argsort(ranking, axis=1)[:, : self.max_agent_in_vec_obs]

        aircraft_rows, ego_attitude = self._build_aircraft_observation_rows_all(
            agent_states, geometry, seen, selected_indices
        )
        vector_obs = jnp.concatenate([aircraft_rows, ego_attitude], axis=1)
        additional_obs = self._observation_tail(map_state)
        if not additional_obs:
            return vector_obs
        tail = jnp.concatenate(additional_obs)
        tail = jnp.broadcast_to(tail[None, :], (self.n_agents, tail.shape[0]))
        return jnp.concatenate([vector_obs, tail], axis=1)

    def _get_seen_mask(
        self,
        has_detected: jax.Array,
        alive: jax.Array,
        distance: jax.Array,
        rng: jax.Array,
        agent_id: int | jax.Array,
    ) -> jax.Array:
        """Return targets known to ``agent_id`` after applying communication rules."""
        teams = self._per_agent_team
        direct_seen = has_detected[:, agent_id] > 0
        ego_seen = self._agent_indices == agent_id
        allied_observer = (
            (teams == teams[agent_id]) & (alive > 0) & (self._agent_indices != agent_id)
        )

        if self.use_stochastic_comm:
            safe_range = jnp.maximum(self.max_communication_range, 1e-6)
            comm_probability = jnp.clip(1.0 - distance / safe_range, 0.0, 1.0)
            comm_probability = jnp.where(self.max_communication_range > 0, comm_probability, 0.0)
            rand = jax.random.uniform(rng, shape=distance.shape, dtype=jnp.float32)
            communicate = allied_observer & (rand <= comm_probability)
        else:
            communicate = allied_observer & (distance <= self.max_communication_range)

        shared_seen = jnp.any((has_detected > 0) & communicate[None, :], axis=1)
        return direct_seen | shared_seen | communicate | ego_seen

    def _observation_tail(self, map_state: dict) -> list[jax.Array]:
        """Return obstacle-map features for WVR observations."""
        if self._maps_names == "empty":
            return []
        boxes = self._maps["boxes"][map_state["map_idx"]]
        return [(boxes / self._box_normalizer).flatten()]

    def _build_aircraft_observation_rows(
        self,
        agent_states: dict,
        seen: jax.Array,
        sorted_indices: jax.Array,
        agent_id: int | jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Build aircraft rows and ego-attitude features for this observation schema."""
        sorted_indices = sorted_indices[: self.max_agent_in_vec_obs]
        same_team = (self._per_agent_team == self._per_agent_team[agent_id]).astype(jnp.float32)
        relative_x = agent_states["x"] - agent_states["x"][agent_id]
        relative_y = agent_states["y"] - agent_states["y"][agent_id]
        relative_z = agent_states["z"] - agent_states["z"][agent_id]

        pitch_ego = agent_states["pitch"][agent_id]
        heading_ego = agent_states["heading"][agent_id]
        roll_ego = agent_states["roll"][agent_id]
        cos_pitch = jnp.cos(pitch_ego)
        sin_pitch = jnp.sin(pitch_ego)
        cos_heading = jnp.cos(heading_ego)
        sin_heading = jnp.sin(heading_ego)
        forward = jnp.array(
            [cos_pitch * cos_heading, cos_pitch * sin_heading, sin_pitch],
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

        cos_roll = jnp.cos(roll_ego)
        sin_roll = jnp.sin(roll_ego)
        right = cos_roll * right_horizontal - sin_roll * up_horizontal
        up = sin_roll * right_horizontal + cos_roll * up_horizontal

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
        selected_health = agent_states["health"][sorted_indices]
        selected_max_health = self._per_agent_max_health[sorted_indices]
        selected_relative_v = relative_v[sorted_indices]
        speed_denominator = jnp.maximum(self.v_max - self.v_min, 1e-6)
        speed_values = selected_seen * selected_relative_v / speed_denominator
        speed_values = speed_values.at[0].set(
            selected_seen[0] * (selected_relative_v[0] - self.v_min) / speed_denominator
        )

        aircraft_rows = jnp.concatenate(
            [
                selected_seen[..., None],
                (selected_seen * same_team[sorted_indices])[..., None],
                (selected_seen * relative_x_body[sorted_indices])[..., None] / self.limits[0],
                (selected_seen * relative_y_body[sorted_indices])[..., None] / self.limits[1],
                (selected_seen * relative_z_body[sorted_indices])[..., None] / self.limits[2],
                (selected_seen * relative_heading[sorted_indices] / jnp.pi)[..., None],
                speed_values[..., None],
                (selected_seen * selected_health)[..., None]
                / jnp.maximum(selected_max_health[..., None], 1e-6),
                selected_seen[..., None] * self._agent_type_one_hot[sorted_indices],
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

    def _append_observation_tail(self, vector_obs: jax.Array, map_state: dict) -> jax.Array:
        additional_obs = self._observation_tail(map_state)
        if not additional_obs:
            return vector_obs
        return jnp.concatenate([vector_obs] + additional_obs)

    def get_observation(self, states: tuple[dict, dict], has_detected, distance, rng, agent_id):
        agent_states, map_state = states
        seen = self._get_seen_mask(has_detected, agent_states["alive"], distance, rng, agent_id)
        ranking = jnp.where(seen, distance, self._far_distance)
        ranking = jnp.where(self._agent_indices == agent_id, -1.0, ranking)
        ranking = ranking + self._agent_indices.astype(jnp.float32) * jnp.finfo(jnp.float32).eps
        sorted_indices = jnp.argsort(ranking)[: self.max_agent_in_vec_obs]
        aircraft_rows, ego_attitude = self._build_aircraft_observation_rows(
            agent_states, seen, sorted_indices, agent_id
        )
        vector_obs = jnp.concatenate([aircraft_rows, ego_attitude])
        return self._append_observation_tail(vector_obs, map_state)
