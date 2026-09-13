"""Within-visual-range AeroJAX environment."""

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionBlock, ActionSpec
from aerojax.base_env import AeroJAXBase, _wrap_pi
from aerojax.locality import (
    block_target_ids,
    compose_local_slots,
    merge_nearest_disjoint,
    observer_target_geometry,
    select_nearest_from_ids,
    stable_smallest_k_indices,
    tiled_collision_mask,
    tiled_nearest_agents,
)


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
        """Reset aircraft/map state and build the bounded local observation."""
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        state = (agent_state, map_state)
        if self.use_stochastic_comm:
            obs_keys = jax.random.split(key, self.n_agents)
        else:
            obs_keys = jnp.broadcast_to(key, (self.n_agents, 2))
        obs = self._build_local_observations(state, obs_keys)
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
        # Pre-process actions.
        actions = self.action_spec.sanitize(actions)

        # Step through agent physics models. Keep the pre-transition alive mask so
        # agents that were already inactive remain reward-inert.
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

        # Cache pre-combat alive counts for kill/death reward deltas.
        alive_team0_pre = jnp.sum(alive_pre * (teams == 0))
        alive_team1_pre = jnp.sum(alive_pre * (teams == 1))

        # Check if any agents are out of bounds.
        out_of_bounds = (
            (x < 0)
            | (x > self.limits[0])
            | (y < 0)
            | (y > self.limits[1])
            | (z < 0)
            | (z > self.limits[2])
        )
        alive = alive * (1 - out_of_bounds)

        # Collision checks remain exact across every aircraft pair, but target blocks
        # are reduced immediately instead of materializing an N x N geometry cache.
        collided = tiled_collision_mask(
            agent_states,
            alive,
            collision_range_sq=self.collision_range,
            collision_altitude=self.collision_altitude,
            block_size=self.interaction_tile_size,
        )
        alive = alive * (1 - collided)

        # Check obstacle collisions.
        boxes = self._maps["boxes"][map_state["map_idx"]]
        hit_box = (
            (x[:, None] > boxes[None, :, 0])
            & (x[:, None] < boxes[None, :, 2])
            & (y[:, None] > boxes[None, :, 1])
            & (y[:, None] < boxes[None, :, 3])
        )
        hit_box = jnp.any(hit_box, axis=1).astype(jnp.float32)
        alive = alive * (1 - hit_box)

        # Discover every physical hostile in bounded target blocks.  The world scan is
        # exact; only retained visual contacts and simultaneous WVR lock memory are
        # finite-capacity resources.
        sensing_state = {**agent_states, "alive": alive}
        if self.use_stochastic_obs:
            key, detection_key = jax.random.split(key)
        else:
            detection_key = key
        (
            direct_ids,
            direct_valid,
            tracked_ids,
            tracked,
            enemies_detected_count,
            detected_by_count,
            damage_received_per_agent,
            damage_dealt_to_enemies,
        ) = self._scan_combat_interactions(
            sensing_state,
            agent_states["tracked_ids"],
            agent_states["tracked"],
            detection_key,
        )

        health = (
            agent_states["health"]
            - damage_received_per_agent * self.damage_per_second * self.time_delta
            + self.healing_per_second * self.time_delta
        ) * alive
        health = jnp.clip(health, 0, self._per_agent_max_health)

        alive = alive * (health > 0)
        alive_team0 = jnp.sum(alive * (teams == 0))
        alive_team1 = jnp.sum(alive * (teams == 1))

        map_state = {
            "map_idx": map_state["map_idx"],
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }
        episode_done = (alive_team0 == 0) & (alive_team1 == 0)
        if self.episode_ends_one_team_dead:
            episode_done = episode_done | (alive_team0 == 0) | (alive_team1 == 0)
        episode_done = episode_done | (map_state["episode_length"] >= self.max_episode_length)

        # Reward terms stay local to WVR because BVR has separate missile-fire and
        # missile-miss costs. The dictionary is only attached to state in debug mode.
        reward_info = {
            "reward_game_won": jnp.zeros((num_agents,)),
            "reward_defeat_one_opponent": jnp.zeros((num_agents,)),
            "reward_detection": jnp.zeros((num_agents,)),
            "reward_damage": jnp.zeros((num_agents,)),
            "reward_idle": jnp.zeros((num_agents,)),
            "reward_agent_disabled": jnp.zeros((num_agents,)),
            "reward_collision_agent": jnp.zeros((num_agents,)),
            "reward_collision_obstacle": jnp.zeros((num_agents,)),
        }

        # Cooperative Dec-POMDP reward: every aircraft that was active when the
        # joint action was chosen receives the same scalar reward as its teammates.
        # Already-dead aircraft are absorbing and receive zero forever. Defaults are
        # sparse: only attrition and the terminal outcome are non-zero.
        auxiliary_reward = jnp.zeros(num_agents, dtype=jnp.float32)

        # Optional static idle biases are aggregated into one team scalar so even
        # custom scenarios retain common-payoff semantics. Built-ins leave them zero.
        team0_idle_bias = self._team_sum(
            self._per_agent_idle_reward * alive_pre, 0
        ) * self._team_event_scale(0)
        team1_idle_bias = self._team_sum(
            self._per_agent_idle_reward * alive_pre, 1
        ) * self._team_event_scale(1)
        auxiliary_reward = auxiliary_reward + self._share_team_scalars(
            team0_idle_bias, team1_idle_bias, alive_pre
        )

        team0_losses = alive_team0_pre - alive_team0
        team1_losses = alive_team1_pre - alive_team1
        if self.reward_defeat_one_opponent > 0:
            team0_attrition, team1_attrition = self._normalized_attrition_values(
                team0_losses, team1_losses
            )
            attrition_reward = self.reward_defeat_one_opponent * self._share_team_scalars(
                team0_attrition, team1_attrition, alive_pre
            )
            auxiliary_reward = auxiliary_reward + attrition_reward
            reward_info["reward_defeat_one_opponent"] = attrition_reward

        if self.reward_detection > 0:
            detection_raw = (
                0.5 * enemies_detected_count * self.time_delta
                - 0.2 * detected_by_count * self.time_delta
            )
            team0_detection = self._team_sum(detection_raw, 0) * self._team_event_scale(0)
            team1_detection = self._team_sum(detection_raw, 1) * self._team_event_scale(1)
            detection_reward = self.reward_detection * self._share_team_scalars(
                team0_detection, team1_detection, alive_pre
            )
            auxiliary_reward = auxiliary_reward + detection_reward
            reward_info["reward_detection"] = detection_reward

        if self.reward_damage > 0:
            damage_raw = (
                damage_dealt_to_enemies * self.time_delta
                - 0.5 * damage_received_per_agent * self.time_delta
            )
            team0_damage = self._team_sum(damage_raw, 0) * self._team_event_scale(0)
            team1_damage = self._team_sum(damage_raw, 1) * self._team_event_scale(1)
            damage_reward = self.reward_damage * self._share_team_scalars(
                team0_damage, team1_damage, alive_pre
            )
            auxiliary_reward = auxiliary_reward + damage_reward
            reward_info["reward_damage"] = damage_reward

        if self.reward_idle > 0:
            idle_scalar = -self.reward_idle * 0.01 * self.time_delta
            idle_reward = self._share_team_scalars(idle_scalar, idle_scalar, alive_pre)
            auxiliary_reward = auxiliary_reward + idle_reward
            reward_info["reward_idle"] = idle_reward

        # Optional safety penalties remain sparse discrete events, but are team-shared.
        if self.reward_collision_agent > 0:
            team0_collisions = self._team_sum(
                collided.astype(jnp.float32), 0
            ) * self._team_event_scale(0)
            team1_collisions = self._team_sum(
                collided.astype(jnp.float32), 1
            ) * self._team_event_scale(1)
            collision_reward = -self.reward_collision_agent * self._share_team_scalars(
                team0_collisions, team1_collisions, alive_pre
            )
            auxiliary_reward = auxiliary_reward + collision_reward
            reward_info["reward_collision_agent"] = collision_reward

        if self.reward_collision_obstacle > 0:
            obstacle_events = (out_of_bounds + hit_box) * alive_pre
            team0_obstacles = self._team_sum(obstacle_events, 0) * self._team_event_scale(0)
            team1_obstacles = self._team_sum(obstacle_events, 1) * self._team_event_scale(1)
            obstacle_reward = -self.reward_collision_obstacle * self._share_team_scalars(
                team0_obstacles, team1_obstacles, alive_pre
            )
            auxiliary_reward = auxiliary_reward + obstacle_reward
            reward_info["reward_collision_obstacle"] = obstacle_reward

        if self.reward_agent_disabled > 0:
            team0_disabled = team0_losses * self._team_event_scale(0)
            team1_disabled = team1_losses * self._team_event_scale(1)
            disabled_reward = -self.reward_agent_disabled * self._share_team_scalars(
                team0_disabled, team1_disabled, alive_pre
            )
            auxiliary_reward = auxiliary_reward + disabled_reward
            reward_info["reward_agent_disabled"] = disabled_reward

        # Zero-sum terminal outcome. A time-limit or simultaneous elimination is a draw.
        team0_won = (alive_team1 == 0) & (alive_team0 > 0)
        team1_won = (alive_team0 == 0) & (alive_team1 > 0)
        team0_terminal = self.reward_game_won * (
            team0_won.astype(jnp.float32) - team1_won.astype(jnp.float32)
        )
        team1_terminal = -team0_terminal
        terminal_reward = self._share_team_scalars(team0_terminal, team1_terminal, alive_pre)
        reward_info["reward_game_won"] = terminal_reward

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
            "tracked_ids": tracked_ids,
            "tracked": tracked,
            "contact_ids": direct_ids,
            "contact_valid": direct_valid,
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
        obs = self._build_local_observations(next_states, obs_keys)

        dones = (1 - alive).astype(jnp.bool_)

        return obs, next_states, reward, dones, episode_done

    def _scan_combat_interactions(
        self,
        agent_states: dict,
        prev_track_ids: jax.Array,
        prev_track: jax.Array,
        rng: jax.Array,
    ) -> tuple[jax.Array, ...]:
        """Scan all WVR target pairs while retaining only bounded contact/lock files."""
        n = self.n_agents
        block = self.interaction_tile_size
        n_blocks = (n + block - 1) // block
        k_contact = max(self.local_aircraft_capacity, 1)
        k_track = self.local_track_capacity
        observer_ids = self._agent_indices[:, None]
        teams = self._per_agent_team
        alive = agent_states["alive"] > 0

        direct_init = (
            jnp.full((n, k_contact), -1, dtype=jnp.int32),
            jnp.full((n, k_contact), jnp.inf, dtype=jnp.float32),
            jnp.zeros((n, k_contact), dtype=bool),
        )
        lock_init = (
            jnp.full((n, k_track), -1, dtype=jnp.int32),
            jnp.full((n, k_track), jnp.inf, dtype=jnp.float32),
            jnp.zeros((n, k_track), dtype=bool),
            jnp.zeros((n, k_track), dtype=jnp.float32),
        )
        detected_by_init = jnp.zeros((n,), dtype=jnp.float32)
        detected_count_init = jnp.zeros((n,), dtype=jnp.float32)

        def body(i, carry):
            direct, locks, detected_count, detected_by = carry
            ids, valid_ids = block_target_ids(n, i, block)
            geometry = observer_target_geometry(agent_states, ids, valid_ids)
            dist_sq = geometry["dist_sq"]
            target_team = teams[ids][None, :]
            observer_team = teams[:, None]
            pair_valid = (
                valid_ids[None, :]
                & alive[:, None]
                & alive[ids][None, :]
                & (target_team != observer_team)
                & (ids[None, :] != observer_ids)
            )
            in_view_cone = (jnp.abs(geometry["yaw_error"]) <= self.cone_horizontal_angle / 2) & (
                jnp.abs(geometry["pitch_error"]) <= self.cone_vertical_angle / 2
            )
            in_damage_cone = (
                jnp.abs(geometry["yaw_error"]) <= self.damage_cone_horizontal_angle / 2
            ) & (jnp.abs(geometry["pitch_error"]) <= self.damage_cone_vertical_angle / 2)
            view_ratio = dist_sq / self.view_range_sq.T
            damage_ratio = dist_sq / self.damage_range_sq.T
            if self.use_stochastic_obs:
                pair_ids = observer_ids * n + ids[None, :]
                random_threshold = jax.vmap(
                    lambda row: jax.vmap(
                        lambda pair_id: jax.random.uniform(jax.random.fold_in(rng, pair_id), ())
                    )(row)
                )(pair_ids)
                detected_gate = (
                    jnp.clip(view_ratio, 0.0, 1.0) + (~in_view_cone) * 1.1
                ) < random_threshold
                detected_gate = detected_gate | ((view_ratio <= 1.0) & in_damage_cone)
            else:
                detected_gate = (view_ratio <= 1.0) & in_view_cone
            detected = pair_valid & ((dist_sq < self.very_close_cone_depth) | detected_gate)
            locked = detected & (damage_ratio <= 1.0) & in_damage_cone

            detected_count = detected_count + jnp.sum(detected, axis=1).astype(jnp.float32)
            detected_by = detected_by.at[ids].add(
                jnp.sum(detected, axis=0).astype(jnp.float32) * valid_ids.astype(jnp.float32)
            )

            new_ids = jnp.broadcast_to(ids[None, :], (n, block))
            direct = merge_nearest_disjoint(
                *direct, new_ids, dist_sq, detected, k_contact
            )

            previous_match = prev_track_ids[:, :, None] == ids[None, None, :]
            previous_time = jnp.max(jnp.where(previous_match, prev_track[:, :, None], 0.0), axis=1)
            candidate_time = jnp.where(locked, previous_time + self.time_delta, 0.0)
            lock_ids, lock_dist, lock_valid, lock_time = locks
            all_ids = jnp.concatenate([lock_ids, new_ids], axis=1)
            all_dist = jnp.concatenate([lock_dist, dist_sq], axis=1)
            all_valid = jnp.concatenate([lock_valid, locked], axis=1)
            all_time = jnp.concatenate([lock_time, candidate_time], axis=1)
            rank = jnp.where(all_valid, all_dist, jnp.inf)
            order = stable_smallest_k_indices(rank, k_track)
            lock_ids = jnp.take_along_axis(all_ids, order, axis=1)
            lock_dist = jnp.take_along_axis(rank, order, axis=1)
            lock_valid = jnp.take_along_axis(all_valid, order, axis=1)
            lock_time = jnp.take_along_axis(all_time, order, axis=1)
            lock_ids = jnp.where(lock_valid, lock_ids, -1).astype(jnp.int32)
            lock_time = jnp.where(lock_valid, lock_time, 0.0)
            return direct, (lock_ids, lock_dist, lock_valid, lock_time), detected_count, detected_by

        direct, locks, detected_count, detected_by = jax.lax.fori_loop(
            0,
            n_blocks,
            body,
            (direct_init, lock_init, detected_count_init, detected_by_init),
        )
        direct_ids, _, direct_valid = direct
        tracked_ids, _, tracked_valid, tracked = locks
        damage_multiplier = jnp.where(
            tracked_valid,
            jnp.clip(tracked, self.min_tracking_time, self.max_tracking_time)
            - self.min_tracking_time,
            0.0,
        )
        safe_targets = jnp.clip(tracked_ids, 0, n - 1)
        damage_received = (
            jnp.zeros((n,), dtype=jnp.float32)
            .at[safe_targets.reshape(-1)]
            .add(damage_multiplier.reshape(-1))
        )
        damage_dealt = jnp.sum(damage_multiplier, axis=1)
        return (
            direct_ids,
            direct_valid,
            tracked_ids,
            tracked,
            detected_count,
            detected_by,
            damage_received,
            damage_dealt,
        )

    def _build_local_observations(
        self,
        states: tuple[dict, dict],
        obs_keys: jax.Array,
    ) -> jax.Array:
        """Build ego + eight-other-aircraft local observations with comm backfill."""
        agent_states, map_state = states
        k = max(self.local_aircraft_capacity, 1)
        friend_ids, _, friend_valid = tiled_nearest_agents(
            agent_states,
            self._per_agent_team,
            capacity=k,
            block_size=self.interaction_tile_size,
            relation="friendly",
            max_range=self.max_communication_range,
            rng_keys=obs_keys,
            stochastic_range=self.use_stochastic_comm,
        )
        own_ids = agent_states["contact_ids"]
        own_valid = agent_states["contact_valid"]
        safe_friends = jnp.clip(friend_ids, 0, self.n_agents - 1)
        shared_ids = agent_states["contact_ids"][safe_friends].reshape(self.n_agents, -1)
        shared_valid = (
            agent_states["contact_valid"][safe_friends] & friend_valid[:, :, None]
        ).reshape(self.n_agents, -1)
        hostile_ids, _, hostile_valid = select_nearest_from_ids(
            agent_states,
            jnp.concatenate([own_ids, shared_ids], axis=1),
            jnp.concatenate([own_valid, shared_valid], axis=1),
            k,
        )
        selected_ids, selected_valid = compose_local_slots(
            self._agent_indices,
            hostile_ids,
            hostile_valid,
            friend_ids,
            friend_valid,
            other_capacity=self.local_aircraft_capacity,
            total_slots=self.max_agent_in_vec_obs,
        )
        rows, attitude = self._build_selected_aircraft_observation_rows(
            agent_states, selected_ids, selected_valid
        )
        vector_obs = jnp.concatenate([rows, attitude], axis=1)
        additional_obs = self._observation_tail(map_state)
        if not additional_obs:
            return vector_obs
        tail = jnp.concatenate(additional_obs)
        return jnp.concatenate(
            [vector_obs, jnp.broadcast_to(tail[None, :], (self.n_agents, tail.shape[0]))],
            axis=1,
        )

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
        """Return targets known to ``agent_id`` after applying communication rules.

        ``has_detected`` uses rows as targets and columns as observers. Direct
        detections are therefore filtered by the observer columns that this
        agent can communicate with. The returned mask is the single source of
        truth for which aircraft rows are populated in WVR observations.
        """
        teams = self._per_agent_team

        direct_seen = has_detected[:, agent_id] > 0
        ego_seen = self._agent_indices == agent_id
        observer_distance = distance
        allied_observer = (
            (teams == teams[agent_id]) & (alive > 0) & (self._agent_indices != agent_id)
        )

        if self.use_stochastic_comm:
            safe_range = jnp.maximum(self.max_communication_range, 1e-6)
            comm_probability = jnp.clip(1.0 - observer_distance / safe_range, 0.0, 1.0)
            comm_probability = jnp.where(self.max_communication_range > 0, comm_probability, 0.0)
            rand = jax.random.uniform(rng, shape=observer_distance.shape, dtype=jnp.float32)
            communicate = allied_observer & (rand <= comm_probability)
        else:
            communicate = allied_observer & (observer_distance <= self.max_communication_range)

        shared_seen = jnp.any((has_detected > 0) & communicate[None, :], axis=1)
        # A communicating teammate also reveals its own aircraft row, matching the
        # previous eye-matrix semantics without coupling local sensing to comms.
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
        """Build aircraft rows and ego-attitude features for this observation schema.

        The first row is the ego aircraft and uses absolute position, heading, and speed.
        Other rows are expressed in the ego body frame with relative heading and speed.
        The ``seen`` mask zeroes unknown aircraft while preserving fixed row count.
        """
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

        # The ego slot is absolute; every non-ego slot remains ego-relative.
        relative_x_body = relative_x_body.at[agent_id].set(agent_states["x"][agent_id])
        relative_y_body = relative_y_body.at[agent_id].set(agent_states["y"][agent_id])
        relative_z_body = relative_z_body.at[agent_id].set(agent_states["z"][agent_id])
        relative_heading = relative_heading.at[agent_id].set(agent_states["heading"][agent_id])
        relative_v = relative_v.at[agent_id].set(agent_states["v"][agent_id])

        selected_seen = seen[sorted_indices].astype(jnp.float32)
        selected_indices = sorted_indices
        selected_health = agent_states["health"][selected_indices]
        selected_max_health = self._per_agent_max_health[selected_indices]
        selected_relative_v = relative_v[selected_indices]
        speed_denominator = jnp.maximum(self.v_max - self.v_min, 1e-6)
        speed_values = selected_seen * selected_relative_v / speed_denominator
        speed_values = speed_values.at[0].set(
            selected_seen[0] * (selected_relative_v[0] - self.v_min) / speed_denominator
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
                (selected_seen * selected_health)[..., None]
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

    def _append_observation_tail(self, vector_obs: jax.Array, map_state: dict) -> jax.Array:
        """Append obstacle features to an observation vector when a map is active."""
        additional_obs = self._observation_tail(map_state)
        if len(additional_obs) == 0:
            return vector_obs
        return jnp.concatenate([vector_obs] + additional_obs)

    def get_observation(self, states, has_detected, distance, rng, agent_id):
        """Compatibility scalar observation builder using the finite local schema."""
        del has_detected, distance
        keys = jax.random.split(rng, self.n_agents)
        return self._build_local_observations(states, keys)[agent_id]
