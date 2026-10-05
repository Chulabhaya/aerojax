"""Within-visual-range AeroJAX environment."""

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionBlock, ActionSpec
from aerojax.base_env import AeroJAXBase
from aerojax.locality import (
    block_target_ids,
    compose_local_slots,
    merge_nearest_disjoint,
    observer_target_geometry,
    select_nearest_from_ids,
    stable_smallest_k_indices,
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
            obs_keys = jnp.broadcast_to(key, (self.n_agents,) + key.shape)
        obs = self._build_local_observations(state, obs_keys)
        return obs, state

    def step(self, states: tuple[dict, dict], actions: jax.Array | int, key: jax.Array):
        """Return ``(obs, state, reward, dead_agents, episode_done)`` after one 0.1 s step."""
        # Pre-process actions.
        actions = self.action_spec.sanitize(actions)

        # Step through agent physics models. Keep the pre-transition alive mask so
        # agents that were already inactive remain reward-inert.
        agent_states, map_state = states
        alive_pre = agent_states["alive"]
        agent_states = self._step_agent_models(agent_states, actions)

        num_agents = agent_states["x"].shape[0]
        teams = self._per_agent_team

        alive, safety = self._resolve_aircraft_safety(agent_states, map_state)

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
        # Damage is simultaneous among aircraft alive at the sensing phase. Once
        # resolved, the returned contact/lock files must describe surviving pairs,
        # including contacts that teammates may communicate in the next observation.
        direct_valid = (
            direct_valid
            & (alive[:, None] > 0)
            & (alive[jnp.clip(direct_ids, 0, num_agents - 1)] > 0)
        )
        direct_ids = jnp.where(direct_valid, direct_ids, -1)
        track_valid = (
            (tracked_ids >= 0)
            & (alive[:, None] > 0)
            & (alive[jnp.clip(tracked_ids, 0, num_agents - 1)] > 0)
        )
        tracked_ids = jnp.where(track_valid, tracked_ids, -1)
        tracked = jnp.where(track_valid, tracked, 0.0)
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

        terms = self._combat_reward_terms(alive_pre, alive, safety)
        if self.reward_detection > 0:
            detection_raw = (
                0.5 * enemies_detected_count - 0.2 * detected_by_count
            ) * self.time_delta
            terms["reward_detection"] = self.reward_detection * self._team_event_reward(
                detection_raw, alive_pre
            )
        if self.reward_damage > 0:
            damage_raw = (
                damage_dealt_to_enemies - 0.5 * damage_received_per_agent
            ) * self.time_delta
            terms["reward_damage"] = self.reward_damage * self._team_event_reward(
                damage_raw, alive_pre
            )

        # Zero-sum terminal outcome. A time-limit or simultaneous elimination is a draw.
        team0_won = (alive_team1 == 0) & (alive_team0 > 0)
        team1_won = (alive_team0 == 0) & (alive_team1 > 0)
        team0_terminal = self.reward_game_won * (
            team0_won.astype(jnp.float32) - team1_won.astype(jnp.float32)
        )
        terms = {name: map_state["aux_rewards_factor"] * value for name, value in terms.items()}
        terms["reward_game_won"] = self._share_team_scalars(
            team0_terminal, -team0_terminal, alive_pre
        )
        agent_states = {
            **agent_states,
            "health": health,
            "alive": alive,
            "tracked_ids": tracked_ids,
            "tracked": tracked,
            "contact_ids": direct_ids,
            "contact_valid": direct_valid,
        }
        reward, agent_states = self._finish_rewards(agent_states, terms)

        next_states = (agent_states, map_state)

        if self.use_stochastic_comm:
            obs_keys = jax.random.split(key, num_agents)
        else:
            obs_keys = jnp.broadcast_to(key, (num_agents,) + key.shape)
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
            view_ratio = dist_sq / jnp.maximum(self.view_range_sq.T, 1e-12)
            damage_ratio = dist_sq / jnp.maximum(self.damage_range_sq.T, 1e-12)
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
            detected_gate = detected_gate & (self.view_range_sq.T > 0)
            detected = pair_valid & ((dist_sq < self.very_close_cone_depth) | detected_gate)
            locked = (
                detected & (self.damage_range_sq.T > 0) & (damage_ratio <= 1.0) & in_damage_cone
            )

            detected_count = detected_count + jnp.sum(detected, axis=1).astype(jnp.float32)
            detected_by = detected_by.at[ids].add(
                jnp.sum(detected, axis=0).astype(jnp.float32) * valid_ids.astype(jnp.float32)
            )

            new_ids = jnp.broadcast_to(ids[None, :], (n, block))
            direct = merge_nearest_disjoint(*direct, new_ids, dist_sq, detected, k_contact)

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
        """Build bounded local aircraft observations with teammate communication backfill."""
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

    def _observation_tail(self, map_state: dict) -> list[jax.Array]:
        """Return obstacle-map features for WVR observations."""
        if self._maps_names == "empty":
            return []
        boxes = self._maps["boxes"][map_state["map_idx"]]
        return [(boxes / self._box_normalizer).flatten()]

    def get_observation(self, states, has_detected, distance, rng, agent_id):
        """Return one agent observation from the finite joint observation builder."""
        del has_detected, distance
        keys = jax.random.split(rng, self.n_agents)
        return self._build_local_observations(states, keys)[agent_id]
