"""One-shot source patch for the scale-100v100-locality development branch."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path: str) -> str:
    return (ROOT / path).read_text()


def write(path: str, text: str) -> None:
    (ROOT / path).write_text(text)


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise RuntimeError(f"missing patch target: {label}")
    if text.count(old) != 1:
        raise RuntimeError(f"non-unique patch target ({text.count(old)}): {label}")
    return text.replace(old, new, 1)


def replace_method(text: str, name: str, replacement: str) -> str:
    pattern = re.compile(rf"\n    def {re.escape(name)}\(")
    match = pattern.search(text)
    if match is None:
        raise RuntimeError(f"method not found: {name}")
    start = match.start() + 1
    next_match = re.search(r"\n    def [A-Za-z_]", text[match.end() :])
    if next_match is None:
        end = len(text)
    else:
        end = match.end() + next_match.start() + 1
    return text[:start] + replacement.rstrip() + "\n" + text[end:]


def insert_before_method(text: str, name: str, insertion: str) -> str:
    marker = f"\n    def {name}("
    if marker not in text:
        raise RuntimeError(f"insert marker not found: {name}")
    return text.replace(marker, "\n" + insertion.rstrip() + "\n" + marker, 1)


def patch_locality() -> None:
    path = "aerojax/locality.py"
    text = read(path)
    # Public alias used by environment-local streaming reductions.
    text = text.replace("def _merge_nearest(\n", "def merge_nearest(\n")
    text = text.replace("return _merge_nearest(\n", "return merge_nearest(\n")
    text = text.replace("return _merge_nearest(*carry, new_ids, new_dist, candidate, capacity)",
                        "return merge_nearest(*carry, new_ids, new_dist, candidate, capacity)")
    write(path, text)


def patch_base() -> None:
    path = "aerojax/base_env.py"
    text = read(path)
    text = replace_once(
        text,
        "from aerojax.jax_utils import Box\n",
        "from aerojax.jax_utils import Box\nfrom aerojax.locality import observer_target_geometry\n",
        "base locality import",
    )
    text = replace_once(
        text,
        "        max_agent_in_vec_obs: int = 15,\n        max_episode_length: int = 1000,",
        "        max_agent_in_vec_obs: int | None = None,\n"
        "        local_aircraft_capacity: int = 8,\n"
        "        local_track_capacity: int = 8,\n"
        "        interaction_tile_size: int = 32,\n"
        "        max_episode_length: int = 1000,",
        "base capacity args",
    )
    text = replace_once(
        text,
        "            max_agent_in_vec_obs: Maximum agents in observation vector. Defaults to 15.\n",
        "            max_agent_in_vec_obs: Optional legacy total aircraft-row capacity, including ego.\n"
        "                If omitted, observations use ego plus ``local_aircraft_capacity`` other aircraft.\n"
        "            local_aircraft_capacity: Maximum other-aircraft contacts exposed to one agent.\n"
        "                Defaults to 8 for every scenario scale.\n"
        "            local_track_capacity: Fixed per-aircraft WVR lock/contact memory capacity.\n"
        "                Defaults to 8.\n"
        "            interaction_tile_size: Internal target-block width for exact tiled interactions.\n"
        "                This affects implementation memory only, not environment semantics.\n",
        "base capacity docs",
    )
    text = replace_once(
        text,
        "        self.n_agents = n_agents\n        self.max_agent_in_vec_obs = min(self.n_agents, max_agent_in_vec_obs)\n",
        "        self.n_agents = n_agents\n"
        "        self.local_aircraft_capacity = max(int(local_aircraft_capacity), 0)\n"
        "        if max_agent_in_vec_obs is None:\n"
        "            self.max_agent_in_vec_obs = min(self.n_agents, self.local_aircraft_capacity + 1)\n"
        "        else:\n"
        "            # Preserve the historical explicit override for custom callers/tests: the\n"
        "            # legacy value counts ego. Built-ins intentionally use the unified local cap.\n"
        "            self.max_agent_in_vec_obs = min(self.n_agents, max(int(max_agent_in_vec_obs), 1))\n"
        "            self.local_aircraft_capacity = max(self.max_agent_in_vec_obs - 1, 0)\n"
        "        self.local_track_capacity = max(int(local_track_capacity), 1)\n"
        "        self.interaction_tile_size = max(int(interaction_tile_size), 1)\n",
        "base capacity init",
    )
    text = replace_once(
        text,
        '            "tracked": jnp.zeros((self.n_agents, self.n_agents), dtype=jnp.float32),\n',
        '            "tracked_ids": jnp.full(\n'
        '                (self.n_agents, self.local_track_capacity), -1, dtype=jnp.int32\n'
        '            ),\n'
        '            "tracked": jnp.zeros(\n'
        '                (self.n_agents, self.local_track_capacity), dtype=jnp.float32\n'
        '            ),\n'
        '            "contact_ids": jnp.full(\n'
        '                (self.n_agents, max(self.local_aircraft_capacity, 1)), -1, dtype=jnp.int32\n'
        '            ),\n'
        '            "contact_valid": jnp.zeros(\n'
        '                (self.n_agents, max(self.local_aircraft_capacity, 1)), dtype=jnp.bool_\n'
        '            ),\n',
        "base finite contact state",
    )
    # Both learned and heuristic physics kernels construct explicit state dictionaries.
    text = text.replace(
        '            "tracked": state["tracked"],\n',
        '            "tracked_ids": state["tracked_ids"],\n'
        '            "tracked": state["tracked"],\n'
        '            "contact_ids": state["contact_ids"],\n'
        '            "contact_valid": state["contact_valid"],\n',
    )

    selected_rows = '''    def _build_selected_aircraft_observation_rows(
        self,
        agent_states: dict,
        selected_indices: jax.Array,
        selected_valid: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Build fixed local aircraft rows without materializing pairwise geometry.

        ``selected_indices`` is observer-major and must put ego in column zero.  Every
        later column is a bounded local contact.  The row encoding is intentionally the
        same as the historical observation schema so MAPX and existing policies only
        see the deliberate change in which contacts are exposed.
        """
        safe = jnp.clip(selected_indices, 0, max(self.n_agents - 1, 0))
        geometry = observer_target_geometry(agent_states, safe, selected_valid)
        seen = selected_valid.astype(jnp.float32)
        same_team = (
            self._per_agent_team[:, None] == self._per_agent_team[safe]
        ).astype(jnp.float32)

        rel_heading = _wrap_pi(
            agent_states["heading"][safe] - agent_states["heading"][:, None]
        )
        rel_v = agent_states["v"][safe] - agent_states["v"][:, None]
        body_x = geometry["body_x"].at[:, 0].set(agent_states["x"])
        body_y = geometry["body_y"].at[:, 0].set(agent_states["y"])
        body_z = geometry["body_z"].at[:, 0].set(agent_states["z"])
        rel_heading = rel_heading.at[:, 0].set(agent_states["heading"])
        rel_v = rel_v.at[:, 0].set(agent_states["v"])

        health = agent_states["health"][safe]
        max_health = self._per_agent_max_health[safe]
        types = self._agent_type_one_hot[safe]
        speed_denominator = jnp.maximum(self.v_max - self.v_min, 1e-6)
        speed_values = seen * rel_v / speed_denominator
        speed_values = speed_values.at[:, 0].set(
            seen[:, 0] * (rel_v[:, 0] - self.v_min) / speed_denominator
        )

        aircraft_rows = jnp.concatenate(
            [
                seen[..., None],
                (seen * same_team)[..., None],
                (seen * body_x)[..., None] / self.limits[0],
                (seen * body_y)[..., None] / self.limits[1],
                (seen * body_z)[..., None] / self.limits[2],
                (seen * rel_heading / jnp.pi)[..., None],
                speed_values[..., None],
                (seen * health)[..., None] / jnp.maximum(max_health[..., None], 1e-6),
                seen[..., None] * types,
            ],
            axis=2,
        ).reshape(self.n_agents, -1)
        ego_attitude = jnp.stack(
            [
                (agent_states["angle_of_attack"] - self.angle_of_attack_min)
                / (self.angle_of_attack_max - self.angle_of_attack_min),
                (agent_states["flight_path_angle"] - self.flight_path_angle_min)
                / (self.flight_path_angle_max - self.flight_path_angle_min),
                (agent_states["pitch"] - self.pitch_angle_min)
                / (self.pitch_angle_max - self.pitch_angle_min),
                (agent_states["roll"] - self.roll_min) / (self.roll_max - self.roll_min),
            ],
            axis=1,
        ).astype(jnp.float32)
        return aircraft_rows, ego_attitude
'''
    text = insert_before_method(text, "_build_aircraft_observation_rows_all", selected_rows)
    write(path, text)


def patch_wvr() -> None:
    path = "aerojax/wvr_env.py"
    text = read(path)
    text = replace_once(
        text,
        "from aerojax.base_env import AeroJAXBase, _pairwise_agent_geometry, _wrap_pi\n",
        "from aerojax.base_env import AeroJAXBase, _pairwise_agent_geometry, _wrap_pi\n"
        "from aerojax.locality import (\n"
        "    block_target_ids,\n"
        "    compose_local_slots,\n"
        "    merge_nearest,\n"
        "    observer_target_geometry,\n"
        "    select_nearest_from_ids,\n"
        "    tiled_collision_mask,\n"
        "    tiled_nearest_agents,\n"
        ")\n",
        "WVR locality imports",
    )

    reset = '''    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict]]:
        """Reset aircraft/map state and build the bounded local observation."""
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        state = (agent_state, map_state)
        if self.use_stochastic_comm:
            obs_keys = jax.random.split(key, self.n_agents)
        else:
            obs_keys = jnp.broadcast_to(key, (self.n_agents, 2))
        obs = self._build_local_observations(state, obs_keys)
        return obs, state
'''
    text = replace_method(text, "reset", reset)

    # Exact collision semantics, bounded temporary memory.
    old_collision = '''        # Pairwise geometry is shared by collision, combat sensing, and observations.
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
'''
    new_collision = '''        # Collision checks remain exact across every aircraft pair, but target blocks
        # are reduced immediately instead of materializing an N x N geometry cache.
        collided = tiled_collision_mask(
            agent_states,
            alive,
            collision_range_sq=self.collision_range,
            collision_altitude=self.collision_altitude,
            block_size=self.interaction_tile_size,
        )
        alive = alive * (1 - collided)
'''
    text = replace_once(text, old_collision, new_collision, "WVR collision")

    start = text.index("        # Check visual detection and direct lock-on damage.")
    end = text.index("        alive = alive * (health > 0)", start)
    old_sensor = text[start:end]
    new_sensor = '''        # Discover every physical hostile in bounded target blocks.  The world scan is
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

'''
    text = text[:start] + new_sensor + text[end:]

    text = replace_once(
        text,
        '            "tracked": tracked,\n',
        '            "tracked_ids": tracked_ids,\n'
        '            "tracked": tracked,\n'
        '            "contact_ids": direct_ids,\n'
        '            "contact_valid": direct_valid,\n',
        "WVR finite state output",
    )
    text = replace_once(
        text,
        "        obs = self._build_observations(next_states, has_detected, geometry, obs_keys)\n",
        "        obs = self._build_local_observations(next_states, obs_keys)\n",
        "WVR local obs call",
    )

    scalable_methods = '''    def _scan_combat_interactions(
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
            in_view_cone = (
                (jnp.abs(geometry["yaw_error"]) <= self.cone_horizontal_angle / 2)
                & (jnp.abs(geometry["pitch_error"]) <= self.cone_vertical_angle / 2)
            )
            in_damage_cone = (
                (jnp.abs(geometry["yaw_error"]) <= self.damage_cone_horizontal_angle / 2)
                & (jnp.abs(geometry["pitch_error"]) <= self.damage_cone_vertical_angle / 2)
            )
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
                    (jnp.clip(view_ratio, 0.0, 1.0) + (~in_view_cone) * 1.1)
                    < random_threshold
                )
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
            direct = merge_nearest(
                *direct, new_ids, dist_sq, detected, k_contact
            )

            previous_match = prev_track_ids[:, :, None] == ids[None, None, :]
            previous_time = jnp.max(
                jnp.where(previous_match, prev_track[:, :, None], 0.0), axis=1
            )
            candidate_time = jnp.where(locked, previous_time + self.time_delta, 0.0)
            lock_ids, lock_dist, lock_valid, lock_time = locks
            all_ids = jnp.concatenate([lock_ids, new_ids], axis=1)
            all_dist = jnp.concatenate([lock_dist, dist_sq], axis=1)
            all_valid = jnp.concatenate([lock_valid, locked], axis=1)
            all_time = jnp.concatenate([lock_time, candidate_time], axis=1)
            rank = jnp.where(all_valid, all_dist, jnp.inf)
            order = jnp.argsort(rank, axis=1, stable=True)[:, :k_track]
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
        damage_received = jnp.zeros((n,), dtype=jnp.float32).at[safe_targets.reshape(-1)].add(
            damage_multiplier.reshape(-1)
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
            agent_states["contact_valid"][safe_friends]
            & friend_valid[:, :, None]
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
'''
    text = insert_before_method(text, "_get_seen_masks_all", scalable_methods)

    get_obs = '''    def get_observation(self, states, has_detected, distance, rng, agent_id):
        """Compatibility scalar observation builder using the finite local schema."""
        del has_detected, distance
        keys = jax.random.split(rng, self.n_agents)
        return self._build_local_observations(states, keys)[agent_id]
'''
    text = replace_method(text, "get_observation", get_obs)
    write(path, text)


def patch_bvr() -> None:
    path = "aerojax/bvr_env.py"
    text = read(path)
    text = replace_once(
        text,
        "    _wrap_pi,\n)\n",
        "    _wrap_pi,\n)\n"
        "from aerojax.locality import (\n"
        "    block_target_ids,\n"
        "    compose_local_slots,\n"
        "    observer_target_geometry,\n"
        "    select_nearest_from_ids,\n"
        "    tiled_collision_mask,\n"
        "    tiled_nearest_agents,\n"
        ")\n",
        "BVR locality imports",
    )
    text = replace_once(
        text,
        "        max_inbound_missiles_in_obs: int = 4,\n        end_on_missiles_exhausted: bool = True,",
        "        max_inbound_missiles_in_obs: int = 4,\n"
        "        max_radar_tracks: int = 8,\n"
        "        max_fused_contacts: int = 8,\n"
        "        radar_track_retention_bonus: float = 1.0e-3,\n"
        "        end_on_missiles_exhausted: bool = True,",
        "BVR capacity args",
    )
    text = replace_once(
        text,
        "        self.datalink_range = datalink_range\n\n        self.missiles_per_agent",
        "        self.datalink_range = datalink_range\n"
        "        self.max_radar_tracks = max(int(max_radar_tracks), 1)\n"
        "        self.max_fused_contacts = max(int(max_fused_contacts), 1)\n"
        "        self.radar_track_retention_bonus = float(radar_track_retention_bonus)\n\n"
        "        self.missiles_per_agent",
        "BVR capacity init",
    )

    empty_state = '''    def _empty_bvr_state(self) -> dict:
        """Create finite-capacity radar and fixed-slot missile state."""
        zeros_m = jnp.zeros((self.n_missiles,), dtype=jnp.float32)
        return {
            "radar_track_ids": jnp.full(
                (self.n_agents, self.max_radar_tracks), -1, dtype=jnp.int32
            ),
            "radar_track": jnp.zeros(
                (self.n_agents, self.max_radar_tracks), dtype=jnp.float32
            ),
            "missile_x": zeros_m,
            "missile_y": zeros_m,
            "missile_z": zeros_m,
            "missile_vx": zeros_m,
            "missile_vy": zeros_m,
            "missile_vz": zeros_m,
            "missile_alive": jnp.zeros((self.n_missiles,), dtype=jnp.bool_),
            "missile_spent": jnp.zeros((self.n_missiles,), dtype=jnp.bool_),
            "missile_target": jnp.zeros((self.n_missiles,), dtype=jnp.int32),
            "missile_age": zeros_m,
            "missile_fuel": zeros_m,
        }
'''
    text = replace_method(text, "_empty_bvr_state", empty_state)

    # Keep the dense score/track methods as explicit reference oracles for tests; add
    # production finite-file updates immediately before target selection.
    finite_radar = '''    def _radar_score_for_ids(
        self,
        agent_states: dict,
        target_ids: jax.Array,
        target_valid: jax.Array,
    ) -> jax.Array:
        """Radar evidence for observer-specific finite target IDs."""
        safe = jnp.clip(target_ids, 0, self.n_agents - 1)
        geometry = observer_target_geometry(agent_states, safe, target_valid)
        distance = jnp.sqrt(jnp.maximum(geometry["dist_sq"], 1e-6))
        range_score = jnp.clip(
            1.0 - distance / jnp.maximum(self.radar_range, 1e-6), 0.0, 1.0
        )
        az_limit = jnp.maximum(self.radar_half_horizontal_angle, 1e-6)
        el_limit = jnp.maximum(self.radar_half_vertical_angle, 1e-6)
        az_score = jnp.clip(1.0 - jnp.abs(geometry["yaw_error"]) / az_limit, 0.0, 1.0)
        el_score = jnp.clip(1.0 - jnp.abs(geometry["pitch_error"]) / el_limit, 0.0, 1.0)
        alive = agent_states["alive"] > 0
        hostile = self._per_agent_team[safe] != self._per_agent_team[:, None]
        can_track = (
            target_valid
            & hostile
            & alive[:, None]
            & alive[safe]
        )
        return range_score * az_score * el_score * can_track.astype(jnp.float32)

    def _radar_score_block(
        self, agent_states: dict, target_ids: jax.Array, target_valid: jax.Array
    ) -> jax.Array:
        ids = jnp.broadcast_to(target_ids[None, :], (self.n_agents, target_ids.shape[0]))
        valid = jnp.broadcast_to(target_valid[None, :], ids.shape)
        return self._radar_score_for_ids(agent_states, ids, valid)

    def _update_radar_track_file(self, agent_states: dict, bvr_state: dict) -> dict:
        """Update eight persistent tracks per observer while scanning every target."""
        prev_ids = bvr_state["radar_track_ids"]
        prev_quality = bvr_state["radar_track"]
        existing_valid = prev_ids >= 0
        existing_score = self._radar_score_for_ids(agent_states, prev_ids, existing_valid)
        existing_delta = (
            existing_score * self.radar_track_gain
            - (existing_score <= 0.0).astype(jnp.float32) * self.radar_track_decay
        )
        existing_quality = jnp.clip(
            prev_quality + self.time_delta * existing_delta, 0.0, 1.0
        )
        safe_existing = jnp.clip(prev_ids, 0, self.n_agents - 1)
        existing_valid = (
            existing_valid
            & (existing_quality > 0.0)
            & (agent_states["alive"][:, None] > 0)
            & (agent_states["alive"][safe_existing] > 0)
            & (
                self._per_agent_team[safe_existing]
                != self._per_agent_team[:, None]
            )
        )
        existing_quality = jnp.where(existing_valid, existing_quality, 0.0)
        existing_ids = jnp.where(existing_valid, prev_ids, -1)

        k = self.max_radar_tracks
        block = self.interaction_tile_size
        n_blocks = (self.n_agents + block - 1) // block
        new_init = (
            jnp.full((self.n_agents, k), -1, dtype=jnp.int32),
            jnp.zeros((self.n_agents, k), dtype=jnp.float32),
            jnp.zeros((self.n_agents, k), dtype=bool),
        )

        def scan_new(i, carry):
            ids, valid_ids = block_target_ids(self.n_agents, i, block)
            score = self._radar_score_block(agent_states, ids, valid_ids)
            candidate_ids = jnp.broadcast_to(ids[None, :], score.shape)
            already = jnp.any(
                existing_ids[:, :, None] == candidate_ids[:, None, :], axis=1
            )
            candidate_valid = (score > 0.0) & valid_ids[None, :] & (~already)
            candidate_quality = jnp.clip(
                self.time_delta * score * self.radar_track_gain, 0.0, 1.0
            )
            old_ids, old_quality, old_valid = carry
            all_ids = jnp.concatenate([old_ids, candidate_ids], axis=1)
            all_quality = jnp.concatenate([old_quality, candidate_quality], axis=1)
            all_valid = jnp.concatenate([old_valid, candidate_valid], axis=1)
            rank = jnp.where(all_valid, -all_quality, jnp.inf)
            order = jnp.argsort(rank, axis=1, stable=True)[:, :k]
            out_ids = jnp.take_along_axis(all_ids, order, axis=1)
            out_quality = jnp.take_along_axis(all_quality, order, axis=1)
            out_valid = jnp.take_along_axis(all_valid, order, axis=1)
            return (
                jnp.where(out_valid, out_ids, -1).astype(jnp.int32),
                jnp.where(out_valid, out_quality, 0.0),
                out_valid,
            )

        new_ids, new_quality, new_valid = jax.lax.fori_loop(
            0, n_blocks, scan_new, new_init
        )
        all_ids = jnp.concatenate([existing_ids, new_ids], axis=1)
        all_quality = jnp.concatenate([existing_quality, new_quality], axis=1)
        all_valid = jnp.concatenate([existing_valid, new_valid], axis=1)
        retained = jnp.concatenate(
            [existing_valid, jnp.zeros_like(new_valid)], axis=1
        ).astype(jnp.float32)
        selection_score = all_quality + self.radar_track_retention_bonus * retained
        rank = jnp.where(all_valid, -selection_score, jnp.inf)
        order = jnp.argsort(rank, axis=1, stable=True)[:, :k]
        ids = jnp.take_along_axis(all_ids, order, axis=1)
        quality = jnp.take_along_axis(all_quality, order, axis=1)
        valid = jnp.take_along_axis(all_valid, order, axis=1)
        next_state = dict(bvr_state)
        next_state["radar_track_ids"] = jnp.where(valid, ids, -1).astype(jnp.int32)
        next_state["radar_track"] = jnp.where(valid, quality, 0.0).astype(jnp.float32)
        return next_state

    def _reconstruct_dense_radar_track(self, bvr_state: dict) -> jax.Array:
        """Reconstruct [target, observer] quality for tests/debug, never the hot path."""
        ids = bvr_state["radar_track_ids"]
        quality = bvr_state["radar_track"]
        valid = ids >= 0
        safe = jnp.clip(ids, 0, self.n_agents - 1)
        dense_observer_major = jnp.zeros(
            (self.n_agents, self.n_agents), dtype=jnp.float32
        ).at[self._agent_indices[:, None], safe].max(jnp.where(valid, quality, 0.0))
        return dense_observer_major.T
'''
    text = insert_before_method(text, "_target_validity", finite_radar)

    target_validity = '''    def _target_validity(
        self,
        agent_states: dict,
        bvr_state: dict,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return launch-valid finite track slots, squared range, and safe target IDs."""
        ids = bvr_state["radar_track_ids"]
        quality = bvr_state["radar_track"]
        valid_ids = ids >= 0
        safe = jnp.clip(ids, 0, self.n_agents - 1)
        geometry = observer_target_geometry(agent_states, safe, valid_ids)
        alive = agent_states["alive"] > 0
        valid = (
            valid_ids
            & (quality >= self.min_launch_track_quality)
            & alive[:, None]
            & alive[safe]
            & (self._per_agent_team[safe] != self._per_agent_team[:, None])
            & (geometry["dist_sq"] <= self.missile_launch_max_range_sq)
        )
        return valid, geometry["dist_sq"], safe
'''
    text = replace_method(text, "_target_validity", target_validity)
    has_target = '''    def _has_auto_target(self, agent_states: dict, bvr_state: dict) -> jax.Array:
        valid, _, _ = self._target_validity(agent_states, bvr_state)
        return jnp.any(valid, axis=1)
'''
    text = replace_method(text, "_has_auto_target", has_target)
    select_targets = '''    def _select_auto_targets(
        self, agent_states: dict, bvr_state: dict
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Allocate shooters across the four nearest launch-valid finite tracks."""
        valid, dist_sq, safe_ids = self._target_validity(agent_states, bvr_state)
        masked = jnp.where(valid, dist_sq, jnp.inf)
        order = jnp.argsort(masked, axis=1, stable=True)
        valid_count = jnp.sum(valid, axis=1).astype(jnp.int32)
        task_width = jnp.minimum(jnp.maximum(valid_count, 1), 4)
        shooter_rank = jnp.mod(self._within_team_rank, task_width)
        slot = order[self._agent_indices, shooter_rank]
        target = safe_ids[self._agent_indices, slot]
        return target.astype(jnp.int32), valid_count > 0, dist_sq
'''
    text = replace_method(text, "_select_auto_targets", select_targets)

    action_availability = '''    def action_availability(self, states) -> jax.Array:
        """Mark fire unavailable exactly when a request could not launch."""
        agent_states, _, bvr_state = states[0], states[1], states[2]
        has_target = self._has_auto_target(agent_states, bvr_state)
        can_launch = self._can_launch(agent_states, self._spent_by_owner(bvr_state), has_target)
        available = jnp.ones((self.n_agents, self.action_dim), dtype=jnp.bool_)
        return available.at[:, self.action_spec.slot("fire")].set(can_launch)
'''
    text = replace_method(text, "action_availability", action_availability)

    # Target-centric hit aggregation: one missile has exactly one target.
    text = replace_once(
        text,
        '''        hit_by_agent = (
            jnp.sum(hit[:, None] * (target[:, None] == self._agent_indices[None, :]), axis=0) > 0
        )
''',
        '''        hit_by_agent = (
            jnp.zeros((self.n_agents,), dtype=jnp.int32)
            .at[target]
            .add(hit.astype(jnp.int32))
            > 0
        )
''',
        "BVR target-centric hit aggregation",
    )

    reset = '''    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict, dict]]:
        """Reset aircraft, finite radar file, and missile state."""
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        bvr_state = self._empty_bvr_state()
        state = (agent_state, map_state, bvr_state)
        obs_key = jax.random.split(key, self.n_agents)
        obs = self._build_observations(state, obs_key)
        return obs, state
'''
    text = replace_method(text, "reset", reset)

    # Step fire-control uses the finite file.
    text = replace_once(
        text,
        '''        radar_track_pre = bvr_state["radar_track"]
        target_for_agent, has_target, _ = self._select_auto_targets(agent_states, radar_track_pre)
''',
        '''        target_for_agent, has_target, _ = self._select_auto_targets(agent_states, bvr_state)
''',
        "BVR pre-fire finite tracks",
    )
    old_collision = '''        geometry = _pairwise_agent_geometry(agent_states)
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
'''
    new_collision = '''        collided = tiled_collision_mask(
            agent_states,
            alive,
            collision_range_sq=self.collision_range,
            collision_altitude=self.collision_altitude,
            block_size=self.interaction_tile_size,
        )
        alive = alive * (1 - collided)
'''
    text = replace_once(text, old_collision, new_collision, "BVR collision")
    text = replace_once(
        text,
        '''        # Recompute tracks after all deaths so observations never expose dead targets.
        radar_track_next = self._compute_radar_track(
            {**agent_states, "alive": alive}, radar_track_pre, geometry
        )
''',
        '''        # Update the finite track file after all deaths so dead contacts cannot leak.
        bvr_state = self._update_radar_track_file(
            {**agent_states, "alive": alive}, bvr_state
        )
''',
        "BVR finite radar update",
    )
    text = replace_once(
        text,
        '        bvr_state = {**bvr_state, "radar_track": radar_track_next}\n',
        "",
        "BVR remove dense radar assignment",
    )
    text = replace_once(
        text,
        '            "tracked": radar_track_next,\n',
        '            "tracked_ids": bvr_state["radar_track_ids"],\n'
        '            "tracked": bvr_state["radar_track"],\n'
        '            "contact_ids": agent_states["contact_ids"],\n'
        '            "contact_valid": agent_states["contact_valid"],\n',
        "BVR mirror finite radar state",
    )
    text = replace_once(
        text,
        "        obs = self._build_observations(next_states, geometry, obs_key)\n",
        "        obs = self._build_observations(next_states, obs_key)\n",
        "BVR finite obs call",
    )

    scalable_obs = '''    def _inbound_missile_file(
        self, agent_states: dict, bvr_state: dict
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Find each aircraft's nearest inbound missiles without an N x M tensor."""
        k = self.max_inbound_missiles_in_obs
        ids = jnp.full((self.n_agents, k), -1, dtype=jnp.int32)
        ranges = jnp.full((self.n_agents, k), jnp.inf, dtype=jnp.float32)
        valid = jnp.zeros((self.n_agents, k), dtype=bool)

        def body(i, carry):
            out_ids, out_ranges, out_valid = carry
            target = bvr_state["missile_target"][i]
            safe_target = jnp.clip(target, 0, self.n_agents - 1)
            dx = bvr_state["missile_x"][i] - agent_states["x"][safe_target]
            dy = bvr_state["missile_y"][i] - agent_states["y"][safe_target]
            dz = bvr_state["missile_z"][i] - agent_states["z"][safe_target]
            range_sq = dx * dx + dy * dy + dz * dz
            candidate = (
                bvr_state["missile_alive"][i]
                & (agent_states["alive"][safe_target] > 0)
                & (self._missile_team[i] != self._per_agent_team[safe_target])
            )

            def update(c):
                cur_ids, cur_ranges, cur_valid = c
                row_ids = cur_ids[safe_target]
                row_ranges = cur_ranges[safe_target]
                row_valid = cur_valid[safe_target]
                all_ids = jnp.concatenate([row_ids, jnp.array([i], dtype=jnp.int32)])
                all_ranges = jnp.concatenate([row_ranges, jnp.array([range_sq])])
                all_valid = jnp.concatenate([row_valid, jnp.array([True])])
                rank = jnp.where(all_valid, all_ranges, jnp.inf)
                order = jnp.argsort(rank, stable=True)[:k]
                row_ids = all_ids[order]
                row_ranges = rank[order]
                row_valid = all_valid[order]
                return (
                    cur_ids.at[safe_target].set(jnp.where(row_valid, row_ids, -1)),
                    cur_ranges.at[safe_target].set(row_ranges),
                    cur_valid.at[safe_target].set(row_valid),
                )

            return jax.lax.cond(candidate, update, lambda c: c, carry)

        return jax.lax.fori_loop(0, self.n_missiles, body, (ids, ranges, valid))

    def _build_observations(
        self,
        states: tuple[dict, dict, dict],
        obs_keys: jax.Array,
    ) -> jax.Array:
        """Build bounded local BVR observations from finite radar/datalink files."""
        del obs_keys
        agent_states, map_state, bvr_state = states
        k = max(self.local_aircraft_capacity, 1)
        track_ids = bvr_state["radar_track_ids"]
        track_quality = bvr_state["radar_track"]
        direct_valid = (track_ids >= 0) & (track_quality >= self.min_launch_track_quality)

        friend_ids, _, friend_valid = tiled_nearest_agents(
            agent_states,
            self._per_agent_team,
            capacity=k,
            block_size=self.interaction_tile_size,
            relation="friendly",
            max_range=self.datalink_range,
        )
        safe_friends = jnp.clip(friend_ids, 0, self.n_agents - 1)
        shared_ids = track_ids[safe_friends].reshape(self.n_agents, -1)
        shared_valid = (
            direct_valid[safe_friends] & friend_valid[:, :, None]
        ).reshape(self.n_agents, -1)
        hostile_ids, _, hostile_valid = select_nearest_from_ids(
            agent_states,
            jnp.concatenate([track_ids, shared_ids], axis=1),
            jnp.concatenate([direct_valid, shared_valid], axis=1),
            self.max_fused_contacts,
        )
        # Observation hostiles use the same eight-contact fused tactical picture; if a
        # caller chooses a smaller local-aircraft capacity it is truncated here.
        hostile_ids = hostile_ids[:, :k]
        hostile_valid = hostile_valid[:, :k]
        selected_ids, selected_valid = compose_local_slots(
            self._agent_indices,
            hostile_ids,
            hostile_valid,
            friend_ids,
            friend_valid,
            other_capacity=self.local_aircraft_capacity,
            total_slots=self.max_agent_in_vec_obs,
        )
        aircraft_rows, ego_attitude = self._build_selected_aircraft_observation_rows(
            agent_states, selected_ids, selected_valid
        )

        has_target = self._has_auto_target(agent_states, bvr_state)
        spent_by_owner = self._spent_by_owner(bvr_state)
        ammo_frac = (self.missiles_per_agent - spent_by_owner) / jnp.maximum(
            self.missiles_per_agent, 1
        )
        enemy_track_count = jnp.sum(direct_valid, axis=1) / jnp.maximum(
            self.max_radar_tracks, 1
        )
        own_energy = (
            0.5 * (agent_states["v"] - self.v_min) / (self.v_max - self.v_min)
            + 0.5 * agent_states["z"] / self.limits[2]
        )

        missile_ids, missile_range_sq, inbound_valid = self._inbound_missile_file(
            agent_states, bvr_state
        )
        safe_missile = jnp.clip(missile_ids, 0, self.n_missiles - 1)
        missile_dx = bvr_state["missile_x"][safe_missile] - agent_states["x"][:, None]
        missile_dy = bvr_state["missile_y"][safe_missile] - agent_states["y"][:, None]
        missile_dz = bvr_state["missile_z"][safe_missile] - agent_states["z"][:, None]
        rel_vx = bvr_state["missile_vx"][safe_missile] - agent_states["vx"][:, None]
        rel_vy = bvr_state["missile_vy"][safe_missile] - agent_states["vy"][:, None]
        rel_vz = bvr_state["missile_vz"][safe_missile] - agent_states["vz"][:, None]
        missile_range = jnp.sqrt(jnp.maximum(missile_range_sq, 0.0))
        closing_speed = -(
            missile_dx * rel_vx * 0.001
            + missile_dy * rel_vy * 0.001
            + missile_dz * rel_vz * 0.001
        ) / jnp.maximum(missile_range, 1e-6)
        mask = inbound_valid.astype(jnp.float32)
        inbound_rows = jnp.stack(
            [
                mask,
                mask * missile_dx / self.limits[0],
                mask * missile_dy / self.limits[1],
                mask * missile_dz / self.limits[2],
                mask * rel_vx / self.missile_max_speed,
                mask * rel_vy / self.missile_max_speed,
                mask
                * closing_speed
                / jnp.maximum(self.missile_max_speed * 0.001, 1e-6),
            ],
            axis=2,
        ).reshape(self.n_agents, -1)
        nearest_inbound = jnp.where(
            jnp.any(inbound_valid, axis=1),
            missile_range[:, 0] / jnp.maximum(self.radar_range, 1e-6),
            1.0,
        )
        bvr_ego_obs = jnp.stack(
            [
                ammo_frac.astype(jnp.float32),
                has_target.astype(jnp.float32),
                enemy_track_count.astype(jnp.float32),
                jnp.any(inbound_valid, axis=1).astype(jnp.float32),
                nearest_inbound.astype(jnp.float32),
                own_energy.astype(jnp.float32),
            ],
            axis=1,
        )
        vector_obs = jnp.concatenate(
            [aircraft_rows, ego_attitude, bvr_ego_obs, inbound_rows], axis=1
        )
        additional_obs = self._observation_tail(map_state)
        if not additional_obs:
            return vector_obs
        tail = jnp.concatenate(additional_obs)
        return jnp.concatenate(
            [vector_obs, jnp.broadcast_to(tail[None, :], (self.n_agents, tail.shape[0]))],
            axis=1,
        )
'''
    text = replace_method(text, "_build_observations", scalable_obs)
    get_obs = '''    def get_observation(
        self, states: tuple[dict, dict, dict], has_detected, took_damage, rng, agent_id
    ):
        """Compatibility scalar accessor for the finite joint BVR observation builder."""
        del has_detected, took_damage
        keys = jax.random.split(rng, self.n_agents)
        return self._build_observations(states, keys)[agent_id]
'''
    text = replace_method(text, "get_observation", get_obs)
    write(path, text)


def patch_ctf() -> None:
    path = "aerojax/bvr_ctf_env.py"
    text = read(path)
    text = replace_once(
        text,
        "from aerojax.base_env import _pairwise_agent_geometry\n",
        "from aerojax.locality import tiled_collision_mask\n",
        "CTF locality import",
    )
    text = replace_once(
        text,
        "        capture_hold_time: float = 1.0,\n        reward_ctf_win: float = 10.0,",
        "        capture_hold_time: float = 1.0,\n"
        "        capture_quorum_max: int = 8,\n"
        "        reward_ctf_win: float = 10.0,",
        "CTF quorum cap arg",
    )
    text = replace_once(
        text,
        "        self.capture_quorum_fraction = float(capture_quorum_fraction)\n        minimum_quorum = 1 if self.n_agents_team0 <= 1 else 2\n        self.capture_quorum = min(\n            self.n_agents_team0,\n            max(\n                minimum_quorum,\n                int(jnp.ceil(self.n_agents_team0 * self.capture_quorum_fraction)),\n            ),\n        )\n",
        "        self.capture_quorum_fraction = float(capture_quorum_fraction)\n"
        "        if capture_quorum_max <= 0:\n"
        "            raise ValueError(\"capture_quorum_max must be positive.\")\n"
        "        self.capture_quorum_max = int(capture_quorum_max)\n"
        "        minimum_quorum = 1 if self.n_agents_team0 <= 1 else 2\n"
        "        self.capture_quorum = min(\n"
        "            self.n_agents_team0,\n"
        "            self.capture_quorum_max,\n"
        "            max(\n"
        "                minimum_quorum,\n"
        "                int(jnp.ceil(self.n_agents_team0 * self.capture_quorum_fraction)),\n"
        "            ),\n"
        "        )\n",
        "CTF bounded quorum",
    )
    reset = '''    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict, dict, dict]]:
        """Reset aircraft, finite BVR state, and the CTF flag state."""
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        bvr_state = self._empty_bvr_state()
        ctf_state = self._empty_ctf_state(map_state["map_idx"])
        state = (agent_state, map_state, bvr_state, ctf_state)
        obs_key = jax.random.split(key, self.n_agents)
        obs = self._build_observations(state, obs_key)
        return obs, state
'''
    text = replace_method(text, "reset", reset)
    text = replace_once(
        text,
        '''        radar_track_pre = bvr_state["radar_track"]
        target_for_agent, has_target, _ = self._select_auto_targets(agent_states, radar_track_pre)
''',
        '''        target_for_agent, has_target, _ = self._select_auto_targets(agent_states, bvr_state)
''',
        "CTF pre-fire finite tracks",
    )
    old_collision = '''        geometry = _pairwise_agent_geometry(agent_states)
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
'''
    new_collision = '''        collided = tiled_collision_mask(
            agent_states,
            alive,
            collision_range_sq=self.collision_range,
            collision_altitude=self.collision_altitude,
            block_size=self.interaction_tile_size,
        )
        alive = alive * (1 - collided)
'''
    text = replace_once(text, old_collision, new_collision, "CTF collision")
    text = replace_once(
        text,
        '''        radar_track_next = self._compute_radar_track(
            {**pre_missile_agent_states, "alive": alive}, radar_track_pre, geometry
        )
''',
        '''        bvr_state = self._update_radar_track_file(
            {**pre_missile_agent_states, "alive": alive}, bvr_state
        )
''',
        "CTF finite radar update",
    )
    text = replace_once(
        text,
        '        bvr_state = {**bvr_state, "radar_track": radar_track_next}\n',
        "",
        "CTF remove dense radar assignment",
    )
    text = replace_once(
        text,
        '            "tracked": radar_track_next,\n',
        '            "tracked_ids": bvr_state["radar_track_ids"],\n'
        '            "tracked": bvr_state["radar_track"],\n'
        '            "contact_ids": agent_states["contact_ids"],\n'
        '            "contact_valid": agent_states["contact_valid"],\n',
        "CTF mirror finite radar state",
    )
    text = replace_once(
        text,
        "        obs = self._build_observations(next_states, geometry, obs_key)\n",
        "        obs = self._build_observations(next_states, obs_key)\n",
        "CTF local obs call",
    )
    build_obs = '''    def _build_observations(
        self,
        states: tuple[dict, dict, dict, dict],
        obs_keys: jax.Array,
    ) -> jax.Array:
        """Build finite BVR observations, then append the CTF role/objective tail."""
        agent_states, map_state, bvr_state, ctf_state = states
        bvr_obs = AeroJAXBVR._build_observations(
            self, (agent_states, map_state, bvr_state), obs_keys
        )
        ctf_obs = jax.vmap(
            lambda agent_id: self._build_ctf_observation(
                agent_states, map_state, ctf_state, agent_id
            )
        )(self._agent_indices)
        if self.obs_var_obstacle_count == 0:
            return jnp.concatenate([bvr_obs, ctf_obs], axis=1)
        obstacle_tail = bvr_obs[:, -self.obs_var_obstacle_count :]
        bvr_without_tail = bvr_obs[:, : -self.obs_var_obstacle_count]
        return jnp.concatenate([bvr_without_tail, ctf_obs, obstacle_tail], axis=1)
'''
    text = replace_method(text, "_build_observations", build_obs)
    write(path, text)


def patch_waypoint() -> None:
    path = "aerojax/waypoint_env.py"
    text = read(path)
    text = replace_once(
        text,
        "from aerojax.base_env import AeroJAXBase, _wrap_pi\n",
        "from aerojax.base_env import AeroJAXBase, _wrap_pi\n"
        "from aerojax.locality import compose_local_slots, tiled_collision_mask, tiled_nearest_agents\n",
        "Waypoint locality imports",
    )
    reset = '''    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict, dict]]:
        """Reset aircraft, map and waypoint state, then build bounded local observations."""
        key, waypoint_key = jax.random.split(key)
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        waypoint_state = self._sample_waypoint_state(waypoint_key)
        state = (agent_state, map_state, waypoint_state)
        obs_keys = jax.random.split(key, self.n_agents)
        obs = self._build_observations(state, obs_keys)
        return obs, state
'''
    text = replace_method(text, "reset", reset)
    old_collision = '''        dx = x[:, None] - x[None, :]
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
'''
    new_collision = '''        collided = tiled_collision_mask(
            agent_states,
            alive,
            collision_range_sq=self.collision_range,
            collision_altitude=self.collision_altitude,
            block_size=self.interaction_tile_size,
        )
        alive = alive * (1.0 - collided.astype(jnp.float32))
'''
    text = replace_once(text, old_collision, new_collision, "Waypoint collision")
    old_obs = '''        obs_keys = jax.random.split(key, self.n_agents)
        obs = self.v_get_observation(
            next_states,
            jnp.zeros((self.n_agents, self.n_agents), dtype=jnp.float32),
            entered_waypoint.astype(jnp.float32),
            obs_keys,
            self._agent_indices,
        )
'''
    text = replace_once(
        text,
        old_obs,
        '''        obs_keys = jax.random.split(key, self.n_agents)
        obs = self._build_observations(next_states, obs_keys)
''',
        "Waypoint joint local obs",
    )
    joint_builder = '''    def _build_observations(
        self,
        states: tuple[dict, dict, dict],
        obs_keys: jax.Array,
    ) -> jax.Array:
        """Build ego + nearest communicating teammates for every aircraft jointly."""
        agent_states, map_state, waypoint_state = states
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
        empty_ids = jnp.full_like(friend_ids, -1)
        empty_valid = jnp.zeros_like(friend_valid)
        selected_ids, selected_valid = compose_local_slots(
            self._agent_indices,
            empty_ids,
            empty_valid,
            friend_ids,
            friend_valid,
            other_capacity=self.local_aircraft_capacity,
            total_slots=self.max_agent_in_vec_obs,
        )
        rows, attitude = self._build_selected_aircraft_observation_rows(
            agent_states, selected_ids, selected_valid
        )
        vector = jnp.concatenate([rows, attitude], axis=1)
        tail = jax.vmap(
            lambda agent_id: jnp.concatenate(
                self._observation_tail(agent_states, map_state, waypoint_state, agent_id)
            )
        )(self._agent_indices)
        return jnp.concatenate([vector, tail], axis=1)
'''
    text = insert_before_method(text, "_observation_tail", joint_builder)
    get_obs = '''    def get_observation(
        self, states: tuple[dict, dict, dict], sensor_state, auxiliary_state, rng, agent_id
    ):
        """Compatibility scalar accessor for the finite joint waypoint observation."""
        del sensor_state, auxiliary_state
        keys = jax.random.split(rng, self.n_agents)
        return self._build_observations(states, keys)[agent_id]
'''
    text = replace_method(text, "get_observation", get_obs)
    write(path, text)


def patch_scenarios() -> None:
    path = "aerojax/scenarios.py"
    text = read(path)
    # Built-ins no longer widen observations with team size: every task uses ego + 8 others.
    text = re.sub(
        r'\n\s*# 16 aircraft exceed the default 15-agent observation cap, so widen it to\n\s*# keep every teammate and opponent visible in the observation vector\.\n\s*"kwargs": \{"max_episode_length": 10000, "max_agent_in_vec_obs": 16\},',
        '\n        "kwargs": {"max_episode_length": 10000},',
        text,
    )
    text = text.replace(
        '"kwargs": {"max_episode_length": 10000, "max_agent_in_vec_obs": 24},',
        '"kwargs": {"max_episode_length": 10000},',
    )
    text = text.replace(
        '''        "kwargs": {
            "max_episode_length": 5000,
            "reward_hit_waypoint": 10.0,
            "max_agent_in_vec_obs": 4,
        },''',
        '''        "kwargs": {"max_episode_length": 5000, "reward_hit_waypoint": 10.0},''',
    )
    text = text.replace(
        '''        "kwargs": {
            "max_episode_length": 10000,
            "reward_hit_waypoint": 10.0,
            "max_agent_in_vec_obs": 8,
        },''',
        '''        "kwargs": {"max_episode_length": 10000, "reward_hit_waypoint": 10.0},''',
    )
    text = text.replace(
        '''        "kwargs": {
            "max_episode_length": 10000,
            "reward_hit_waypoint": 10.0,
            "max_agent_in_vec_obs": 12,
        },''',
        '''        "kwargs": {"max_episode_length": 10000, "reward_hit_waypoint": 10.0},''',
    )
    # First-class large-scale presets preserve approximately the 12v12 horizontal density.
    marker = '\n}\n\n\ndef make_scenario('
    if marker not in text:
        raise RuntimeError("scenario registry end marker missing")
    additions = '''
    "wvr_32_vs_32": {
        "environment": "wvr", "team_0": _team(32), "team_1": _team(32),
        "map": "empty", "map_size": (50, 50), "kwargs": {"max_episode_length": 15000},
    },
    "wvr_100_vs_100": {
        "environment": "wvr", "team_0": _team(100), "team_1": _team(100),
        "map": "empty", "map_size": (90, 90), "kwargs": {"max_episode_length": 20000},
    },
    "bvr_32_vs_32": {
        "environment": "bvr", "team_0": _team(32), "team_1": _team(32),
        "map": "empty", "map_size": (165, 165), "kwargs": {"max_episode_length": 15000},
    },
    "bvr_100_vs_100": {
        "environment": "bvr", "team_0": _team(100), "team_1": _team(100),
        "map": "empty", "map_size": (290, 290), "kwargs": {"max_episode_length": 20000},
    },
    "bvr_ctf_32_vs_32": {
        "environment": "bvr_ctf", "team_0": _team(32), "team_1": _team(32),
        "map": "empty", "map_size": (165, 165), "kwargs": {"max_episode_length": 15000},
    },
    "bvr_ctf_100_vs_100": {
        "environment": "bvr_ctf", "team_0": _team(100), "team_1": _team(100),
        "map": "empty", "map_size": (290, 290), "kwargs": {"max_episode_length": 20000},
    },
    "waypoint_64_agent": {
        "environment": "waypoint", "team_0": _team(64), "team_1": {},
        "map": "empty", "map_size": (70, 70),
        "kwargs": {"max_episode_length": 15000, "reward_hit_waypoint": 10.0},
    },
    "waypoint_200_agent": {
        "environment": "waypoint", "team_0": _team(200), "team_1": {},
        "map": "empty", "map_size": (125, 125),
        "kwargs": {"max_episode_length": 20000, "reward_hit_waypoint": 10.0},
    },
'''
    text = text.replace(marker, additions + marker, 1)
    write(path, text)


def main() -> None:
    patch_locality()
    patch_base()
    patch_wvr()
    patch_bvr()
    patch_ctf()
    patch_waypoint()
    patch_scenarios()


if __name__ == "__main__":
    main()
