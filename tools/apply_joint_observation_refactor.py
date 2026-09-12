from __future__ import annotations

from pathlib import Path
import re


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise RuntimeError(f"missing replacement anchor: {label}")
    return text.replace(old, new, 1)


def replace_method(text: str, start: str, next_def: str, new_method: str, label: str) -> str:
    pattern = rf"(?ms)^    def {re.escape(start)}\(.*?(?=^    def {re.escape(next_def)}\()"
    new_text, n = re.subn(pattern, new_method.rstrip() + "\n\n", text, count=1)
    if n != 1:
        raise RuntimeError(f"failed method replacement: {label}")
    return new_text


root = Path(__file__).resolve().parents[1]

# -----------------------------------------------------------------------------
# Shared pairwise geometry + all-agent aircraft-row construction.
# -----------------------------------------------------------------------------
base_path = root / "aerojax" / "base_env.py"
base = base_path.read_text()
base = replace_once(
    base,
    '''    return {
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "dist_sq": dist_sq,
        "distance": jnp.sqrt(jnp.maximum(dist_sq, 0.0)),
        "yaw_error": yaw_error,
        "pitch_error": pitch_error,
    }
''',
    '''    return {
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
''',
    "geometry body-frame outputs",
)

joint_rows = '''    def _build_aircraft_observation_rows_all(
        self,
        agent_states: dict,
        geometry: dict[str, jax.Array],
        seen: jax.Array,
        selected_indices: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Build aircraft rows for all observers from one pairwise geometry cache.

        ``geometry`` uses the environment convention ``[target, observer]`` while
        ``seen`` and ``selected_indices`` are observer-major. The returned row tensor
        is flattened per observer to match the historical scalar observation builder.
        """
        selected_indices = selected_indices[:, : self.max_agent_in_vec_obs]
        observer_indices = self._agent_indices
        eye = observer_indices[:, None] == observer_indices[None, :]

        body_x = geometry["body_x"].T
        body_y = geometry["body_y"].T
        body_z = geometry["body_z"].T
        rel_heading = _wrap_pi(
            agent_states["heading"][None, :] - agent_states["heading"][:, None]
        )
        rel_v = agent_states["v"][None, :] - agent_states["v"][:, None]

        body_x = jnp.where(eye, agent_states["x"][:, None], body_x)
        body_y = jnp.where(eye, agent_states["y"][:, None], body_y)
        body_z = jnp.where(eye, agent_states["z"][:, None], body_z)
        rel_heading = jnp.where(eye, agent_states["heading"][:, None], rel_heading)
        rel_v = jnp.where(eye, agent_states["v"][:, None], rel_v)

        def gather(matrix: jax.Array) -> jax.Array:
            return jnp.take_along_axis(matrix, selected_indices, axis=1)

        selected_seen = gather(seen.astype(jnp.float32))
        same_team = self._per_agent_team[:, None] == self._per_agent_team[None, :]
        selected_same_team = gather(same_team.astype(jnp.float32))
        selected_x = gather(body_x)
        selected_y = gather(body_y)
        selected_z = gather(body_z)
        selected_heading = gather(rel_heading)
        selected_v = gather(rel_v)
        selected_health = agent_states["health"][selected_indices]
        selected_max_health = self._per_agent_max_health[selected_indices]
        selected_types = self._agent_type_one_hot[selected_indices]

        speed_denominator = jnp.maximum(self.v_max - self.v_min, 1e-6)
        speed_values = selected_seen * selected_v / speed_denominator
        speed_values = speed_values.at[:, 0].set(
            selected_seen[:, 0] * (selected_v[:, 0] - self.v_min) / speed_denominator
        )

        aircraft_rows = jnp.concatenate(
            [
                selected_seen[..., None],
                (selected_seen * selected_same_team)[..., None],
                (selected_seen * selected_x)[..., None] / self.limits[0],
                (selected_seen * selected_y)[..., None] / self.limits[1],
                (selected_seen * selected_z)[..., None] / self.limits[2],
                (selected_seen * selected_heading / jnp.pi)[..., None],
                speed_values[..., None],
                (selected_seen * selected_health)[..., None]
                / jnp.maximum(selected_max_health[..., None], 1e-6),
                selected_seen[..., None] * selected_types,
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
base = replace_once(base, "    # Abstract environment API.\n", joint_rows + "    # Abstract environment API.\n", "joint rows insertion")
base_path.write_text(base)

# -----------------------------------------------------------------------------
# WVR: one geometry cache + one all-agent observation build per transition.
# -----------------------------------------------------------------------------
wvr_path = root / "aerojax" / "wvr_env.py"
wvr = wvr_path.read_text()

wvr_reset = '''    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict]]:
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
'''
wvr = replace_method(wvr, "reset", "step", wvr_reset, "WVR reset")

wvr = replace_once(
    wvr,
    '''        # Check collisions.
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dz = z[:, None] - z[None, :]
        collided = (
''',
    '''        # Pairwise geometry is shared by collision, combat sensing, and observations.
        geometry = _pairwise_agent_geometry(agent_states)
        dx = geometry["dx"]
        dy = geometry["dy"]
        dz = geometry["dz"]
        collided = (
''',
    "WVR collision geometry",
)
wvr = replace_once(
    wvr,
    '''        geometry = _pairwise_agent_geometry(agent_states)
        dist_3d = geometry["dist_sq"]
''',
    '''        dist_3d = geometry["dist_sq"]
''',
    "WVR duplicate geometry",
)
wvr = replace_once(
    wvr,
    '''        distance = jnp.sqrt(jnp.maximum(dist_3d, 0.0))
        if self.use_stochastic_comm:
            obs_keys = jax.random.split(key, num_agents)
        else:
            obs_keys = jnp.broadcast_to(key, (num_agents, 2))
        obs = self.v_get_observation(
            next_states,
            has_detected,
            distance,
            obs_keys,
            self._agent_indices,
        )
''',
    '''        if self.use_stochastic_comm:
            obs_keys = jax.random.split(key, num_agents)
        else:
            obs_keys = jnp.broadcast_to(key, (num_agents, 2))
        obs = self._build_observations(next_states, has_detected, geometry, obs_keys)
''',
    "WVR joint observation call",
)

wvr_joint = '''    def _get_seen_masks_all(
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
                lambda rng: jax.random.uniform(
                    rng, shape=(self.n_agents,), dtype=jnp.float32
                )
            )(obs_keys)
            communicate = allied_observer & (random_values <= comm_probability)
        else:
            communicate = allied_observer & (distance <= self.max_communication_range)

        direct_seen = has_detected.T > 0
        shared_seen = jnp.any(
            (has_detected[None, :, :] > 0) & communicate[:, None, :], axis=2
        )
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
        ranking = ranking + self._agent_indices[None, :].astype(jnp.float32) * jnp.finfo(
            jnp.float32
        ).eps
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

'''
wvr = replace_once(wvr, "    def _get_seen_mask(\n", wvr_joint + "    def _get_seen_mask(\n", "WVR joint builder insertion")
wvr_path.write_text(wvr)

# -----------------------------------------------------------------------------
# BVR: reuse aircraft geometry and build aircraft/missile observations jointly.
# -----------------------------------------------------------------------------
bvr_path = root / "aerojax" / "bvr_env.py"
bvr = bvr_path.read_text()

bvr = replace_once(
    bvr,
    "    def _compute_radar_score(self, agent_states: dict) -> jax.Array:\n",
    "    def _compute_radar_score(\n        self, agent_states: dict, geometry: dict[str, jax.Array] | None = None\n    ) -> jax.Array:\n",
    "BVR radar score signature",
)
bvr = replace_once(
    bvr,
    '        geometry = _pairwise_agent_geometry(agent_states)\n        distance = jnp.sqrt(jnp.maximum(geometry["dist_sq"], 1e-6))\n',
    '        if geometry is None:\n            geometry = _pairwise_agent_geometry(agent_states)\n        distance = jnp.sqrt(jnp.maximum(geometry["dist_sq"], 1e-6))\n',
    "BVR radar geometry reuse",
)
bvr = replace_once(
    bvr,
    "    def _compute_radar_track(self, agent_states: dict, prev_track: jax.Array) -> jax.Array:\n",
    "    def _compute_radar_track(\n        self,\n        agent_states: dict,\n        prev_track: jax.Array,\n        geometry: dict[str, jax.Array] | None = None,\n    ) -> jax.Array:\n",
    "BVR radar track signature",
)
bvr = replace_once(
    bvr,
    "        radar_score = self._compute_radar_score(agent_states)\n",
    "        radar_score = self._compute_radar_score(agent_states, geometry)\n",
    "BVR radar track reuse",
)

select_method = '''    def _target_validity(
        self,
        agent_states: dict,
        radar_track: jax.Array,
        geometry: dict[str, jax.Array] | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Return launch-valid target pairs and their squared ranges."""
        if geometry is None:
            geometry = _pairwise_agent_geometry(agent_states)
        dist_sq = geometry["dist_sq"]
        alive = agent_states["alive"]
        valid = (
            self._enemy_matrix
            & (alive[:, None] == 1)
            & (alive[None, :] == 1)
            & (radar_track >= self.min_launch_track_quality)
            & (dist_sq <= self.missile_launch_max_range_sq)
        )
        return valid, dist_sq

    def _has_auto_target(
        self,
        agent_states: dict,
        radar_track: jax.Array,
        geometry: dict[str, jax.Array] | None = None,
    ) -> jax.Array:
        valid, _ = self._target_validity(agent_states, radar_track, geometry)
        return jnp.any(valid, axis=0)

    def _select_auto_targets(
        self,
        agent_states: dict,
        radar_track: jax.Array,
        geometry: dict[str, jax.Array] | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Select the same formation-deconflicted launch target as the legacy path."""
        valid, dist_sq = self._target_validity(agent_states, radar_track, geometry)
        invalid_distance = jnp.square(self.limits[0] + self.limits[1] + self.limits[2]) + 1.0
        masked_dist = jnp.where(valid, dist_sq, invalid_distance)
        shooter_sorted_targets = jnp.argsort(masked_dist.T, axis=1)
        valid_count = jnp.sum(valid, axis=0).astype(jnp.int32)
        task_width = jnp.minimum(jnp.maximum(valid_count, 1), 4)
        shooter_rank = jnp.mod(self._within_team_rank, task_width)
        target = shooter_sorted_targets[self._agent_indices, shooter_rank].astype(jnp.int32)
        return target, valid_count > 0, dist_sq
'''
bvr = replace_method(bvr, "_select_auto_targets", "_spent_by_owner", select_method, "BVR target selection")

spent_method = '''    def _spent_by_owner(self, bvr_state: dict) -> jax.Array:
        """Count expended slots using the owner-major fixed missile layout."""
        return jnp.sum(
            bvr_state["missile_spent"].reshape(self.n_agents, self.missiles_per_agent),
            axis=1,
        ).astype(jnp.int32)
'''
bvr = replace_method(bvr, "_spent_by_owner", "_can_launch", spent_method, "BVR spent accounting")

bvr = replace_once(
    bvr,
    '''        launch_count_by_agent = jnp.sum(
            launch_slot[:, None] * self._missile_owner_matrix, axis=0
        ).astype(jnp.float32)
''',
    '''        launch_count_by_agent = jnp.sum(
            launch_slot.reshape(self.n_agents, self.missiles_per_agent), axis=1
        ).astype(jnp.float32)
''',
    "BVR launch accounting",
)
bvr = replace_once(
    bvr,
    '''        miss_by_owner = jnp.sum(
            miss[:, None] * self._missile_owner_matrix,
            axis=0,
        ).astype(jnp.float32)
''',
    '''        miss_by_owner = jnp.sum(
            miss.reshape(self.n_agents, self.missiles_per_agent), axis=1
        ).astype(jnp.float32)
''',
    "BVR miss accounting",
)

bvr_reset = '''    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict, dict]]:
        """Reset aircraft, map, radar, and missile state for a BVR episode."""
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        bvr_state = self._empty_bvr_state()
        state = (agent_state, map_state, bvr_state)
        obs_key = jax.random.split(key, self.n_agents)
        geometry = _pairwise_agent_geometry(agent_state)
        obs = self._build_observations(state, geometry, obs_key)
        return obs, state
'''
bvr = replace_method(bvr, "reset", "step", bvr_reset, "BVR reset")

bvr = replace_once(
    bvr,
    '''        radar_track_pre = bvr_state["radar_track"]
        target_for_agent, has_target, _ = self._select_auto_targets(agent_states, radar_track_pre)
''',
    '''        radar_track_pre = bvr_state["radar_track"]
        pre_geometry = _pairwise_agent_geometry(agent_states)
        target_for_agent, has_target, _ = self._select_auto_targets(
            agent_states, radar_track_pre, pre_geometry
        )
''',
    "BVR pre-move geometry",
)
bvr = replace_once(
    bvr,
    '''        alive = alive * (1 - out_of_bounds)
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dz = z[:, None] - z[None, :]
        collided = (
''',
    '''        alive = alive * (1 - out_of_bounds)
        geometry = _pairwise_agent_geometry(agent_states)
        dx = geometry["dx"]
        dy = geometry["dy"]
        dz = geometry["dz"]
        collided = (
''',
    "BVR post-move geometry",
)
bvr = replace_once(
    bvr,
    '''        radar_track_next = self._compute_radar_track(
            {**agent_states, "alive": alive}, radar_track_pre
        )
''',
    '''        radar_track_next = self._compute_radar_track(
            {**agent_states, "alive": alive}, radar_track_pre, geometry
        )
''',
    "BVR radar geometry pass",
)
bvr = replace_once(
    bvr,
    '''        spent_by_owner = jnp.sum(
            jnp.where(bvr_state["missile_spent"], 1, 0)[:, None] * self._missile_owner_matrix,
            axis=0,
        )
''',
    '''        spent_by_owner = self._spent_by_owner(bvr_state)
''',
    "BVR terminal ammo accounting",
)
bvr = replace_once(
    bvr,
    '''        next_states = (agent_states, map_state, bvr_state)
        obs_key = jax.random.split(key, num_agents)
        obs = self.v_get_observation(
            next_states,
            radar_track_next,
            hit_by_missile,
            obs_key,
            jnp.arange(num_agents),
        )
''',
    '''        next_states = (agent_states, map_state, bvr_state)
        obs_key = jax.random.split(key, num_agents)
        obs = self._build_observations(next_states, geometry, obs_key)
''',
    "BVR joint observation call",
)

bvr_joint = '''    def _build_observations(
        self,
        states: tuple[dict, dict, dict],
        geometry: dict[str, jax.Array],
        obs_keys: jax.Array,
    ) -> jax.Array:
        """Build all BVR observations from shared aircraft and missile interactions."""
        del obs_keys
        agent_states, map_state, bvr_state = states
        alive = agent_states["alive"]
        teams = self._per_agent_team
        direct_tracks = bvr_state["radar_track"] >= self.min_launch_track_quality

        distance = geometry["distance"].T
        same_team = teams[:, None] == teams[None, :]
        in_datalink = same_team & (alive[None, :] == 1) & (distance <= self.datalink_range)
        shared_tracks = jnp.any(
            direct_tracks[None, :, :] & in_datalink[:, None, :], axis=2
        )
        seen = (direct_tracks.T | shared_tracks) & (alive[None, :] == 1)
        seen = seen | in_datalink
        eye = self._agent_indices[:, None] == self._agent_indices[None, :]
        seen = seen | eye

        selected_indices = (
            self._agent_indices[:, None] + self._agent_indices[None, :]
        ) % self.n_agents
        selected_indices = selected_indices[:, : self.max_agent_in_vec_obs]
        aircraft_rows, ego_attitude = self._build_aircraft_observation_rows_all(
            agent_states, geometry, seen, selected_indices
        )

        has_target = self._has_auto_target(agent_states, bvr_state["radar_track"], geometry)
        spent_by_owner = self._spent_by_owner(bvr_state)
        ammo_frac = (self.missiles_per_agent - spent_by_owner) / jnp.maximum(
            self.missiles_per_agent, 1
        )
        enemy_track_count = jnp.sum(
            (bvr_state["radar_track"] >= self.min_launch_track_quality) & self._enemy_matrix,
            axis=0,
        ) / jnp.maximum(self.n_agents - 1, 1)
        own_energy = (
            0.5 * (agent_states["v"] - self.v_min) / (self.v_max - self.v_min)
            + 0.5 * agent_states["z"] / self.limits[2]
        )

        inbound = (
            bvr_state["missile_alive"][None, :]
            & (bvr_state["missile_target"][None, :] == self._agent_indices[:, None])
            & (self._missile_team[None, :] != teams[:, None])
        )
        missile_dx = bvr_state["missile_x"][None, :] - agent_states["x"][:, None]
        missile_dy = bvr_state["missile_y"][None, :] - agent_states["y"][:, None]
        missile_dz = bvr_state["missile_z"][None, :] - agent_states["z"][:, None]
        missile_range_sq = missile_dx * missile_dx + missile_dy * missile_dy + missile_dz * missile_dz
        missile_range = jnp.sqrt(jnp.maximum(missile_range_sq, 0.0))
        missing_rank = jnp.square(self.limits[0] + self.limits[1] + self.limits[2])
        missile_rank = jnp.where(inbound, missile_range, missing_rank)
        missile_order = jnp.argsort(missile_rank, axis=1)[:, : self.max_inbound_missiles_in_obs]
        inbound_mask = jnp.take_along_axis(inbound, missile_order, axis=1).astype(jnp.float32)

        rel_vx = bvr_state["missile_vx"][None, :] - agent_states["vx"][:, None]
        rel_vy = bvr_state["missile_vy"][None, :] - agent_states["vy"][:, None]
        rel_vz = bvr_state["missile_vz"][None, :] - agent_states["vz"][:, None]
        range_safe = jnp.maximum(missile_range, 1e-6)
        closing_speed = -(
            missile_dx * rel_vx * 0.001
            + missile_dy * rel_vy * 0.001
            + missile_dz * rel_vz * 0.001
        ) / range_safe

        def gather_missiles(values: jax.Array) -> jax.Array:
            return jnp.take_along_axis(values, missile_order, axis=1)

        inbound_rows = jnp.stack(
            [
                inbound_mask,
                inbound_mask * gather_missiles(missile_dx) / self.limits[0],
                inbound_mask * gather_missiles(missile_dy) / self.limits[1],
                inbound_mask * gather_missiles(missile_dz) / self.limits[2],
                inbound_mask * gather_missiles(rel_vx) / self.missile_max_speed,
                inbound_mask * gather_missiles(rel_vy) / self.missile_max_speed,
                inbound_mask
                * gather_missiles(closing_speed)
                / jnp.maximum(self.missile_max_speed * 0.001, 1e-6),
            ],
            axis=2,
        ).reshape(self.n_agents, -1)

        nearest_inbound = jnp.min(
            jnp.where(
                inbound,
                missile_range / jnp.maximum(jnp.sqrt(self.radar_range_sq), 1e-6),
                1.0,
            ),
            axis=1,
        )
        bvr_ego_obs = jnp.stack(
            [
                ammo_frac.astype(jnp.float32),
                has_target.astype(jnp.float32),
                enemy_track_count.astype(jnp.float32),
                jnp.any(inbound, axis=1).astype(jnp.float32),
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
        tail = jnp.broadcast_to(tail[None, :], (self.n_agents, tail.shape[0]))
        return jnp.concatenate([vector_obs, tail], axis=1)

'''
bvr = replace_once(bvr, "    def get_observation(\n", bvr_joint + "    def get_observation(\n", "BVR joint builder insertion")
bvr_path.write_text(bvr)

# -----------------------------------------------------------------------------
# CTF: reuse the BVR joint builder and the same post-motion aircraft geometry.
# -----------------------------------------------------------------------------
ctf_path = root / "aerojax" / "bvr_ctf_env.py"
ctf = ctf_path.read_text()
ctf = replace_once(
    ctf,
    "from aerojax.bvr_env import AeroJAXBVR\n",
    "from aerojax.base_env import _pairwise_agent_geometry\nfrom aerojax.bvr_env import AeroJAXBVR\n",
    "CTF geometry import",
)

ctf_reset = '''    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict, dict, dict]]:
        """Reset aircraft, BVR missile/radar state, and the CTF flag state."""
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        bvr_state = self._empty_bvr_state()
        ctf_state = self._empty_ctf_state(map_state["map_idx"])
        state = (agent_state, map_state, bvr_state, ctf_state)
        obs_key = jax.random.split(key, self.n_agents)
        geometry = _pairwise_agent_geometry(agent_state)
        obs = self._build_observations(state, geometry, obs_key)
        return obs, state
'''
ctf = replace_method(ctf, "reset", "step", ctf_reset, "CTF reset")
ctf = replace_once(
    ctf,
    '''        radar_track_pre = bvr_state["radar_track"]
        target_for_agent, has_target, _ = self._select_auto_targets(agent_states, radar_track_pre)
''',
    '''        radar_track_pre = bvr_state["radar_track"]
        pre_geometry = _pairwise_agent_geometry(agent_states)
        target_for_agent, has_target, _ = self._select_auto_targets(
            agent_states, radar_track_pre, pre_geometry
        )
''',
    "CTF pre-move geometry",
)
ctf = replace_once(
    ctf,
    '''        alive = alive * (1 - out_of_bounds)
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dz = z[:, None] - z[None, :]
        collided = (
''',
    '''        alive = alive * (1 - out_of_bounds)
        geometry = _pairwise_agent_geometry(agent_states)
        dx = geometry["dx"]
        dy = geometry["dy"]
        dz = geometry["dz"]
        collided = (
''',
    "CTF post-move geometry",
)
ctf = replace_once(
    ctf,
    '''        radar_track_next = self._compute_radar_track(
            {**agent_states, "alive": alive}, radar_track_pre
        )
''',
    '''        radar_track_next = self._compute_radar_track(
            {**agent_states, "alive": alive}, radar_track_pre, geometry
        )
''',
    "CTF radar geometry pass",
)
ctf = replace_once(
    ctf,
    '''        next_states = (agent_states, map_state, bvr_state, ctf_state)
        obs_key = jax.random.split(key, num_agents)
        obs = self.v_get_observation(
            next_states,
            radar_track_next,
            hit_by_missile,
            obs_key,
            jnp.arange(num_agents),
        )
''',
    '''        next_states = (agent_states, map_state, bvr_state, ctf_state)
        obs_key = jax.random.split(key, num_agents)
        obs = self._build_observations(next_states, geometry, obs_key)
''',
    "CTF joint observation call",
)

ctf_joint = '''    def _build_observations(
        self,
        states: tuple[dict, dict, dict, dict],
        geometry: dict[str, jax.Array],
        obs_keys: jax.Array,
    ) -> jax.Array:
        """Build BVR observations jointly, then append the small CTF role tail."""
        agent_states, map_state, bvr_state, ctf_state = states
        bvr_obs = AeroJAXBVR._build_observations(
            self, (agent_states, map_state, bvr_state), geometry, obs_keys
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
ctf = replace_once(ctf, "    def get_observation(\n", ctf_joint + "    def get_observation(\n", "CTF joint builder insertion")
ctf_path.write_text(ctf)

print("joint observation refactor applied")
