"""Beyond-visual-range AeroJAX environment with radar tracks and missiles."""

import math
from numbers import Integral

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionBlock, ActionSpec
from aerojax.base_env import AeroJAXBase, _aircraft_forward_vector
from aerojax.locality import (
    block_target_ids,
    compose_local_slots,
    merge_nearest,
    observer_target_geometry,
    select_nearest_from_ids,
    stable_smallest_k_indices,
    tiled_nearest_agents,
)


class AeroJAXBVR(AeroJAXBase):
    """Radar/missile combat with [flight controls, target rank, fire] actions."""

    def __init__(
        self,
        *args,
        radar_range: float = 80.0,
        radar_horizontal_angle: float = jnp.deg2rad(140.0),
        radar_vertical_angle: float = jnp.deg2rad(80.0),
        radar_track_gain: float = 2.0,
        radar_track_decay: float = 0.75,
        min_launch_track_quality: float = 0.25,
        datalink_range: float = 80.0,
        missiles_per_agent: int = 4,
        missile_fire_threshold: float = 0.0,
        missile_launch_cooldown: float = 2.5,
        missile_launch_boost: float = 300.0,
        missile_motor_accel: float = 160.0,
        missile_burn_time: float = 5.0,
        missile_max_flight_time: float = 60.0,
        missile_max_speed: float = 1400.0,
        missile_drag_k: float = 4.0e-5,
        missile_density_scale_km: float = 7.5,
        missile_guidance_gain: float = 4.5,
        missile_max_lateral_g: float = 25.0,
        missile_seeker_half_angle: float = math.radians(60.0),
        missile_seeker_loss_time: float = 1.0,
        missile_kill_radius: float = 0.20,
        missile_launch_max_range: float = 70.0,
        missile_ceiling_z: float = 25.0,
        reward_missile_fire: float = 0.0,
        reward_missile_miss: float = 0.0,
        max_inbound_missiles_in_obs: int = 4,
        max_radar_tracks: int = 8,
        max_fused_contacts: int = 8,
        radar_track_retention_bonus: float = 1.0e-3,
        end_on_missiles_exhausted: bool = True,
        **kwargs,
    ):
        """Configure fixed radar/missile capacities. Ranges are km, speeds m/s, times seconds."""
        kwargs.setdefault("limit_x", 100.0)
        kwargs.setdefault("limit_y", 100.0)
        # Aircraft and missiles have separate altitude ceilings.
        kwargs.setdefault("limit_z", 15.0)
        kwargs.setdefault("cone_depth", 5.0)
        kwargs.setdefault("damage_cone_depth", 0.0)
        kwargs.setdefault("reward_damage", 0.0)
        super().__init__(*args, **kwargs)

        for name, value in {
            "radar_range": radar_range,
            "radar_track_gain": radar_track_gain,
            "radar_track_decay": radar_track_decay,
            "datalink_range": datalink_range,
            "missile_launch_boost": missile_launch_boost,
            "missile_motor_accel": missile_motor_accel,
            "missile_burn_time": missile_burn_time,
            "missile_drag_k": missile_drag_k,
            "missile_guidance_gain": missile_guidance_gain,
            "missile_max_lateral_g": missile_max_lateral_g,
            "missile_kill_radius": missile_kill_radius,
            "missile_launch_max_range": missile_launch_max_range,
        }.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name, value in {
            "missile_max_speed": missile_max_speed,
            "missile_max_flight_time": missile_max_flight_time,
            "missile_density_scale_km": missile_density_scale_km,
            "missile_ceiling_z": missile_ceiling_z,
            "missile_seeker_loss_time": missile_seeker_loss_time,
        }.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not all(
            math.isfinite(angle) for angle in (radar_horizontal_angle, radar_vertical_angle)
        ):
            raise ValueError("radar cone angles must be finite")
        if not 0.0 <= min_launch_track_quality <= 1.0:
            raise ValueError("min_launch_track_quality must be in [0, 1]")
        if not 0.0 < missile_seeker_half_angle <= math.pi:
            raise ValueError("missile_seeker_half_angle must be in (0, pi]")

        self.radar_range = radar_range
        self.radar_range_sq = jnp.square(radar_range)
        self.radar_horizontal_angle = jnp.clip(radar_horizontal_angle, 0.0, jnp.pi)
        self.radar_vertical_angle = jnp.clip(radar_vertical_angle, 0.0, 0.5 * jnp.pi)
        self.radar_half_horizontal_angle = 0.5 * self.radar_horizontal_angle
        self.radar_half_vertical_angle = 0.5 * self.radar_vertical_angle
        self.radar_track_gain = radar_track_gain
        self.radar_track_decay = radar_track_decay
        self.min_launch_track_quality = min_launch_track_quality
        self.datalink_range = datalink_range
        self.max_radar_tracks = max(int(max_radar_tracks), 1)
        self.max_fused_contacts = max(int(max_fused_contacts), 1)
        self.target_choice_count = 4
        # Only the leading hostile observation rows are selectable targets.
        self.target_choice_capacity = min(
            self.target_choice_count,
            self.max_fused_contacts,
            min(4, (self.local_aircraft_capacity + 1) // 2),
        )
        self.radar_track_retention_bonus = float(radar_track_retention_bonus)

        if not isinstance(missiles_per_agent, Integral) or missiles_per_agent < 1:
            raise ValueError("missiles_per_agent must be a positive integer")
        self.missiles_per_agent = int(missiles_per_agent)
        self.n_missiles = self.n_agents * self.missiles_per_agent
        # End as a draw once every surviving aircraft has exhausted its missiles and
        # no missile remains in flight.
        self.end_on_missiles_exhausted = bool(end_on_missiles_exhausted)
        # Retain the old threshold argument only when it preserves 0/1 fire categories.
        if not 0.0 <= missile_fire_threshold < 1.0:
            raise ValueError("missile_fire_threshold must separate fire categories 0 and 1")
        self.missile_fire_threshold = missile_fire_threshold
        self.missile_launch_cooldown = max(float(missile_launch_cooldown), 0.0)
        self.missile_launch_cooldown_steps = max(
            int(math.ceil(self.missile_launch_cooldown / max(float(self.time_delta), 1e-6))),
            0,
        )
        self.missile_launch_boost = missile_launch_boost
        self.missile_motor_accel = missile_motor_accel
        self.missile_burn_time = missile_burn_time
        self.missile_max_flight_time = missile_max_flight_time
        self.missile_max_speed = missile_max_speed
        self.missile_drag_k = missile_drag_k
        self.missile_density_scale_km = missile_density_scale_km
        self.missile_guidance_gain = missile_guidance_gain
        self.missile_max_lateral_accel = missile_max_lateral_g * self.g
        self.missile_seeker_cos_half_angle = math.cos(missile_seeker_half_angle)
        self.missile_seeker_loss_time = missile_seeker_loss_time
        self.missile_kill_radius = missile_kill_radius
        self.missile_launch_max_range_sq = jnp.square(missile_launch_max_range)
        # Missile ceiling must be at least the aircraft ceiling.
        self.missile_ceiling_z = jnp.maximum(float(missile_ceiling_z), float(self.limits[2]))
        self.reward_missile_fire = reward_missile_fire
        self.reward_missile_miss = reward_missile_miss
        self.max_inbound_missiles_in_obs = min(
            max(int(max_inbound_missiles_in_obs), 0), self.n_missiles
        )

        # Precompute fixed missile ownership metadata once; launch/step only uses masks.
        self._missile_indices = jnp.arange(self.n_missiles, dtype=jnp.int32)
        self._missile_owner = jnp.repeat(
            jnp.arange(self.n_agents, dtype=jnp.int32), self.missiles_per_agent
        )
        self._missile_team = self._per_agent_team[self._missile_owner]
        self._missile_slot_in_owner = jnp.tile(
            jnp.arange(self.missiles_per_agent, dtype=jnp.int32), self.n_agents
        )

        # Observation layout: aircraft rows, ego aircraft state, BVR ego cues,
        # nearest inbound missile rows, then optional obstacle-map tails.
        self.obs_var_bvr_ego_count = 6
        self.obs_var_inbound_missile_count = 7 * self.max_inbound_missiles_in_obs
        observation_dim = (
            self.obs_var_shared_count
            + self.obs_var_ego_count
            + self.obs_var_bvr_ego_count
            + self.obs_var_inbound_missile_count
            + self.obs_var_obstacle_count
        )
        self._configure_environment_api(
            action_spec=ActionSpec.of(
                ActionBlock.continuous("flight_controls", 3),
                ActionBlock.categorical("target", num_categories=self.target_choice_count),
                ActionBlock.categorical("fire", num_categories=2),
            ),
            observation_dim=observation_dim,
            observation_vmap_in_axes=(None, None, None, 0, 0),
        )

    def _empty_bvr_state(self) -> dict:
        """Create finite-capacity radar and fixed-slot missile state."""
        zeros_m = jnp.zeros((self.n_missiles,), dtype=jnp.float32)
        return {
            "radar_track_ids": jnp.full(
                (self.n_agents, self.max_radar_tracks), -1, dtype=jnp.int32
            ),
            "radar_track": jnp.zeros((self.n_agents, self.max_radar_tracks), dtype=jnp.float32),
            "radar_fresh": jnp.zeros((self.n_agents, self.max_radar_tracks), dtype=jnp.bool_),
            "fused_contact_ids": jnp.full(
                (self.n_agents, self.max_fused_contacts), -1, dtype=jnp.int32
            ),
            "fused_contact_valid": jnp.zeros(
                (self.n_agents, self.max_fused_contacts), dtype=jnp.bool_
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
            "missile_seeker_lost_time": zeros_m,
            "missile_launch_cooldown_steps": jnp.zeros((self.n_agents,), dtype=jnp.int32),
        }

    def _radar_score_for_ids(
        self,
        agent_states: dict,
        target_ids: jax.Array,
        target_valid: jax.Array,
    ) -> jax.Array:
        """Radar evidence for observer-specific finite target IDs."""
        safe = jnp.clip(target_ids, 0, self.n_agents - 1)
        geometry = observer_target_geometry(agent_states, safe, target_valid)
        distance = jnp.sqrt(jnp.maximum(geometry["dist_sq"], 1e-6))
        range_score = jnp.clip(1.0 - distance / jnp.maximum(self.radar_range, 1e-6), 0.0, 1.0)
        az_limit = jnp.maximum(self.radar_half_horizontal_angle, 1e-6)
        el_limit = jnp.maximum(self.radar_half_vertical_angle, 1e-6)
        az_score = jnp.clip(1.0 - jnp.abs(geometry["yaw_error"]) / az_limit, 0.0, 1.0)
        el_score = jnp.clip(1.0 - jnp.abs(geometry["pitch_error"]) / el_limit, 0.0, 1.0)
        alive = agent_states["alive"] > 0
        hostile = self._per_agent_team[safe] != self._per_agent_team[:, None]
        can_track = target_valid & hostile & alive[:, None] & alive[safe]
        return range_score * az_score * el_score * can_track.astype(jnp.float32)

    def _radar_score_block(
        self, agent_states: dict, target_ids: jax.Array, target_valid: jax.Array
    ) -> jax.Array:
        ids = jnp.broadcast_to(target_ids[None, :], (self.n_agents, target_ids.shape[0]))
        valid = jnp.broadcast_to(target_valid[None, :], ids.shape)
        return self._radar_score_for_ids(agent_states, ids, valid)

    def _update_radar_track_file(self, agent_states: dict, bvr_state: dict) -> dict:
        """Integrate/decay track quality; only fresh radar evidence enters observations and launch
        choices.
        """
        prev_ids = bvr_state["radar_track_ids"]
        prev_quality = bvr_state["radar_track"]
        existing_valid = prev_ids >= 0
        existing_score = self._radar_score_for_ids(agent_states, prev_ids, existing_valid)
        existing_delta = (
            existing_score * self.radar_track_gain
            - (existing_score <= 0.0).astype(jnp.float32) * self.radar_track_decay
        )
        existing_quality = jnp.clip(prev_quality + self.time_delta * existing_delta, 0.0, 1.0)
        safe_existing = jnp.clip(prev_ids, 0, self.n_agents - 1)
        existing_valid = (
            existing_valid
            & (existing_quality > 0.0)
            & (agent_states["alive"][:, None] > 0)
            & (agent_states["alive"][safe_existing] > 0)
            & (self._per_agent_team[safe_existing] != self._per_agent_team[:, None])
        )
        existing_fresh = existing_valid & (existing_score > 0.0)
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
            already = jnp.any(existing_ids[:, :, None] == candidate_ids[:, None, :], axis=1)
            candidate_valid = (score > 0.0) & valid_ids[None, :] & (~already)
            candidate_quality = jnp.clip(self.time_delta * score * self.radar_track_gain, 0.0, 1.0)
            old_ids, old_quality, old_valid = carry
            all_ids = jnp.concatenate([old_ids, candidate_ids], axis=1)
            all_quality = jnp.concatenate([old_quality, candidate_quality], axis=1)
            all_valid = jnp.concatenate([old_valid, candidate_valid], axis=1)
            rank = jnp.where(all_valid, -all_quality, jnp.inf)
            order = stable_smallest_k_indices(rank, k)
            out_ids = jnp.take_along_axis(all_ids, order, axis=1)
            out_quality = jnp.take_along_axis(all_quality, order, axis=1)
            out_valid = jnp.take_along_axis(all_valid, order, axis=1)
            return (
                jnp.where(out_valid, out_ids, -1).astype(jnp.int32),
                jnp.where(out_valid, out_quality, 0.0),
                out_valid,
            )

        new_ids, new_quality, new_valid = jax.lax.fori_loop(0, n_blocks, scan_new, new_init)
        all_ids = jnp.concatenate([existing_ids, new_ids], axis=1)
        all_quality = jnp.concatenate([existing_quality, new_quality], axis=1)
        all_valid = jnp.concatenate([existing_valid, new_valid], axis=1)
        all_fresh = jnp.concatenate([existing_fresh, new_valid], axis=1)
        retained = jnp.concatenate([existing_valid, jnp.zeros_like(new_valid)], axis=1).astype(
            jnp.float32
        )
        selection_score = all_quality + self.radar_track_retention_bonus * retained
        rank = jnp.where(all_valid, -selection_score, jnp.inf)
        order = stable_smallest_k_indices(rank, k)
        ids = jnp.take_along_axis(all_ids, order, axis=1)
        quality = jnp.take_along_axis(all_quality, order, axis=1)
        valid = jnp.take_along_axis(all_valid, order, axis=1)
        fresh = jnp.take_along_axis(all_fresh, order, axis=1) & valid
        next_state = dict(bvr_state)
        next_state["radar_track_ids"] = jnp.where(valid, ids, -1).astype(jnp.int32)
        next_state["radar_track"] = jnp.where(valid, quality, 0.0).astype(jnp.float32)
        next_state["radar_fresh"] = fresh.astype(jnp.bool_)
        return next_state

    def _target_candidates(
        self, agent_states: dict, bvr_state: dict
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Four cached hostile target ranks; unused or out-of-range choices cannot launch."""
        width = self.target_choice_capacity
        ids = bvr_state["fused_contact_ids"][:, :width]
        valid = bvr_state["fused_contact_valid"][:, :width]
        pad = self.target_choice_count - width
        if pad:
            ids = jnp.pad(ids, ((0, 0), (0, pad)), constant_values=-1)
            valid = jnp.pad(valid, ((0, 0), (0, pad)), constant_values=False)

        safe = jnp.clip(ids, 0, self.n_agents - 1)
        geometry = observer_target_geometry(agent_states, safe, valid)
        alive = agent_states["alive"] > 0
        launch_valid = (
            valid
            & alive[:, None]
            & alive[safe]
            & (self._per_agent_team[safe] != self._per_agent_team[:, None])
            & (geometry["dist_sq"] <= self.missile_launch_max_range_sq)
        )
        return safe.astype(jnp.int32), launch_valid, geometry["dist_sq"]

    def _select_action_targets(
        self, agent_states: dict, bvr_state: dict, actions: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Decode each agent's explicit target category against its visible contacts."""
        target_ids, target_valid, dist_sq = self._target_candidates(agent_states, bvr_state)
        choice = self.action_spec.categories(actions, "target")[:, 0]
        rows = self._agent_indices
        return (
            target_ids[rows, choice],
            target_valid[rows, choice],
            dist_sq[rows, choice],
        )

    def _spent_by_owner(self, bvr_state: dict) -> jax.Array:
        """Count expended slots using the owner-major fixed missile layout."""
        return jnp.sum(
            bvr_state["missile_spent"].reshape(self.n_agents, self.missiles_per_agent),
            axis=1,
        ).astype(jnp.int32)

    def _can_launch(
        self,
        agent_states: dict,
        spent_by_owner: jax.Array,
        has_target: jax.Array,
        cooldown_steps: jax.Array,
    ) -> jax.Array:
        """Launch requires a live shooter, valid target, ammunition and expired cooldown."""
        return (
            (agent_states["alive"] == 1)
            & has_target
            & (spent_by_owner < self.missiles_per_agent)
            & (cooldown_steps <= 0)
        )

    def action_availability(self, states) -> jax.Array:
        """Mark target/fire slots live when at least one target is launchable; check the selected
        rank at launch.
        """
        agent_states, _, bvr_state = states[0], states[1], states[2]
        _, target_valid, _ = self._target_candidates(agent_states, bvr_state)
        has_target = jnp.any(target_valid, axis=1)
        can_launch = self._can_launch(
            agent_states,
            self._spent_by_owner(bvr_state),
            has_target,
            bvr_state["missile_launch_cooldown_steps"],
        )
        available = jnp.ones((self.n_agents, self.action_dim), dtype=jnp.bool_)
        available = available.at[:, self.action_spec.slot("target")].set(has_target)
        return available.at[:, self.action_spec.slot("fire")].set(can_launch)

    def _launch_missiles(
        self,
        agent_states: dict,
        bvr_state: dict,
        actions: jax.Array,
        target_for_agent: jax.Array,
        target_valid: jax.Array,
    ) -> tuple[dict, jax.Array]:
        """Launch the next unspent owner-major slot for each valid fire request."""
        fire = self.action_spec.categories(actions, "fire")[:, 0] == 1
        spent_by_owner = self._spent_by_owner(bvr_state)
        valid_fire = fire & self._can_launch(
            agent_states,
            spent_by_owner,
            target_valid,
            bvr_state["missile_launch_cooldown_steps"],
        )
        launch_slot = (
            valid_fire[self._missile_owner]
            & (~bvr_state["missile_spent"])
            & (~bvr_state["missile_alive"])
            & (self._missile_slot_in_owner == spent_by_owner[self._missile_owner])
        )

        owner = self._missile_owner
        # Launch energy inherits the shooter velocity plus a nose-direction boost,
        # so high, fast, upward shots have a meaningful flyout advantage.
        forward = _aircraft_forward_vector(agent_states)
        launch_vx = agent_states["vx"][owner] + self.missile_launch_boost * forward[owner, 0]
        launch_vy = agent_states["vy"][owner] + self.missile_launch_boost * forward[owner, 1]
        launch_vz = agent_states["vz"][owner] + self.missile_launch_boost * forward[owner, 2]
        target = target_for_agent[owner]

        next_state = dict(bvr_state)
        next_state["missile_x"] = jnp.where(
            launch_slot, agent_states["x"][owner], bvr_state["missile_x"]
        )
        next_state["missile_y"] = jnp.where(
            launch_slot, agent_states["y"][owner], bvr_state["missile_y"]
        )
        next_state["missile_z"] = jnp.where(
            launch_slot, agent_states["z"][owner], bvr_state["missile_z"]
        )
        next_state["missile_vx"] = jnp.where(launch_slot, launch_vx, bvr_state["missile_vx"])
        next_state["missile_vy"] = jnp.where(launch_slot, launch_vy, bvr_state["missile_vy"])
        next_state["missile_vz"] = jnp.where(launch_slot, launch_vz, bvr_state["missile_vz"])
        next_state["missile_alive"] = bvr_state["missile_alive"] | launch_slot
        next_state["missile_spent"] = bvr_state["missile_spent"] | launch_slot
        next_state["missile_target"] = jnp.where(launch_slot, target, bvr_state["missile_target"])
        next_state["missile_age"] = jnp.where(launch_slot, 0.0, bvr_state["missile_age"])
        next_state["missile_fuel"] = jnp.where(
            launch_slot, self.missile_burn_time, bvr_state["missile_fuel"]
        )
        next_state["missile_seeker_lost_time"] = jnp.where(
            launch_slot, 0.0, bvr_state["missile_seeker_lost_time"]
        )
        launch_count_by_agent = jnp.sum(
            launch_slot.reshape(self.n_agents, self.missiles_per_agent), axis=1
        ).astype(jnp.float32)
        next_state["missile_launch_cooldown_steps"] = jnp.where(
            launch_count_by_agent > 0,
            jnp.asarray(self.missile_launch_cooldown_steps, dtype=jnp.int32),
            bvr_state["missile_launch_cooldown_steps"],
        )
        return next_state, launch_count_by_agent

    def _step_missiles(
        self, bvr_state: dict, agent_states: dict, previous_agent_states: dict | None = None
    ) -> tuple[dict, jax.Array, jax.Array]:
        """Integrate seeker-gated guidance, motor, drag and gravity with a swept fuse."""
        mx = bvr_state["missile_x"]
        my = bvr_state["missile_y"]
        mz = bvr_state["missile_z"]
        mvx = bvr_state["missile_vx"]
        mvy = bvr_state["missile_vy"]
        mvz = bvr_state["missile_vz"]
        active = bvr_state["missile_alive"]
        target = bvr_state["missile_target"]

        target_alive = agent_states["alive"][target] == 1
        tx = agent_states["x"][target]
        ty = agent_states["y"][target]
        tz = agent_states["z"][target]
        if previous_agent_states is None:
            previous_agent_states = agent_states
        tx_prev = previous_agent_states["x"][target]
        ty_prev = previous_agent_states["y"][target]
        tz_prev = previous_agent_states["z"][target]
        dx = tx - mx
        dy = ty - my
        dz = tz - mz
        range_to_target = jnp.sqrt(dx * dx + dy * dy + dz * dz + 1e-8)
        dir_x = dx / range_to_target
        dir_y = dy / range_to_target
        dir_z = dz / range_to_target

        speed = jnp.sqrt(mvx * mvx + mvy * mvy + mvz * mvz + 1e-8)
        vel_x = mvx / speed
        vel_y = mvy / speed
        vel_z = mvz / speed

        # The point-mass missile looks along its velocity. Blind flight is unguided;
        # the same target can be reacquired until the continuous loss timer expires.
        lost_time = bvr_state["missile_seeker_lost_time"]
        tracking = (
            active
            & target_alive
            & (lost_time < self.missile_seeker_loss_time)
            & (dir_x * vel_x + dir_y * vel_y + dir_z * vel_z >= self.missile_seeker_cos_half_angle)
        )
        lost_time_next = jnp.where(
            tracking, 0.0, jnp.minimum(lost_time + self.time_delta, self.missile_seeker_loss_time)
        )

        # PN turns with line-of-sight rotation (positions converted to metres).
        # A small perpendicular acquisition term steers off-axis/low-closing-speed shots.
        r_m = jnp.stack([dx, dy, dz], axis=-1) * 1000.0
        rel_v = jnp.stack(
            [
                agent_states["vx"][target] - mvx,
                agent_states["vy"][target] - mvy,
                agent_states["vz"][target] - mvz,
            ],
            axis=-1,
        )
        r_sq_m = jnp.sum(r_m * r_m, axis=-1) + 1e-6
        r_hat = r_m / jnp.sqrt(r_sq_m)[..., None]
        missile_hat = jnp.stack([vel_x, vel_y, vel_z], axis=-1)
        closing_speed = jnp.maximum(-jnp.sum(r_hat * rel_v, axis=-1), 0.0)
        los_rate = jnp.cross(r_m, rel_v) / r_sq_m[..., None]
        pn_accel = (
            self.missile_guidance_gain * closing_speed[..., None] * jnp.cross(los_rate, missile_hat)
        )
        acquisition_direction = jnp.stack([dir_x, dir_y, dir_z], axis=-1)
        acquisition_accel = (
            0.05
            * self.missile_guidance_gain
            * speed[..., None]
            * (
                acquisition_direction
                - jnp.sum(acquisition_direction * missile_hat, axis=-1)[..., None] * missile_hat
            )
        )
        guide = pn_accel + acquisition_accel
        guide_norm = jnp.linalg.norm(guide, axis=-1) + 1e-8
        guide_scale = jnp.minimum(1.0, self.missile_max_lateral_accel / guide_norm)
        guide = jnp.where(tracking[:, None], guide * guide_scale[..., None], 0.0)
        guide_x, guide_y, guide_z = guide[:, 0], guide[:, 1], guide[:, 2]

        # Motor burn adds thrust along current velocity; after burnout the missile coasts.
        burning = jnp.clip(bvr_state["missile_fuel"] / jnp.maximum(self.time_delta, 1e-6), 0.0, 1.0)
        thrust_x = burning * self.missile_motor_accel * vel_x
        thrust_y = burning * self.missile_motor_accel * vel_y
        thrust_z = burning * self.missile_motor_accel * vel_z

        # Air density, hence drag, decreases with altitude.
        density = jnp.exp(-jnp.maximum(mz, 0.0) / self.missile_density_scale_km)
        drag_x = -self.missile_drag_k * density * speed * mvx
        drag_y = -self.missile_drag_k * density * speed * mvy
        drag_z = -self.missile_drag_k * density * speed * mvz

        ax = guide_x + thrust_x + drag_x
        ay = guide_y + thrust_y + drag_y
        az = guide_z + thrust_z + drag_z - self.g
        vx_next = mvx + self.time_delta * ax
        vy_next = mvy + self.time_delta * ay
        vz_next = mvz + self.time_delta * az
        speed_next = jnp.sqrt(vx_next * vx_next + vy_next * vy_next + vz_next * vz_next + 1e-8)
        speed_scale = jnp.minimum(1.0, self.missile_max_speed / speed_next)
        vx_next = vx_next * speed_scale
        vy_next = vy_next * speed_scale
        vz_next = vz_next * speed_scale

        x_next = mx + self.time_delta * vx_next * 0.001
        y_next = my + self.time_delta * vy_next * 0.001
        z_next = mz + self.time_delta * vz_next * 0.001
        age_next = bvr_state["missile_age"] + self.time_delta
        fuel_next = jnp.maximum(bvr_state["missile_fuel"] - self.time_delta, 0.0)

        # Closest point on the relative-motion segment catches crossings between endpoints.
        r0x = tx_prev - mx
        r0y = ty_prev - my
        r0z = tz_prev - mz
        r1x = tx - x_next
        r1y = ty - y_next
        r1z = tz - z_next
        drx = r1x - r0x
        dry = r1y - r0y
        drz = r1z - r0z
        dr_sq = drx * drx + dry * dry + drz * drz
        closest_t = jnp.clip(
            -(r0x * drx + r0y * dry + r0z * drz) / jnp.maximum(dr_sq, 1e-12),
            0.0,
            1.0,
        )
        closest_x = r0x + closest_t * drx
        closest_y = r0y + closest_t * dry
        closest_z = r0z + closest_t * drz
        closest_range_sq = closest_x * closest_x + closest_y * closest_y + closest_z * closest_z
        # Missile slots are cleared on hit, timeout, boundary exit, or dead target.
        hit = active & target_alive & (closest_range_sq <= self.missile_kill_radius**2)
        out_of_bounds = (
            (x_next < 0.0)
            | (x_next > self.limits[0])
            | (y_next < 0.0)
            | (y_next > self.limits[1])
            | (z_next < 0.0)
            | (z_next > self.missile_ceiling_z)
        )
        timed_out = age_next >= self.missile_max_flight_time
        alive_next = active & (~hit) & (~out_of_bounds) & (~timed_out) & target_alive
        # Charge timeout/boundary misses; target death alone does not waste a shot.
        miss = active & (~hit) & (out_of_bounds | timed_out)

        next_state = dict(bvr_state)
        next_state["missile_x"] = jnp.where(active, x_next, mx)
        next_state["missile_y"] = jnp.where(active, y_next, my)
        next_state["missile_z"] = jnp.where(active, z_next, mz)
        next_state["missile_vx"] = jnp.where(active, vx_next, mvx)
        next_state["missile_vy"] = jnp.where(active, vy_next, mvy)
        next_state["missile_vz"] = jnp.where(active, vz_next, mvz)
        next_state["missile_alive"] = alive_next
        next_state["missile_age"] = jnp.where(active, age_next, bvr_state["missile_age"])
        next_state["missile_fuel"] = jnp.where(active, fuel_next, bvr_state["missile_fuel"])
        next_state["missile_seeker_lost_time"] = jnp.where(active, lost_time_next, lost_time)

        hit_by_agent = (
            jnp.zeros((self.n_agents,), dtype=jnp.int32).at[target].add(hit.astype(jnp.int32)) > 0
        )
        miss_by_owner = jnp.sum(
            miss.reshape(self.n_agents, self.missiles_per_agent), axis=1
        ).astype(jnp.float32)
        return next_state, hit_by_agent, miss_by_owner

    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict, dict]]:
        """Reset aircraft, finite radar file, and missile state."""
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        bvr_state = self._empty_bvr_state()
        state = (agent_state, map_state, bvr_state)
        obs = self._build_observations(state)
        return obs, state

    def _advance_combat(
        self, agent_states: dict, map_state: dict, bvr_state: dict, actions: jax.Array
    ) -> tuple[dict, dict, dict]:
        """Shared BVR/CTF transition: launch, move, resolve deaths, refresh sensors."""
        # Target and fire decisions use the cached tactical picture that produced
        # the current observation. Aircraft and missiles move only after launch.
        target_for_agent, target_valid, _ = self._select_action_targets(
            agent_states, bvr_state, actions
        )
        bvr_state, launch_count_by_agent = self._launch_missiles(
            agent_states, bvr_state, actions, target_for_agent, target_valid
        )

        # Step aircraft first, then resolve terrain/collision deaths before missiles.
        agent_states_before_motion = agent_states
        flight_actions = actions[:, self.action_spec.slots("flight_controls")]
        agent_states = self._step_agent_models(agent_states, flight_actions)
        alive, safety = self._resolve_aircraft_safety(agent_states, map_state)

        # Missiles fly against the post-aircraft, post-collision world state.
        agent_states = {**agent_states, "alive": alive, "health": agent_states["health"] * alive}
        bvr_state, hit_by_missile, miss_by_owner = self._step_missiles(
            bvr_state, agent_states, agent_states_before_motion
        )
        bvr_state = {
            **bvr_state,
            "missile_launch_cooldown_steps": jnp.maximum(
                bvr_state["missile_launch_cooldown_steps"] - 1, 0
            ),
        }
        alive = alive * (1 - hit_by_missile.astype(jnp.float32))
        health = jnp.where(hit_by_missile, 0.0, agent_states["health"]) * alive
        agent_states = {**agent_states, "alive": alive, "health": health}
        bvr_state = self._update_radar_track_file(agent_states, bvr_state)
        bvr_state = self._update_fused_contacts(agent_states, bvr_state)
        return (
            agent_states,
            bvr_state,
            {
                "launches": launch_count_by_agent,
                "misses": miss_by_owner,
                **safety,
            },
        )

    _reward_names = AeroJAXBase._reward_names + ("reward_missile_fire", "reward_missile_miss")

    def _combat_reward_terms(self, alive_pre, alive, events):
        terms = super()._combat_reward_terms(alive_pre, alive, events)
        if self.reward_missile_fire > 0:
            terms["reward_missile_fire"] = -self.reward_missile_fire * self._team_event_reward(
                events["launches"]
            )
        if self.reward_missile_miss > 0:
            terms["reward_missile_miss"] = -self.reward_missile_miss * self._team_event_reward(
                events["misses"]
            )
        return terms

    def step(self, states: tuple[dict, dict, dict], actions: jax.Array | int, key: jax.Array):
        """Advance aircraft, radar tracks, missile lifecycle, rewards, and observations."""
        actions = self.action_spec.sanitize(actions)
        agent_states, map_state, bvr_state = states
        alive_pre = agent_states["alive"]
        teams = self._per_agent_team
        agent_states, bvr_state, events = self._advance_combat(
            agent_states, map_state, bvr_state, actions
        )
        alive = agent_states["alive"]
        alive_team0 = jnp.sum(alive * (teams == 0))
        alive_team1 = jnp.sum(alive * (teams == 1))

        map_state = {
            "map_idx": map_state["map_idx"],
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }

        terms = self._combat_reward_terms(alive_pre, alive, events)

        spent_by_owner = self._spent_by_owner(bvr_state)
        alive_has_ammo = (alive == 1) & (spent_by_owner < self.missiles_per_agent)
        missiles_in_flight = jnp.any(bvr_state["missile_alive"])
        all_missiles_exhausted = (~jnp.any(alive_has_ammo)) & (~missiles_in_flight)
        time_limit_reached = map_state["episode_length"] >= self.max_episode_length

        terms = {name: map_state["aux_rewards_factor"] * value for name, value in terms.items()}
        terms["reward_game_won"] = self._elimination_reward(alive_team0, alive_team1)
        reward, agent_states = self._finish_rewards(agent_states, terms)

        next_states = (agent_states, map_state, bvr_state)
        obs = self._build_observations(next_states)
        dones = (1 - alive).astype(jnp.bool_)
        episode_done = (alive_team0 == 0) & (alive_team1 == 0)
        if self.episode_ends_one_team_dead:
            episode_done = episode_done | (alive_team0 == 0) | (alive_team1 == 0)
        episode_done = episode_done | time_limit_reached
        if self.end_on_missiles_exhausted:
            episode_done = episode_done | all_missiles_exhausted
        return obs, next_states, reward, dones, episode_done

    def _observation_tail(self, map_state: dict) -> list[jax.Array]:
        """Return obstacle-map features for BVR observations."""
        if self._maps_names == "empty":
            return []
        boxes = self._maps["boxes"][map_state["map_idx"]]
        return [(boxes / self._box_normalizer).flatten()]

    def _fused_contact_file(
        self, agent_states: dict, bvr_state: dict
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Fuse fresh tracks from every in-range teammate, retaining nearest unique hostile IDs."""
        track_ids = bvr_state["radar_track_ids"]
        track_quality = bvr_state["radar_track"]
        track_fresh = bvr_state["radar_fresh"]
        direct_valid = (
            (track_ids >= 0) & (track_quality >= self.min_launch_track_quality) & track_fresh
        )
        fused = select_nearest_from_ids(
            agent_states, track_ids, direct_valid, self.max_fused_contacts
        )

        n = self.n_agents
        block = self.interaction_tile_size
        n_blocks = (n + block - 1) // block
        observers = self._agent_indices[:, None]
        alive = agent_states["alive"] > 0
        datalink_range_sq = self.datalink_range * self.datalink_range

        def body(i, carry):
            friend_ids, valid_friend_ids = block_target_ids(n, i, block)
            friend_geometry = observer_target_geometry(agent_states, friend_ids, valid_friend_ids)
            friend_ok = (
                valid_friend_ids[None, :]
                & alive[:, None]
                & alive[friend_ids][None, :]
                & (self._per_agent_team[friend_ids][None, :] == self._per_agent_team[:, None])
                & (friend_ids[None, :] != observers)
                & (friend_geometry["dist_sq"] <= datalink_range_sq)
            )

            contributed_ids = track_ids[friend_ids]
            contributed_valid = (
                (contributed_ids >= 0)
                & (track_quality[friend_ids] >= self.min_launch_track_quality)
                & track_fresh[friend_ids]
            )
            candidate_ids = jnp.broadcast_to(
                contributed_ids[None, :, :],
                (n, block, self.max_radar_tracks),
            ).reshape(n, -1)
            candidate_valid = (friend_ok[:, :, None] & contributed_valid[None, :, :]).reshape(n, -1)
            candidate_geometry = observer_target_geometry(
                agent_states, candidate_ids, candidate_valid
            )
            return merge_nearest(
                *carry,
                candidate_ids,
                candidate_geometry["dist_sq"],
                candidate_valid,
                self.max_fused_contacts,
            )

        return jax.lax.fori_loop(0, n_blocks, body, fused)

    def _update_fused_contacts(self, agent_states: dict, bvr_state: dict) -> dict:
        """Cache the bounded tactical picture shared by observation and target actions."""
        ids, _, valid = self._fused_contact_file(agent_states, bvr_state)
        return {
            **bvr_state,
            "fused_contact_ids": ids.astype(jnp.int32),
            "fused_contact_valid": valid.astype(jnp.bool_),
        }

    def _inbound_missile_file(
        self, agent_states: dict, bvr_state: dict
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Keep each aircraft's nearest inbound missiles, breaking ties by slot ID.

        Each missile has one target. Segment reductions find the nearest range and
        then its lowest slot ID; removing that slot repeats the process for the
        small observation capacity. Work is O(capacity * missile_count), with no
        aircraft-by-missile matrix.
        """
        k = self.max_inbound_missiles_in_obs
        if k <= 0:
            shape = (self.n_agents, 0)
            return (
                jnp.empty(shape, dtype=jnp.int32),
                jnp.empty(shape, dtype=jnp.float32),
                jnp.empty(shape, dtype=bool),
            )

        targets = jnp.clip(bvr_state["missile_target"], 0, self.n_agents - 1)
        dx = bvr_state["missile_x"] - agent_states["x"][targets]
        dy = bvr_state["missile_y"] - agent_states["y"][targets]
        dz = bvr_state["missile_z"] - agent_states["z"][targets]
        range_sq = dx * dx + dy * dy + dz * dz
        candidate = (
            bvr_state["missile_alive"]
            & (agent_states["alive"][targets] > 0)
            & (self._missile_team != self._per_agent_team[targets])
        )
        missile_ids = self._missile_indices

        out_ids = []
        out_ranges = []
        out_valid = []
        remaining = candidate
        for _ in range(k):
            nearest_range = jax.ops.segment_min(
                jnp.where(remaining, range_sq, jnp.inf),
                targets,
                num_segments=self.n_agents,
                indices_are_sorted=False,
            )
            tied_for_nearest = remaining & (range_sq == nearest_range[targets])
            nearest_id = jax.ops.segment_min(
                jnp.where(tied_for_nearest, missile_ids, self.n_missiles),
                targets,
                num_segments=self.n_agents,
                indices_are_sorted=False,
            )
            valid = nearest_id < self.n_missiles
            out_ids.append(jnp.where(valid, nearest_id, -1).astype(jnp.int32))
            out_ranges.append(jnp.where(valid, nearest_range, jnp.inf))
            out_valid.append(valid)
            remaining = remaining & (missile_ids != nearest_id[targets])

        return (
            jnp.stack(out_ids, axis=1),
            jnp.stack(out_ranges, axis=1),
            jnp.stack(out_valid, axis=1),
        )

    def _build_observations(
        self,
        states: tuple[dict, dict, dict],
    ) -> jax.Array:
        """Build bounded local BVR observations from finite radar/datalink files."""
        agent_states, map_state, bvr_state = states
        k = max(self.local_aircraft_capacity, 1)
        track_ids = bvr_state["radar_track_ids"]
        track_quality = bvr_state["radar_track"]
        direct_valid = (
            (track_ids >= 0)
            & (track_quality >= self.min_launch_track_quality)
            & bvr_state["radar_fresh"]
        )

        friend_ids, _, friend_valid = tiled_nearest_agents(
            agent_states,
            self._per_agent_team,
            capacity=k,
            block_size=self.interaction_tile_size,
            relation="friendly",
            max_range=self.datalink_range,
        )
        # Observation hostiles come directly from the cached fused tactical
        # picture that also defines the explicit target categories.
        hostile_ids = bvr_state["fused_contact_ids"][:, :k]
        hostile_valid = bvr_state["fused_contact_valid"][:, :k]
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

        _, target_valid, _ = self._target_candidates(agent_states, bvr_state)
        has_target = jnp.any(target_valid, axis=1)
        spent_by_owner = self._spent_by_owner(bvr_state)
        ammo_frac = (self.missiles_per_agent - spent_by_owner) / jnp.maximum(
            self.missiles_per_agent, 1
        )
        track_count_denominator = max(min(self.max_radar_tracks, self.n_agents - 1), 1)
        enemy_track_count = jnp.sum(direct_valid, axis=1) / track_count_denominator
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
            missile_dx * rel_vx * 0.001 + missile_dy * rel_vy * 0.001 + missile_dz * rel_vz * 0.001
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
                mask * closing_speed / jnp.maximum(self.missile_max_speed * 0.001, 1e-6),
            ],
            axis=2,
        ).reshape(self.n_agents, -1)
        nearest_inbound = (
            jnp.where(
                jnp.any(inbound_valid, axis=1),
                missile_range[:, 0] / jnp.maximum(self.radar_range, 1e-6),
                1.0,
            )
            if self.max_inbound_missiles_in_obs > 0
            else jnp.ones((self.n_agents,), dtype=jnp.float32)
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

    def get_observation(
        self, states: tuple[dict, dict, dict], has_detected, took_damage, rng, agent_id
    ):
        """Return one agent observation from the finite joint BVR builder."""
        del has_detected, took_damage, rng
        return AeroJAXBVR._build_observations(self, states)[agent_id]

    def get_render_data(self, states: tuple[dict, dict, dict]):
        """Return aircraft render metadata plus active missile positions."""
        agent_states, _, bvr_state = states
        meta = super().get_render_data((agent_states, states[1]))
        meta["missile_x"] = bvr_state["missile_x"].astype(jnp.float32)
        meta["missile_y"] = bvr_state["missile_y"].astype(jnp.float32)
        meta["missile_z"] = bvr_state["missile_z"].astype(jnp.float32)
        meta["missile_alive"] = bvr_state["missile_alive"].astype(jnp.uint8)
        meta["missile_team"] = self._missile_team.astype(jnp.uint8)
        return meta
