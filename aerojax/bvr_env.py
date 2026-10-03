"""Beyond-visual-range AeroJAX environment with radar tracks and missiles."""

import math
from functools import partial

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionBlock, ActionSpec
from aerojax.base_env import AeroJAXBase, _aircraft_forward_vector
from aerojax.locality import (
    block_target_ids,
    compose_local_slots,
    observer_target_geometry,
    stable_smallest_k_indices,
    tiled_collision_mask,
    tiled_nearest_agents,
)


class AeroJAXBVR(AeroJAXBase):
    """Beyond-visual-range AeroJAX environment with radar tracks and missiles.

    The BVR environment intentionally exposes a different RL interface from WVR:
    actions are ``[aileron, elevator, throttle, fire]`` and kills come from fixed-slot
    missile flyout rather than direct cone damage. Target selection is automatic: a
    firing aircraft uses deterministic team-local track allocation across valid hostile
    radar tracks.
    """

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
        """Initialize the BVR environment and fixed missile/radar schema.

        BVR uses a deliberately compact 4D action space. The fire scalar is a
        request, not a target command; target selection is computed from the
        current fixed-capacity radar-track file to keep policy outputs simple and stable while
        distributing team fire. All
        missile arrays are fixed-size so reset/step remain vmap- and jit-friendly.
        """
        kwargs.setdefault("limit_x", 100.0)
        kwargs.setdefault("limit_y", 100.0)
        # Aircraft share the same altitude ceiling as WVR; missiles are allowed to
        # loft above it via ``missile_ceiling_z`` for realistic BVR flyout.
        kwargs.setdefault("limit_z", 15.0)
        kwargs.setdefault("cone_depth", 5.0)
        kwargs.setdefault("damage_cone_depth", 0.0)
        kwargs.setdefault("reward_damage", 0.0)
        super().__init__(*args, **kwargs)

        if self.n_agents > 1 and self.local_aircraft_capacity < 1:
            raise ValueError("BVR requires at least one contact row to expose the firing target.")
        if max_radar_tracks < 1 or max_fused_contacts < 1:
            raise ValueError("Radar and fused-contact capacities must be positive.")
        if missiles_per_agent < 1 or max_inbound_missiles_in_obs < 0:
            raise ValueError("Require missiles_per_agent >= 1 and inbound capacity >= 0.")
        if not 0 < min_launch_track_quality <= 1:
            raise ValueError("min_launch_track_quality must be in (0, 1].")
        if radar_track_gain < 0 or radar_track_decay <= 0:
            raise ValueError("Require nonnegative radar gain and positive track decay.")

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
        self.radar_track_retention_bonus = float(radar_track_retention_bonus)

        self.missiles_per_agent = int(missiles_per_agent)
        self.n_missiles = self.n_agents * self.missiles_per_agent
        # End as a draw once every surviving aircraft has exhausted its missiles and
        # no missile remains in flight.
        self.end_on_missiles_exhausted = bool(end_on_missiles_exhausted)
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
        self.missile_kill_radius = missile_kill_radius
        self.missile_launch_max_range_sq = jnp.square(missile_launch_max_range)
        # Missiles may fly above the aircraft ceiling (self.limits[2]) up to this
        # altitude, so a lofted BVR shot is not clipped at the platform ceiling.
        self.missile_ceiling_z = jnp.maximum(float(missile_ceiling_z), float(self.limits[2]))
        self.reward_missile_fire = reward_missile_fire
        self.reward_missile_miss = reward_missile_miss
        self.max_inbound_missiles_in_obs = min(int(max_inbound_missiles_in_obs), self.n_missiles)

        # Precompute fixed missile ownership metadata once; launch/step only uses masks.
        self._missile_indices = jnp.arange(self.n_missiles, dtype=jnp.int32)
        self._missile_owner = jnp.repeat(
            jnp.arange(self.n_agents, dtype=jnp.int32), self.missiles_per_agent
        )
        self._missile_team = self._per_agent_team[self._missile_owner]
        self._missile_slot_in_owner = jnp.tile(
            jnp.arange(self.missiles_per_agent, dtype=jnp.int32), self.n_agents
        )
        # Deterministic rank inside each team. Fire control uses this rather than the
        # global agent index so team-local reference policies can mirror the exact
        # allocation without privileged information or extra target-action dimensions.
        team0_rank = jnp.cumsum((self._per_agent_team == 0).astype(jnp.int32)) - 1
        team1_rank = jnp.cumsum((self._per_agent_team == 1).astype(jnp.int32)) - 1
        self._within_team_rank = jnp.where(self._per_agent_team == 0, team0_rank, team1_rank)

        # Observation layout: aircraft rows, ego aircraft state, BVR ego cues,
        # nearest inbound missile rows, contact metadata, then optional map tails.
        self.obs_var_bvr_ego_count = 6
        self.obs_var_inbound_missile_count = 7 * self.max_inbound_missiles_in_obs
        # Quality, normalized measurement age, own-file membership, firing-target marker
        # for each non-ego aircraft row; friendly and empty rows are zero.
        self.obs_var_bvr_contact_count = 4 * (self.max_agent_in_vec_obs - 1)
        observation_dim = (
            self.obs_var_shared_count
            + self.obs_var_ego_count
            + self.obs_var_bvr_ego_count
            + self.obs_var_inbound_missile_count
            + self.obs_var_bvr_contact_count
            + self.obs_var_obstacle_count
        )
        self._configure_environment_api(
            action_spec=ActionSpec.of(
                ActionBlock.continuous("flight_controls", 3),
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
            # Estimated world x/y/z (km), velocity (m/s), heading, speed and health.
            "radar_track_state": jnp.zeros(
                (self.n_agents, self.max_radar_tracks, 9), dtype=jnp.float32
            ),
            "radar_track_age": jnp.zeros((self.n_agents, self.max_radar_tracks), dtype=jnp.float32),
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
            "missile_launch_cooldown_steps": jnp.zeros((self.n_agents,), dtype=jnp.int32),
        }

    @staticmethod
    def _measure_track_states(agent_states: dict, target_ids: jax.Array) -> jax.Array:
        """Capture bounded sensor measurements; call only for acquired contacts."""
        safe = jnp.clip(target_ids, 0, agent_states["x"].shape[0] - 1)
        return jnp.stack(
            [
                agent_states[name][safe]
                for name in ("x", "y", "z", "vx", "vy", "vz", "heading", "v", "health")
            ],
            axis=-1,
        )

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
        """Update each observer's bounded persistent radar file while scanning every target."""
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
            & (self._per_agent_team[safe_existing] != self._per_agent_team[:, None])
        )
        existing_quality = jnp.where(existing_valid, existing_quality, 0.0)
        existing_ids = jnp.where(existing_valid, prev_ids, -1)
        measured = self._measure_track_states(agent_states, prev_ids)
        predicted = (
            bvr_state["radar_track_state"]
            .at[..., :3]
            .add(bvr_state["radar_track_state"][..., 3:6] * (self.time_delta * 0.001))
        )
        existing_states = jnp.where((existing_score > 0)[..., None], measured, predicted)
        existing_age = jnp.where(
            existing_score > 0, 0.0, bvr_state["radar_track_age"] + self.time_delta
        )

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
        retained = jnp.concatenate([existing_valid, jnp.zeros_like(new_valid)], axis=1).astype(
            jnp.float32
        )
        selection_score = all_quality + self.radar_track_retention_bonus * retained
        rank = jnp.where(all_valid, -selection_score, jnp.inf)
        order = stable_smallest_k_indices(rank, k)
        ids = jnp.take_along_axis(all_ids, order, axis=1)
        quality = jnp.take_along_axis(all_quality, order, axis=1)
        valid = jnp.take_along_axis(all_valid, order, axis=1)
        all_states = jnp.concatenate(
            [existing_states, self._measure_track_states(agent_states, new_ids)], axis=1
        )
        all_age = jnp.concatenate([existing_age, jnp.zeros_like(new_quality)], axis=1)
        states = jnp.take_along_axis(all_states, order[..., None], axis=1)
        ages = jnp.take_along_axis(all_age, order, axis=1)
        next_state = dict(bvr_state)
        next_state["radar_track_ids"] = jnp.where(valid, ids, -1).astype(jnp.int32)
        next_state["radar_track"] = jnp.where(valid, quality, 0.0).astype(jnp.float32)
        next_state["radar_track_state"] = jnp.where(valid[..., None], states, 0.0)
        next_state["radar_track_age"] = jnp.where(valid, ages, 0.0)
        return next_state

    def _target_validity(
        self,
        agent_states: dict,
        bvr_state: dict,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return launch-valid finite track slots, squared range, and safe target IDs."""
        ids = bvr_state["radar_track_ids"]
        quality = bvr_state["radar_track"]
        valid_ids = ids >= 0
        safe = jnp.clip(ids, 0, self.n_agents - 1)
        geometry = observer_target_geometry(
            agent_states, safe, valid_ids, target_positions=bvr_state["radar_track_state"][..., :3]
        )
        alive = agent_states["alive"] > 0
        valid = (
            valid_ids
            & (quality >= self.min_launch_track_quality)
            & alive[:, None]
            & (self._per_agent_team[safe] != self._per_agent_team[:, None])
            & (geometry["dist_sq"] <= self.missile_launch_max_range_sq)
        )
        return valid, geometry["dist_sq"], safe

    def _has_auto_target(self, agent_states: dict, bvr_state: dict) -> jax.Array:
        valid, _, _ = self._target_validity(agent_states, bvr_state)
        return jnp.any(valid, axis=1)

    def _select_auto_targets(
        self, agent_states: dict, bvr_state: dict
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Allocate shooters across the four nearest launch-valid finite tracks."""
        valid, dist_sq, safe_ids = self._target_validity(agent_states, bvr_state)
        masked = jnp.where(valid, dist_sq, jnp.inf)
        candidate_width = min(4, self.max_radar_tracks)
        order = stable_smallest_k_indices(masked, candidate_width)
        valid_count = jnp.sum(valid, axis=1).astype(jnp.int32)
        task_width = jnp.minimum(jnp.maximum(valid_count, 1), candidate_width)
        shooter_rank = jnp.mod(self._within_team_rank, task_width)
        slot = order[self._agent_indices, shooter_rank]
        target = safe_ids[self._agent_indices, slot]
        return target.astype(jnp.int32), valid_count > 0, dist_sq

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
        """Whether each agent's fire request would actually put a missile in the air.

        A request only becomes a launch when the shooter is alive, still has an unspent
        missile, holds a hostile radar track inside the launch-range limit, and its
        physical launch cooldown has elapsed. Sharing this predicate between
        :meth:`_launch_missiles` and :meth:`action_availability` keeps the action mask
        exactly equal to the gate it advertises.
        """
        return (
            (agent_states["alive"] == 1)
            & has_target
            & (spent_by_owner < self.missiles_per_agent)
            & (cooldown_steps <= 0)
        )

    def action_availability(self, states) -> jax.Array:
        """Mark fire unavailable exactly when a request could not launch."""
        agent_states, _, bvr_state = states[0], states[1], states[2]
        has_target = self._has_auto_target(agent_states, bvr_state)
        can_launch = self._can_launch(
            agent_states,
            self._spent_by_owner(bvr_state),
            has_target,
            bvr_state["missile_launch_cooldown_steps"],
        )
        available = jnp.ones((self.n_agents, self.action_dim), dtype=jnp.bool_)
        return available.at[:, self.action_spec.slot("fire")].set(can_launch)

    def _launch_missiles(
        self,
        agent_states: dict,
        bvr_state: dict,
        actions: jax.Array,
        target_for_agent: jax.Array,
        has_target: jax.Array,
    ) -> tuple[dict, jax.Array]:
        """Fill one available missile slot per valid shooter-fire request.

        The selected slot is the next unspent slot owned by each shooter. This
        deterministic slot policy avoids dynamic queues and keeps ammo accounting
        transparent for tests and batched training.
        """
        fire = actions[:, self.action_spec.slot("fire")] > self.missile_fire_threshold
        spent_by_owner = self._spent_by_owner(bvr_state)
        valid_fire = fire & self._can_launch(
            agent_states,
            spent_by_owner,
            has_target,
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
        """Advance every missile slot with loft-relevant point-mass dynamics.

        Active missiles receive thrust while fuel remains, density-scaled drag,
        gravity, and capped proportional-navigation guidance toward their assigned target. Higher
        launch altitude reduces drag and upward/high-energy launches retain more
        range, which gives policies an incentive to learn lofting behavior.
        """
        mx = bvr_state["missile_x"]
        my = bvr_state["missile_y"]
        mz = bvr_state["missile_z"]
        mvx = bvr_state["missile_vx"]
        mvy = bvr_state["missile_vy"]
        mvz = bvr_state["missile_vz"]
        active = bvr_state["missile_alive"]
        target = bvr_state["missile_target"]

        # Guidance uses the target state from this step.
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

        # Proportional-navigation guidance. Positions are stored in km while velocities
        # are m/s, so convert the relative position to metres for LOS-rate math. PN
        # leads maneuvering targets instead of tail-chasing them with pure pursuit. A
        # small boresight-acquisition term keeps guidance well behaved immediately after
        # launch when closing speed is near zero or the target is far off the velocity
        # vector. Both components are gated by the same navigation-gain parameter.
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
        acquisition_accel = (
            0.05
            * self.missile_guidance_gain
            * speed[..., None]
            * (jnp.stack([dir_x, dir_y, dir_z], axis=-1) - missile_hat)
        )
        guide = pn_accel + acquisition_accel
        guide_norm = jnp.linalg.norm(guide, axis=-1) + 1e-8
        guide_scale = jnp.minimum(1.0, self.missile_max_lateral_accel / guide_norm)
        guide = guide * guide_scale[..., None]
        guide_x, guide_y, guide_z = guide[:, 0], guide[:, 1], guide[:, 2]

        # Motor burn adds thrust along current velocity; after burnout the missile coasts.
        burning = (bvr_state["missile_fuel"] > 0).astype(jnp.float32)
        thrust_x = burning * self.missile_motor_accel * vel_x
        thrust_y = burning * self.missile_motor_accel * vel_y
        thrust_z = burning * self.missile_motor_accel * vel_z

        # Exponential density makes high-altitude launches retain more energy, which
        # creates the learning signal for lofting without hard-coding a loft reward.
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

        target_alive = agent_states["alive"][target] == 1
        # Swept relative-motion proximity test.  r0/r1 are target-minus-missile
        # relative positions at the start/end of the timestep.  The closest point on
        # that relative segment catches a crossing inside the fuse radius even when
        # neither endpoint happens to lie inside it.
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
        # A "miss" is a wasted shot the owner is responsible for: the missile fell out
        # of bounds or timed out without a hit. A missile that deactivates only because
        # its target died to another cause is not charged as a miss.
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

    def step(self, states: tuple[dict, dict, dict], actions: jax.Array | int, key: jax.Array):
        """Advance aircraft, radar tracks, missile lifecycle, rewards, and observations."""
        actions = self.action_spec.sanitize(actions)
        flight_actions = actions[:, self.action_spec.slots("flight_controls")]
        agent_states, map_state, bvr_state = states
        alive_pre = agent_states["alive"]

        # Fire decisions use pre-movement radar tracks so actions correspond to the
        # observation that produced them. Aircraft and missiles move after launch.
        target_for_agent, has_target, _ = self._select_auto_targets(agent_states, bvr_state)
        bvr_state, launch_count_by_agent = self._launch_missiles(
            agent_states, bvr_state, actions, target_for_agent, has_target
        )

        # Step aircraft first, then resolve terrain/collision deaths before missiles.
        agent_states_before_motion = agent_states
        agent_states = self._step_agent_models(agent_states, flight_actions)
        num_agents = agent_states["x"].shape[0]
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        teams = self._per_agent_team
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
        collided = tiled_collision_mask(
            agent_states,
            alive,
            collision_range_sq=self.collision_range,
            collision_altitude=self.collision_altitude,
            block_size=self.interaction_tile_size,
        )
        alive = alive * (1 - collided)
        if self._maps_names != "empty":
            boxes = self._maps["boxes"][map_state["map_idx"]]
            hit_box = (
                (x[:, None] > boxes[None, :, 0])
                & (x[:, None] < boxes[None, :, 2])
                & (y[:, None] > boxes[None, :, 1])
                & (y[:, None] < boxes[None, :, 3])
            )
            hit_box = (jnp.sum(hit_box.astype(jnp.float32), axis=1) > 0).astype(jnp.float32)
        else:
            hit_box = jnp.zeros_like(alive)
        alive = alive * (1.0 - hit_box)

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
        alive_team0 = jnp.sum(alive * (teams == 0))
        alive_team1 = jnp.sum(alive * (teams == 1))

        # Update after combat so inactive observers lose their radar files. Hidden
        # target deaths do not erase other aircraft's last-measured reports.
        bvr_state = self._update_radar_track_file({**agent_states, "alive": alive}, bvr_state)
        map_state = {
            "map_idx": map_state["map_idx"],
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }

        # Common-payoff, event-driven reward. Defaults are intentionally sparse:
        # attrition events and the terminal outcome are the only non-zero signals.
        # Optional missile/safety costs are also team-shared so enabling them does not
        # change the task into a mixed-reward stochastic game.
        auxiliary_reward = jnp.zeros(num_agents, dtype=jnp.float32)
        team0_losses = alive_team0_pre - alive_team0
        team1_losses = alive_team1_pre - alive_team1

        if self.reward_defeat_one_opponent > 0:
            team0_attrition, team1_attrition = self._normalized_attrition_values(
                team0_losses, team1_losses
            )
            auxiliary_reward = (
                auxiliary_reward
                + self.reward_defeat_one_opponent
                * self._share_team_scalars(team0_attrition, team1_attrition)
            )

        if self.reward_idle > 0:
            idle_scalar = -self.reward_idle * 0.01 * self.time_delta
            auxiliary_reward = auxiliary_reward + self._share_team_scalars(idle_scalar, idle_scalar)

        if self.reward_collision_agent > 0:
            team0_collisions = self._team_sum(
                collided.astype(jnp.float32), 0
            ) * self._team_event_scale(0)
            team1_collisions = self._team_sum(
                collided.astype(jnp.float32), 1
            ) * self._team_event_scale(1)
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_collision_agent
                * self._share_team_scalars(team0_collisions, team1_collisions)
            )

        if self.reward_collision_obstacle > 0:
            obstacle_events = (out_of_bounds + hit_box) * alive_pre
            team0_obstacles = self._team_sum(obstacle_events, 0) * self._team_event_scale(0)
            team1_obstacles = self._team_sum(obstacle_events, 1) * self._team_event_scale(1)
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_collision_obstacle
                * self._share_team_scalars(team0_obstacles, team1_obstacles)
            )

        if self.reward_agent_disabled > 0:
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_agent_disabled
                * self._share_team_scalars(
                    team0_losses * self._team_event_scale(0),
                    team1_losses * self._team_event_scale(1),
                )
            )

        if self.reward_missile_fire > 0:
            team0_launches = self._team_sum(launch_count_by_agent, 0) * self._team_event_scale(0)
            team1_launches = self._team_sum(launch_count_by_agent, 1) * self._team_event_scale(1)
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_missile_fire
                * self._share_team_scalars(team0_launches, team1_launches)
            )

        if self.reward_missile_miss > 0:
            team0_misses = self._team_sum(miss_by_owner, 0) * self._team_event_scale(0)
            team1_misses = self._team_sum(miss_by_owner, 1) * self._team_event_scale(1)
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_missile_miss * self._share_team_scalars(team0_misses, team1_misses)
            )

        # BVR uses the same victory semantics as WVR: the terminal game-win reward is
        # reserved for eliminating the opposing team while retaining at least one
        # survivor. Running out of missiles or reaching the time limit may still end
        # the episode for efficiency, but if both teams still have survivors the
        # outcome is a draw; partial success is represented by the attrition reward.
        spent_by_owner = self._spent_by_owner(bvr_state)
        alive_has_ammo = (alive == 1) & (spent_by_owner < self.missiles_per_agent)
        missiles_in_flight = jnp.any(bvr_state["missile_alive"])
        all_missiles_exhausted = (~jnp.any(alive_has_ammo)) & (~missiles_in_flight)
        time_limit_reached = map_state["episode_length"] >= self.max_episode_length

        team0_won = (alive_team1 == 0) & (alive_team0 > 0)
        team1_won = (alive_team0 == 0) & (alive_team1 > 0)
        team0_terminal = self.reward_game_won * (
            team0_won.astype(jnp.float32) - team1_won.astype(jnp.float32)
        )
        terminal_reward = self._share_team_scalars(team0_terminal, -team0_terminal)
        reward = map_state["aux_rewards_factor"] * auxiliary_reward + terminal_reward

        agent_states = {
            **agent_states,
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
            "tracked_ids": bvr_state["radar_track_ids"],
            "tracked": bvr_state["radar_track"],
            "contact_ids": agent_states["contact_ids"],
            "contact_valid": agent_states["contact_valid"],
            "ail_cmd": agent_states["ail_cmd"],
            "ele_cmd": agent_states["ele_cmd"],
            "thr_cmd": agent_states["thr_cmd"],
            "n": agent_states["n"],
        }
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

    def _merge_contact_records(self, agent_states: dict, old: tuple, new: tuple) -> tuple:
        """Retain the freshest reports, then nearest contacts, with unique target IDs.

        Duplicate resolution and capacity selection use the same total priority:
        age, estimated distance, descending quality, target ID. This makes bounded
        merging associative and independent of teammate tile size.
        """
        ids, ages, quality, valid = (
            jnp.concatenate([old[i], new[i]], axis=1) for i in (0, 2, 3, 4)
        )
        valid = valid & (ids >= 0)
        positions = jnp.stack([agent_states[name] for name in ("x", "y", "z")], axis=1)
        dist_sq = jnp.concatenate(
            [
                jnp.sum((records[1][..., :3] - positions[:, None, :]) ** 2, axis=-1)
                for records in (old, new)
            ],
            axis=1,
        )

        # K small reductions avoid sorting an entire N x (B*K) report block by
        # four keys. After selecting a report, remove every duplicate of its ID.
        # Each reduction preserves the exact lexicographic priority above.
        def select(i, carry):
            available, order, out_valid = carry
            candidates = available & (
                ages == jnp.min(jnp.where(available, ages, jnp.inf), axis=1)[:, None]
            )
            candidates = candidates & (
                dist_sq == jnp.min(jnp.where(candidates, dist_sq, jnp.inf), axis=1)[:, None]
            )
            candidates = candidates & (
                quality == jnp.max(jnp.where(candidates, quality, -jnp.inf), axis=1)[:, None]
            )
            candidates = candidates & (
                ids
                == jnp.min(jnp.where(candidates, ids, jnp.iinfo(jnp.int32).max), axis=1)[:, None]
            )
            slot = jnp.argmax(candidates, axis=1)
            chosen_id = jnp.take_along_axis(ids, slot[:, None], axis=1)
            return (
                available & (ids != chosen_id),
                order.at[:, i].set(slot),
                out_valid.at[:, i].set(jnp.any(candidates, axis=1)),
            )

        shape = (self.n_agents, self.max_fused_contacts)
        _, order, out_valid = jax.lax.fori_loop(
            0,
            self.max_fused_contacts,
            select,
            (valid, jnp.zeros(shape, dtype=jnp.int32), jnp.zeros(shape, dtype=bool)),
        )
        # Gather the small selected state files separately. Concatenating nine
        # fields for every broadcast teammate report would force a large temporary.
        old_width = old[0].shape[1]
        old_order = jnp.minimum(order, old_width - 1)
        new_order = jnp.clip(order - old_width, 0, new[0].shape[1] - 1)
        states = jnp.where(
            (order < old_width)[..., None],
            jnp.take_along_axis(old[1], old_order[..., None], axis=1),
            jnp.take_along_axis(new[1], new_order[..., None], axis=1),
        )
        return (
            jnp.where(out_valid, jnp.take_along_axis(ids, order, axis=1), -1),
            jnp.where(out_valid[..., None], states, 0.0),
            jnp.where(out_valid, jnp.take_along_axis(ages, order, axis=1), 0.0),
            jnp.where(out_valid, jnp.take_along_axis(quality, order, axis=1), 0.0),
            out_valid,
        )

    def _fused_contact_records(self, agent_states: dict, bvr_state: dict) -> tuple:
        """Receive stored radar reports from all live teammates within datalink range.

        Datalink transfers measured/predicted records, never current hidden target
        geometry. Teammates are scanned in fixed-width blocks. Retained storage is
        O(NK), with O(NBK) temporary candidates for fixed capacities K and B.
        """
        track_ids = bvr_state["radar_track_ids"]
        track_quality = bvr_state["radar_track"]
        alive = agent_states["alive"] > 0
        direct_valid = (
            (track_ids >= 0) & (track_quality >= self.min_launch_track_quality) & alive[:, None]
        )
        k = self.max_fused_contacts
        empty = (
            jnp.full((self.n_agents, k), -1, dtype=jnp.int32),
            jnp.zeros((self.n_agents, k, 9), dtype=jnp.float32),
            jnp.zeros((self.n_agents, k), dtype=jnp.float32),
            jnp.zeros((self.n_agents, k), dtype=jnp.float32),
            jnp.zeros((self.n_agents, k), dtype=bool),
        )
        fused = self._merge_contact_records(
            agent_states,
            empty,
            (
                track_ids,
                bvr_state["radar_track_state"],
                bvr_state["radar_track_age"],
                track_quality,
                direct_valid,
            ),
        )
        n = self.n_agents
        block = min(self.interaction_tile_size, n)
        n_blocks = (n + block - 1) // block
        observers = self._agent_indices[:, None]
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
            candidate_valid = (
                friend_ok[:, :, None] & direct_valid[friend_ids][None, :, :]
            ).reshape(n, -1)
            candidate_ids = jnp.broadcast_to(
                track_ids[friend_ids][None, :, :], (n, block, self.max_radar_tracks)
            ).reshape(n, -1)
            candidate_states = jnp.broadcast_to(
                bvr_state["radar_track_state"][friend_ids][None, ...],
                (n, block, self.max_radar_tracks, 9),
            ).reshape(n, -1, 9)
            candidate_age = jnp.broadcast_to(
                bvr_state["radar_track_age"][friend_ids][None, ...],
                (n, block, self.max_radar_tracks),
            ).reshape(n, -1)
            candidate_quality = jnp.broadcast_to(
                track_quality[friend_ids][None, ...], (n, block, self.max_radar_tracks)
            ).reshape(n, -1)
            return self._merge_contact_records(
                agent_states,
                carry,
                (
                    candidate_ids,
                    candidate_states,
                    candidate_age,
                    candidate_quality,
                    candidate_valid,
                ),
            )

        return jax.lax.fori_loop(0, n_blocks, body, fused)

    def _fused_contact_file(
        self, agent_states: dict, bvr_state: dict
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return bounded contact IDs and ranges computed from stored reports."""
        ids, states, _, _, valid = self._fused_contact_records(agent_states, bvr_state)
        geometry = observer_target_geometry(
            agent_states, ids, valid, target_positions=states[..., :3]
        )
        return ids, geometry["dist_sq"], valid

    def _inbound_missile_file(
        self, agent_states: dict, bvr_state: dict
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Find each aircraft's nearest inbound missiles with segmented reductions.

        Each missile already has exactly one assigned target, so scanning missile slots
        sequentially is unnecessary. For each retained observation slot, reduce all
        candidate missiles by target to find the nearest range, then the lowest missile
        ID as the deterministic equal-range tie break. ``k`` is a small static
        observation capacity (four by default), so this loop is unrolled by JAX while
        work over the population-sized missile array remains parallel.

        Scaling caveat: the two segmented reductions per slot are serially dependent
        through ``remaining``, so cost grows as ``O(k * n_missiles)`` and the unrolled
        chain cannot overlap. Measured on 128v128 BVR this is 0.011 s at ``k = 4``,
        0.037 s at ``k = 16`` and 0.075 s at ``k = 32``. If
        ``max_inbound_missiles_in_obs`` ever needs to grow past roughly eight, replace
        the loop with a single ``jnp.lexsort((range_sq, targets))`` plus a
        ``searchsorted`` for each target's segment start, then slice ``k`` entries per
        segment: one sort of a length ``n_missiles`` vector is essentially independent
        of ``k`` (0.018 s at ``k = 4``, 0.022 s at ``k = 32``) and yields identical
        results because sorting by range with a stable ID order reproduces the same tie
        break. The sort loses at small ``k`` only because it pays for the full ordering
        up front, so keep the reductions while ``k`` stays small.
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

    @partial(jax.jit, static_argnums=0)
    def _build_observations(
        self,
        states: tuple[dict, dict, dict],
    ) -> jax.Array:
        """Build bounded local BVR observations from finite radar/datalink files."""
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
        fused_ids, fused_states, fused_age, fused_quality, fused_valid = (
            self._fused_contact_records(agent_states, bvr_state)
        )
        target, has_target, _ = self._select_auto_targets(agent_states, bvr_state)
        own_target_slot = jnp.argmax(track_ids == target[:, None], axis=1)
        target_state = bvr_state["radar_track_state"][self._agent_indices, own_target_slot]
        target_age = bvr_state["radar_track_age"][self._agent_indices, own_target_slot]
        target_quality = track_quality[self._agent_indices, own_target_slot]
        # Reserve the first hostile contact for the actual firing target, even when
        # other teammates' nearer reports fill the fused capacity. Its geometry is
        # the same own-file estimate used by fire control.
        fused_valid = fused_valid & (~has_target[:, None] | (fused_ids != target[:, None]))
        fused_ids = jnp.concatenate([target[:, None], fused_ids], axis=1)
        fused_states = jnp.concatenate([target_state[:, None, :], fused_states], axis=1)
        fused_age = jnp.concatenate([target_age[:, None], fused_age], axis=1)
        fused_quality = jnp.concatenate([target_quality[:, None], fused_quality], axis=1)
        fused_valid = jnp.concatenate([has_target[:, None], fused_valid], axis=1)
        order = jnp.argsort(~fused_valid, axis=1, stable=True)[:, : self.max_fused_contacts]
        fused_ids = jnp.take_along_axis(fused_ids, order, axis=1)
        fused_states = jnp.take_along_axis(fused_states, order[..., None], axis=1)
        fused_age = jnp.take_along_axis(fused_age, order, axis=1)
        fused_quality = jnp.take_along_axis(fused_quality, order, axis=1)
        fused_valid = jnp.take_along_axis(fused_valid, order, axis=1)
        # Observation hostiles use the same bounded fused tactical picture; if the
        # local-aircraft capacity is smaller, it is truncated here.
        hostile_ids = fused_ids[:, :k]
        hostile_valid = fused_valid[:, :k]
        selected_ids, selected_valid = compose_local_slots(
            self._agent_indices,
            hostile_ids,
            hostile_valid,
            friend_ids,
            friend_valid,
            other_capacity=self.local_aircraft_capacity,
            total_slots=self.max_agent_in_vec_obs,
        )
        report_match = (selected_ids[:, :, None] == fused_ids[:, None, :]) & fused_valid[:, None, :]
        report_slot = jnp.argmax(report_match, axis=2)
        is_hostile = jnp.any(report_match, axis=2) & selected_valid
        reports = jnp.take_along_axis(fused_states, report_slot[..., None], axis=1)
        safe = jnp.clip(selected_ids, 0, self.n_agents - 1)
        contact_states = {
            name: jnp.where(is_hostile, reports[..., index], agent_states[name][safe])
            for name, index in (
                ("x", 0),
                ("y", 1),
                ("z", 2),
                ("heading", 6),
                ("v", 7),
                ("health", 8),
            )
        }
        aircraft_rows, ego_attitude = self._build_selected_aircraft_observation_rows(
            agent_states, selected_ids, selected_valid, contact_states=contact_states
        )
        quality = jnp.take_along_axis(fused_quality, report_slot, axis=1)
        age = jnp.take_along_axis(fused_age, report_slot, axis=1)
        in_own_file = jnp.any(
            (selected_ids[:, :, None] == track_ids[:, None, :]) & direct_valid[:, None, :], axis=2
        )
        is_target = has_target[:, None] & (selected_ids == target[:, None]) & is_hostile
        contact_metadata = jnp.stack(
            [
                jnp.where(is_hostile, quality, 0.0),
                jnp.where(is_hostile, age * self.radar_track_decay, 0.0),
                (in_own_file & is_hostile).astype(jnp.float32),
                is_target.astype(jnp.float32),
            ],
            axis=-1,
        )[:, 1:, :].reshape(self.n_agents, -1)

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
        if self.max_inbound_missiles_in_obs:
            nearest_inbound = jnp.where(
                jnp.any(inbound_valid, axis=1),
                missile_range[:, 0] / jnp.maximum(self.radar_range, 1e-6),
                1.0,
            )
        else:
            nearest_inbound = jnp.ones((self.n_agents,), dtype=jnp.float32)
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
            [aircraft_rows, ego_attitude, bvr_ego_obs, inbound_rows, contact_metadata], axis=1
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
