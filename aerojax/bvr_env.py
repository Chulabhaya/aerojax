"""Beyond-visual-range AeroJAX environment with radar tracks and missiles."""

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionBlock, ActionSpec
from aerojax.base_env import (
    AeroJAXBase,
    _aircraft_forward_vector,
    _pairwise_agent_geometry,
    _wrap_pi,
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
        end_on_missiles_exhausted: bool = True,
        **kwargs,
    ):
        """Initialize the BVR environment and fixed missile/radar schema.

        BVR uses a deliberately compact 4D action space. The fire scalar is a
        request, not a target command; target selection is computed from the
        current radar-track matrix to keep policy outputs simple and stable while distributing
        team fire. All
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

        self.missiles_per_agent = int(missiles_per_agent)
        self.n_missiles = self.n_agents * self.missiles_per_agent
        # Once every surviving aircraft has fired all its missiles and none remain
        # in flight, a BVR engagement can no longer be resolved by combat: the
        # scripted/learned agents keep maneuvering to intercept with nothing to
        # shoot, which produces meaningless mid-air collisions. Ending the episode
        # as a draw at that point keeps outcomes attributable to missiles.
        self.end_on_missiles_exhausted = bool(end_on_missiles_exhausted)
        self.missile_fire_threshold = missile_fire_threshold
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
        self.max_inbound_missiles_in_obs = min(max_inbound_missiles_in_obs, self.n_missiles)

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
        # global agent index so MAPX's per-team wrappers can mirror the exact target
        # allocation without privileged information or extra target-action dimensions.
        team0_rank = jnp.cumsum((self._per_agent_team == 0).astype(jnp.int32)) - 1
        team1_rank = jnp.cumsum((self._per_agent_team == 1).astype(jnp.int32)) - 1
        self._within_team_rank = jnp.where(self._per_agent_team == 0, team0_rank, team1_rank)
        self._enemy_matrix = self._per_agent_team[:, None] != self._per_agent_team[None, :]
        self._enemy_matrix_f32 = self._enemy_matrix.astype(jnp.float32)
        self._missile_owner_matrix = self._missile_owner[:, None] == self._agent_indices[None, :]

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
                ActionBlock.categorical("fire", num_categories=2),
            ),
            observation_dim=observation_dim,
            observation_vmap_in_axes=(None, None, None, 0, 0),
        )

    def _empty_bvr_state(self) -> dict:
        """Create inactive fixed-slot radar/missile state for reset.

        Missile slots are never appended or removed. Launching marks a slot as
        spent/alive, while hits, misses, and timeouts only clear the alive flag.
        """
        zeros_m = jnp.zeros((self.n_missiles,), dtype=jnp.float32)
        return {
            "radar_track": jnp.zeros((self.n_agents, self.n_agents), dtype=jnp.float32),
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

    def _compute_radar_score(
        self, agent_states: dict, geometry: dict[str, jax.Array] | None = None
    ) -> jax.Array:
        """Return continuous BVR radar evidence with rows=targets, cols=observers.

        Radar uses the same body-frame line-of-sight convention as WVR, but with a
        longer range and continuous quality instead of a binary gate. A target near
        the radar boresight and close to the shooter contributes strong track gain;
        targets near the scan-volume edge contribute weaker evidence; targets outside
        range or angular limits contribute zero. This makes the horizontal and
        vertical radar-angle parameters literal while still keeping the hot path as
        fixed-shape array math.
        """
        if geometry is None:
            geometry = _pairwise_agent_geometry(agent_states)
        distance = jnp.sqrt(jnp.maximum(geometry["dist_sq"], 1e-6))

        # Range evidence is strongest close in and decays smoothly to zero at the
        # radar range limit. Self/enemy/alive masks are applied after scoring.
        range_score = jnp.clip(1.0 - distance / jnp.maximum(self.radar_range, 1e-6), 0.0, 1.0)

        # Independent azimuth/elevation scores make the configured horizontal and
        # vertical scan angles physically interpretable. A zero-width scan is guarded
        # to avoid division by zero while still producing a zero score off boresight.
        az_limit = jnp.maximum(self.radar_half_horizontal_angle, 1e-6)
        el_limit = jnp.maximum(self.radar_half_vertical_angle, 1e-6)
        az_score = jnp.clip(1.0 - jnp.abs(geometry["yaw_error"]) / az_limit, 0.0, 1.0)
        el_score = jnp.clip(1.0 - jnp.abs(geometry["pitch_error"]) / el_limit, 0.0, 1.0)

        alive = agent_states["alive"]
        can_track = self._enemy_matrix_f32 * alive[:, None] * alive[None, :]
        return range_score * az_score * el_score * can_track

    def _compute_radar_track(
        self,
        agent_states: dict,
        prev_track: jax.Array,
        geometry: dict[str, jax.Array] | None = None,
    ) -> jax.Array:
        """Update long-range BVR radar track quality.

        Track quality integrates continuous radar evidence up and decays when the
        shooter has no useful radar evidence. The result stays in ``[0, 1]`` and is
        masked by live hostile pairs, so downstream launch and observation logic can
        use a single threshold without additional validity checks.
        """
        radar_score = self._compute_radar_score(agent_states, geometry)
        alive = agent_states["alive"]
        can_track = self._enemy_matrix_f32 * alive[:, None] * alive[None, :]
        no_evidence = (radar_score <= 0.0).astype(jnp.float32)
        track_delta = radar_score * self.radar_track_gain - no_evidence * self.radar_track_decay
        track = jnp.clip(prev_track + self.time_delta * track_delta, 0.0, 1.0)
        return track * can_track

    def _target_validity(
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

    def _spent_by_owner(self, bvr_state: dict) -> jax.Array:
        """Count expended slots using the owner-major fixed missile layout."""
        return jnp.sum(
            bvr_state["missile_spent"].reshape(self.n_agents, self.missiles_per_agent),
            axis=1,
        ).astype(jnp.int32)

    def _can_launch(
        self, agent_states: dict, spent_by_owner: jax.Array, has_target: jax.Array
    ) -> jax.Array:
        """Whether each agent's fire request would actually put a missile in the air.

        A request only becomes a launch when the shooter is alive, still has an unspent
        missile, and holds a hostile radar track inside the launch-range limit. Sharing
        this predicate between :meth:`_launch_missiles` and :meth:`action_availability`
        keeps the action mask exactly equal to the gate it advertises.
        """
        return (
            (agent_states["alive"] == 1) & has_target & (spent_by_owner < self.missiles_per_agent)
        )

    def action_availability(self, states) -> jax.Array:
        """Mark the fire slot dead while a launch request could not be honoured.

        The mask is derived from the stored radar track represented in the current
        observation, so a masked fire slot is precisely one the environment would discard. Slots
        that carry flight commands stay live: masking never removes a real choice, only
        no-ops that would otherwise absorb policy-gradient signal.
        """
        agent_states, _, bvr_state = states[0], states[1], states[2]
        radar_track = bvr_state["radar_track"]
        _, has_target, _ = self._select_auto_targets(agent_states, radar_track)
        can_launch = self._can_launch(agent_states, self._spent_by_owner(bvr_state), has_target)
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
        valid_fire = fire & self._can_launch(agent_states, spent_by_owner, has_target)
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

        # Guidance aims at the target position at this step; the simple pursuit law is
        # intentionally cheap and stable for large vmapped training batches.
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
            jnp.sum(hit[:, None] * (target[:, None] == self._agent_indices[None, :]), axis=0) > 0
        )
        miss_by_owner = jnp.sum(
            miss.reshape(self.n_agents, self.missiles_per_agent), axis=1
        ).astype(jnp.float32)
        return next_state, hit_by_agent, miss_by_owner

    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict, dict]]:
        """Reset aircraft, map, radar, and missile state for a BVR episode."""
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        bvr_state = self._empty_bvr_state()
        state = (agent_state, map_state, bvr_state)
        obs_key = jax.random.split(key, self.n_agents)
        geometry = _pairwise_agent_geometry(agent_state)
        obs = self._build_observations(state, geometry, obs_key)
        return obs, state

    def step(self, states: tuple[dict, dict, dict], actions: jax.Array | int, key: jax.Array):
        """Advance aircraft, radar tracks, missile lifecycle, rewards, and observations."""
        actions = self.action_spec.sanitize(actions)
        flight_actions = actions[:, self.action_spec.slots("flight_controls")]
        agent_states, map_state, bvr_state = states
        alive_pre = agent_states["alive"]

        # Fire decisions use pre-movement radar tracks so actions correspond to the
        # observation that produced them. Aircraft and missiles move after launch.
        radar_track_pre = bvr_state["radar_track"]
        pre_geometry = _pairwise_agent_geometry(agent_states)
        target_for_agent, has_target, _ = self._select_auto_targets(
            agent_states, radar_track_pre, pre_geometry
        )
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
        alive = alive * (1 - hit_by_missile.astype(jnp.float32))
        health = jnp.where(hit_by_missile, 0.0, agent_states["health"]) * alive
        alive_team0 = jnp.sum(alive * (teams == 0))
        alive_team1 = jnp.sum(alive * (teams == 1))

        # Recompute tracks after all deaths so observations never expose dead targets.
        radar_track_next = self._compute_radar_track(
            {**agent_states, "alive": alive}, radar_track_pre, geometry
        )
        map_state = {
            "map_idx": map_state["map_idx"],
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }
        bvr_state = {**bvr_state, "radar_track": radar_track_next}

        # Common-payoff, event-driven reward. Defaults are intentionally sparse:
        # attrition events and the terminal outcome are the only non-zero signals.
        # Optional missile/safety costs are also team-shared so enabling them does not
        # change the task into a mixed-reward stochastic game.
        auxiliary_reward = jnp.zeros(num_agents, dtype=jnp.float32)
        team0_losses = alive_team0_pre - alive_team0
        team1_losses = alive_team1_pre - alive_team1

        if self.reward_defeat_one_opponent > 0:
            team0_attrition = (team1_losses - team0_losses) * self._team_event_scale(0)
            team1_attrition = (team0_losses - team1_losses) * self._team_event_scale(1)
            auxiliary_reward = (
                auxiliary_reward
                + self.reward_defeat_one_opponent
                * self._share_team_scalars(team0_attrition, team1_attrition, alive_pre)
            )

        if self.reward_idle > 0:
            idle_scalar = -self.reward_idle * 0.01 * self.time_delta
            auxiliary_reward = auxiliary_reward + self._share_team_scalars(
                idle_scalar, idle_scalar, alive_pre
            )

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
                * self._share_team_scalars(team0_collisions, team1_collisions, alive_pre)
            )

        if self.reward_collision_obstacle > 0:
            obstacle_events = (out_of_bounds + hit_box) * alive_pre
            team0_obstacles = self._team_sum(obstacle_events, 0) * self._team_event_scale(0)
            team1_obstacles = self._team_sum(obstacle_events, 1) * self._team_event_scale(1)
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_collision_obstacle
                * self._share_team_scalars(team0_obstacles, team1_obstacles, alive_pre)
            )

        if self.reward_agent_disabled > 0:
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_agent_disabled
                * self._share_team_scalars(
                    team0_losses * self._team_event_scale(0),
                    team1_losses * self._team_event_scale(1),
                    alive_pre,
                )
            )

        if self.reward_missile_fire > 0:
            team0_launches = self._team_sum(launch_count_by_agent, 0) * self._team_event_scale(0)
            team1_launches = self._team_sum(launch_count_by_agent, 1) * self._team_event_scale(1)
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_missile_fire
                * self._share_team_scalars(team0_launches, team1_launches, alive_pre)
            )

        if self.reward_missile_miss > 0:
            team0_misses = self._team_sum(miss_by_owner, 0) * self._team_event_scale(0)
            team1_misses = self._team_sum(miss_by_owner, 1) * self._team_event_scale(1)
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_missile_miss
                * self._share_team_scalars(team0_misses, team1_misses, alive_pre)
            )

        # BVR engagements need not end in literal annihilation.  Once every surviving
        # shooter is Winchester and no missile remains airborne, adjudicate the mission
        # by surviving force strength.  The time limit uses the same sparse terminal
        # criterion, which prevents a side with an attrition deficit from turning a
        # losing engagement into a draw simply by disengaging forever.
        spent_by_owner = self._spent_by_owner(bvr_state)
        alive_has_ammo = (alive == 1) & (spent_by_owner < self.missiles_per_agent)
        missiles_in_flight = jnp.any(bvr_state["missile_alive"])
        all_missiles_exhausted = (~jnp.any(alive_has_ammo)) & (~missiles_in_flight)
        time_limit_reached = map_state["episode_length"] >= self.max_episode_length
        score_terminal = (
            all_missiles_exhausted & self.end_on_missiles_exhausted
        ) | time_limit_reached

        team0_won = ((alive_team1 == 0) & (alive_team0 > 0)) | (
            score_terminal & (alive_team0 > alive_team1)
        )
        team1_won = ((alive_team0 == 0) & (alive_team1 > 0)) | (
            score_terminal & (alive_team1 > alive_team0)
        )
        team0_terminal = self.reward_game_won * (
            team0_won.astype(jnp.float32) - team1_won.astype(jnp.float32)
        )
        terminal_reward = self._share_team_scalars(team0_terminal, -team0_terminal, alive_pre)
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
            "tracked": radar_track_next,
            "ail_cmd": agent_states["ail_cmd"],
            "ele_cmd": agent_states["ele_cmd"],
            "thr_cmd": agent_states["thr_cmd"],
            "n": agent_states["n"],
        }
        next_states = (agent_states, map_state, bvr_state)
        obs_key = jax.random.split(key, num_agents)
        obs = self._build_observations(next_states, geometry, obs_key)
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

    def _build_observations(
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
        shared_tracks = jnp.any(direct_tracks[None, :, :] & in_datalink[:, None, :], axis=2)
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
        missile_range_sq = (
            missile_dx * missile_dx + missile_dy * missile_dy + missile_dz * missile_dz
        )
        missile_range = jnp.sqrt(jnp.maximum(missile_range_sq, 0.0))
        missing_rank = jnp.square(self.limits[0] + self.limits[1] + self.limits[2])
        missile_rank = jnp.where(inbound, missile_range, missing_rank)
        missile_order = jnp.argsort(missile_rank, axis=1)[:, : self.max_inbound_missiles_in_obs]
        inbound_mask = jnp.take_along_axis(inbound, missile_order, axis=1).astype(jnp.float32)

        rel_vx = bvr_state["missile_vx"][None, :] - agent_states["vx"][:, None]
        rel_vy = bvr_state["missile_vy"][None, :] - agent_states["vy"][:, None]
        rel_vz = bvr_state["missile_vz"][None, :] - agent_states["vz"][:, None]
        range_safe = jnp.maximum(missile_range, 1e-6)
        closing_speed = (
            -(
                missile_dx * rel_vx * 0.001
                + missile_dy * rel_vy * 0.001
                + missile_dz * rel_vz * 0.001
            )
            / range_safe
        )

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

    def get_observation(
        self, states: tuple[dict, dict, dict], has_detected, took_damage, rng, agent_id
    ):
        """Build one BVR observation with radar tracks and inbound-missile cues.

        The first aircraft row is ego. Remaining aircraft rows use a fixed cyclic
        ordering rather than nearest-neighbor sorting, which keeps observation
        construction cheaper under vmap/jit. Missile rows are sorted by inbound
        range because immediate threats are few and tactically important.
        """
        del has_detected, took_damage, rng
        agent_states, map_state, bvr_state = states
        num_agents = agent_states["x"].shape[0]
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        teams = self._per_agent_team
        direct_tracks = bvr_state["radar_track"][:, agent_id] >= self.min_launch_track_quality

        distance_to_allies = jnp.sqrt(
            jnp.square(x[agent_id] - x) + jnp.square(y[agent_id] - y) + jnp.square(z[agent_id] - z)
        )
        in_datalink = (
            (teams == teams[agent_id]) & (alive == 1) & (distance_to_allies <= self.datalink_range)
        )
        shared_tracks = jnp.any(
            (bvr_state["radar_track"] >= self.min_launch_track_quality) & in_datalink[None, :],
            axis=1,
        )
        seen = ((direct_tracks | shared_tracks) & (alive == 1)) | in_datalink
        seen = seen | (jnp.arange(num_agents) == agent_id)
        # Keep BVR observations permutation-stable without sort-heavy nearest-neighbor
        # ranking in the hot path: the ego row is first, followed by a cyclic scan of
        # the other fixed agent slots. Unknown rows are still zeroed by ``seen``.
        sorted_indices = (self._agent_indices + agent_id) % num_agents

        aircraft_rows, ego_attitude = self._build_aircraft_observation_rows(
            agent_states, seen, sorted_indices, agent_id
        )
        target_for_agent, has_target, _ = self._select_auto_targets(
            agent_states, bvr_state["radar_track"]
        )
        del target_for_agent
        spent_by_owner = jnp.sum(
            jnp.where(bvr_state["missile_spent"], 1.0, 0.0)[:, None] * self._missile_owner_matrix,
            axis=0,
        )
        ammo_frac = (self.missiles_per_agent - spent_by_owner[agent_id]) / jnp.maximum(
            self.missiles_per_agent, 1
        )
        enemy_track_count = jnp.sum(
            (bvr_state["radar_track"][:, agent_id] >= self.min_launch_track_quality)
            & (teams != teams[agent_id])
        ) / jnp.maximum(self.n_agents_team1 + self.n_agents_team0 - 1, 1)
        own_energy = (
            0.5 * (agent_states["v"][agent_id] - self.v_min) / (self.v_max - self.v_min)
            + 0.5 * agent_states["z"][agent_id] / self.limits[2]
        )

        # Inbound missile rows expose the nearest hostile threats only; inactive or
        # friendly missiles are masked out to avoid leaking irrelevant state.
        inbound = (
            bvr_state["missile_alive"]
            & (bvr_state["missile_target"] == agent_id)
            & (self._missile_team != teams[agent_id])
        )
        missile_dx = bvr_state["missile_x"] - agent_states["x"][agent_id]
        missile_dy = bvr_state["missile_y"] - agent_states["y"][agent_id]
        missile_dz = bvr_state["missile_z"] - agent_states["z"][agent_id]
        missile_range = jnp.sqrt(
            jnp.square(missile_dx) + jnp.square(missile_dy) + jnp.square(missile_dz)
        )
        missing_missile_rank = jnp.square(self.limits[0] + self.limits[1] + self.limits[2])
        missile_rank = jnp.where(inbound, missile_range, missing_missile_rank)
        missile_order = jnp.argsort(missile_rank)[: self.max_inbound_missiles_in_obs]
        inbound_mask = inbound[missile_order].astype(jnp.float32)
        rel_vx = bvr_state["missile_vx"] - agent_states["vx"][agent_id]
        rel_vy = bvr_state["missile_vy"] - agent_states["vy"][agent_id]
        rel_vz = bvr_state["missile_vz"] - agent_states["vz"][agent_id]
        range_safe = jnp.maximum(missile_range, 1e-6)
        closing_speed = (
            -(
                missile_dx * rel_vx * 0.001
                + missile_dy * rel_vy * 0.001
                + missile_dz * rel_vz * 0.001
            )
            / range_safe
        )
        inbound_rows = jnp.stack(
            [
                inbound_mask,
                inbound_mask * missile_dx[missile_order] / self.limits[0],
                inbound_mask * missile_dy[missile_order] / self.limits[1],
                inbound_mask * missile_dz[missile_order] / self.limits[2],
                inbound_mask * rel_vx[missile_order] / self.missile_max_speed,
                inbound_mask * rel_vy[missile_order] / self.missile_max_speed,
                inbound_mask
                * closing_speed[missile_order]
                / jnp.maximum(self.missile_max_speed * 0.001, 1e-6),
            ],
            axis=1,
        ).flatten()
        bvr_ego_obs = jnp.array(
            [
                ammo_frac,
                has_target[agent_id].astype(jnp.float32),
                enemy_track_count,
                jnp.any(inbound).astype(jnp.float32),
                jnp.min(
                    jnp.where(
                        inbound,
                        missile_range / jnp.maximum(self.radar_range_sq**0.5, 1e-6),
                        1.0,
                    )
                ),
                own_energy,
            ]
        )
        vector_obs = jnp.concatenate([aircraft_rows, ego_attitude, bvr_ego_obs, inbound_rows])
        return self._append_observation_tail(vector_obs, map_state)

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
