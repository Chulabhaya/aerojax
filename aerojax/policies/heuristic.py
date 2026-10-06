"""Reference policies using only team observations, action masks and static task metadata."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from aerojax.locality import aircraft_body_basis, stable_smallest_k_indices
from aerojax.policies.base import AircraftControlMode


def _wrap_pi(angle: jax.Array) -> jax.Array:
    return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


class _ObservationContext(NamedTuple):
    """Decoded ego frame and bounded local-contact data for one team batch."""

    ego_x: jax.Array
    ego_y: jax.Array
    ego_z: jax.Array
    heading: jax.Array
    speed: jax.Array
    fpa: jax.Array
    pitch: jax.Array
    roll: jax.Array
    alive: jax.Array
    forward: jax.Array
    left: jax.Array
    up: jax.Array
    world_dx: jax.Array
    world_dy: jax.Array
    world_dz: jax.Array
    seen: jax.Array
    teammate: jax.Array


class _PursuitState(NamedTuple):
    """Last observed target with approximate horizontal velocity in km/s."""

    position: jax.Array
    velocity: jax.Array
    age: jax.Array


class _ReferenceHeuristic:
    """Shared observation decoding, deconfliction, and boundary handling."""

    control_mode = AircraftControlMode.SETPOINT

    def __init__(self, env: Any, team_id: int):
        if team_id not in (0, 1):
            raise ValueError("team_id must be 0 or 1")
        self.env = env
        self.team_id = int(team_id)
        self.action_dim = int(env.action_dim)
        self._row_width = 8 + int(env._num_agent_types)
        self._ego_start = int(env.max_agent_in_vec_obs) * self._row_width

        self.deconflict_radius_km = 1.5
        self.deconflict_push_km = 0.6

        # Tactical cadence is formation-level discipline; physical launch spacing is
        # separately enforced by AeroJAX's missile launch cooldown.
        self.fire_interval = max(int(getattr(env, "missile_launch_cooldown_steps", 25)), 1)
        # Long-range shots are easily outrun; save ammunition for closer engagements.
        self.fire_range_frac = 0.28
        self.fire_cone_cos = 0.55
        self.fire_stagger = 5

    def initial_state(self, params: Any, observation: jax.Array, key: jax.Array) -> tuple:
        del params, observation, key
        return ()

    def _ego(self, obs: jax.Array) -> tuple[jax.Array, ...]:
        env = self.env
        ego_x = obs[:, 2] * env.limits[0]
        ego_y = obs[:, 3] * env.limits[1]
        ego_z = obs[:, 4] * env.limits[2]
        heading = obs[:, 5] * jnp.pi
        speed = env.v_min + obs[:, 6] * (env.v_max - env.v_min)
        alive = obs[:, 7] > 0.0

        fpa_norm = obs[:, self._ego_start + 1]
        pitch_norm = obs[:, self._ego_start + 2]
        roll_norm = obs[:, self._ego_start + 3]
        fpa = (
            fpa_norm * (env.flight_path_angle_max - env.flight_path_angle_min)
            + env.flight_path_angle_min
        )
        pitch = pitch_norm * (env.pitch_angle_max - env.pitch_angle_min) + env.pitch_angle_min
        roll = roll_norm * (env.roll_max - env.roll_min) + env.roll_min
        return ego_x, ego_y, ego_z, heading, speed, fpa, pitch, roll, alive

    def _decode_observation(self, obs: jax.Array) -> _ObservationContext:
        """Decode ego state and bounded local contacts once for the policy hot path."""
        env = self.env
        ego_x, ego_y, ego_z, heading, speed, fpa, pitch, roll, alive = self._ego(obs)
        forward, left, up = aircraft_body_basis(heading, pitch, roll)

        starts = jnp.arange(1, env.max_agent_in_vec_obs) * self._row_width
        seen = obs[:, starts] > 0.5
        teammate = obs[:, starts + 1] > 0.5
        rel_x = obs[:, starts + 2] * env.limits[0]
        rel_y = obs[:, starts + 3] * env.limits[1]
        rel_z = obs[:, starts + 4] * env.limits[2]

        world_dx = rel_x * forward[:, :1] + rel_y * left[:, :1] + rel_z * up[:, :1]
        world_dy = rel_x * forward[:, 1:2] + rel_y * left[:, 1:2] + rel_z * up[:, 1:2]
        world_dz = rel_x * forward[:, 2:3] + rel_y * left[:, 2:3] + rel_z * up[:, 2:3]
        return _ObservationContext(
            ego_x,
            ego_y,
            ego_z,
            heading,
            speed,
            fpa,
            pitch,
            roll,
            alive,
            forward,
            left,
            up,
            world_dx,
            world_dy,
            world_dz,
            seen,
            teammate,
        )

    def _enemy_data(
        self,
        context: _ObservationContext,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return only hostile contacts from an already-decoded local observation."""
        # BVR may display extra hostiles as backfill; only leading target rows are selectable.
        width = getattr(self.env, "target_choice_capacity", context.seen.shape[1])
        hostile = context.seen[:, :width] & (~context.teammate[:, :width])
        return (
            context.ego_x,
            context.ego_y,
            context.ego_z,
            context.ego_x[:, None] + context.world_dx[:, :width],
            context.ego_y[:, None] + context.world_dy[:, :width],
            context.ego_z[:, None] + context.world_dz[:, :width],
            hostile.astype(jnp.float32),
        )

    def _local_deconfliction_bias(self, context: _ObservationContext) -> jax.Array:
        """Separate nearby observed teammates vertically in O(aircraft * contact_capacity) work."""
        dxy = jnp.sqrt(context.world_dx * context.world_dx + context.world_dy * context.world_dy)
        proximity = jnp.clip(1.0 - dxy / jnp.maximum(self.deconflict_radius_km, 1e-6), 0.0, 1.0)
        proximity = proximity * jnp.clip(
            1.0 - jnp.abs(context.world_dz) / jnp.maximum(3.0 * self.env.collision_altitude, 0.1),
            0.0,
            1.0,
        )

        eps = 1e-6
        horizontal_tie = jnp.where(
            context.world_dx > eps,
            -1.0,
            jnp.where(
                context.world_dx < -eps,
                1.0,
                jnp.where(
                    context.world_dy > eps,
                    -1.0,
                    jnp.where(context.world_dy < -eps, 1.0, 0.0),
                ),
            ),
        )
        separation_sign = jnp.where(
            context.world_dz < -eps,
            1.0,
            jnp.where(context.world_dz > eps, -1.0, horizontal_tie),
        )
        nearby_teammate = context.seen & context.teammate & (proximity > 0.0)
        return jnp.sum(jnp.where(nearby_teammate, separation_sign * proximity, 0.0), axis=1)

    @staticmethod
    def _assigned_enemy(
        ego_x: jax.Array,
        ego_y: jax.Array,
        ego_z: jax.Array,
        enemy_x: jax.Array,
        enemy_y: jax.Array,
        enemy_z: jax.Array,
        enemy_mask: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Spread shooters over visible hostiles and return the chosen observation row."""
        n = ego_x.shape[0]
        if enemy_x.shape[1] == 0:
            return (
                ego_x,
                ego_y,
                ego_z,
                jnp.full((n,), jnp.inf, dtype=jnp.float32),
                jnp.zeros((n,), dtype=jnp.bool_),
                jnp.zeros((n,), dtype=jnp.int32),
            )
        dx = enemy_x - ego_x[:, None]
        dy = enemy_y - ego_y[:, None]
        dz = enemy_z - ego_z[:, None]
        dist_sq = dx * dx + dy * dy + dz * dz
        valid = enemy_mask > 0.5
        masked = jnp.where(valid, dist_sq, jnp.inf)
        count = jnp.sum(valid, axis=1).astype(jnp.int32)
        rows = jnp.arange(n)
        width = min(4, enemy_x.shape[1])
        order = stable_smallest_k_indices(masked, width)
        task_width = jnp.minimum(jnp.maximum(count, 1), width)
        idx = order[rows, jnp.mod(rows, task_width)]
        return (
            enemy_x[rows, idx],
            enemy_y[rows, idx],
            enemy_z[rows, idx],
            jnp.sqrt(masked[rows, idx]),
            count > 0,
            idx,
        )

    def _nearest_inbound(self, obs: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        n = obs.shape[0]
        k = int(getattr(self.env, "max_inbound_missiles_in_obs", 0))
        if k <= 0:
            return (
                jnp.zeros((n,), dtype=jnp.bool_),
                jnp.full((n,), jnp.inf, dtype=jnp.float32),
                jnp.zeros((n,), dtype=jnp.float32),
            )
        start = self._ego_start + self.env.obs_var_ego_count + self.env.obs_var_bvr_ego_count
        rows = obs[:, start : start + 7 * k].reshape(n, k, 7)
        nearest = rows[:, 0]
        present = nearest[:, 0] > 0.5
        dx = nearest[:, 1] * self.env.limits[0]
        dy = nearest[:, 2] * self.env.limits[1]
        dz = nearest[:, 3] * self.env.limits[2]
        distance = jnp.sqrt(dx * dx + dy * dy + dz * dz)
        return present, jnp.where(present, distance, jnp.inf), _wrap_pi(jnp.arctan2(dy, dx))

    def _missile_defense(
        self,
        obs: jax.Array,
        heading: jax.Array,
        speed: jax.Array,
        altitude: jax.Array,
        ego_z: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        inbound, missile_range, bearing = self._nearest_inbound(obs)
        launch_range = jnp.sqrt(getattr(self.env, "missile_launch_max_range_sq", 0.0))
        defend = inbound & (missile_range < 0.60 * jnp.maximum(launch_range, 1.0))
        # Retreat stretches missile range; a sideways turn alone need not break seeker lock.
        escape_heading = _wrap_pi(bearing + jnp.pi)
        defensive_altitude = jnp.clip(ego_z - 1.5, 1.5, 0.80 * self.env.limits[2])
        return (
            jnp.where(defend, escape_heading, heading),
            jnp.where(defend, jnp.minimum(self.env.v_max * 0.94, 450.0), speed),
            jnp.where(defend, defensive_altitude, altitude),
        )

    def _finalize_flight(
        self,
        heading: jax.Array,
        speed: jax.Array,
        altitude: jax.Array,
        x: jax.Array,
        y: jax.Array,
        z: jax.Array,
        alive: jax.Array,
        deconfliction_bias: jax.Array,
    ) -> jax.Array:
        """Apply local teammate deconfliction and boundary avoidance."""
        env = self.env
        lim_x, lim_y, z_max = env.limits
        altitude = altitude + self.deconflict_push_km * jnp.clip(deconfliction_bias, -1.5, 1.5)

        threshold = 0.15

        def repulsion(fraction: jax.Array) -> jax.Array:
            normalized = (threshold - fraction) / threshold
            return jnp.maximum(0.0, normalized) ** 3

        rep_x = jnp.maximum(repulsion(x / lim_x), repulsion((lim_x - x) / lim_x))
        rep_y = jnp.maximum(repulsion(y / lim_y), repulsion((lim_y - y) / lim_y))
        rep_z = jnp.maximum(repulsion(z / z_max), repulsion((z_max - z) / z_max))
        horizontal = jnp.maximum(rep_x, rep_y)
        center_heading = _wrap_pi(jnp.arctan2(0.5 * lim_y - y, 0.5 * lim_x - x))
        blend = 1.0 - jnp.exp(-6.0 * horizontal)
        heading = _wrap_pi(heading + blend * _wrap_pi(center_heading - heading))
        speed = speed * (1.0 - 0.7 * horizontal)

        altitude_blend = 1.0 - jnp.exp(-6.0 * rep_z)
        altitude = (1.0 - altitude_blend) * altitude + altitude_blend * 0.5 * z_max

        heading_norm = heading / jnp.pi
        speed_norm = (
            2.0 * jnp.clip((speed - env.v_min) / jnp.maximum(env.v_max - env.v_min, 1e-6), 0.0, 1.0)
            - 1.0
        )
        altitude_norm = 2.0 * jnp.clip(altitude / jnp.maximum(z_max, 1e-6), 0.0, 1.0) - 1.0
        action = jnp.stack([heading_norm, speed_norm, altitude_norm], axis=1).astype(jnp.float32)
        return jnp.where(alive[:, None], action, 0.0)

    def _augment_fire(
        self,
        flight: jax.Array,
        obs: jax.Array,
        action_mask: jax.Array,
        step: jax.Array,
        assigned: tuple[jax.Array, ...],
        context: _ObservationContext | None = None,
    ) -> jax.Array:
        if self.action_dim < 4:
            return flight

        if context is None:
            context = self._decode_observation(obs)
        ego_x = context.ego_x
        ego_y = context.ego_y
        ego_z = context.ego_z
        heading = context.heading
        speed = context.speed
        fpa = context.fpa
        target_x, target_y, target_z, target_range, has_target, target_choice = assigned
        tx, ty, tz = target_x - ego_x, target_y - ego_y, target_z - ego_z

        horizontal = speed * jnp.cos(fpa)
        vx = horizontal * jnp.cos(heading)
        vy = horizontal * jnp.sin(heading)
        vz = speed * jnp.sin(fpa)
        vx = vx + self.env.missile_launch_boost * context.forward[:, 0]
        vy = vy + self.env.missile_launch_boost * context.forward[:, 1]
        vz = vz + self.env.missile_launch_boost * context.forward[:, 2]
        denom = jnp.maximum(jnp.sqrt(vx * vx + vy * vy + vz * vz), 1e-6)
        los_norm = jnp.maximum(target_range, 1e-6)
        cos_aspect = (tx * vx / denom + ty * vy / denom + tz * vz / denom) / los_norm

        launch_range = jnp.sqrt(self.env.missile_launch_max_range_sq)
        cone_cos = jnp.maximum(self.fire_cone_cos, self.env.missile_seeker_cos_half_angle)
        in_envelope = (target_range < self.fire_range_frac * launch_range) & (
            cos_aspect >= cone_cos
        )
        rows = jnp.arange(obs.shape[0])
        phase = (rows * self.fire_stagger) % self.fire_interval
        cadence = ((step - phase) % self.fire_interval) == 0
        target_slot = self.env.action_spec.slot("target")
        fire_slot = self.env.action_spec.slot("fire")
        want_fire = has_target & in_envelope & cadence & action_mask[:, fire_slot]
        fire = jnp.where(want_fire, 1.0, 0.0).astype(jnp.float32)
        action = jnp.zeros((flight.shape[0], self.action_dim), dtype=jnp.float32)
        action = action.at[:, self.env.action_spec.slots("flight_controls")].set(flight)
        action = action.at[:, target_slot].set(target_choice.astype(jnp.float32))
        return action.at[:, fire_slot].set(fire)


class WVRHeuristicPolicy(_ReferenceHeuristic):
    """Observation-limited bracket-and-pursuit WVR reference policy."""

    def __init__(self, env: Any, team_id: int):
        super().__init__(env, team_id)
        indices = env._team0_indices if team_id == 0 else env._team1_indices
        self._weapon_range_km = jnp.sqrt(env.damage_range_sq[0, indices])
        self.contact_memory_time = 4.0

    def initial_state(self, params, observation, key):
        del params, key
        n = observation.shape[0]
        return _PursuitState(
            jnp.broadcast_to(0.5 * jnp.asarray(self.env.limits), (n, 3)),
            jnp.zeros((n, 2), dtype=jnp.float32),
            jnp.full((n,), self.contact_memory_time, dtype=jnp.float32),
        )

    def act(self, params, policy_state, observation, action_mask, done, step, key):
        del params, action_mask, done, step, key
        context = self._decode_observation(observation)
        enemy_data = self._enemy_data(context)
        ego_x, ego_y, ego_z, *_ = enemy_data
        tx, ty, tz, _, seen_enemy, target_row = self._assigned_enemy(*enemy_data)
        rows = jnp.arange(observation.shape[0])
        prediction = policy_state.position.at[:, :2].add(
            self.env.time_delta * policy_state.velocity
        )
        velocity = jnp.zeros_like(policy_state.velocity)
        if context.seen.shape[1] > 0:
            # Keep a visible target when it matches the previous motion prediction.
            ex, ey, ez, mask = enemy_data[3:]
            match_distance = jnp.where(
                mask > 0.5,
                (ex - prediction[:, :1]) ** 2
                + (ey - prediction[:, 1:2]) ** 2
                + (ez - prediction[:, 2:3]) ** 2,
                jnp.inf,
            )
            match_row = jnp.argmin(match_distance, axis=1)
            keep_target = (policy_state.age < self.contact_memory_time) & (
                match_distance[rows, match_row] < 0.3**2
            )
            target_row = jnp.where(keep_target, match_row, target_row)
            tx, ty, tz = ex[rows, target_row], ey[rows, target_row], ez[rows, target_row]
            start = (target_row + 1) * self._row_width
            target_heading = context.heading + observation[rows, start + 5] * jnp.pi
            target_speed = context.speed + observation[rows, start + 6] * (
                self.env.v_max - self.env.v_min
            )
            velocity = (
                target_speed[:, None]
                * jnp.stack([jnp.cos(target_heading), jnp.sin(target_heading)], axis=1)
                * 0.001
            )
        age = jnp.where(seen_enemy, 0.0, policy_state.age + self.env.time_delta)
        position = jnp.where(seen_enemy[:, None], jnp.stack([tx, ty, tz], axis=1), prediction)
        velocity = jnp.where(seen_enemy[:, None], velocity, policy_state.velocity)
        policy_state = _PursuitState(position, velocity, jnp.minimum(age, self.contact_memory_time))
        has_enemy = seen_enemy | (age < self.contact_memory_time)
        tx, ty, tz = position[:, 0], position[:, 1], position[:, 2]
        target_range = jnp.linalg.norm(position - jnp.stack([ego_x, ego_y, ego_z], axis=1), axis=1)
        lim_x, lim_y, z_max = self.env.limits
        tx = jnp.where(has_enemy, tx, 0.5 * lim_x)
        ty = jnp.where(has_enemy, ty, 0.5 * lim_y)
        tz = jnp.where(has_enemy, tz, 0.5 * z_max)
        target_range = jnp.where(has_enemy, target_range, jnp.inf)

        side = jnp.where((rows % 2) == 0, 1.0, -1.0)
        los = _wrap_pi(jnp.arctan2(ty - ego_y, tx - ego_x))
        bracket_weight = jnp.clip(
            (target_range - 0.75 * self._weapon_range_km) / 5.0,
            0.0,
            1.0,
        )
        n_scale = jnp.sqrt(4.0 / jnp.maximum(float(observation.shape[0]), 4.0))
        heading = _wrap_pi(los + side * jnp.deg2rad(25.0) * n_scale * bracket_weight)
        patrol_radius = 2.0 + 0.5 * (rows % 4)
        center_range = jnp.hypot(0.5 * lim_x - ego_x, 0.5 * lim_y - ego_y)
        patrol = _wrap_pi(los + jnp.arctan2(patrol_radius, center_range - patrol_radius))
        heading = jnp.where((~has_enemy) & (center_range < 2.0 * patrol_radius), patrol, heading)
        # Close quickly, then match observed target speed to avoid overshooting.
        pursuit_speed = jnp.clip(
            jnp.linalg.norm(velocity, axis=1) * 1000.0 + 40.0, self.env.v_min, self.env.v_max
        )
        speed = jnp.where(target_range > self._weapon_range_km, 440.0, pursuit_speed)
        speed = jnp.where(has_enemy, speed, 360.0)
        altitude = tz + side * 0.45 * bracket_weight
        patrol_lane = (rows % 8) - 0.5 * min(observation.shape[0] - 1, 7)
        altitude = jnp.where(has_enemy, altitude, tz + min(0.4, 0.06 * z_max) * patrol_lane)
        action = self._finalize_flight(
            heading,
            speed,
            altitude,
            ego_x,
            ego_y,
            ego_z,
            context.alive,
            self._local_deconfliction_bias(context),
        )
        return action, policy_state


class BVRHeuristicPolicy(_ReferenceHeuristic):
    """Observation-limited commit/crank/drag BVR reference policy."""

    def act(self, params, policy_state, observation, action_mask, done, step, key):
        del params, done, key
        context = self._decode_observation(observation)
        enemy_data = self._enemy_data(context)
        ego_x, ego_y, ego_z, *_ = enemy_data
        assigned = self._assigned_enemy(*enemy_data)
        tx, ty, tz, target_range, has_enemy, _ = assigned
        lim_x, lim_y, z_max = self.env.limits
        tx = jnp.where(has_enemy, tx, 0.5 * lim_x)
        ty = jnp.where(has_enemy, ty, 0.5 * lim_y)
        tz = jnp.where(has_enemy, tz, 0.60 * z_max)
        target_range = jnp.where(has_enemy, target_range, jnp.inf)

        rows = jnp.arange(observation.shape[0])
        side = jnp.where((rows % 2) == 0, 1.0, -1.0)
        los = _wrap_pi(jnp.arctan2(ty - ego_y, tx - ego_x))
        launch_range = jnp.sqrt(self.env.missile_launch_max_range_sq)
        commit = target_range > 0.72 * launch_range
        drag = target_range < 0.16 * launch_range
        crank = _wrap_pi(los + side * jnp.deg2rad(38.0))
        drag_heading = _wrap_pi(los + jnp.pi + side * jnp.deg2rad(12.0))
        heading = jnp.where(commit, los, jnp.where(drag, drag_heading, crank))
        speed = jnp.where(commit, 335.0, jnp.where(drag, 440.0, 360.0)).astype(jnp.float32)
        altitude = jnp.where(
            drag,
            jnp.clip(ego_z - 2.0, 2.0, 0.70 * z_max),
            jnp.maximum(tz + 1.5, 0.65 * z_max),
        )
        heading, speed, altitude = self._missile_defense(
            observation, heading, speed, altitude, ego_z
        )
        flight = self._finalize_flight(
            heading,
            speed,
            altitude,
            ego_x,
            ego_y,
            ego_z,
            context.alive,
            self._local_deconfliction_bias(context),
        )
        return (
            self._augment_fire(flight, observation, action_mask, step, assigned, context=context),
            policy_state,
        )


class CTFHeuristicPolicy(BVRHeuristicPolicy):
    """Role-aware CTF reference policy: team 0 attacks; team 1 defends."""

    def __init__(self, env: Any, team_id: int):
        super().__init__(env, team_id)
        self._ctf_start = (
            self._ego_start
            + env.obs_var_ego_count
            + env.obs_var_bvr_ego_count
            + env.obs_var_inbound_missile_count
        )

    def _flag_center(
        self, obs: jax.Array, context: _ObservationContext
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        ctf = obs[:, self._ctf_start : self._ctf_start + self.env.obs_var_ctf_ego_count]
        bx = ctf[:, 2] * self.env.limits[0]
        by = ctf[:, 3] * self.env.limits[1]
        bz = ctf[:, 4] * self.env.limits[2]
        dx = bx * context.forward[:, 0] + by * context.left[:, 0] + bz * context.up[:, 0]
        dy = bx * context.forward[:, 1] + by * context.left[:, 1] + bz * context.up[:, 1]
        dz = bx * context.forward[:, 2] + by * context.left[:, 2] + bz * context.up[:, 2]
        return context.ego_x + dx, context.ego_y + dy, context.ego_z + dz

    def _attacker(self, policy_state, observation, action_mask, step):
        context = self._decode_observation(observation)
        enemy_data = self._enemy_data(context)
        ego_x, ego_y, ego_z, *_ = enemy_data
        assigned = self._assigned_enemy(*enemy_data)
        flag_x, flag_y, flag_z = self._flag_center(observation, context)
        rows = jnp.arange(observation.shape[0])
        slot = (rows + 0.5) / max(observation.shape[0], 1) - 0.5
        # Separate approach lanes stay inside the flag zone so arrivals can form a quorum.
        target_y = flag_y + slot * 0.75 * self.env.flag_zone_size[1]
        heading = _wrap_pi(jnp.arctan2(target_y - ego_y, flag_x - ego_x))
        speed = jnp.full_like(heading, 440.0)
        lane = (rows % 8) - 0.5 * min(observation.shape[0] - 1, 7)
        altitude = flag_z + min(0.4, 0.06 * self.env.limits[2]) * lane
        escape_heading, escape_speed, escape_altitude = self._missile_defense(
            observation, heading, speed, altitude, ego_z
        )
        ctf = observation[:, self._ctf_start : self._ctf_start + self.env.obs_var_ctf_ego_count]
        _, missile_range, _ = self._nearest_inbound(observation)
        remaining_hold = jnp.maximum(
            self.env.time_delta, self.env.capture_hold_time * (1.0 - ctf[:, 9])
        )
        safe_range = (
            self.env.missile_kill_radius
            + (self.env.missile_max_speed + self.env.v_max) * remaining_hold * 0.001
        )
        # Finish an active capture if even maximum closing speed cannot reach us in time.
        finish_capture = (
            (ctf[:, 6] > 0.5)
            & ((ctf[:, 9] > 0.0) | (self.env.capture_hold_time == 0.0))
            & (missile_range > safe_range)
        )
        heading = jnp.where(finish_capture, heading, escape_heading)
        speed = jnp.where(finish_capture, speed, escape_speed)
        altitude = jnp.where(finish_capture, altitude, escape_altitude)
        flight = self._finalize_flight(
            heading,
            speed,
            altitude,
            ego_x,
            ego_y,
            ego_z,
            context.alive,
            self._local_deconfliction_bias(context),
        )
        return (
            self._augment_fire(flight, observation, action_mask, step, assigned, context=context),
            policy_state,
        )

    def _defender(self, policy_state, observation, action_mask, step):
        context = self._decode_observation(observation)
        enemy_data = self._enemy_data(context)
        ego_x, ego_y, ego_z, ex, ey, ez, mask = enemy_data
        flag_x, flag_y, flag_z = self._flag_center(observation, context)
        n = observation.shape[0]
        rows = jnp.arange(n)

        if ex.shape[1] == 0:
            tx, ty, tz = ego_x, ego_y, ego_z
            selected_threat = jnp.full((n,), jnp.inf, dtype=jnp.float32)
            has_enemy = jnp.zeros((n,), dtype=jnp.bool_)
            idx = jnp.zeros((n,), dtype=jnp.int32)
        else:
            # Distance to the rectangular capture zone prioritizes incursions along either edge.
            dx = jnp.maximum(jnp.abs(ex - flag_x[:, None]) - 0.5 * self.env.flag_zone_size[0], 0.0)
            dy = jnp.maximum(jnp.abs(ey - flag_y[:, None]) - 0.5 * self.env.flag_zone_size[1], 0.0)
            threat_distance = jnp.hypot(dx, dy)
            valid = mask > 0.5
            threat_score = jnp.where(valid, threat_distance, jnp.inf)
            order = stable_smallest_k_indices(threat_score, min(4, ex.shape[1]))
            count = jnp.sum(valid, axis=1).astype(jnp.int32)
            width = min(4, ex.shape[1])
            task_width = jnp.minimum(jnp.maximum(count, 1), width)
            idx = order[rows, jnp.mod(rows, task_width)]
            tx, ty, tz = ex[rows, idx], ey[rows, idx], ez[rows, idx]
            selected_threat = threat_score[rows, idx]
            has_enemy = count > 0

        lim_x, lim_y, z_max = self.env.limits
        slot = (rows.astype(jnp.float32) + 0.5) / jnp.maximum(float(n), 1.0) - 0.5
        toward_center = jnp.where(flag_x < 0.5 * lim_x, 1.0, -1.0)
        reserve = (rows % 4) == 0
        depth = jnp.where(reserve, 0.08 * lim_x, 0.20 * lim_x)
        anchor_x = jnp.clip(flag_x + toward_center * depth, 2.0, lim_x - 2.0)
        anchor_y = jnp.clip(flag_y + slot * 0.55 * lim_y, 2.0, lim_y - 2.0)
        anchor_z = jnp.clip(flag_z + slot * 2.0, 2.0, 0.85 * z_max)

        engage_radius = jnp.where(reserve, 0.20 * lim_x, 0.68 * lim_x)
        engage = has_enemy & (selected_threat < engage_radius)
        target_x = jnp.where(engage, 0.72 * tx + 0.28 * flag_x, anchor_x)
        target_y = jnp.where(engage, 0.72 * ty + 0.28 * flag_y, anchor_y)
        target_z = jnp.where(
            engage,
            tz + jnp.where((rows % 2) == 0, 0.7, -0.7),
            anchor_z,
        )
        heading = _wrap_pi(jnp.arctan2(target_y - ego_y, target_x - ego_x))
        speed = jnp.where(engage, 440.0, 255.0).astype(jnp.float32)
        heading, speed, target_z = self._missile_defense(
            observation, heading, speed, target_z, ego_z
        )
        flight = self._finalize_flight(
            heading,
            speed,
            target_z,
            ego_x,
            ego_y,
            ego_z,
            context.alive,
            self._local_deconfliction_bias(context),
        )
        assigned = (
            tx,
            ty,
            tz,
            jnp.sqrt((tx - ego_x) ** 2 + (ty - ego_y) ** 2 + (tz - ego_z) ** 2),
            has_enemy,
            idx,
        )
        return (
            self._augment_fire(flight, observation, action_mask, step, assigned, context=context),
            policy_state,
        )

    def act(self, params, policy_state, observation, action_mask, done, step, key):
        del params, done, key
        if self.team_id == 0:
            return self._attacker(policy_state, observation, action_mask, step)
        return self._defender(policy_state, observation, action_mask, step)


def make_heuristic_policy(env: Any, team_id: int):
    """Return the canonical reference heuristic for an AeroJAX combat environment."""
    from aerojax.bvr_ctf_env import AeroJAXBVRCaptureFlag
    from aerojax.bvr_env import AeroJAXBVR
    from aerojax.wvr_env import AeroJAXWVR

    if isinstance(env, AeroJAXBVRCaptureFlag):
        return CTFHeuristicPolicy(env, team_id)
    if isinstance(env, AeroJAXBVR):
        return BVRHeuristicPolicy(env, team_id)
    if isinstance(env, AeroJAXWVR):
        return WVRHeuristicPolicy(env, team_id)
    raise TypeError(f"No reference heuristic is defined for {type(env).__name__}.")
