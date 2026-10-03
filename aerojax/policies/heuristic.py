"""Observation-limited reference heuristics shipped with AeroJAX.

The canonical scripted opponents use each controlled team's AeroJAX observation,
public action-availability mask, and static team-local row/role metadata. They never
read hidden opponent state or other dynamic information unavailable to the team.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from aerojax.locality import stable_smallest_k_indices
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
    right: jax.Array
    up: jax.Array
    world_dx: jax.Array
    world_dy: jax.Array
    world_dz: jax.Array
    seen: jax.Array
    teammate: jax.Array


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

        self.deconflict_radius_km = 1.0
        self.deconflict_push_km = 0.6

        # Tactical cadence is formation-level discipline; physical launch spacing is
        # separately enforced by AeroJAX's missile launch cooldown.
        self.fire_interval = max(int(getattr(env, "missile_launch_cooldown_steps", 25)), 1)
        self.fire_range_frac = 0.70
        self.fire_no_escape_frac = 0.45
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

    @staticmethod
    def _basis_from_attitude(
        heading: jax.Array, pitch: jax.Array, roll: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return body-frame basis vectors in world coordinates."""
        cp, sp = jnp.cos(pitch), jnp.sin(pitch)
        ch, sh = jnp.cos(heading), jnp.sin(heading)
        cr, sr = jnp.cos(roll), jnp.sin(roll)

        forward = jnp.stack([cp * ch, cp * sh, sp], axis=1)
        world_up = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
        right0 = jnp.cross(world_up, forward)
        norm = jnp.linalg.norm(right0, axis=1, keepdims=True)
        fallback = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32), forward.shape)
        right0 = jnp.where(norm > 1e-6, right0 / jnp.maximum(norm, 1e-6), fallback)
        up0 = jnp.cross(forward, right0)
        right = cr[:, None] * right0 - sr[:, None] * up0
        up = sr[:, None] * right0 + cr[:, None] * up0
        return forward, right, up

    def _decode_observation(self, obs: jax.Array) -> _ObservationContext:
        """Decode ego state and bounded local contacts once for the policy hot path."""
        env = self.env
        ego_x, ego_y, ego_z, heading, speed, fpa, pitch, roll, alive = self._ego(obs)
        forward, right, up = self._basis_from_attitude(heading, pitch, roll)

        starts = jnp.arange(1, env.max_agent_in_vec_obs) * self._row_width
        seen = obs[:, starts] > 0.5
        teammate = obs[:, starts + 1] > 0.5
        rel_x = obs[:, starts + 2] * env.limits[0]
        rel_y = obs[:, starts + 3] * env.limits[1]
        rel_z = obs[:, starts + 4] * env.limits[2]

        world_dx = rel_x * forward[:, :1] + rel_y * right[:, :1] + rel_z * up[:, :1]
        world_dy = rel_x * forward[:, 1:2] + rel_y * right[:, 1:2] + rel_z * up[:, 1:2]
        world_dz = rel_x * forward[:, 2:3] + rel_y * right[:, 2:3] + rel_z * up[:, 2:3]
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
            right,
            up,
            world_dx,
            world_dy,
            world_dz,
            seen,
            teammate,
        )

    @staticmethod
    def _enemy_data(
        context: _ObservationContext,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return only hostile contacts from an already-decoded local observation."""
        hostile = context.seen & (~context.teammate)
        return (
            context.ego_x,
            context.ego_y,
            context.ego_z,
            context.ego_x[:, None] + context.world_dx,
            context.ego_y[:, None] + context.world_dy,
            context.ego_z[:, None] + context.world_dz,
            hostile.astype(jnp.float32),
        )

    def _local_deconfliction_bias(self, context: _ObservationContext) -> jax.Array:
        """Compute bounded teammate separation using only locally observed contacts.

        This is deliberately O(N*K), where K is the fixed contact capacity. It avoids
        the old all-own-team scan and therefore neither leaks hidden teammate state nor
        grows quadratically with team population.
        """
        dxy = jnp.sqrt(context.world_dx * context.world_dx + context.world_dy * context.world_dy)
        proximity = jnp.clip(1.0 - dxy / jnp.maximum(self.deconflict_radius_km, 1e-6), 0.0, 1.0)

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
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Spread shooters over at most their four nearest visible hostiles."""
        n = ego_x.shape[0]
        if enemy_x.shape[1] == 0:
            return (
                ego_x,
                ego_y,
                ego_z,
                jnp.full((n,), jnp.inf, dtype=jnp.float32),
                jnp.zeros((n,), dtype=jnp.bool_),
            )
        dx = enemy_x - ego_x[:, None]
        dy = enemy_y - ego_y[:, None]
        dz = enemy_z - ego_z[:, None]
        dist_sq = dx * dx + dy * dy + dz * dz
        valid = enemy_mask > 0.5
        masked = jnp.where(valid, dist_sq, jnp.inf)
        width = min(4, enemy_x.shape[1])
        order = stable_smallest_k_indices(masked, width)
        count = jnp.sum(valid, axis=1).astype(jnp.int32)
        rows = jnp.arange(n)
        task_width = jnp.minimum(jnp.maximum(count, 1), width)
        idx = order[rows, jnp.mod(rows, task_width)]
        return (
            enemy_x[rows, idx],
            enemy_y[rows, idx],
            enemy_z[rows, idx],
            jnp.sqrt(masked[rows, idx]),
            count > 0,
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
        rows = jnp.arange(obs.shape[0])
        side = jnp.where((rows % 2) == 0, 1.0, -1.0)
        notch = _wrap_pi(bearing + side * 0.5 * jnp.pi)
        defensive_altitude = jnp.clip(ego_z - 1.5, 1.5, 0.80 * self.env.limits[2])
        return (
            jnp.where(defend, notch, heading),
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
        # BVR firing follows the simulator's advertised own-file target. The
        # steering objective may differ (for example the defended CTF flag).
        target_x, target_y, target_z, target_range, has_target = self._fire_control_target(
            obs, context
        )
        tx, ty, tz = target_x - ego_x, target_y - ego_y, target_z - ego_z

        horizontal = speed * jnp.cos(fpa)
        vx = horizontal * jnp.cos(heading)
        vy = horizontal * jnp.sin(heading)
        vz = speed * jnp.sin(fpa)
        denom = jnp.maximum(speed, 1e-6)
        los_norm = jnp.maximum(target_range, 1e-6)
        cos_aspect = (tx * vx / denom + ty * vy / denom + tz * vz / denom) / los_norm

        launch_range = jnp.sqrt(self.env.missile_launch_max_range_sq)
        in_envelope = (target_range < self.fire_range_frac * launch_range) & (
            (cos_aspect >= self.fire_cone_cos)
            | (target_range < self.fire_no_escape_frac * launch_range)
        )
        rows = jnp.arange(obs.shape[0])
        phase = (rows * self.fire_stagger) % self.fire_interval
        cadence = ((step - phase) % self.fire_interval) == 0
        fire_slot = self.env.action_spec.slot("fire")
        want_fire = has_target & in_envelope & cadence & action_mask[:, fire_slot]
        fire = jnp.where(want_fire, 1.0, 0.0).astype(jnp.float32)
        return jnp.concatenate([flight, fire[:, None]], axis=1)

    def _fire_control_target(
        self, obs: jax.Array, context: _ObservationContext
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Decode the marked firing contact using only actor-visible observations."""
        if self.env.max_agent_in_vec_obs <= 1:
            return (
                context.ego_x,
                context.ego_y,
                context.ego_z,
                jnp.full_like(context.ego_x, jnp.inf),
                jnp.zeros_like(context.alive),
            )
        start = (
            self.env.obs_var_shared_count
            + self.env.obs_var_ego_count
            + self.env.obs_var_bvr_ego_count
            + self.env.obs_var_inbound_missile_count
        )
        metadata = obs[:, start : start + self.env.obs_var_bvr_contact_count].reshape(
            obs.shape[0], self.env.max_agent_in_vec_obs - 1, 4
        )
        marked = metadata[..., 3] > 0.5
        slot = jnp.argmax(marked, axis=1)
        rows = jnp.arange(obs.shape[0])
        dx = context.world_dx[rows, slot]
        dy = context.world_dy[rows, slot]
        dz = context.world_dz[rows, slot]
        return (
            context.ego_x + dx,
            context.ego_y + dy,
            context.ego_z + dz,
            jnp.sqrt(dx * dx + dy * dy + dz * dz),
            jnp.any(marked, axis=1),
        )


class WVRHeuristicPolicy(_ReferenceHeuristic):
    """Observation-limited bracket-and-pursuit WVR reference policy."""

    def act(self, params, policy_state, observation, action_mask, done, step, key):
        del params, action_mask, done, step, key
        context = self._decode_observation(observation)
        enemy_data = self._enemy_data(context)
        ego_x, ego_y, ego_z, *_ = enemy_data
        tx, ty, tz, target_range, has_enemy = self._assigned_enemy(*enemy_data)
        lim_x, lim_y, z_max = self.env.limits
        tx = jnp.where(has_enemy, tx, 0.5 * lim_x)
        ty = jnp.where(has_enemy, ty, 0.5 * lim_y)
        tz = jnp.where(has_enemy, tz, 0.5 * z_max)
        target_range = jnp.where(has_enemy, target_range, jnp.inf)

        rows = jnp.arange(observation.shape[0])
        side = jnp.where((rows % 2) == 0, 1.0, -1.0)
        los = _wrap_pi(jnp.arctan2(ty - ego_y, tx - ego_x))
        bracket_weight = jnp.clip(
            (target_range - 0.75 * jnp.sqrt(self.env.damage_range_sq[0, 0])) / 5.0,
            0.0,
            1.0,
        )
        n_scale = jnp.sqrt(4.0 / jnp.maximum(float(observation.shape[0]), 4.0))
        heading = _wrap_pi(los + side * jnp.deg2rad(25.0) * n_scale * bracket_weight)
        action = self._finalize_flight(
            heading,
            jnp.full_like(heading, 290.0),
            tz + side * 0.45,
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
        tx, ty, tz, target_range, has_enemy = assigned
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
        drag = target_range < 0.34 * launch_range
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
            self._augment_fire(flight, observation, action_mask, step, context=context),
            policy_state,
        )


class CTFHeuristicPolicy(BVRHeuristicPolicy):
    """Role-aware CTF reference policy: team 0 attacks; team 1 defends."""

    def _flag_center(
        self, obs: jax.Array, context: _ObservationContext
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        start = (
            self.env.obs_var_shared_count
            + self.env.obs_var_ego_count
            + self.env.obs_var_bvr_ego_count
            + self.env.obs_var_inbound_missile_count
            + self.env.obs_var_bvr_contact_count
        )
        ctf = obs[:, start : start + self.env.obs_var_ctf_ego_count]
        bx = ctf[:, 2] * self.env.limits[0]
        by = ctf[:, 3] * self.env.limits[1]
        bz = ctf[:, 4] * self.env.limits[2]
        dx = bx * context.forward[:, 0] + by * context.right[:, 0] + bz * context.up[:, 0]
        dy = bx * context.forward[:, 1] + by * context.right[:, 1] + bz * context.up[:, 1]
        dz = bx * context.forward[:, 2] + by * context.right[:, 2] + bz * context.up[:, 2]
        return context.ego_x + dx, context.ego_y + dy, context.ego_z + dz

    def _attacker(self, policy_state, observation, action_mask, step):
        context = self._decode_observation(observation)
        enemy_data = self._enemy_data(context)
        ego_x, ego_y, ego_z, *_ = enemy_data
        flag_x, flag_y, flag_z = self._flag_center(observation, context)
        heading = _wrap_pi(jnp.arctan2(flag_y - ego_y, flag_x - ego_x))
        speed = jnp.full_like(heading, 360.0)
        heading, speed, altitude = self._missile_defense(observation, heading, speed, flag_z, ego_z)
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
            self._augment_fire(flight, observation, action_mask, step, context=context),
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
        else:
            threat_distance = jnp.sqrt((ex - flag_x[:, None]) ** 2 + (ey - flag_y[:, None]) ** 2)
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

        engage_radius = jnp.where(reserve, 0.45 * lim_x, 0.68 * lim_x)
        engage = has_enemy & (selected_threat < engage_radius)
        target_x = jnp.where(engage, 0.72 * tx + 0.28 * flag_x, anchor_x)
        target_y = jnp.where(engage, 0.72 * ty + 0.28 * flag_y, anchor_y)
        target_z = jnp.where(
            engage,
            tz + jnp.where((rows % 2) == 0, 0.7, -0.7),
            anchor_z,
        )
        heading = _wrap_pi(jnp.arctan2(target_y - ego_y, target_x - ego_x))
        speed = jnp.where(engage, 345.0, 255.0).astype(jnp.float32)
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
        return (
            self._augment_fire(flight, observation, action_mask, step, context=context),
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
