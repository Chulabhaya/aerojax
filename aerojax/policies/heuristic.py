"""Deterministic tactical controllers for the setpoint flight model."""

import jax
import jax.numpy as jnp

from aerojax.aerojax_env import AeroJAX


def _wrap_to_pi(angle: jax.Array) -> jax.Array:
    """Wrap angles to [-pi, pi)."""
    return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


def _boundary_repulsion(
    x: jax.Array, y: jax.Array, z: jax.Array, limits: tuple[float, float, float]
) -> tuple[jax.Array, jax.Array]:
    """Return horizontal and vertical repulsion within 15% of arena boundaries.

    Cubic strength is zero away from the boundary, one at the boundary, and can
    exceed one outside the arena.
    """
    lim_x, lim_y, z_max = limits
    boundary_threshold = 0.15

    def repulsion(distance):
        normalized_dist = (boundary_threshold - distance) / boundary_threshold
        linear_repulsion = jnp.maximum(0.0, normalized_dist)
        return linear_repulsion**3

    x_min = repulsion(x / lim_x)
    x_max = repulsion((lim_x - x) / lim_x)
    y_min = repulsion(y / lim_y)
    y_max = repulsion((lim_y - y) / lim_y)
    z_min = repulsion(z / z_max)
    z_max_repulsion = repulsion((z_max - z) / z_max)
    horizontal = jnp.maximum(jnp.maximum(x_min, x_max), jnp.maximum(y_min, y_max))
    vertical = jnp.maximum(z_min, z_max_repulsion)
    return horizontal, vertical


class HeuristicPolicy:
    """Alternate pursuit and flanking, with boundary avoidance.

    Both methods return ``[heading, speed, altitude]`` commands in ``[-1, 1]``.
    Enable the receiving team's heuristic flight model before applying them.
    """

    def __init__(self, env: AeroJAX):
        self._env = env

    def privileged_action(
        self,
        observation: jax.Array,
        step: int | jax.Array,
        own_aircraft: dict[str, jax.Array],
        enemy_aircraft: dict[str, jax.Array],
    ) -> jax.Array:
        """Choose targets from full enemy positions and alive flags.

        ``observation`` supplies own positions. Aircraft dictionaries are sliced to
        each team; ``step`` advances the flanking phase. Dead own aircraft receive
        zero commands. The result has shape ``(team_size, 3)`` and float32 dtype.
        """
        dtype = jnp.float32
        num_agents = observation.shape[0]

        lim_x, lim_y, z_max = self._env.limits

        # Observation indices: 2=x/lim_x, 3=y/lim_y, 4=z/z_max
        agent_x = observation[:, 2] * lim_x
        agent_y = observation[:, 3] * lim_y
        agent_z = observation[:, 4] * z_max

        enemy_x = enemy_aircraft["x"]
        enemy_y = enemy_aircraft["y"]
        enemy_z = enemy_aircraft["z"]
        enemy_alive = enemy_aircraft["alive"]

        own_alive = own_aircraft["alive"]

        # Shape: (num_agents, num_enemies)
        dx = enemy_x[None, :] - agent_x[:, None]
        dy = enemy_y[None, :] - agent_y[:, None]
        dz = enemy_z[None, :] - agent_z[:, None]
        distances = jnp.sqrt(dx**2 + dy**2 + dz**2)

        # Mask out dead enemies with large distance
        distances = jnp.where(enemy_alive[None, :], distances, 1e6)

        nearest_enemy_idx = jnp.argmin(distances, axis=1)
        nearest_enemy_x = enemy_x[nearest_enemy_idx]
        nearest_enemy_y = enemy_y[nearest_enemy_idx]
        nearest_enemy_z = enemy_z[nearest_enemy_idx]

        num_alive_enemies = jnp.maximum(jnp.sum(enemy_alive), 1.0)
        enemy_centroid_x = jnp.sum(enemy_x * enemy_alive) / num_alive_enemies
        enemy_centroid_y = jnp.sum(enemy_y * enemy_alive) / num_alive_enemies
        enemy_centroid_z = jnp.sum(enemy_z * enemy_alive) / num_alive_enemies

        agent_indices = jnp.arange(num_agents)
        # Even roster rows pursue; odd rows flank around the enemy centroid.
        is_group1 = agent_indices % 2 == 0

        pursuit_heading = _wrap_to_pi(
            jnp.arctan2(nearest_enemy_y - agent_y, nearest_enemy_x - agent_x)
        )
        pursuit_speed = jnp.asarray(200.0, dtype=dtype)  # m/s
        pursuit_altitude = nearest_enemy_z + 0.5

        to_centroid_angle = jnp.arctan2(enemy_centroid_y - agent_y, enemy_centroid_x - agent_x)
        # Sweep the flanking offset around a perpendicular heading.
        flank_offset = jnp.pi / 2.0 + jnp.pi / 4.0 * jnp.sin(step * 0.03)
        flank_heading = _wrap_to_pi(to_centroid_angle + flank_offset)
        flank_speed = jnp.asarray(180.0, dtype=dtype)  # m/s
        flank_altitude = enemy_centroid_z + 1.5 * jnp.cos(step * 0.03)

        heading_rad = jnp.where(is_group1, pursuit_heading, flank_heading)
        speed_values = jnp.where(is_group1, pursuit_speed, flank_speed)
        altitude_values = jnp.where(is_group1, pursuit_altitude, flank_altitude)

        actions = self._flight_commands(
            agent_x, agent_y, agent_z, heading_rad, speed_values, altitude_values
        )

        return jnp.where(own_alive[:, None], actions, 0.0)

    def observation_action(self, observation: jax.Array, step: int | jax.Array) -> jax.Array:
        """Choose targets using sensed contacts, falling back to the map centre.

        Contact positions are transformed from the ego body frame to world axes.
        ``step`` advances the flanking phase. The result has shape
        ``(team_size, 3)`` and float32 dtype.
        """
        dtype = jnp.float32
        num_agents = observation.shape[0]

        lim_x, lim_y, z_max = self._env.limits

        # Aircraft slots contain eight kinematic/contact features and one-hot type IDs.
        obs_per_agent = 8 + self._env._num_agent_types
        max_agents_in_obs = self._env.max_agent_in_vec_obs

        # The ego slot comes first and stores absolute normalized position and heading.
        ego_x = observation[:, 2] * lim_x
        ego_y = observation[:, 3] * lim_y
        ego_z = observation[:, 4] * z_max
        ego_heading = observation[:, 5] * jnp.pi

        # Four ego attitude features follow the aircraft slots, before optional features.
        ego_obs_start = max_agents_in_obs * obs_per_agent
        ego_pitch_norm = observation[:, ego_obs_start + 2]
        ego_roll_norm = observation[:, ego_obs_start + 3]

        ego_pitch = (
            ego_pitch_norm * (self._env.pitch_angle_max - self._env.pitch_angle_min)
            + self._env.pitch_angle_min
        )
        ego_roll = ego_roll_norm * (self._env.roll_max - self._env.roll_min) + self._env.roll_min

        cos_pitch = jnp.cos(ego_pitch)
        sin_pitch = jnp.sin(ego_pitch)
        cos_heading = jnp.cos(ego_heading)
        sin_heading = jnp.sin(ego_heading)
        cos_roll = jnp.cos(ego_roll)
        sin_roll = jnp.sin(ego_roll)

        # Body-frame basis vectors have shape (team_size, 3).
        forward = jnp.stack([cos_pitch * cos_heading, cos_pitch * sin_heading, sin_pitch], axis=1)

        # Construct horizontal lateral axes, then apply the aircraft's roll.
        world_up = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
        right_horizontal = jnp.cross(world_up, forward)
        right_horizontal_norm = jnp.linalg.norm(right_horizontal, axis=1, keepdims=True)
        right_horizontal = jnp.where(
            right_horizontal_norm > 1e-6,
            right_horizontal / right_horizontal_norm,
            jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
        )
        up_horizontal = jnp.cross(forward, right_horizontal)

        # Apply roll rotation: [right; up] = R(roll) * [right_h; up_h]
        right = cos_roll[:, None] * right_horizontal - sin_roll[:, None] * up_horizontal
        up = sin_roll[:, None] * right_horizontal + cos_roll[:, None] * up_horizontal

        # Contact arrays have shape (team_size, max_agents_in_obs - 1), excluding ego.
        slot_indices = jnp.arange(1, max_agents_in_obs)
        slot_starts = slot_indices * obs_per_agent

        seen = observation[:, slot_starts + 0]
        is_teammate = observation[:, slot_starts + 1]
        rel_x_norm = observation[:, slot_starts + 2]
        rel_y_norm = observation[:, slot_starts + 3]
        rel_z_norm = observation[:, slot_starts + 4]

        # Denormalize relative positions (in body frame)
        rel_x = rel_x_norm * lim_x
        rel_y = rel_y_norm * lim_y
        rel_z = rel_z_norm * z_max

        # Rotate body-relative contacts into world coordinates for each observer.
        world_dx = rel_x * forward[:, 0:1] + rel_y * right[:, 0:1] + rel_z * up[:, 0:1]
        world_dy = rel_x * forward[:, 1:2] + rel_y * right[:, 1:2] + rel_z * up[:, 1:2]
        world_dz = rel_x * forward[:, 2:3] + rel_y * right[:, 2:3] + rel_z * up[:, 2:3]

        detected_enemies_x = ego_x[:, None] + world_dx
        detected_enemies_y = ego_y[:, None] + world_dy
        detected_enemies_z = ego_z[:, None] + world_dz

        detected_enemies_mask = seen * (1.0 - is_teammate)

        dx = detected_enemies_x - ego_x[:, None]
        dy = detected_enemies_y - ego_y[:, None]
        dz = detected_enemies_z - ego_z[:, None]
        distances = jnp.sqrt(dx**2 + dy**2 + dz**2)

        # Mask out undetected enemies with large distance
        distances = jnp.where(detected_enemies_mask > 0.5, distances, 1e6)

        nearest_enemy_idx = jnp.argmin(distances, axis=1)
        nearest_enemy_x = detected_enemies_x[jnp.arange(num_agents), nearest_enemy_idx]
        nearest_enemy_y = detected_enemies_y[jnp.arange(num_agents), nearest_enemy_idx]
        nearest_enemy_z = detected_enemies_z[jnp.arange(num_agents), nearest_enemy_idx]
        has_detected_enemy = jnp.min(distances, axis=1) < 1e5

        num_detected_per_agent = jnp.sum(detected_enemies_mask, axis=1)
        num_detected_per_agent = jnp.maximum(num_detected_per_agent, 1.0)  # Avoid division by zero
        enemy_centroid_x = (
            jnp.sum(detected_enemies_x * detected_enemies_mask, axis=1) / num_detected_per_agent
        )
        enemy_centroid_y = (
            jnp.sum(detected_enemies_y * detected_enemies_mask, axis=1) / num_detected_per_agent
        )
        enemy_centroid_z = (
            jnp.sum(detected_enemies_z * detected_enemies_mask, axis=1) / num_detected_per_agent
        )

        # With no sensed enemies, search towards the map centre.
        center_x = lim_x * 0.5
        center_y = lim_y * 0.5
        center_z = z_max * 0.5

        nearest_enemy_x = jnp.where(has_detected_enemy, nearest_enemy_x, center_x)
        nearest_enemy_y = jnp.where(has_detected_enemy, nearest_enemy_y, center_y)
        nearest_enemy_z = jnp.where(has_detected_enemy, nearest_enemy_z, center_z)
        enemy_centroid_x = jnp.where(has_detected_enemy, enemy_centroid_x, center_x)
        enemy_centroid_y = jnp.where(has_detected_enemy, enemy_centroid_y, center_y)
        enemy_centroid_z = jnp.where(has_detected_enemy, enemy_centroid_z, center_z)

        agent_indices = jnp.arange(num_agents)
        is_group1 = agent_indices % 2 == 0

        pursuit_heading = _wrap_to_pi(jnp.arctan2(nearest_enemy_y - ego_y, nearest_enemy_x - ego_x))
        pursuit_speed = jnp.asarray(200.0, dtype=dtype)  # m/s
        pursuit_altitude = nearest_enemy_z + 0.5

        to_centroid_angle = jnp.arctan2(enemy_centroid_y - ego_y, enemy_centroid_x - ego_x)
        flank_offset = jnp.pi / 2.0 + jnp.pi / 4.0 * jnp.sin(step * 0.03)
        flank_heading = _wrap_to_pi(to_centroid_angle + flank_offset)
        flank_speed = jnp.asarray(180.0, dtype=dtype)  # m/s
        flank_altitude = enemy_centroid_z + 1.5 * jnp.cos(step * 0.03)

        heading_rad = jnp.where(is_group1, pursuit_heading, flank_heading)
        speed_values = jnp.where(is_group1, pursuit_speed, flank_speed)
        altitude_values = jnp.where(is_group1, pursuit_altitude, flank_altitude)

        return self._flight_commands(
            ego_x, ego_y, ego_z, heading_rad, speed_values, altitude_values
        )

    def _flight_commands(
        self,
        agent_x: jax.Array,
        agent_y: jax.Array,
        agent_z: jax.Array,
        heading_rad: jax.Array,
        speed_values: jax.Array,
        altitude_values: jax.Array,
    ) -> jax.Array:
        """Blend boundary avoidance into tactics and normalize flight setpoints."""
        dtype = jnp.float32
        lim_x, lim_y, z_max = self._env.limits
        v_min, v_max = self._env.v_min, self._env.v_max

        max_horizontal_repulsion, max_vertical_repulsion = _boundary_repulsion(
            agent_x, agent_y, agent_z, self._env.limits
        )

        center_x, center_y = lim_x * 0.5, lim_y * 0.5
        to_center_heading = _wrap_to_pi(jnp.arctan2(center_y - agent_y, center_x - agent_x))

        # Exponential weights emphasize boundary avoidance near the arena edges.
        blend_weight = 1.0 - jnp.exp(-6.0 * max_horizontal_repulsion)

        heading_rad = _wrap_to_pi(
            (1.0 - blend_weight) * heading_rad + blend_weight * to_center_heading
        )

        # Slow near walls to allow tighter turns.
        boundary_speed_factor = 1.0 - 0.7 * max_horizontal_repulsion
        speed_values = speed_values * boundary_speed_factor

        # Blend towards mid-altitude near the floor or ceiling.
        safe_altitude = z_max * 0.5
        altitude_blend = 1.0 - jnp.exp(-6.0 * max_vertical_repulsion)
        altitude_values = (1.0 - altitude_blend) * altitude_values + altitude_blend * safe_altitude

        heading_norm = (heading_rad / jnp.pi).astype(dtype)

        speed_norm = (
            2.0 * jnp.clip((speed_values - v_min) / jnp.maximum(v_max - v_min, 1e-6), 0.0, 1.0)
            - 1.0
        )

        altitude_values = jnp.clip(altitude_values, 0.0, z_max)
        altitude_norm = 2.0 * jnp.clip(altitude_values / jnp.maximum(z_max, 1e-6), 0.0, 1.0) - 1.0

        return jnp.stack([heading_norm, speed_norm, altitude_norm], axis=1).astype(dtype)
