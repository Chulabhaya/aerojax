# Copyright 2022 InstaDeep Ltd. All rights reserved.
# Extracted from the MARS submission Mava adapter, 2026.
# SPDX-License-Identifier: Apache-2.0

"""Unmodified observation-based and privileged scripted action calculations."""

import jax
import jax.numpy as jnp

from aerojax.aerojax_env import AeroJAX


class PaperHeuristic:
    """Original scripted controller; pair it with the environment's heuristic flight model.

    ``observation_action`` is the opponent used by the paper's dogfight benchmarks.
    ``privileged_action`` is the original full-state alternative. Both accept the
    submission's ``(key, observation, spawn_xyz, step, own_state, enemy_state)`` inputs.
    """

    def __init__(self, env: AeroJAX):
        self._env = env

    def privileged_action(
        self,
        key: jax.Array,
        obs: jax.Array,
        home_xyz: jax.Array,
        t_step: int,
        state_own_team: tuple[dict, dict],
        state_enemy_team: tuple[dict, dict],
    ) -> jax.Array:
        """Generate coordinated heuristic actions with group tactics.

        Agents split into groups with different behaviors:
        - Group 1 (odd indices): Aggressive pursuit of nearest enemy
        - Group 2 (even indices): Flanking maneuver around enemy positions

        Args:
        ----
            key: Random key for stochastic behaviors.
            obs: Agent observations (N, obs_dim).
            home_xyz: Spawn positions [x, y, z] in km for each agent (N, 3).
            t_step: Current timestep.
            state_own_team: State information for the team using this heuristic.
            state_enemy_team: State information for the enemy team.

        Returns:
        -------
            Actions as [heading, speed, altitude] normalized to [-1,1]^3.

        """
        dtype = jnp.float32
        num_agents = obs.shape[0]

        # Get environment limits
        lim_x, lim_y, z_max = self._env.limits
        v_min, v_max = self._env.v_min, self._env.v_max

        # Extract current agent positions from observations
        # Observation indices: 2=x/lim_x, 3=y/lim_y, 4=z/z_max
        agent_x = obs[:, 2] * lim_x
        agent_y = obs[:, 3] * lim_y
        agent_z = obs[:, 4] * z_max

        # Extract enemy positions and alive status
        enemy_x = state_enemy_team[0]["x"]
        enemy_y = state_enemy_team[0]["y"]
        enemy_z = state_enemy_team[0]["z"]
        enemy_alive = state_enemy_team[0]["alive"]

        # Extract own team alive status
        own_alive = state_own_team[0]["alive"]

        # Helper function to wrap angles to [-pi, pi]
        def wrap_to_pi(angle):
            return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

        # Calculate distances to all enemies for each agent
        # Shape: (num_agents, num_enemies)
        dx = enemy_x[None, :] - agent_x[:, None]
        dy = enemy_y[None, :] - agent_y[:, None]
        dz = enemy_z[None, :] - agent_z[:, None]
        distances = jnp.sqrt(dx**2 + dy**2 + dz**2)

        # Mask out dead enemies with large distance
        distances = jnp.where(enemy_alive[None, :], distances, 1e6)

        # Find nearest enemy for each agent
        nearest_enemy_idx = jnp.argmin(distances, axis=1)
        nearest_enemy_x = enemy_x[nearest_enemy_idx]
        nearest_enemy_y = enemy_y[nearest_enemy_idx]
        nearest_enemy_z = enemy_z[nearest_enemy_idx]

        # Calculate centroid of alive enemies for flanking
        num_alive_enemies = jnp.maximum(jnp.sum(enemy_alive), 1.0)
        enemy_centroid_x = jnp.sum(enemy_x * enemy_alive) / num_alive_enemies
        enemy_centroid_y = jnp.sum(enemy_y * enemy_alive) / num_alive_enemies
        enemy_centroid_z = jnp.sum(enemy_z * enemy_alive) / num_alive_enemies

        # Determine group membership (alternating assignment)
        agent_indices = jnp.arange(num_agents)
        is_group1 = agent_indices % 2 == 0  # Aggressive pursuers

        # GROUP 1: Aggressive pursuit - head directly toward nearest enemy
        pursuit_heading = wrap_to_pi(
            jnp.arctan2(nearest_enemy_y - agent_y, nearest_enemy_x - agent_x)
        )
        pursuit_speed = jnp.asarray(200.0, dtype=dtype)  # High speed
        pursuit_altitude = nearest_enemy_z + 0.5  # Slight altitude advantage

        # GROUP 2: Flanking maneuver - circle widely around enemy centroid
        # Calculate angle toward centroid
        to_centroid_angle = jnp.arctan2(enemy_centroid_y - agent_y, enemy_centroid_x - agent_x)
        # Add large perpendicular offset to create wide circling motion
        # Base offset of π/2 makes them fly perpendicular to centroid, oscillation varies it
        flank_offset = jnp.pi / 2.0 + jnp.pi / 4.0 * jnp.sin(t_step * 0.03)
        flank_heading = wrap_to_pi(to_centroid_angle + flank_offset)
        flank_speed = jnp.asarray(180.0, dtype=dtype)  # Moderate speed
        # Alternate altitude to create 3D flanking
        flank_altitude = enemy_centroid_z + 1.5 * jnp.cos(t_step * 0.03)

        # Combine behaviors based on group membership
        heading_rad = jnp.where(is_group1, pursuit_heading, flank_heading)
        speed_values = jnp.where(is_group1, pursuit_speed, flank_speed)
        altitude_values = jnp.where(is_group1, pursuit_altitude, flank_altitude)

        # === BOUNDARY AVOIDANCE (HIGHEST PRIORITY) ===
        # Define boundary threshold - increased for safety margin
        boundary_threshold = 0.15  # Start avoiding when within 30% of boundary

        # Calculate distances to boundaries (normalized to [0, 1])
        # Coordinate system is [0, lim_x] x [0, lim_y] x [0, z_max]
        dist_to_x_min = agent_x / lim_x  # distance from x=0
        dist_to_x_max = (lim_x - agent_x) / lim_x  # distance from x=lim_x
        dist_to_y_min = agent_y / lim_y  # distance from y=0
        dist_to_y_max = (lim_y - agent_y) / lim_y  # distance from y=lim_y
        dist_to_z_min = agent_z / z_max  # distance from z=0 (ground)
        dist_to_z_max = (z_max - agent_z) / z_max  # distance from z=z_max (ceiling)

        # Calculate repulsion strength with cubic scaling for very aggressive avoidance
        # Result: 0 = far from boundary, 1 = at boundary
        def calc_repulsion(dist_to_boundary: jax.Array) -> jax.Array:
            normalized_dist = (boundary_threshold - dist_to_boundary) / boundary_threshold
            linear_repulsion = jnp.maximum(0.0, normalized_dist)
            # Cubic scaling makes it extremely aggressive near boundaries
            return linear_repulsion**3

        repulsion_x_min = calc_repulsion(dist_to_x_min)
        repulsion_x_max = calc_repulsion(dist_to_x_max)
        repulsion_y_min = calc_repulsion(dist_to_y_min)
        repulsion_y_max = calc_repulsion(dist_to_y_max)
        repulsion_z_min = calc_repulsion(dist_to_z_min)
        repulsion_z_max = calc_repulsion(dist_to_z_max)

        # Find maximum repulsion from any boundary (most critical one)
        max_horizontal_repulsion = jnp.maximum(
            jnp.maximum(repulsion_x_min, repulsion_x_max),
            jnp.maximum(repulsion_y_min, repulsion_y_max),
        )
        max_vertical_repulsion = jnp.maximum(repulsion_z_min, repulsion_z_max)

        # Calculate direction toward map center (always safe)
        center_x, center_y = lim_x * 0.5, lim_y * 0.5  # Map center
        to_center_heading = wrap_to_pi(jnp.arctan2(center_y - agent_y, center_x - agent_x))

        # Use exponential scaling for blend weight to make boundary avoidance dominant
        # Even more aggressive: at 30% from boundary, this should kick in strongly
        blend_weight = 1.0 - jnp.exp(-6.0 * max_horizontal_repulsion)

        # Override tactical heading with center-seeking when near boundaries
        heading_rad = wrap_to_pi(
            (1.0 - blend_weight) * heading_rad + blend_weight * to_center_heading
        )

        # Reduce speed significantly when near boundaries to allow tighter turns
        boundary_speed_factor = 1.0 - 0.7 * max_horizontal_repulsion
        speed_values = speed_values * boundary_speed_factor

        # Override altitude with safe mid-level when near vertical boundaries
        safe_altitude = z_max * 0.5
        altitude_blend = 1.0 - jnp.exp(-6.0 * max_vertical_repulsion)
        altitude_values = (1.0 - altitude_blend) * altitude_values + altitude_blend * safe_altitude

        # Normalize heading to [-1, 1]
        heading_norm = (heading_rad / jnp.pi).astype(dtype)

        # Normalize speed to [-1, 1]
        speed_norm = (
            2.0 * jnp.clip((speed_values - v_min) / jnp.maximum(v_max - v_min, 1e-6), 0.0, 1.0)
            - 1.0
        )

        # Normalize altitude to [-1, 1]
        altitude_values = jnp.clip(altitude_values, 0.0, z_max)
        altitude_norm = 2.0 * jnp.clip(altitude_values / jnp.maximum(z_max, 1e-6), 0.0, 1.0) - 1.0

        # Pack into action vector
        actions = jnp.stack([heading_norm, speed_norm, altitude_norm], axis=1).astype(dtype)

        # If agent is dead, return zero action (though this shouldn't affect anything)
        actions = jnp.where(own_alive[:, None], actions, 0.0)

        return actions

    def observation_action(
        self,
        key: jax.Array,
        obs: jax.Array,
        home_xyz: jax.Array,
        t_step: int,
        state_own_team: tuple[dict, dict],
        state_enemy_team: tuple[dict, dict],
    ) -> jax.Array:
        """Generate coordinated heuristic actions using ONLY observation information.

        This version provides a fair comparison to learned policies by only using
        information available through partial observations (sensor detections).
        Unlike _heuristic_team_action, this does NOT use privileged state information.

        Key differences from privileged version:
        - Only sees detected enemies (subject to sensor cone and range limits)
        - Positions may be stale or incomplete
        - Must handle cases where no enemies are detected (falls back to flying toward map center)
        - Uses body-frame relative positions that need transformation

        Args:
        ----
            key: Random key for stochastic behaviors.
            obs: Agent observations (N, obs_dim) containing partial enemy information.
            t_step: Current timestep.

        Returns:
        -------
            Actions as [heading, speed, altitude] normalized to [-1,1]^3.
        """
        dtype = jnp.float32
        num_agents = obs.shape[0]

        # Get environment limits
        lim_x, lim_y, z_max = self._env.limits
        v_min, v_max = self._env.v_min, self._env.v_max

        # Parse observation structure
        # Each agent observation has: [seen, relative_team, x, y, z, heading, speed, health, type_onehot...]
        # The first agent (index 0) is always the ego agent itself
        obs_per_agent = 8 + self._env._num_agent_types  # 8 features + one-hot type encoding
        max_agents_in_obs = self._env.max_agent_in_vec_obs

        # Extract ego agent information from observations
        # Ego agent is always first in sorted observation (relative positions set to absolute)
        ego_x = obs[:, 2] * lim_x  # Absolute position for ego
        ego_y = obs[:, 3] * lim_y
        ego_z = obs[:, 4] * z_max
        ego_heading = obs[:, 5] * jnp.pi  # Absolute heading for ego

        # Extract ego agent's attitude for coordinate transformation
        # These come from the last 4 values of the observation (ego-specific features)
        ego_obs_start = max_agents_in_obs * obs_per_agent
        ego_pitch_norm = obs[:, ego_obs_start + 2]
        ego_roll_norm = obs[:, ego_obs_start + 3]

        # Denormalize ego attitude angles
        ego_pitch = (
            ego_pitch_norm * (self._env.pitch_angle_max - self._env.pitch_angle_min)
            + self._env.pitch_angle_min
        )
        ego_roll = ego_roll_norm * (self._env.roll_max - self._env.roll_min) + self._env.roll_min

        # Build rotation matrices for all agents (vectorized)
        # Shape: (num_agents, 3, 3) - one rotation matrix per agent
        cos_pitch = jnp.cos(ego_pitch)
        sin_pitch = jnp.sin(ego_pitch)
        cos_heading = jnp.cos(ego_heading)
        sin_heading = jnp.sin(ego_heading)
        cos_roll = jnp.cos(ego_roll)
        sin_roll = jnp.sin(ego_roll)

        # Construct body frame basis vectors for all agents
        # Forward vector (nose direction): (num_agents, 3)
        forward = jnp.stack([cos_pitch * cos_heading, cos_pitch * sin_heading, sin_pitch], axis=1)

        # Right vector (after applying roll)
        # Start with horizontal right (perpendicular to forward and world up)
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

        # Parse detected agents from observation vector (fully vectorized)
        # Extract all agent slots at once: skip first slot (ego), get slots 1 to max_agents_in_obs-1
        # Shape of indices to extract: (max_agents_in_obs - 1, obs_per_agent)
        slot_indices = jnp.arange(1, max_agents_in_obs)  # Skip ego agent at index 0
        slot_starts = slot_indices * obs_per_agent

        # Extract features for all slots and all agents simultaneously
        # seen: (num_agents, max_agents-1)
        seen = obs[:, slot_starts + 0]
        is_teammate = obs[:, slot_starts + 1]
        rel_x_norm = obs[:, slot_starts + 2]
        rel_y_norm = obs[:, slot_starts + 3]
        rel_z_norm = obs[:, slot_starts + 4]

        # Denormalize relative positions (in body frame)
        rel_x = rel_x_norm * lim_x  # (num_agents, max_agents-1)
        rel_y = rel_y_norm * lim_y
        rel_z = rel_z_norm * z_max

        # Transform from body frame to world frame (vectorized over all agents and all slots)
        # rel_x/y/z: (num_agents, max_agents-1)
        # forward/right/up: (num_agents, 3)
        # Result: (num_agents, max_agents-1)
        world_dx = rel_x * forward[:, 0:1] + rel_y * right[:, 0:1] + rel_z * up[:, 0:1]
        world_dy = rel_x * forward[:, 1:2] + rel_y * right[:, 1:2] + rel_z * up[:, 1:2]
        world_dz = rel_x * forward[:, 2:3] + rel_y * right[:, 2:3] + rel_z * up[:, 2:3]

        # Compute absolute world positions
        detected_enemies_x = ego_x[:, None] + world_dx  # (num_agents, max_agents-1)
        detected_enemies_y = ego_y[:, None] + world_dy
        detected_enemies_z = ego_z[:, None] + world_dz

        # Mark as valid enemy if seen AND not a teammate
        detected_enemies_mask = seen * (1.0 - is_teammate)  # (num_agents, max_agents-1)

        # Helper function to wrap angles to [-pi, pi]
        def wrap_to_pi(angle):
            return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

        # Calculate distances to detected enemies
        dx = detected_enemies_x - ego_x[:, None]
        dy = detected_enemies_y - ego_y[:, None]
        dz = detected_enemies_z - ego_z[:, None]
        distances = jnp.sqrt(dx**2 + dy**2 + dz**2)

        # Mask out undetected enemies with large distance
        distances = jnp.where(detected_enemies_mask > 0.5, distances, 1e6)

        # Find nearest detected enemy for each agent
        nearest_enemy_idx = jnp.argmin(distances, axis=1)
        nearest_enemy_x = detected_enemies_x[jnp.arange(num_agents), nearest_enemy_idx]
        nearest_enemy_y = detected_enemies_y[jnp.arange(num_agents), nearest_enemy_idx]
        nearest_enemy_z = detected_enemies_z[jnp.arange(num_agents), nearest_enemy_idx]
        has_detected_enemy = jnp.min(distances, axis=1) < 1e5  # Check if any enemy detected

        # Calculate centroid of detected enemies for flanking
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

        # Fallback: if no enemies detected, fly toward map center
        # This keeps agents active and increases chance of detection
        center_x = lim_x * 0.5
        center_y = lim_y * 0.5
        center_z = z_max * 0.5

        nearest_enemy_x = jnp.where(has_detected_enemy, nearest_enemy_x, center_x)
        nearest_enemy_y = jnp.where(has_detected_enemy, nearest_enemy_y, center_y)
        nearest_enemy_z = jnp.where(has_detected_enemy, nearest_enemy_z, center_z)
        enemy_centroid_x = jnp.where(has_detected_enemy, enemy_centroid_x, center_x)
        enemy_centroid_y = jnp.where(has_detected_enemy, enemy_centroid_y, center_y)
        enemy_centroid_z = jnp.where(has_detected_enemy, enemy_centroid_z, center_z)

        # Determine group membership (alternating assignment)
        agent_indices = jnp.arange(num_agents)
        is_group1 = agent_indices % 2 == 0  # Aggressive pursuers

        # GROUP 1: Aggressive pursuit - head directly toward nearest detected enemy
        pursuit_heading = wrap_to_pi(jnp.arctan2(nearest_enemy_y - ego_y, nearest_enemy_x - ego_x))
        pursuit_speed = jnp.asarray(200.0, dtype=dtype)  # High speed
        pursuit_altitude = nearest_enemy_z + 0.5  # Slight altitude advantage

        # GROUP 2: Flanking maneuver - circle widely around detected enemy centroid
        to_centroid_angle = jnp.arctan2(enemy_centroid_y - ego_y, enemy_centroid_x - ego_x)
        flank_offset = jnp.pi / 2.0 + jnp.pi / 4.0 * jnp.sin(t_step * 0.03)
        flank_heading = wrap_to_pi(to_centroid_angle + flank_offset)
        flank_speed = jnp.asarray(180.0, dtype=dtype)  # Moderate speed
        flank_altitude = enemy_centroid_z + 1.5 * jnp.cos(t_step * 0.03)

        # Combine behaviors based on group membership
        heading_rad = jnp.where(is_group1, pursuit_heading, flank_heading)
        speed_values = jnp.where(is_group1, pursuit_speed, flank_speed)
        altitude_values = jnp.where(is_group1, pursuit_altitude, flank_altitude)

        # === BOUNDARY AVOIDANCE (HIGHEST PRIORITY) ===
        boundary_threshold = 0.15

        # Calculate distances to boundaries
        dist_to_x_min = ego_x / lim_x
        dist_to_x_max = (lim_x - ego_x) / lim_x
        dist_to_y_min = ego_y / lim_y
        dist_to_y_max = (lim_y - ego_y) / lim_y
        dist_to_z_min = ego_z / z_max
        dist_to_z_max = (z_max - ego_z) / z_max

        # Calculate repulsion strength
        def calc_repulsion(dist_to_boundary: jax.Array) -> jax.Array:
            normalized_dist = (boundary_threshold - dist_to_boundary) / boundary_threshold
            linear_repulsion = jnp.maximum(0.0, normalized_dist)
            return linear_repulsion**3

        repulsion_x_min = calc_repulsion(dist_to_x_min)
        repulsion_x_max = calc_repulsion(dist_to_x_max)
        repulsion_y_min = calc_repulsion(dist_to_y_min)
        repulsion_y_max = calc_repulsion(dist_to_y_max)
        repulsion_z_min = calc_repulsion(dist_to_z_min)
        repulsion_z_max = calc_repulsion(dist_to_z_max)

        max_horizontal_repulsion = jnp.maximum(
            jnp.maximum(repulsion_x_min, repulsion_x_max),
            jnp.maximum(repulsion_y_min, repulsion_y_max),
        )
        max_vertical_repulsion = jnp.maximum(repulsion_z_min, repulsion_z_max)

        # Calculate direction toward map center
        center_x, center_y = lim_x * 0.5, lim_y * 0.5
        to_center_heading = wrap_to_pi(jnp.arctan2(center_y - ego_y, center_x - ego_x))

        # Blend tactical heading with boundary avoidance
        blend_weight = 1.0 - jnp.exp(-6.0 * max_horizontal_repulsion)
        heading_rad = wrap_to_pi(
            (1.0 - blend_weight) * heading_rad + blend_weight * to_center_heading
        )

        # Reduce speed near boundaries
        boundary_speed_factor = 1.0 - 0.7 * max_horizontal_repulsion
        speed_values = speed_values * boundary_speed_factor

        # Override altitude near vertical boundaries
        safe_altitude = z_max * 0.5
        altitude_blend = 1.0 - jnp.exp(-6.0 * max_vertical_repulsion)
        altitude_values = (1.0 - altitude_blend) * altitude_values + altitude_blend * safe_altitude

        # Normalize to action space [-1, 1]
        heading_norm = (heading_rad / jnp.pi).astype(dtype)
        speed_norm = (
            2.0 * jnp.clip((speed_values - v_min) / jnp.maximum(v_max - v_min, 1e-6), 0.0, 1.0)
            - 1.0
        )
        altitude_values = jnp.clip(altitude_values, 0.0, z_max)
        altitude_norm = 2.0 * jnp.clip(altitude_values / jnp.maximum(z_max, 1e-6), 0.0, 1.0) - 1.0

        # Pack into action vector
        actions = jnp.stack([heading_norm, speed_norm, altitude_norm], axis=1).astype(dtype)

        return actions
