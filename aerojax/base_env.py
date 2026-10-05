"""Shared aircraft physics, maps and JAX APIs. Tasks define their own objectives.

Based on Gigastep: https://github.com/mlech26l/gigastep
"""

from abc import ABC, abstractmethod
from math import isfinite
from numbers import Integral

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionSpec
from aerojax.builtin_maps import get_builtin_maps
from aerojax.jax_utils import Box
from aerojax.locality import observer_target_geometry, tiled_collision_mask

# Shared geometry helpers.


def _wrap_pi(angle: jax.Array) -> jax.Array:
    """Wrap angles to [-π, π]."""
    return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


def _normalize(vec: jax.Array, eps: float = 1e-8) -> jax.Array:
    """Normalize vectors along the last axis with a small zero-division guard."""
    norm = jnp.sqrt(jnp.sum(vec * vec, axis=-1, keepdims=True))
    return vec / (norm + eps)


def _aircraft_forward_vector(agent_states: dict) -> jax.Array:
    """Return each aircraft nose-forward unit vector in world coordinates."""
    cos_pitch = jnp.cos(agent_states["pitch"])
    sin_pitch = jnp.sin(agent_states["pitch"])
    cos_heading = jnp.cos(agent_states["heading"])
    sin_heading = jnp.sin(agent_states["heading"])
    return jnp.stack([cos_pitch * cos_heading, cos_pitch * sin_heading, sin_pitch], axis=-1)


def _update_live_aircraft(state: dict, updates: dict) -> dict:
    """Keep all dynamic fields absorbing once an aircraft is dead."""
    return {
        **state,
        **{
            name: jnp.where(state["alive"] > 0, value, state[name])
            for name, value in updates.items()
        },
    }


def _limit_nose_angle(direction: jax.Array, nose: jax.Array, limit: float) -> jax.Array:
    """Project a unit direction onto the nose cone, including the antipodal case."""
    cosine = jnp.sum(direction * nose, axis=-1, keepdims=True)
    sideways = direction - cosine * nose
    reference = jnp.where(
        jnp.abs(nose[..., 2:3]) < 0.9, jnp.array([0.0, 0.0, 1.0]), jnp.array([1.0, 0.0, 0.0])
    )
    sideways = jnp.where(
        jnp.sum(sideways * sideways, axis=-1, keepdims=True) > 1e-12,
        sideways,
        jnp.cross(reference, nose),
    )
    boundary = jnp.cos(limit) * nose + jnp.sin(limit) * _normalize(sideways)
    return jnp.where(cosine < jnp.cos(limit), boundary, direction)


class AeroJAXBase(ABC):
    """Shared aircraft, map, geometry, and vectorization utilities."""

    _reward_names = (
        "reward_game_won",
        "reward_defeat_one_opponent",
        "reward_detection",
        "reward_damage",
        "reward_idle",
        "reward_agent_disabled",
        "reward_collision_agent",
        "reward_collision_obstacle",
    )

    def __init__(
        self,
        very_close_cone_depth: float = 1.0,
        cone_depth: float = 8.0,
        cone_horizontal_angle: float = jnp.deg2rad(135.0),
        cone_vertical_angle: float = jnp.deg2rad(60.0),
        damage_cone_depth: float = 4.0,
        damage_cone_horizontal_angle: float = jnp.deg2rad(60.0),
        damage_cone_vertical_angle: float = jnp.deg2rad(30.0),
        damage_per_second: float = 1.0,
        min_tracking_time: float = 0.3,
        max_tracking_time: float = 1.0,
        communication_range: float = 8,
        healing_per_second: float = 0.1,
        use_stochastic_obs: bool = True,
        use_stochastic_comm: bool = True,
        collision_range: float = 0.2,
        collision_altitude: float = 0.1,
        limit_x: float = 20,
        limit_y: float = 20,
        limit_z: float = 15,
        n_agents: int = 10,
        maps: str = "empty",
        per_agent_type: jax.Array | None = None,
        per_agent_thrust: jax.Array | None = None,
        per_agent_max_health: jax.Array | None = None,
        per_agent_range: jax.Array | None = None,
        per_agent_damage_range: jax.Array | None = None,
        per_agent_team: jax.Array | None = None,
        per_agent_idle_reward: jax.Array | None = None,
        num_agent_types: int | None = None,
        reward_game_won=5.0,
        reward_defeat_one_opponent=2.0,
        reward_detection=0,
        reward_damage=0,
        reward_idle=0,
        reward_agent_disabled=0,
        reward_collision_agent=0,
        reward_collision_obstacle=0,
        divide_reward_by_team_size=True,
        max_agent_in_vec_obs: int | None = None,
        local_aircraft_capacity: int = 8,
        local_track_capacity: int = 8,
        interaction_tile_size: int = 32,
        max_episode_length: int | None = 1000,
        episode_ends_one_team_dead: bool = True,
        heuristic_model_team0: bool = False,
        heuristic_model_team1: bool = False,
        debug_reward: bool = False,
    ):
        """Configure shared aircraft, sensors and rewards.

        Positions/ranges are km, speeds m/s, angles radians and tracking times seconds.
        Cone angles are full widths. Collisions use XY distance plus an altitude tolerance;
        obstacles are vertical columns. Per-agent arrays have shape ``(n_agents,)``.

        WVR damage is ``damage_per_second * dt * clip(lock_time - min_tracking_time,
        0, max_tracking_time - min_tracking_time)``. Range/thrust arrays are multipliers.
        Team IDs are 0/1; type IDs index ``num_agent_types`` one-hot classes.

        Rewards are shared among teammates alive before the transition. Team events
        use initial roster sizes when ``divide_reward_by_team_size`` is enabled.
        ``debug_reward`` stores each scaled contribution, whose sum equals the reward.
        Local capacities bound information; tiling bounds memory while scanning all agents.
        """
        if not isinstance(n_agents, Integral) or n_agents < 1:
            raise ValueError("n_agents must be a positive integer")
        if not all(isfinite(limit) and limit > 0 for limit in (limit_x, limit_y, limit_z)):
            raise ValueError("map limits must be finite and positive")
        for name, value in {
            "very_close_cone_depth": very_close_cone_depth,
            "cone_depth": cone_depth,
            "damage_cone_depth": damage_cone_depth,
            "communication_range": communication_range,
            "collision_range": collision_range,
            "collision_altitude": collision_altitude,
            "damage_per_second": damage_per_second,
            "healing_per_second": healing_per_second,
            "min_tracking_time": min_tracking_time,
            "max_tracking_time": max_tracking_time,
        }.items():
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if max_tracking_time < min_tracking_time:
            raise ValueError("max_tracking_time must be >= min_tracking_time")
        if not all(
            isfinite(angle)
            for angle in (
                cone_horizontal_angle,
                cone_vertical_angle,
                damage_cone_horizontal_angle,
                damage_cone_vertical_angle,
            )
        ):
            raise ValueError("sensor cone angles must be finite")
        self.n_agents = n_agents
        self.local_aircraft_capacity = max(int(local_aircraft_capacity), 0)
        if max_agent_in_vec_obs is None:
            self.max_agent_in_vec_obs = min(self.n_agents, self.local_aircraft_capacity + 1)
        else:
            # Explicit row count includes ego.
            self.max_agent_in_vec_obs = min(self.n_agents, max(int(max_agent_in_vec_obs), 1))
            self.local_aircraft_capacity = max(self.max_agent_in_vec_obs - 1, 0)
        self.local_track_capacity = max(int(local_track_capacity), 1)
        self.interaction_tile_size = max(int(interaction_tile_size), 1)
        # Finite horizons guarantee termination for return estimation.
        if not isinstance(max_episode_length, Integral) or max_episode_length < 1:
            raise ValueError("max_episode_length must be a positive integer")
        self.max_episode_length = max_episode_length
        self.episode_ends_one_team_dead = episode_ends_one_team_dead
        self.debug_reward = debug_reward

        self._per_agent_type = self._agent_parameter("type", per_agent_type, 0, integer=True)
        self._per_agent_thrust = self._agent_parameter("thrust", per_agent_thrust, 1.0)
        self._per_agent_max_health = self._agent_parameter("max_health", per_agent_max_health, 1.0)
        self._per_agent_range = self._agent_parameter("range", per_agent_range, 1.0)
        self._per_agent_damage_range = self._agent_parameter(
            "damage_range", per_agent_damage_range, 1.0
        )
        self._per_agent_idle_reward = self._agent_parameter(
            "idle_reward", per_agent_idle_reward, 0.0
        )
        if num_agent_types is None:
            # ScenarioBuilder remaps arbitrary IDs; direct constructors use one-hot indices.
            num_agent_types = (
                int(jax.device_get(jnp.max(self._per_agent_type))) + 1
                if self._per_agent_type.size
                else 0
            )
        if not isinstance(num_agent_types, Integral) or num_agent_types < 1:
            raise ValueError("num_agent_types must be a positive integer")
        self._num_agent_types = num_agent_types

        self.very_close_cone_depth = jnp.square(very_close_cone_depth)
        self.cone_depth = jnp.square(cone_depth)
        self.view_range_sq = (self.cone_depth * (self._per_agent_range**2))[None, :]
        self.cone_horizontal_angle = jnp.clip(cone_horizontal_angle, 0.0, jnp.pi)
        self.cone_vertical_angle = jnp.clip(cone_vertical_angle, 0.0, 0.5 * jnp.pi)
        self.use_stochastic_obs = use_stochastic_obs

        self.damage_cone_depth = jnp.square(damage_cone_depth)
        self.damage_range_sq = (self.damage_cone_depth * (self._per_agent_damage_range**2))[None, :]
        self.damage_cone_horizontal_angle = jnp.clip(damage_cone_horizontal_angle, 0.0, jnp.pi)
        self.damage_cone_vertical_angle = jnp.clip(damage_cone_vertical_angle, 0.0, 0.5 * jnp.pi)
        self.damage_per_second = damage_per_second
        self.min_tracking_time = min_tracking_time
        self.max_tracking_time = max_tracking_time
        self.healing_per_second = healing_per_second

        self.max_communication_range = communication_range
        self.use_stochastic_comm = use_stochastic_comm

        self.collision_range = jnp.square(collision_range)
        self.collision_altitude = collision_altitude

        self.heuristic_model_team0 = heuristic_model_team0
        self.heuristic_model_team1 = heuristic_model_team1

        self.reward_game_won = reward_game_won
        self.reward_defeat_one_opponent = reward_defeat_one_opponent
        self.reward_detection = reward_detection
        self.reward_damage = reward_damage
        self.reward_idle = reward_idle
        self.reward_agent_disabled = reward_agent_disabled
        self.reward_collision_agent = reward_collision_agent
        self.reward_collision_obstacle = reward_collision_obstacle
        self.divide_reward_by_team_size = divide_reward_by_team_size

        if per_agent_team is None:
            team0_count = self.n_agents // 2
            team1_count = self.n_agents - team0_count
            per_agent_team = jnp.concatenate(
                [
                    jnp.zeros((team0_count,), dtype=jnp.int32),
                    jnp.ones((team1_count,), dtype=jnp.int32),
                ],
                axis=0,
            )
        self._per_agent_team = self._agent_parameter("team", per_agent_team, 0, integer=True)
        if not bool(jnp.all((self._per_agent_team == 0) | (self._per_agent_team == 1))):
            raise ValueError("per_agent_team entries must be 0 or 1")
        if not bool(
            jnp.all((self._per_agent_type >= 0) & (self._per_agent_type < num_agent_types))
        ):
            raise ValueError("per_agent_type entries must index num_agent_types")
        if not bool(jnp.all(self._per_agent_max_health > 0)):
            raise ValueError("per_agent_max_health must be positive")
        for name in ("thrust", "range", "damage_range"):
            if not bool(jnp.all(getattr(self, f"_per_agent_{name}") >= 0)):
                raise ValueError(f"per_agent_{name} must be nonnegative")

        # Python team sizes determine static JAX shapes.
        n_ego_agents = int(jax.device_get(jnp.sum(self._per_agent_team == 0)))
        n_opponents = int(jax.device_get(jnp.sum(self._per_agent_team == 1)))
        self.n_teams = [n_ego_agents, n_opponents]
        self.n_agents_team0 = n_ego_agents
        self.n_agents_team1 = n_opponents

        self._team0_mask = self._per_agent_team == 0
        self._team1_mask = self._per_agent_team == 1
        self._team0_indices = jnp.where(self._team0_mask, size=self.n_agents_team0)[0]
        self._team1_indices = jnp.where(self._team1_mask, size=self.n_agents_team1)[0]

        self._agent_indices = jnp.arange(self.n_agents, dtype=jnp.int32)
        self._agent_type_one_hot = jax.nn.one_hot(
            self._per_agent_type, num_classes=self._num_agent_types
        ).astype(jnp.float32)
        self._down_vector = jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)

        self.time_delta = 0.1  # seconds (10 Hz)

        self.limits = (limit_x, limit_y, limit_z)  # km
        self.z_max = limit_z
        self.spawn_altitude_min_km = 0.15 * self.z_max  # 15% above ground
        self.spawn_altitude_max_km = 0.85 * self.z_max  # 85% below ceiling
        self._maps_names = maps
        self._maps = get_builtin_maps(maps, self.limits)
        self._limits_xy = jnp.array(self.limits[:2], dtype=jnp.float32)
        self._box_normalizer = jnp.array(
            [[self.limits[0], self.limits[1], self.limits[0], self.limits[1]]],
            dtype=jnp.float32,
        )

        self.g = 9.81  # m/s^2

        # Speed clamps keep the arcade aircraft flying; there is no stall model.
        self.v_max = 480.0  # m/s
        self.v_min = 150.0  # m/s
        self.v_nom = 300.0  # m/s

        self.roll_max = jnp.deg2rad(180.0)  # rad - maximum roll angle
        self.roll_min = jnp.deg2rad(-180.0)  # rad - minimum roll angle
        self.flight_path_angle_max = jnp.deg2rad(60.0)  # rad - maximum flight path angle
        self.flight_path_angle_min = jnp.deg2rad(-60.0)  # rad - minimum flight path angle

        self.angle_of_attack_max = jnp.deg2rad(25.0)  # rad - maximum AoA
        self.angle_of_attack_min = jnp.deg2rad(-12.0)  # rad - minimum AoA

        # Initial nose-up offset; neutral controls do not trim level flight.
        self.aoa_trim = jnp.deg2rad(2.0)  # rad
        # Derived pitch angle limits: sum of flight path angle and AoA, avoiding gimbal lock
        self.pitch_angle_max = jnp.minimum(
            self.flight_path_angle_max + self.angle_of_attack_max,
            jnp.deg2rad(90.0) - 1e-3,
        )
        self.pitch_angle_min = jnp.maximum(
            self.flight_path_angle_min + self.angle_of_attack_min,
            -jnp.deg2rad(90.0) + 1e-3,
        )

        self.accel_rate = 9.0  # m/s^2 - maximum acceleration/deceleration

        self.roll_cmd_max = jnp.deg2rad(80.0)  # rad - max commanded bank angle
        self.roll_rate_max = jnp.deg2rad(240.0)  # rad/s
        self.angle_of_attack_rate_max = jnp.deg2rad(120.0)  # rad/s

        # Coordinated-turn heading response from bank angle.
        self.turn_gain = 4.0  # dimensionless
        self.max_yaw_rate = jnp.deg2rad(170.0)  # rad/s safety clamp

        self.align_rate = 1.6  # 1/s: velocity aligns toward the nose

        self.hdg_track_rate = 2.5  # 1/s: nose heading aligns toward velocity

        self.max_nose_vel_angle = jnp.deg2rad(115.0)  # rad: nose/velocity separation limit

        self.gravity_dir_scale = 0.25  # gravity's downward bending of velocity
        self.gravity_energy_scale = 0.6  # gravity's speed loss/gain in climbs/dives

        self.induced_drag_factor = 2.0  # m/s² per load-factor unit above 1g

        self.parasitic_drag = 0.03  # 1/s: baseline drag proportional to speed above v_min

        self.obs_var_shared_count = (
            8 * self.max_agent_in_vec_obs + self._num_agent_types * self.max_agent_in_vec_obs
        )
        self.obs_var_ego_count = 4
        if self._maps_names != "empty":
            self.obs_var_obstacle_count = self._maps["boxes"][0].shape[0] * 4
        else:
            self.obs_var_obstacle_count = 0

        self._v_step_agents = jax.vmap(self._step_agents, in_axes=(0, 0, 0))
        self._v_heuristic_step_agents = jax.vmap(self._heuristic_step_agents, in_axes=(0, 0))

    def _agent_parameter(self, name, value, default, *, integer=False) -> jax.Array:
        """Validate per-aircraft metadata before converting to its runtime dtype."""
        value = jnp.full(self.n_agents, default) if value is None else jnp.asarray(value)
        if value.shape != (self.n_agents,) or not bool(jnp.all(jnp.isfinite(value))):
            raise ValueError(f"per_agent_{name} must contain {self.n_agents} finite values")
        if integer and not bool(jnp.all(value == jnp.floor(value))):
            raise ValueError(f"per_agent_{name} entries must be integers")
        return value.astype(jnp.int32 if integer else jnp.float32)

    def _configure_environment_api(
        self,
        *,
        action_spec: ActionSpec,
        observation_dim: int,
        observation_vmap_in_axes: tuple,
        jit_vectorized: bool = True,
    ) -> None:
        """Set fixed action/observation specs and batch transforms after task initialization."""
        self.action_spec = action_spec
        self._jit_vectorized = jit_vectorized
        self.action_dim = action_spec.size
        self.obs_var_count = observation_dim
        self.action_space = Box(
            low=action_spec.low,
            high=action_spec.high,
            is_categorical=action_spec.is_categorical_slot,
        )
        self.observation_space = Box(
            low=-jnp.inf * jnp.ones(observation_dim, dtype=jnp.float32),
            high=jnp.inf * jnp.ones(observation_dim, dtype=jnp.float32),
        )
        v_reset = jax.vmap(self.reset)
        self._refresh_vectorized_step()
        self.v_reset = jax.jit(v_reset) if jit_vectorized else v_reset
        self.jit_v_reset = self.v_reset if jit_vectorized else jax.jit(v_reset)
        self.v_set_aux_reward_factor = jax.vmap(self.set_aux_reward_factor, in_axes=(0, None))
        self.v_get_observation = jax.vmap(self.get_observation, in_axes=observation_vmap_in_axes)

    @property
    def teams(self):
        """Team IDs (0 or 1), with shape ``(n_agents,)``."""
        return self._per_agent_team

    def team_won(self, states, team_id: int) -> jax.Array:
        """An elimination win requires at least one survivor and no surviving opponent."""
        if team_id not in (0, 1):
            raise ValueError("team_id must be 0 or 1")
        if self.n_agents_team0 == 0 or self.n_agents_team1 == 0:
            return jnp.asarray(False)
        alive = states[0]["alive"]
        team0_alive = jnp.any(alive[self._team0_indices] > 0)
        team1_alive = jnp.any(alive[self._team1_indices] > 0)
        if team_id == 0:
            return team0_alive & (~team1_alive)
        return team1_alive & (~team0_alive)

    def _team_event_scale(self, team: int) -> float:
        """Return the fixed initial-roster scale for sparse team event counts."""
        if not self.divide_reward_by_team_size:
            return 1.0
        team_size = self.n_agents_team0 if team == 0 else self.n_agents_team1
        return 1.0 / max(team_size, 1)

    def _elimination_reward(self, alive_team0, alive_team1, eligible) -> jax.Array:
        """Reward surviving winners only when both teams had an initial roster."""
        if self.n_agents_team0 == 0 or self.n_agents_team1 == 0:
            return jnp.zeros(self.n_agents, dtype=jnp.float32)
        team0_won = (alive_team1 == 0) & (alive_team0 > 0)
        team1_won = (alive_team0 == 0) & (alive_team1 > 0)
        terminal = self.reward_game_won * (
            team0_won.astype(jnp.float32) - team1_won.astype(jnp.float32)
        )
        return self._share_team_scalars(terminal, -terminal, eligible)

    def _normalized_attrition_values(
        self, team0_losses: jax.Array | float, team1_losses: jax.Array | float
    ) -> tuple[jax.Array, jax.Array]:
        """Zero-sum difference of losses, each normalized by the roster that suffered them."""
        team0_loss_fraction = team0_losses * self._team_event_scale(0)
        team1_loss_fraction = team1_losses * self._team_event_scale(1)
        team0_value = team1_loss_fraction - team0_loss_fraction
        return team0_value, -team0_value

    def _share_team_scalars(
        self, team0_value: jax.Array | float, team1_value: jax.Array | float, eligible: jax.Array
    ) -> jax.Array:
        """Share each team value with aircraft alive before the transition, including new deaths."""
        team_value = jnp.where(self._per_agent_team == 0, team0_value, team1_value)
        return team_value.astype(jnp.float32) * eligible.astype(jnp.float32)

    def _team_sum(self, values: jax.Array, team: int) -> jax.Array:
        """Sum a per-agent event quantity over one team."""
        return jnp.sum(values * (self._per_agent_team == team).astype(values.dtype))

    def _team_event_reward(self, events: jax.Array, eligible: jax.Array) -> jax.Array:
        """Share event counts, normalized by initial team size, among active teammates."""
        events = events.astype(jnp.float32)
        return self._share_team_scalars(
            self._team_sum(events, 0) * self._team_event_scale(0),
            self._team_sum(events, 1) * self._team_event_scale(1),
            eligible,
        )

    def _empty_reward_terms(self) -> dict:
        return {name: jnp.zeros(self.n_agents, dtype=jnp.float32) for name in self._reward_names}

    def _combat_reward_terms(self, alive_pre: jax.Array, alive: jax.Array, events: dict) -> dict:
        """Shared attrition, idle and safety rewards; task-specific terms are added later."""
        terms = self._empty_reward_terms()
        losses = alive_pre - alive
        if self.reward_defeat_one_opponent > 0:
            team0, team1 = self._normalized_attrition_values(
                self._team_sum(losses, 0), self._team_sum(losses, 1)
            )
            terms["reward_defeat_one_opponent"] = (
                self.reward_defeat_one_opponent * self._share_team_scalars(team0, team1, alive_pre)
            )
        terms["reward_idle"] = self._team_event_reward(
            self._per_agent_idle_reward * alive_pre, alive_pre
        )
        if self.reward_idle > 0:
            idle = -self.reward_idle * 0.01 * self.time_delta
            terms["reward_idle"] += self._share_team_scalars(idle, idle, alive_pre)
        if self.reward_collision_agent > 0:
            terms["reward_collision_agent"] = (
                -self.reward_collision_agent
                * self._team_event_reward(events["collided"], alive_pre)
            )
        if self.reward_collision_obstacle > 0:
            obstacle_events = (events["out_of_bounds"] + events["hit_box"]) * alive_pre
            terms["reward_collision_obstacle"] = (
                -self.reward_collision_obstacle
                * self._team_event_reward(obstacle_events, alive_pre)
            )
        if self.reward_agent_disabled > 0:
            terms["reward_agent_disabled"] = -self.reward_agent_disabled * self._team_event_reward(
                losses, alive_pre
            )
        return terms

    def _finish_rewards(self, agent_states: dict, terms: dict) -> tuple[jax.Array, dict]:
        """Sum actual reward contributions and optionally retain their debug breakdown."""
        reward = sum(terms.values(), jnp.zeros(self.n_agents, dtype=jnp.float32))
        if self.debug_reward:
            agent_states = {**agent_states, **terms}
        return reward, agent_states

    def _resolve_aircraft_safety(
        self, agent_states: dict, map_state: dict
    ) -> tuple[jax.Array, dict]:
        """Resolve boundary exits, aircraft collisions, then obstacle-column impacts."""
        x, y, z = (agent_states[axis] for axis in ("x", "y", "z"))
        out_of_bounds = (
            (x < 0)
            | (x > self.limits[0])
            | (y < 0)
            | (y > self.limits[1])
            | (z < 0)
            | (z > self.limits[2])
        )
        alive = agent_states["alive"] * (1 - out_of_bounds)
        collided = tiled_collision_mask(
            agent_states,
            alive,
            collision_range_sq=self.collision_range,
            collision_altitude=self.collision_altitude,
            block_size=self.interaction_tile_size,
        )
        alive = alive * (1 - collided)
        boxes = self._maps["boxes"][map_state["map_idx"]]
        hit_box = jnp.any(
            (x[:, None] > boxes[None, :, 0])
            & (x[:, None] < boxes[None, :, 2])
            & (y[:, None] > boxes[None, :, 1])
            & (y[:, None] < boxes[None, :, 3]),
            axis=1,
        ).astype(jnp.float32)
        return alive * (1 - hit_box), {
            "out_of_bounds": out_of_bounds,
            "collided": collided,
            "hit_box": hit_box,
        }

    def set_heuristic_model_team0(self, enabled: bool = True) -> None:
        """Change team 0's model and refresh built-in compiled steps.

        Set the model before compiling any external wrapper around ``step``.
        """
        if self.heuristic_model_team0 != enabled:
            self.heuristic_model_team0 = enabled
            self._refresh_vectorized_step()

    def set_heuristic_model_team1(self, enabled: bool = True) -> None:
        """Change team 1's model; external compiled wrappers must be rebuilt."""
        if self.heuristic_model_team1 != enabled:
            self.heuristic_model_team1 = enabled
            self._refresh_vectorized_step()

    def _refresh_vectorized_step(self) -> None:
        """Static model flags are captured by JIT, so changing them needs a new trace."""
        step = jax.vmap(self.step)
        self.v_step = jax.jit(step) if self._jit_vectorized else step
        self.jit_v_step = self.v_step if self._jit_vectorized else jax.jit(step)

    def _heuristic_step_agents(self, state: dict, action: jax.Array) -> dict:
        """Track [heading/π, normalized speed, normalized altitude] setpoints.

        Positions are km, velocities m/s, angles radians and dt seconds. The
        autopilot directly commands heading/climb rates; inferred bank and load
        factor describe those maneuvers rather than limiting them aerodynamically.
        """
        dt, g = self.time_delta, self.g
        action = jnp.clip(action, -1.0, 1.0)
        heading_target = jnp.pi * action[..., 0]
        speed_target = self.v_min + 0.5 * (action[..., 1] + 1.0) * (self.v_max - self.v_min)
        altitude_target = 0.5 * (action[..., 2] + 1.0) * self.z_max
        heading_rate = jnp.clip(1.2 * _wrap_pi(heading_target - state["heading"]), -0.8, 0.8)
        heading = _wrap_pi(state["heading"] + dt * heading_rate)

        # Vertical speed is V sin(gamma), with a lagged response to altitude error.
        speed_safe = jnp.maximum(state["v"], self.v_min)
        climb_limit = jnp.minimum(80.0, speed_safe * jnp.sin(0.9 * self.flight_path_angle_max))
        climb_target = jnp.clip(1600.0 * (altitude_target - state["z"]), -climb_limit, climb_limit)
        gamma_target = jnp.arcsin(jnp.clip(climb_target / speed_safe, -1.0, 1.0))
        gamma = jnp.clip(
            state["flight_path_angle"]
            + (1.0 - jnp.exp(-dt / 0.9)) * (gamma_target - state["flight_path_angle"]),
            self.flight_path_angle_min,
            self.flight_path_angle_max,
        )
        gamma_rate = (gamma - state["flight_path_angle"]) / jnp.maximum(dt, 1e-6)
        speed = jnp.clip(
            state["v"]
            + (1.0 - jnp.exp(-dt)) * (speed_target - state["v"])
            - g * jnp.sin(gamma) * dt,
            self.v_min,
            self.v_max,
        )

        # Infer coordinated-turn lift; positive heading rate requires a left bank.
        vertical_g = jnp.cos(gamma) + jnp.maximum(speed, 1.0) * gamma_rate / g
        lateral_g = jnp.maximum(speed, 1.0) * jnp.cos(gamma) * heading_rate / g
        load = jnp.clip(jnp.sqrt(vertical_g**2 + lateral_g**2), 0.1, 12.0)
        roll = jnp.arctan2(-lateral_g, vertical_g)
        aoa = jnp.clip(0.08 * (load - 1.0), self.angle_of_attack_min, self.angle_of_attack_max)
        pitch = jnp.clip(gamma + aoa, self.pitch_angle_min, self.pitch_angle_max)
        aoa = pitch - gamma
        horizontal = speed * jnp.cos(gamma)
        vx, vy, vz = (
            horizontal * jnp.cos(heading),
            horizontal * jnp.sin(heading),
            speed * jnp.sin(gamma),
        )

        # Display controls share the learned model's [-1, 1] encoding.
        throttle_target = 2.0 * (speed_target - self.v_min) / (self.v_max - self.v_min) - 1.0
        throttle = state["thr_cmd"] + (1.0 - jnp.exp(-dt / 0.8)) * (
            throttle_target - state["thr_cmd"]
        )
        return _update_live_aircraft(
            state,
            {
                "x": state["x"] + vx * dt * 0.001,
                "y": state["y"] + vy * dt * 0.001,
                "z": state["z"] + vz * dt * 0.001,
                "v": speed,
                "vx": vx,
                "vy": vy,
                "vz": vz,
                "heading": heading,
                "roll": roll,
                "pitch": pitch,
                "flight_path_angle": gamma,
                "angle_of_attack": aoa,
                "ail_cmd": jnp.clip(roll / jnp.deg2rad(60.0), -1.0, 1.0),
                "ele_cmd": jnp.clip((load - 1.0) / 5.0, -1.0, 1.0),
                "thr_cmd": jnp.clip(throttle, -1.0, 1.0),
                "n": load,
            },
        )

    def _step_agents(self, state: dict, action: jax.Array, max_thrust: float) -> dict:
        """Integrate raw [aileron, elevator, throttle] controls in [-1, 1].

        Aileron sets bank rate, elevator sets pitch-minus-flight-path-angle rate,
        and throttle sets thrust fraction. Nose and velocity turn independently:
        velocity follows the nose with a lag while gravity bends the flight path.
        This is an arcade model, not an aerodynamic force balance.
        """

        x, y, z = state["x"], state["y"], state["z"]

        v = state["v"]
        heading = state["heading"]
        roll = state["roll"]
        pitch = state["pitch"]

        vx, vy, vz = state["vx"], state["vy"], state["vz"]

        action_clipped = jnp.clip(action, -1.0, 1.0)
        aileron_cmd = action_clipped[..., 0]  # Roll rate command
        elevator_cmd = action_clipped[..., 1]  # Angle of attack rate command
        throttle_cmd = action_clipped[..., 2]  # Thrust command

        roll_rate_cmd = aileron_cmd * self.roll_rate_max

        speed_fraction = jnp.clip(
            (v - self.v_min) / jnp.maximum(self.v_max - self.v_min, 1e-6), 0.0, 1.0
        )
        aoa_rate_gain = 0.85 + 0.15 * speed_fraction  # Reduced authority at low speed
        aoa_rate_cmd = elevator_cmd * self.angle_of_attack_rate_max * aoa_rate_gain

        thrust_fraction = 0.5 * (throttle_cmd + 1.0)

        roll_next = _wrap_pi(roll + roll_rate_cmd * self.time_delta)
        roll_next = jnp.clip(roll_next, -self.roll_cmd_max, self.roll_cmd_max)

        max_thrust_acceleration = self.accel_rate * max_thrust
        thrust_acceleration = thrust_fraction * max_thrust_acceleration

        # Parasitic drag (m/s²)
        parasitic_drag_acceleration = self.parasitic_drag * jnp.maximum(v - self.v_min, 0.0)

        # Induced drag from maneuvering (m/s²)
        load_factor = jnp.clip(
            1.0 / jnp.maximum(jnp.cos(roll_next), 0.15), 0.1, 12.0
        )  # Prevent division by zero at 90° bank
        g_excess = jnp.maximum(load_factor - 1.0, 0.0)
        induced_drag_acceleration = self.induced_drag_factor * g_excess

        # Gravity component along the flight path. (m/s²)
        velocity_vector = jnp.stack([vx, vy, vz], axis=-1)
        velocity_magnitude = jnp.linalg.norm(velocity_vector, axis=-1)
        velocity_dir_z = jnp.where(
            velocity_magnitude > 1e-6,
            velocity_vector[..., 2] / velocity_magnitude,
            jnp.sin(pitch),  # Fallback to pitch if velocity is near zero
        )
        gravity_acceleration = -(self.gravity_energy_scale * self.g) * velocity_dir_z

        total_acceleration = (
            thrust_acceleration
            - parasitic_drag_acceleration
            - induced_drag_acceleration
            + gravity_acceleration
        )
        v_next = jnp.clip(v + total_acceleration * self.time_delta, self.v_min, self.v_max)

        # Positive roll banks right, so heading decreases in world XY.
        v_safe = jnp.maximum(v_next, 1.0)  # Avoid division by zero
        heading_rate = -self.turn_gain * self.g * jnp.tan(roll_next) / v_safe
        heading_rate = jnp.clip(heading_rate, -self.max_yaw_rate, self.max_yaw_rate)
        heading_next = _wrap_pi(heading + heading_rate * self.time_delta)

        # Recover current velocity direction.
        cos_pitch_fallback = jnp.cos(pitch)
        sin_pitch_fallback = jnp.sin(pitch)
        cos_heading_next = jnp.cos(heading_next)
        sin_heading_next = jnp.sin(heading_next)
        forward_fallback = jnp.stack(
            [
                cos_pitch_fallback * cos_heading_next,
                cos_pitch_fallback * sin_heading_next,
                sin_pitch_fallback,
            ],
            axis=-1,
        )
        velocity_dir = jnp.where(
            velocity_magnitude[..., None] > 1e-3,
            velocity_vector / (velocity_magnitude[..., None] + 1e-8),
            forward_fallback,
        )

        # Bias velocity direction downward due to gravity.
        gravity_magnitude = self.gravity_dir_scale * self.g * self.time_delta / v_safe
        velocity_dir = _normalize(velocity_dir + gravity_magnitude[..., None] * self._down_vector)

        # Clamp flight-path angle before AoA dynamics.
        velocity_horizontal_norm = jnp.linalg.norm(velocity_dir[..., :2], axis=-1)
        velocity_track = jnp.where(
            velocity_horizontal_norm > 1e-6,
            jnp.arctan2(velocity_dir[..., 1], velocity_dir[..., 0]),
            heading_next,
        )
        flight_path_angle_unclamped = jnp.arcsin(jnp.clip(velocity_dir[..., 2], -1.0, 1.0))
        flight_path_angle_clamped = jnp.clip(
            flight_path_angle_unclamped,
            self.flight_path_angle_min,
            self.flight_path_angle_max,
        )

        cos_gamma = jnp.cos(flight_path_angle_clamped)
        sin_gamma = jnp.sin(flight_path_angle_clamped)
        velocity_dir = jnp.stack(
            [
                cos_gamma * jnp.cos(velocity_track),
                cos_gamma * jnp.sin(velocity_track),
                sin_gamma,
            ],
            axis=-1,
        )

        # AoA here is pitch minus flight-path angle; sideslip is separate.

        angle_of_attack_current = jnp.clip(
            _wrap_pi(pitch - flight_path_angle_clamped),
            self.angle_of_attack_min,
            self.angle_of_attack_max,
        )

        angle_of_attack_next = jnp.clip(
            angle_of_attack_current + aoa_rate_cmd * self.time_delta,
            self.angle_of_attack_min,
            self.angle_of_attack_max,
        )

        pitch_next = jnp.clip(
            flight_path_angle_clamped + angle_of_attack_next,
            self.pitch_angle_min,
            self.pitch_angle_max,
        )
        pitch_next = jnp.clip(pitch_next, -jnp.deg2rad(89.5), jnp.deg2rad(89.5))

        cos_pitch_next = jnp.cos(pitch_next)
        sin_pitch_next = jnp.sin(pitch_next)
        cos_heading_next = jnp.cos(heading_next)
        sin_heading_next = jnp.sin(heading_next)
        forward_vector = jnp.stack(
            [
                cos_pitch_next * cos_heading_next,
                cos_pitch_next * sin_heading_next,
                sin_pitch_next,
            ],
            axis=-1,
        )

        # Align velocity toward the nose direction.
        alignment_blend = 1.0 - jnp.exp(-self.align_rate * self.time_delta)
        velocity_dir = _normalize(velocity_dir + alignment_blend * (forward_vector - velocity_dir))

        velocity_dir = _limit_nose_angle(velocity_dir, forward_vector, self.max_nose_vel_angle)

        velocity_horizontal_norm2 = jnp.linalg.norm(velocity_dir[..., :2], axis=-1)
        velocity_track2 = jnp.where(
            velocity_horizontal_norm2 > 1e-6,
            jnp.arctan2(velocity_dir[..., 1], velocity_dir[..., 0]),
            heading_next,
        )
        flight_path_angle_unclamped2 = jnp.arcsin(jnp.clip(velocity_dir[..., 2], -1.0, 1.0))
        flight_path_angle_clamped2 = jnp.clip(
            flight_path_angle_unclamped2,
            self.flight_path_angle_min,
            self.flight_path_angle_max,
        )

        cos_gamma2 = jnp.cos(flight_path_angle_clamped2)
        sin_gamma2 = jnp.sin(flight_path_angle_clamped2)
        velocity_dir = jnp.stack(
            [
                cos_gamma2 * jnp.cos(velocity_track2),
                cos_gamma2 * jnp.sin(velocity_track2),
                sin_gamma2,
            ],
            axis=-1,
        )

        pitch_next = jnp.clip(
            flight_path_angle_clamped2 + angle_of_attack_next,
            self.pitch_angle_min,
            self.pitch_angle_max,
        )
        pitch_next = jnp.clip(pitch_next, -jnp.deg2rad(89.5), jnp.deg2rad(89.5))

        # Couple nose heading softly toward velocity track.
        heading_track_blend = 1.0 - jnp.exp(-self.hdg_track_rate * self.time_delta)
        heading_next = jnp.where(
            velocity_horizontal_norm2 > 1e-6,
            _wrap_pi(heading_next + heading_track_blend * _wrap_pi(velocity_track2 - heading_next)),
            heading_next,
        )

        cos_pitch_final = jnp.cos(pitch_next)
        sin_pitch_final = jnp.sin(pitch_next)
        cos_heading_final = jnp.cos(heading_next)
        sin_heading_final = jnp.sin(heading_next)
        forward_vector_final = jnp.stack(
            [
                cos_pitch_final * cos_heading_final,
                cos_pitch_final * sin_heading_final,
                sin_pitch_final,
            ],
            axis=-1,
        )

        velocity_dir = _limit_nose_angle(
            velocity_dir, forward_vector_final, self.max_nose_vel_angle
        )

        velocity_vector_next = v_next[..., None] * velocity_dir
        vx_next = velocity_vector_next[..., 0]
        vy_next = velocity_vector_next[..., 1]
        vz_next = velocity_vector_next[..., 2]

        x_next = x + vx_next * self.time_delta * 0.001  # km
        y_next = y + vy_next * self.time_delta * 0.001  # km
        z_next = z + vz_next * self.time_delta * 0.001  # km

        flight_path_angle_next = jnp.arcsin(
            jnp.clip(vz_next / jnp.maximum(v_next, 1e-6), -1.0, 1.0)
        )
        angle_of_attack_next = _wrap_pi(pitch_next - flight_path_angle_next)

        load_factor_next = load_factor

        return _update_live_aircraft(
            state,
            {
                "x": x_next,
                "y": y_next,
                "z": z_next,
                "v": v_next,
                "vx": vx_next,
                "vy": vy_next,
                "vz": vz_next,
                "heading": heading_next,
                "roll": roll_next,
                "pitch": pitch_next,
                "flight_path_angle": flight_path_angle_next,
                "angle_of_attack": angle_of_attack_next,
                "ail_cmd": aileron_cmd,
                "ele_cmd": elevator_cmd,
                "thr_cmd": throttle_cmd,
                "n": load_factor_next,
            },
        )

    def _step_physics_model(
        self,
        agent_states: dict,
        actions: jax.Array,
        use_heuristic: bool,
    ) -> dict:
        """Step a homogeneous group of agents with one physics model."""
        if use_heuristic:
            return self._v_heuristic_step_agents(agent_states, actions)
        return self._v_step_agents(agent_states, actions, self._per_agent_thrust)

    def _step_indexed_physics_model(
        self,
        agent_states: dict,
        actions: jax.Array,
        team_indices: jax.Array,
        use_heuristic: bool,
    ) -> dict:
        """Step a static subset of agents without vmapping over a per-agent cond."""
        team_states = jax.tree_util.tree_map(
            lambda x: jnp.take(x, team_indices, axis=0), agent_states
        )
        team_actions = jnp.take(actions, team_indices, axis=0)
        if use_heuristic:
            return self._v_heuristic_step_agents(team_states, team_actions)
        team_thrust = jnp.take(self._per_agent_thrust, team_indices, axis=0)
        return self._v_step_agents(team_states, team_actions, team_thrust)

    def _step_agent_models(self, agent_states: dict, actions: jax.Array) -> dict:
        """Static team dispatch avoids evaluating both physics models through a vmapped
        conditional.
        """
        if self.heuristic_model_team0 == self.heuristic_model_team1:
            return self._step_physics_model(
                agent_states, actions, use_heuristic=self.heuristic_model_team0
            )

        team0_next = self._step_indexed_physics_model(
            agent_states,
            actions,
            self._team0_indices,
            use_heuristic=self.heuristic_model_team0,
        )
        team1_next = self._step_indexed_physics_model(
            agent_states,
            actions,
            self._team1_indices,
            use_heuristic=self.heuristic_model_team1,
        )

        return jax.tree_util.tree_map(
            lambda full, t0, t1: (
                full.at[self._team0_indices].set(t0).at[self._team1_indices].set(t1)
            ),
            agent_states,
            team0_next,
            team1_next,
        )

    def _build_selected_aircraft_observation_rows(
        self,
        agent_states: dict,
        selected_indices: jax.Array,
        selected_valid: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Encode ego first, then body-frame contacts; invalid rows are zero-filled."""
        safe = jnp.clip(selected_indices, 0, max(self.n_agents - 1, 0))
        geometry = observer_target_geometry(agent_states, safe, selected_valid)
        seen = selected_valid.astype(jnp.float32)
        same_team = (self._per_agent_team[:, None] == self._per_agent_team[safe]).astype(
            jnp.float32
        )

        rel_heading = _wrap_pi(agent_states["heading"][safe] - agent_states["heading"][:, None])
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

    @abstractmethod
    def reset(self, key: jax.Array):
        """Reset a concrete task environment."""

    @abstractmethod
    def step(self, states, actions: jax.Array | int, key: jax.Array):
        """Step a concrete task environment."""

    @abstractmethod
    def get_observation(self, states, sensor_state, auxiliary_state, rng, agent_id):
        """Build one concrete environment observation."""

    def action_availability(self, states) -> jax.Array:
        """Boolean ``(n_agents, action_dim)`` mask: false slots cannot affect the next step."""
        del states
        return jnp.ones((self.n_agents, self.action_dim), dtype=jnp.bool_)

    def _build_map_state(self, map_idx: jax.Array, episode_length: int = 0) -> dict:
        """Create the shared fixed-shape map state."""
        return {
            "map_idx": map_idx,
            "aux_rewards_factor": jnp.float32(1.0),
            "episode_length": jnp.int32(episode_length),
        }

    def _sample_initial_agent_and_map_state(self, key: jax.Array) -> tuple[jax.Array, dict, dict]:
        """Sample aircraft/map state with three fixed collision-resampling attempts."""
        key, map_key = jax.random.split(key, 2)
        n_maps = self._maps["boxes"].shape[0]
        map_idx = jax.random.randint(map_key, shape=(), minval=0, maxval=n_maps)
        map_state = self._build_map_state(map_idx)

        def sample_team_range(key, bounds_a, bounds_b):
            key, key_a, key_b = jax.random.split(key, 3)
            a = jax.random.uniform(
                key_a, (self.n_agents,), minval=bounds_a[0], maxval=bounds_a[1], dtype=jnp.float32
            )
            b = jax.random.uniform(
                key_b, (self.n_agents,), minval=bounds_b[0], maxval=bounds_b[1], dtype=jnp.float32
            )
            # Map A hosts team 1; map B hosts team 0.
            return key, self._per_agent_team * a + (1 - self._per_agent_team) * b

        spawn_a = self._maps["start_pos_team_a"][map_idx]
        spawn_b = self._maps["start_pos_team_b"][map_idx]
        height_a = self._maps["start_height_team_a"][map_idx]
        height_b = self._maps["start_height_team_b"][map_idx]
        key, x = sample_team_range(key, spawn_a[jnp.array([0, 2])], spawn_b[jnp.array([0, 2])])
        key, y = sample_team_range(key, spawn_a[jnp.array([1, 3])], spawn_b[jnp.array([1, 3])])
        key, z = sample_team_range(key, height_a, height_b)
        z = jnp.clip(z, self.spawn_altitude_min_km, self.spawn_altitude_max_km)
        key, heading = sample_team_range(
            key, self._maps["start_heading_a"][map_idx], self._maps["start_heading_b"][map_idx]
        )
        key, speed = sample_team_range(key, (290.0, 310.0), (290.0, 310.0))

        for _ in range(3):
            safety_margin = 0.2
            base_radius = jnp.sqrt(self.collision_range)
            effective_radius = base_radius + safety_margin

            agent_collided = tiled_collision_mask(
                {"x": x, "y": y, "z": z},
                jnp.ones((self.n_agents,), dtype=jnp.float32),
                collision_range_sq=effective_radius * effective_radius,
                collision_altitude=self.collision_altitude + safety_margin,
                block_size=self.interaction_tile_size,
            )

            boxes = self._maps["boxes"][map_idx]
            obstacle_collision = (
                (boxes[None, :, 2] > boxes[None, :, 0])
                & (boxes[None, :, 3] > boxes[None, :, 1])
                & (x[:, None] > boxes[None, :, 0] - safety_margin)
                & (x[:, None] < boxes[None, :, 2] + safety_margin)
                & (y[:, None] > boxes[None, :, 1] - safety_margin)
                & (y[:, None] < boxes[None, :, 3] + safety_margin)
            )
            obstacle_collided = jnp.any(obstacle_collision, axis=1)
            need_to_resample = agent_collided | obstacle_collided

            key, x_new = sample_team_range(
                key, spawn_a[jnp.array([0, 2])], spawn_b[jnp.array([0, 2])]
            )
            key, y_new = sample_team_range(
                key, spawn_a[jnp.array([1, 3])], spawn_b[jnp.array([1, 3])]
            )
            key, z_new = sample_team_range(key, height_a, height_b)
            z_new = jnp.clip(z_new, self.spawn_altitude_min_km, self.spawn_altitude_max_km)
            x = jnp.where(need_to_resample, x_new, x)
            y = jnp.where(need_to_resample, y_new, y)
            z = jnp.where(need_to_resample, z_new, z)

        roll = jnp.zeros(self.n_agents, dtype=jnp.float32)
        flight_path_angle = jnp.zeros(self.n_agents, dtype=jnp.float32)
        angle_of_attack = jnp.ones(self.n_agents, dtype=jnp.float32) * self.aoa_trim
        pitch = flight_path_angle + angle_of_attack
        vxy = speed * jnp.cos(flight_path_angle)
        vx = vxy * jnp.cos(heading)
        vy = vxy * jnp.sin(heading)
        vz = speed * jnp.sin(flight_path_angle)
        thr_cmd = (self.parasitic_drag * jnp.maximum(speed - self.v_min, 0.0)) / (
            jnp.maximum(self.accel_rate * self._per_agent_thrust, 1e-6)
        )
        thr_cmd = 2.0 * jnp.clip(thr_cmd, 0.0, 1.0) - 1.0

        agent_state = {
            "x": x,
            "y": y,
            "z": z,
            "v": speed,
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "heading": heading,
            "roll": roll,
            "pitch": pitch,
            "flight_path_angle": flight_path_angle,
            "angle_of_attack": angle_of_attack,
            "ail_cmd": jnp.zeros((self.n_agents,), dtype=jnp.float32),
            "ele_cmd": jnp.zeros((self.n_agents,), dtype=jnp.float32),
            "thr_cmd": thr_cmd,
            "n": jnp.ones((self.n_agents,), dtype=jnp.float32),
            "health": self._per_agent_max_health.astype(jnp.float32),
            "alive": jnp.ones((self.n_agents,), dtype=jnp.float32),
            "type": self._per_agent_type,
            "tracked_ids": jnp.full(
                (self.n_agents, self.local_track_capacity), -1, dtype=jnp.int32
            ),
            "tracked": jnp.zeros((self.n_agents, self.local_track_capacity), dtype=jnp.float32),
            "contact_ids": jnp.full(
                (self.n_agents, max(self.local_aircraft_capacity, 1)), -1, dtype=jnp.int32
            ),
            "contact_valid": jnp.zeros(
                (self.n_agents, max(self.local_aircraft_capacity, 1)), dtype=jnp.bool_
            ),
        }
        if self.debug_reward:
            agent_state.update(self._empty_reward_terms())
        return key, agent_state, map_state

    def get_dones(self, states):
        """Per-aircraft death flags, independent of episode termination."""
        return states[0]["alive"] <= 0

    def get_render_data(self, states: tuple[dict, dict]):
        """Aircraft IDs, teams, alive flags, positions in km and headings in radians."""
        agent_states, _ = states
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        heading = agent_states["heading"]
        teams = self._per_agent_team

        meta = {
            "agent_id": self._agent_indices,
            "team": teams.astype(jnp.uint8),
            "alive": alive.astype(jnp.uint8),
            "x": x.astype(jnp.float32),
            "y": y.astype(jnp.float32),
            "z": z.astype(jnp.float32),
            "heading": heading.astype(jnp.float32),
        }
        return meta

    def set_aux_reward_factor(self, state, aux_rewards_factor):
        """Set shared auxiliary reward scaling while preserving optional extra state."""
        agent_states, map_state, *extra_state = state
        map_state = {**map_state, "aux_rewards_factor": aux_rewards_factor}
        return (agent_states, map_state, *extra_state)

    def reset_done_episodes(self, obs, states, ep_dones, rng_key):
        """Replace completed rows in a batched observation/state using fresh reset keys."""
        batch_size = ep_dones.shape[0]
        reset_keys = jax.random.split(rng_key, batch_size)
        new_obs, new_states = self.v_reset(reset_keys)

        reset_states = jax.tree_util.tree_map(
            lambda new, old: jnp.where(
                ep_dones.reshape(*([batch_size] + [1] * (old.ndim - 1))),
                new,
                old,
            ),
            new_states,
            states,
        )
        obs = jnp.where(ep_dones.reshape(batch_size, 1, 1), new_obs, obs)
        return obs, reset_states
