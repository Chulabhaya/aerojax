"""Aerial combat dynamics, sensing, rewards, and observations."""

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionBlock, ActionSpec
from aerojax.builtin_maps import get_builtin_maps
from aerojax.jax_utils import Box


class AeroJAX:
    """Multi-agent aerial combat with three-dimensional flight dynamics.

    Aircraft have continuous controls, cone-based sensing, sustained-tracking
    damage, and team communication. Per-aircraft parameters support heterogeneous
    thrust, health, and sensing ranges. Scripted controllers can use a setpoint
    flight model instead of control-surface inputs.

    State is an explicit ``(aircraft, map)`` pair of array dictionaries. Reset and
    step accept JAX random keys and support ``jax.jit`` and ``jax.vmap``. Configure
    the environment before compiling bound methods.

    Attributes:
        n_agents: Total aircraft count across both teams.
        action_space: Bounds for a single aircraft's three controls.
        observation_space: Shape and dtype of a single aircraft's observation.
        limits: Arena dimensions ``(x, y, z)`` in kilometers.
    """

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
        enable_waypoints: bool = False,
        collision_range: float = 0.2,
        collision_altitude: float = 0.1,
        limit_x: float = 20,
        limit_y: float = 20,
        limit_z: float = 15,
        waypoint_size: float = 1.2,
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
        reward_game_won=10,
        reward_defeat_one_opponent=100,
        reward_detection=0,
        reward_damage=0,
        reward_idle=0,
        reward_agent_disabled=0,
        reward_collision_agent=0,
        reward_collision_obstacle=0,
        reward_hit_waypoint=0,
        divide_reward_by_team_size=True,
        max_agent_in_vec_obs: int = 15,
        max_episode_length: int | None = 1000,
        episode_ends_one_team_dead: bool = True,
        heuristic_model_team0: bool = False,
        heuristic_model_team1: bool = False,
        debug_reward: bool = False,
    ) -> None:
        """Configure dynamics, sensing, combat, rewards, and observation layout.

        Distances are in kilometers, speeds in meters per second, angles in radians,
        and durations in seconds. Per-aircraft arrays have shape ``(n_agents,)``.

        Args:
            very_close_cone_depth: Detection distance independent of view direction.
            cone_depth: Sensor range before per-aircraft scaling.
            cone_horizontal_angle: Horizontal sensor half-angle, capped at pi.
            cone_vertical_angle: Vertical sensor half-angle, capped at pi/2.
            damage_cone_depth: Weapon range before per-aircraft scaling.
            damage_cone_horizontal_angle: Horizontal weapon half-angle, capped at pi.
            damage_cone_vertical_angle: Vertical weapon half-angle, capped at pi/2.
            damage_per_second: Damage coefficient applied to accumulated tracking.
            min_tracking_time: Tracking duration required before applying damage.
            max_tracking_time: Tracking duration at which damage stops increasing.
            communication_range: Maximum range for sharing allied detections.
            healing_per_second: Health regeneration applied alongside damage.
            use_stochastic_obs: Sample detections according to sensor confidence.
            use_stochastic_comm: Sample communication according to distance.
            enable_waypoints: Include waypoint objectives and observation features.
            collision_range: Horizontal aircraft collision distance.
            collision_altitude: Vertical aircraft collision tolerance.
            limit_x: Arena extent along x.
            limit_y: Arena extent along y.
            limit_z: Arena ceiling.
            waypoint_size: Width of the waypoint capture box.
            n_agents: Total aircraft count.
            maps: ``"empty"``, ``"all"``, or a built-in map name.
            per_agent_type: Zero-based type indices for one-hot encoding; defaults to
                all ones. ``ScenarioBuilder`` remaps arbitrary IDs to dense indices.
            per_agent_thrust: Thrust multipliers; defaults to all ones.
            per_agent_max_health: Maximum health; defaults to all ones.
            per_agent_range: Sensor range multipliers; defaults to all ones.
            per_agent_damage_range: Weapon range multipliers; defaults to all ones.
            per_agent_team: Team IDs 0 or 1; defaults to contiguous teams with
                ``n_agents // 2`` aircraft on team 0 and the remainder on team 1.
            per_agent_idle_reward: Constant per-step reward; defaults to all zeros.
            num_agent_types: One-hot width; defaults to 1 without inferring type IDs.
            reward_game_won: Coefficient for eliminating the opposing team.
            reward_defeat_one_opponent: Coefficient for team death-count differences.
            reward_detection: Coefficient for detections and exposure.
            reward_damage: Coefficient for damage dealt and received.
            reward_idle: Coefficient for a constant per-step penalty.
            reward_agent_disabled: Coefficient for own aircraft death penalties.
            reward_collision_agent: Coefficient for aircraft collision penalties.
            reward_collision_obstacle: Coefficient for obstacle and boundary penalties.
            reward_hit_waypoint: Coefficient for waypoint capture rewards.
            divide_reward_by_team_size: Divide rewards by the total aircraft count
                across both teams, despite the parameter name.
            max_agent_in_vec_obs: Maximum aircraft slots per observation, including ego.
            max_episode_length: Step limit; ``None`` disables the horizon.
            episode_ends_one_team_dead: End on either team's elimination. Mutual
                destruction always ends the episode.
            heuristic_model_team0: Interpret team 0 actions as heading, speed, and
                altitude setpoints instead of aileron, elevator, and throttle.
            heuristic_model_team1: Select the setpoint flight model for team 1.
            debug_reward: Store reward components before auxiliary scaling and
                normalization in the map state.
        """
        # Basic Environment Parameters
        self.n_agents = n_agents
        self.max_agent_in_vec_obs = min(self.n_agents, max_agent_in_vec_obs)
        self.max_episode_length = max_episode_length
        self.episode_ends_one_team_dead = episode_ends_one_team_dead
        self.debug_reward = debug_reward

        # Heterogeneous Agent Configuration
        if per_agent_type is None:
            per_agent_type = jnp.ones(n_agents, dtype=jnp.int32)
        self._per_agent_type = per_agent_type
        if per_agent_thrust is None:
            per_agent_thrust = jnp.ones(n_agents, dtype=jnp.float32)
        self._per_agent_thrust = per_agent_thrust
        if per_agent_max_health is None:
            per_agent_max_health = jnp.ones(n_agents, dtype=jnp.float32)
        self._per_agent_max_health = per_agent_max_health
        if per_agent_range is None:
            per_agent_range = jnp.ones(n_agents, dtype=jnp.float32)
        self._per_agent_range = per_agent_range
        if per_agent_damage_range is None:
            per_agent_damage_range = jnp.ones(n_agents, dtype=jnp.float32)
        self._per_agent_damage_range = per_agent_damage_range
        if per_agent_idle_reward is None:
            per_agent_idle_reward = jnp.zeros(n_agents, dtype=jnp.float32)
        self._per_agent_idle_reward = per_agent_idle_reward
        if num_agent_types is None:
            # By default assume there's only one agent type in the scenario
            num_agent_types = 1
        self._num_agent_types = num_agent_types

        # Sensor and Detection Parameters
        self.very_close_cone_depth = jnp.square(very_close_cone_depth)
        self.cone_depth = jnp.square(cone_depth)
        self.view_range_sq = (self.cone_depth * (self._per_agent_range**2))[None, :]
        self.cone_horizontal_angle = jnp.clip(cone_horizontal_angle, 0.0, jnp.pi)
        self.cone_vertical_angle = jnp.clip(cone_vertical_angle, 0.0, 0.5 * jnp.pi)
        self.use_stochastic_obs = use_stochastic_obs

        # Weapon and Damage Parameters
        self.damage_cone_depth = jnp.square(damage_cone_depth)
        self.damage_range_sq = (self.damage_cone_depth * (self._per_agent_damage_range**2))[None, :]
        self.damage_cone_horizontal_angle = jnp.clip(damage_cone_horizontal_angle, 0.0, jnp.pi)
        self.damage_cone_vertical_angle = jnp.clip(damage_cone_vertical_angle, 0.0, 0.5 * jnp.pi)
        self.damage_per_second = damage_per_second
        self.min_tracking_time = min_tracking_time
        self.max_tracking_time = max_tracking_time
        self.healing_per_second = healing_per_second

        # Communication Parameters
        self.max_communication_range = communication_range
        self.use_stochastic_comm = use_stochastic_comm

        # Collision Parameters
        self.collision_range = jnp.square(collision_range)
        self.collision_altitude = collision_altitude

        # Waypoint Parameters
        self.enable_waypoints = enable_waypoints
        self.waypoint_size = waypoint_size

        # Physics Model Selection
        self.heuristic_model_team0 = heuristic_model_team0
        self.heuristic_model_team1 = heuristic_model_team1

        # Reward Parameters
        self.reward_game_won = reward_game_won
        self.reward_defeat_one_opponent = reward_defeat_one_opponent
        self.reward_detection = reward_detection
        self.reward_damage = reward_damage
        self.reward_idle = reward_idle
        self.reward_agent_disabled = reward_agent_disabled
        self.reward_collision_agent = reward_collision_agent
        self.reward_collision_obstacle = reward_collision_obstacle
        self.reward_hit_waypoint = reward_hit_waypoint
        self.divide_reward_by_team_size = divide_reward_by_team_size

        # Team Configuration
        if per_agent_team is None:
            team0_count = self.n_agents // 2
            team1_count = self.n_agents - team0_count
            per_agent_team = jnp.concatenate(
                [jnp.zeros((team0_count,)), jnp.ones((team1_count,))], axis=0
            )
        self._per_agent_team = per_agent_team

        # Count agents per team
        n_ego_agents = 0
        n_opponents = 0
        for i in self._per_agent_team:
            if i == 0:
                n_ego_agents += 1
            else:
                n_opponents += 1
        self.n_teams = [n_ego_agents, n_opponents]
        self.n_agents_team0 = n_ego_agents
        self.n_agents_team1 = n_opponents

        # Create boolean masks for efficient team-based vmapping operations
        self._team0_mask = self._per_agent_team == 0
        self._team1_mask = self._per_agent_team == 1
        self._team0_indices = jnp.where(self._team0_mask)[0]
        self._team1_indices = jnp.where(self._team1_mask)[0]

        # Time Parameters
        # Environment simulation timestep in seconds (10 Hz update rate).
        # Tracking, healing, and dense reward terms use this duration.
        self.time_delta = 0.1  # seconds per timestep (10 Hz)

        # Map Configuration
        self.limits = (
            limit_x,
            limit_y,
            limit_z,
        )  # Environment boundaries in km (x, y, z)
        self.z_max = limit_z
        # Spawn safety margins: keep initial positions away from ground/ceiling to prevent immediate
        # collisions
        self.spawn_altitude_min_km = 0.15 * self.z_max  # 15% above ground
        self.spawn_altitude_max_km = 0.85 * self.z_max  # 85% below ceiling
        self._maps_names = maps
        self._maps = get_builtin_maps(maps, self.limits)

        # Simplified Physics Parameters
        # Gravitational acceleration
        self.g = 9.81  # m/s^2

        # Aircraft speed envelope (arcade-style flight model)
        self.v_max = 480.0  # m/s - maximum airspeed (never stall model)
        self.v_min = 150.0  # m/s - minimum airspeed (soft floor)
        self.v_nom = 300.0  # m/s - nominal cruise speed for initialization

        # Angular limits
        self.roll_max = jnp.deg2rad(180.0)  # rad - maximum roll angle
        self.roll_min = jnp.deg2rad(-180.0)  # rad - minimum roll angle
        self.flight_path_angle_max = jnp.deg2rad(60.0)  # rad - maximum flight path angle
        self.flight_path_angle_min = jnp.deg2rad(-60.0)  # rad - minimum flight path angle

        # Angle of attack limits
        self.angle_of_attack_max = jnp.deg2rad(25.0)  # rad - maximum AoA
        self.angle_of_attack_min = jnp.deg2rad(-12.0)  # rad - minimum AoA

        # Initial nose pitch offset from the level flight path.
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

        # Control response parameters
        self.max_roll_rate = jnp.deg2rad(180.0)  # rad/s - roll rate at full stick
        self.max_g = 9.0  # Maximum positive G load factor
        self.min_g = -1.0  # Minimum negative G load factor
        self.accel_rate = 9.0  # m/s^2 - thrust acceleration before per-aircraft scaling

        # Attitude can change faster than velocity direction. Aileron commands roll rate,
        # elevator commands angle-of-attack rate, and throttle commands thrust fraction.
        self.roll_cmd_max = jnp.deg2rad(80.0)  # rad - max commanded bank angle
        self.pitch_cmd_max = jnp.deg2rad(40.0)  # rad - max commanded pitch angle (nose)
        # Rate-command limits for 10 Hz control (absolute rate commands)
        self.roll_rate_max = jnp.deg2rad(240.0)  # rad/s - max roll rate command (~240 deg/s)
        self.angle_of_attack_rate_max = jnp.deg2rad(
            120.0
        )  # rad/s - max angle_of_attack rate command (~120 deg/s)

        # First-order response time constants (smaller -> snappier)
        self.roll_time_constant = 0.30  # s
        self.pitch_time_constant = 0.40  # s
        self.speed_time_constant = 0.70  # s

        # Coordinated-turn style heading response from bank (arcade approximation)
        self.turn_gain = 4.0  # dimensionless
        self.max_yaw_rate = jnp.deg2rad(170.0)  # rad/s safety clamp

        # How quickly velocity direction aligns to the nose direction (1/s).
        # Lower values -> more "slide / post-stall" feel; higher -> more coordinated flight.
        self.align_rate = 1.6  # 1/s

        # How quickly the nose heading is softly pulled toward the actual velocity track (1/s).
        # Helps prevent heading/track divergence artifacts at higher frame rates, while still
        # allowing pointing.
        self.hdg_track_rate = 2.5  # 1/s

        # Maximum allowed angle between nose forward direction and velocity direction.
        # Large values allow slice-backs and pointing maneuvers while maintaining stability.
        self.max_nose_vel_angle = jnp.deg2rad(115.0)  # rad

        # Gravity / energy (arcade-friendly):
        # - gravity_dir_scale bends the velocity direction downward a bit each step.
        # - gravity_energy_scale couples climb/dive into speed loss/gain.
        # Smaller values make altitude hold + learning easier.
        self.gravity_dir_scale = 0.25
        self.gravity_energy_scale = 0.6

        # Induced drag / energy bleed: speed loss per G above 1g (more arcade => smaller).
        self.induced_drag_factor = 2.0  # m/s^2 per (n_turn - 1)

        # Parasitic drag: baseline aero drag toward v_min (helps give a natural cruise speed).
        self.parasitic_drag = 0.03  # 1/s

        # Observation Space Configuration
        self.obs_var_shared_count = (
            8 * self.max_agent_in_vec_obs + self._num_agent_types * self.max_agent_in_vec_obs
        )
        self.obs_var_ego_count = 4
        if self.enable_waypoints:
            self.obs_var_waypoint_count = 5
        else:
            self.obs_var_waypoint_count = 0
        if self._maps_names != "empty":
            self.obs_var_obstacle_count = self._maps["boxes"][0].shape[0] * 4
        else:
            self.obs_var_obstacle_count = 0
        self.obs_var_count = (
            self.obs_var_shared_count
            + self.obs_var_ego_count
            + self.obs_var_waypoint_count
            + self.obs_var_obstacle_count
        )

        obs_spec = Box(
            low=-jnp.inf
            * jnp.ones(
                self.obs_var_count,
                dtype=jnp.float32,
            ),
            high=jnp.inf
            * jnp.ones(
                self.obs_var_count,
                dtype=jnp.float32,
            ),
        )
        self.observation_space = obs_spec

        # Action Space Configuration
        self.action_space = Box(low=-jnp.ones(3), high=jnp.ones(3))
        self.action_spec = ActionSpec.of(ActionBlock.continuous("flight", 3))
        self.action_dim = self.action_spec.size

        # Initialize vectorized helper functions
        self.v_step = jax.vmap(self.step)
        self.v_reset = jax.vmap(self.reset)
        self.v_set_aux_reward_factor = jax.vmap(self.set_aux_reward_factor, in_axes=(0, None))
        self.v_get_observation = jax.vmap(self.get_observation, in_axes=(None, None, None, 0, 0))
        self._v_step_models = jax.vmap(self._step_agent_models, in_axes=(0, 0, 0, 0, 0))

    # Properties and Configuration Methods

    @property
    def teams(self) -> jax.Array:
        """Team IDs for all aircraft, in state and action order."""
        return self._per_agent_team

    def team_indices(self, team_id: int) -> jax.Array:
        """Aircraft indices for a team, in their original roster order."""
        if team_id == 0:
            return self._team0_indices
        if team_id == 1:
            return self._team1_indices
        raise ValueError("team_id must be 0 or 1")

    def action_availability(self, states: tuple[dict, dict]) -> jax.Array:
        """All three controls remain available, including for disabled aircraft."""
        del states
        return jnp.ones((self.n_agents, self.action_dim), dtype=bool)

    def team_won(self, states: tuple[dict, dict], team_id: int) -> jax.Array:
        """Whether this team has more survivors; evaluate at episode completion."""
        alive = states[0]["alive"]
        own = jnp.sum(alive[self.team_indices(team_id)])
        other = jnp.sum(alive[self.team_indices(1 - team_id)])
        return own > other

    def set_heuristic_model_team0(self, enabled: bool = True) -> None:
        """Select team 0's setpoint flight model before compiling reset or step."""
        self.heuristic_model_team0 = enabled

    def set_heuristic_model_team1(self, enabled: bool = True) -> None:
        """Select team 1's setpoint flight model before compiling reset or step."""
        self.heuristic_model_team1 = enabled

    # Physics Models

    def _heuristic_step_agents(
        self, state: dict, action: jax.Array, _max_thrust_unused: float
    ) -> dict:
        """Advance aircraft using heading, speed, and altitude setpoints.

        Actions in ``[-1, 1]`` map to headings in ``[-pi, pi]``, speeds in
        ``[v_min, v_max]`` m/s, and altitudes in ``[0, z_max]`` km. A rate-limited
        heading controller, cascaded altitude controller, and first-order speed
        response determine the trajectory. Bank and load factor are inferred from
        the commanded rates; control-surface fields are display indicators.

        ``_max_thrust_unused`` is accepted by the shared flight-model interface but
        does not affect this model.
        """

        # Helper Functions

        def wrap_pi(angle):
            """Wrap angles to the half-open interval [-pi, pi)."""
            return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

        # Time, speed, and altitude limits

        dt = getattr(self, "time_delta", 1.0)  # s
        g = getattr(self, "g", 9.81)  # m/s² - gravitational acceleration
        v_min = getattr(self, "v_min", 100.0)  # m/s - minimum airspeed
        v_max = getattr(self, "v_max", 480.0)  # m/s - maximum airspeed
        z_max = getattr(self, "z_max", 15.0)  # km - maximum altitude

        # State Unpacking

        # Position (km)
        x, y, z = state["x"], state["y"], state["z"]

        # Velocity and orientation
        v = state["v"]  # m/s - speed magnitude
        heading = state["heading"]  # rad - horizontal heading
        flight_path_angle = state.get("flight_path_angle", jnp.zeros_like(x))  # rad - climb angle
        alive = state["alive"]  # 1.0 if alive, 0.0 if dead

        # Previous throttle command for smooth throttle transitions
        throttle_prev = state.get("thr_cmd", jnp.full_like(x, 0.5))

        # Action Decoding (Setpoints)

        action_clipped = jnp.clip(action, -1.0, 1.0)

        # Heading setpoint: [-1, 1] → [-π, π] radians
        heading_setpoint = jnp.pi * action_clipped[..., 0]

        # Speed setpoint: [-1, 1] → [v_min, v_max] m/s
        speed_setpoint = v_min + 0.5 * (action_clipped[..., 1] + 1.0) * (v_max - v_min)

        # Altitude setpoint: [-1, 1] → [0, z_max] km
        altitude_setpoint = 0.5 * (action_clipped[..., 2] + 1.0) * z_max

        # Heading Controller (Proportional with Rate Limits)
        # Proportional controller: commands turn rate proportional to heading error
        # Rate-limited to prevent unrealistic instantaneous turns

        heading_gain = jnp.asarray(1.2)  # 1/s - proportional gain
        max_heading_rate = jnp.asarray(0.8)  # rad/s - maximum turn rate (~46°/s)

        # Compute shortest-path heading error in [-pi, pi).
        heading_error = wrap_pi(heading_setpoint - heading)

        # Command heading rate (proportional control with saturation)
        heading_rate_cmd = jnp.clip(
            heading_gain * heading_error, -max_heading_rate, max_heading_rate
        )

        # Integrate heading rate
        heading_next = wrap_pi(heading + dt * heading_rate_cmd)

        # Altitude Controller (Cascaded: Altitude → Climb Rate → Flight Path Angle)
        # Two-stage cascade:
        # 1. Altitude error → Desired climb rate (proportional with limits)
        # 2. Desired climb rate → Desired flight path angle (kinematic conversion)
        # First-order lag filter applied for smooth flight path angle transitions

        altitude_gain = jnp.asarray(1.6)  # 1/s - proportional gain for altitude error
        max_climb_rate_kms = jnp.asarray(0.08)  # km/s ≈ 80 m/s - maximum vertical speed
        flight_path_time_constant = jnp.asarray(0.9)  # s - first-order lag time constant

        # Stage 1: Altitude error → Desired climb rate
        # w = dz/dt (vertical velocity)
        altitude_error = altitude_setpoint - z
        climb_rate_desired_kms = jnp.clip(
            altitude_gain * altitude_error, -max_climb_rate_kms, max_climb_rate_kms
        )

        # Bound the climb command using the tangent-based flight-path approximation below.
        v_safe = jnp.maximum(v, 150.0)  # Minimum speed for flight path angle calculation
        flight_path_angle_limit = 0.90 * self.flight_path_angle_max  # rad - conservative limit
        max_achievable_climb_kms = (v_safe * jnp.tan(flight_path_angle_limit)) / 1000.0
        climb_rate_desired_kms = jnp.clip(
            climb_rate_desired_kms, -max_achievable_climb_kms, +max_achievable_climb_kms
        )

        # Stage 2: Desired climb rate → Desired flight path angle
        # γ = arctan(w / V_horizontal) ≈ arctan(w / V) for small angles
        climb_rate_desired_ms = 1000.0 * climb_rate_desired_kms  # Convert km/s → m/s
        flight_path_angle_desired = jnp.arctan2(climb_rate_desired_ms, v_safe)

        # Apply first-order lag filter for smooth transitions
        # Using exponential blend: α = 1 - exp(-dt/τ) for proper time-constant behavior
        flight_path_blend = 1.0 - jnp.exp(-dt / jnp.maximum(flight_path_time_constant, 1e-6))
        flight_path_angle_next = jnp.clip(
            flight_path_angle + flight_path_blend * (flight_path_angle_desired - flight_path_angle),
            self.flight_path_angle_min,
            self.flight_path_angle_max,
        )

        # Compute flight path angle rate (needed for load factor calculation)
        flight_path_angle_rate = (flight_path_angle_next - flight_path_angle) / jnp.maximum(
            dt, 1e-6
        )

        # Speed Controller (First-Order Tracking with Gravity Compensation)
        # Exponentially converge to target speed while accounting for gravity effects

        speed_time_constant = jnp.asarray(1.0)  # s - speed response time constant

        # Exponential blend factor for smooth convergence
        speed_blend = 1.0 - jnp.exp(-dt / jnp.maximum(speed_time_constant, 1e-6))

        # Clamp commanded speed to valid range
        speed_setpoint = jnp.clip(speed_setpoint, v_min, v_max)

        # Gravity component along flight path
        # When climbing (sin(γ) > 0): lose speed (negative acceleration)
        # When diving (sin(γ) < 0): gain speed (positive acceleration)
        gravity_speed_change = -g * jnp.sin(flight_path_angle_next) * dt  # m/s

        # Update speed: exponential tracking + gravity effect
        v_next = jnp.clip(
            v + speed_blend * (speed_setpoint - v) + gravity_speed_change, v_min, v_max
        )

        # Load Factor and Bank Angle (Kinematic Inference)
        # Dimensionless normal and lateral load components determine bank and load factor.

        V_safe = jnp.maximum(v_next, 1.0)  # Avoid division by zero

        # Normal load component: cos(gamma) + (V/g) * gamma_rate
        accel_z_component = jnp.cos(flight_path_angle_next) + (V_safe / g) * flight_path_angle_rate

        # Lateral load component: (V * cos(gamma) / g) * heading_rate
        accel_y_component = (V_safe * jnp.cos(flight_path_angle_next) / g) * heading_rate_cmd

        # Total load factor (Pythagorean combination)
        load_factor = jnp.clip(jnp.sqrt(accel_z_component**2 + accel_y_component**2), 0.1, 12.0)

        # Bank angle (roll) from lateral vs vertical acceleration
        roll_angle = jnp.arctan2(accel_y_component, accel_z_component)

        # Angle of Attack (Estimated from Load Factor)
        # Approximate angle of attack based on load factor
        # Higher G-load requires higher AoA to generate lift

        aoa_gain = jnp.asarray(0.08)  # rad per g - empirical gain
        angle_of_attack_next = jnp.clip(
            aoa_gain * (load_factor - 1.0),
            self.angle_of_attack_min,
            self.angle_of_attack_max,
        )

        # Pitch angle = flight path angle + angle of attack
        pitch_angle = jnp.clip(
            flight_path_angle_next + angle_of_attack_next,
            self.pitch_angle_min,
            self.pitch_angle_max,
        )

        # Kinematics (Position Integration)
        # Compute velocity components and integrate position

        # Horizontal velocity component (m/s)
        velocity_horizontal = v_next * jnp.cos(flight_path_angle_next)

        # World-frame velocity components (m/s)
        vx_ms = velocity_horizontal * jnp.cos(heading_next)
        vy_ms = velocity_horizontal * jnp.sin(heading_next)
        vz_ms = v_next * jnp.sin(flight_path_angle_next)

        # Velocity components for position update (km/s)
        vx_kms = 0.001 * vx_ms
        vy_kms = 0.001 * vy_ms
        vz_kms = 0.001 * vz_ms

        # Integrate position (km)
        x_next = x + dt * vx_kms
        y_next = y + dt * vy_kms
        z_next = z + dt * vz_kms

        # Control Surface Indicators (for visualization/logging)
        # Compute "virtual" control surface deflections for display purposes
        # These don't affect the physics but help visualize what the autopilot is doing

        throttle_time_constant = 0.8  # s - throttle response time
        throttle_blend = 1.0 - jnp.exp(-dt / throttle_time_constant)

        # Map commanded speed to throttle position [0, 1]
        throttle_target = jnp.clip(
            (speed_setpoint - v_min) / jnp.maximum(v_max - v_min, 1e-6), 0.0, 1.0
        )
        # Smooth throttle transitions
        throttle_cmd = jnp.clip(
            throttle_prev + throttle_blend * (throttle_target - throttle_prev), 0.0, 1.0
        )

        # Map roll angle to aileron deflection [-1, 1]
        # Reference: ±60° roll → full aileron deflection
        aileron_cmd = jnp.clip(roll_angle / jnp.deg2rad(60.0), -1.0, 1.0)

        # Map load factor to elevator deflection [-1, 1]
        # Reference: n=6g → full pull (5g above 1g baseline)
        elevator_cmd = jnp.clip((load_factor - 1.0) / 5.0, -1.0, 1.0)

        # Dead Agent Masking
        # Preserve the selected fields below for dead aircraft.

        x_next = alive * x_next + (1.0 - alive) * state["x"]
        y_next = alive * y_next + (1.0 - alive) * state["y"]
        z_next = alive * z_next + (1.0 - alive) * state["z"]
        v_next = alive * v_next + (1.0 - alive) * state["v"]
        heading_next = alive * heading_next + (1.0 - alive) * state["heading"]
        roll_angle = alive * roll_angle + (1.0 - alive) * state["roll"]
        flight_path_angle_next = (
            alive * flight_path_angle_next + (1.0 - alive) * state["flight_path_angle"]
        )
        angle_of_attack_next = (
            alive * angle_of_attack_next + (1.0 - alive) * state["angle_of_attack"]
        )
        throttle_cmd = alive * throttle_cmd + (1.0 - alive) * throttle_prev

        return {
            "x": x_next,
            "y": y_next,
            "z": z_next,
            "v": v_next,
            "vx": vx_ms,
            "vy": vy_ms,
            "vz": vz_ms,
            "heading": heading_next,
            "roll": roll_angle,
            "pitch": pitch_angle,
            "flight_path_angle": flight_path_angle_next,
            "angle_of_attack": angle_of_attack_next,
            "health": state["health"],
            "alive": alive,
            "type": state.get("type", jnp.ones_like(alive)),
            "tracked": state["tracked"],
            "ail_cmd": aileron_cmd,
            "ele_cmd": elevator_cmd,
            "thr_cmd": throttle_cmd,
            "n": load_factor,
        }

    def _step_agents(self, state: dict, action: jax.Array, max_thrust: float) -> dict:
        """Advance aircraft using aileron, elevator, and throttle inputs.

        Actions in ``[-1, 1]`` command roll rate, angle-of-attack rate, and thrust.
        Attitude and velocity direction evolve separately: velocity aligns toward
        the nose under gravity and angular limits. Speed integrates thrust, drag,
        and gravity before position is advanced. ``max_thrust`` scales propulsion.

        Positions use kilometers, velocity components use meters per second, and
        angles use radians.
        """

        # Helper Functions

        def wrap_pi(angle):
            """Wrap angles to the half-open interval [-pi, pi)."""
            return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

        def normalize(vec, eps: float = 1e-8):
            """Scale vectors by their length plus ``eps``."""
            norm = jnp.linalg.norm(vec, axis=-1, keepdims=True)
            return vec / (norm + eps)

        # State Unpacking

        # Position (km)
        x, y, z = state["x"], state["y"], state["z"]

        # Speed magnitude (m/s) and angles (rad)
        v = state["v"]
        heading = state["heading"]
        roll = state["roll"]
        pitch = state["pitch"]
        alive = state["alive"]

        # World-frame velocity (m/s), reconstructed if components are absent
        if "vx" in state:
            vx, vy, vz = state["vx"], state["vy"], state["vz"]
        else:
            # Reconstruct from speed and angles
            flight_path_angle = state["flight_path_angle"]
            v_horizontal = v * jnp.cos(flight_path_angle)
            vx = v_horizontal * jnp.cos(heading)
            vy = v_horizontal * jnp.sin(heading)
            vz = v * jnp.sin(flight_path_angle)

        # Action Decoding

        action_clipped = jnp.clip(action, -1.0, 1.0)
        aileron_cmd = action_clipped[..., 0]  # Roll rate command
        elevator_cmd = action_clipped[..., 1]  # Angle of attack rate command
        throttle_cmd = action_clipped[..., 2]  # Thrust command

        # Control Command Processing

        # Aileron → Roll rate (rad/s)
        roll_rate_cmd = aileron_cmd * self.roll_rate_max

        # Elevator → Angle of attack rate (rad/s)
        # Scale by speed fraction for smoother low-speed handling
        speed_fraction = jnp.clip(
            (v - self.v_min) / jnp.maximum(self.v_max - self.v_min, 1e-6), 0.0, 1.0
        )
        aoa_rate_gain = 0.85 + 0.15 * speed_fraction  # Reduced authority at low speed
        aoa_rate_cmd = elevator_cmd * self.angle_of_attack_rate_max * aoa_rate_gain

        # Throttle → Thrust fraction [0, 1]
        thrust_fraction = 0.5 * (throttle_cmd + 1.0)

        # Roll Dynamics (Bank Angle)
        # Integrate roll rate and clamp to maximum bank angle
        roll_next = wrap_pi(roll + roll_rate_cmd * self.time_delta)
        roll_next = jnp.clip(roll_next, -self.roll_cmd_max, self.roll_cmd_max)

        # Speed Dynamics (Energy Equation)
        # Speed changes based on thrust, drag, and gravity components

        # Thrust acceleration (m/s²)
        # Heterogeneous agents have different thrust capabilities via max_thrust multiplier
        max_thrust_acceleration = self.accel_rate * max_thrust
        thrust_acceleration = thrust_fraction * max_thrust_acceleration

        # Parasitic drag (m/s²)
        # Always-on aerodynamic resistance, increases with speed above v_min
        parasitic_drag_acceleration = self.parasitic_drag * jnp.maximum(v - self.v_min, 0.0)

        # Induced drag from maneuvering (m/s²)
        # High-G turns bleed energy proportional to load factor above 1g
        # Load factor n = 1/cos(φ) for coordinated turns
        load_factor = jnp.clip(
            1.0 / jnp.maximum(jnp.cos(roll_next), 0.15), 0.1, 12.0
        )  # Prevent division by zero at 90° bank
        g_excess = jnp.maximum(load_factor - 1.0, 0.0)
        induced_drag_acceleration = self.induced_drag_factor * g_excess

        # Gravity component along flight path (m/s²)
        # Gain energy when diving (vel_dir_z < 0), lose energy when climbing (vel_dir_z > 0)
        velocity_vector = jnp.stack([vx, vy, vz], axis=-1)
        velocity_magnitude = jnp.linalg.norm(velocity_vector, axis=-1)
        # Vertical component of unit velocity vector (sin of flight path angle)
        velocity_dir_z = jnp.where(
            velocity_magnitude > 1e-6,
            velocity_vector[..., 2] / velocity_magnitude,
            jnp.sin(pitch),  # Fallback to pitch if velocity is near zero
        )
        gravity_acceleration = -(self.gravity_energy_scale * self.g) * velocity_dir_z

        # Total speed change
        total_acceleration = (
            thrust_acceleration
            - parasitic_drag_acceleration
            - induced_drag_acceleration
            + gravity_acceleration
        )
        v_next = jnp.clip(v + total_acceleration * self.time_delta, self.v_min, self.v_max)

        # Heading Dynamics (Yaw from Coordinated Turn)
        # Arcade approximation: heading rate from bank angle (coordinated turn)
        # Heading rate: ψ̇ = -turn_gain · g · tan(φ) / V
        v_safe = jnp.maximum(v_next, 1.0)  # Avoid division by zero
        heading_rate = -self.turn_gain * self.g * jnp.tan(roll_next) / v_safe
        heading_rate = jnp.clip(heading_rate, -self.max_yaw_rate, self.max_yaw_rate)
        heading_next = wrap_pi(heading + heading_rate * self.time_delta)

        # Velocity Direction Evolution
        # The velocity direction evolves based on:
        # 1. Previous velocity direction
        # 2. Gravity pull (downward bias)
        # 3. Alignment toward nose direction (aerodynamic forces)
        # 4. Flight path angle limits (physical constraints)

        # --- Current velocity direction (unit vector) ---
        velocity_magnitude = jnp.linalg.norm(velocity_vector, axis=-1)
        # Fallback: if speed is near zero, use current attitude as initial direction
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

        # --- Apply gravity bias to velocity direction ---
        # Adds a small downward component each timestep (simulates gravity's effect on trajectory)
        gravity_magnitude = self.gravity_dir_scale * self.g * self.time_delta / v_safe
        velocity_dir = normalize(
            velocity_dir
            + gravity_magnitude[..., None] * jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)
        )

        # --- Enforce flight path angle limits (Part 1) ---
        # Clamp the vertical angle of velocity to prevent unrealistic climbs/dives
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

        # Reconstruct velocity direction with clamped flight path angle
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

        # Angle of Attack Dynamics
        # Elevator commands change angle of attack (nose pitch relative to flight path)
        # This generates lift and normal acceleration for maneuvering

        # Current angle of attack: difference between nose pitch and flight path angle
        angle_of_attack_current = jnp.clip(
            wrap_pi(pitch - flight_path_angle_clamped),
            self.angle_of_attack_min,
            self.angle_of_attack_max,
        )

        # Integrate angle of attack rate command
        angle_of_attack_next = jnp.clip(
            angle_of_attack_current + aoa_rate_cmd * self.time_delta,
            self.angle_of_attack_min,
            self.angle_of_attack_max,
        )

        # Reconstruct nose pitch from flight path angle + angle of attack
        pitch_next = jnp.clip(
            flight_path_angle_clamped + angle_of_attack_next,
            self.pitch_angle_min,
            self.pitch_angle_max,
        )
        pitch_next = jnp.clip(pitch_next, -jnp.deg2rad(89.5), jnp.deg2rad(89.5))

        # Nose Direction (Forward Vector from Attitude)
        # Compute 3D forward vector from heading and pitch angles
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

        # Velocity Alignment Toward Nose (Aerodynamic Coupling)
        # Velocity gradually aligns with nose direction (simulates aerodynamic forces)
        # Uses exponential blend for smooth, dt-consistent behavior
        alignment_blend = 1.0 - jnp.exp(-self.align_rate * self.time_delta)
        velocity_dir = normalize(velocity_dir + alignment_blend * (forward_vector - velocity_dir))

        # Misalignment Clamping (Prevent Excessive Divergence)
        # Limit the angle between nose and velocity to max_nose_vel_angle
        # Uses spherical linear interpolation (SLERP) only when needed

        dot_product = jnp.clip(jnp.sum(forward_vector * velocity_dir, axis=-1), -1.0, 1.0)
        misalignment_angle = jnp.arccos(dot_product)
        max_allowed_angle = self.max_nose_vel_angle

        needs_clamping = misalignment_angle > max_allowed_angle

        # SLERP calculation (only applied if needed)
        misalignment_safe = jnp.maximum(misalignment_angle, 1e-6)  # Avoid singularity at 0
        sin_misalignment = jnp.sin(misalignment_safe)

        # Interpolation weights for SLERP
        fraction = max_allowed_angle / misalignment_safe  # Ratio of allowed/actual angle
        weight_nose = jnp.sin((1.0 - fraction) * misalignment_safe) / (sin_misalignment + 1e-8)
        weight_velocity = jnp.sin(fraction * misalignment_safe) / (sin_misalignment + 1e-8)
        velocity_dir_clamped = normalize(
            weight_nose[..., None] * forward_vector + weight_velocity[..., None] * velocity_dir
        )

        velocity_dir = jnp.where(needs_clamping[..., None], velocity_dir_clamped, velocity_dir)

        # Re-enforce Flight Path Angle Limits (Part 2)
        # After alignment/clamping, re-apply flight path limits to maintain consistency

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

        # Update pitch to reflect final flight path angle + angle of attack
        pitch_next = jnp.clip(
            flight_path_angle_clamped2 + angle_of_attack_next,
            self.pitch_angle_min,
            self.pitch_angle_max,
        )
        pitch_next = jnp.clip(pitch_next, -jnp.deg2rad(89.5), jnp.deg2rad(89.5))

        # Heading-Track Coupling
        # Softly pull nose heading toward velocity track to reduce drift at 10 Hz
        # Still allows pointing maneuvers, just prevents excessive divergence
        heading_track_blend = 1.0 - jnp.exp(-self.hdg_track_rate * self.time_delta)
        heading_next = jnp.where(
            velocity_horizontal_norm2 > 1e-6,
            wrap_pi(heading_next + heading_track_blend * wrap_pi(velocity_track2 - heading_next)),
            heading_next,
        )

        # Final Misalignment Check (After Heading Coupling)
        # Recompute forward vector with updated heading and re-apply misalignment clamp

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

        dot_product_final = jnp.clip(
            jnp.sum(forward_vector_final * velocity_dir, axis=-1), -1.0, 1.0
        )
        misalignment_angle_final = jnp.arccos(dot_product_final)
        needs_clamping_final = misalignment_angle_final > max_allowed_angle

        misalignment_safe_final = jnp.maximum(misalignment_angle_final, 1e-6)
        sin_misalignment_final = jnp.sin(misalignment_safe_final)

        fraction_final = max_allowed_angle / misalignment_safe_final
        weight_nose_final = jnp.sin((1.0 - fraction_final) * misalignment_safe_final) / (
            sin_misalignment_final + 1e-8
        )
        weight_velocity_final = jnp.sin(fraction_final * misalignment_safe_final) / (
            sin_misalignment_final + 1e-8
        )
        velocity_dir_clamped_final = normalize(
            weight_nose_final[..., None] * forward_vector_final
            + weight_velocity_final[..., None] * velocity_dir
        )

        velocity_dir = jnp.where(
            needs_clamping_final[..., None], velocity_dir_clamped_final, velocity_dir
        )

        # Velocity Vector Reconstruction
        # Combine speed magnitude with finalized velocity direction
        velocity_vector_next = v_next[..., None] * velocity_dir
        vx_next = velocity_vector_next[..., 0]
        vy_next = velocity_vector_next[..., 1]
        vz_next = velocity_vector_next[..., 2]

        # Position Integration
        # Integrate velocity to update position (convert m/s to km/s with 0.001 factor)
        x_next = x + vx_next * self.time_delta * 0.001  # km
        y_next = y + vy_next * self.time_delta * 0.001  # km
        z_next = z + vz_next * self.time_delta * 0.001  # km

        # Derived State Variables
        # Compute flight path angle and angle of attack from final velocity and pitch
        flight_path_angle_next = jnp.arcsin(
            jnp.clip(vz_next / jnp.maximum(v_next, 1e-6), -1.0, 1.0)
        )
        angle_of_attack_next = wrap_pi(pitch_next - flight_path_angle_next)

        # Load factor for observations and logging (from coordinated turn model)
        load_factor_next = load_factor

        # Dead Agent Masking
        # Preserve the selected fields below for dead aircraft.
        x_next = alive * x_next + (1.0 - alive) * x
        y_next = alive * y_next + (1.0 - alive) * y
        z_next = alive * z_next + (1.0 - alive) * z
        v_next = alive * v_next + (1.0 - alive) * v
        heading_next = alive * heading_next + (1.0 - alive) * heading
        roll_next = alive * roll_next + (1.0 - alive) * roll
        pitch_next = alive * pitch_next + (1.0 - alive) * pitch
        flight_path_angle_next = (
            alive * flight_path_angle_next + (1.0 - alive) * state["flight_path_angle"]
        )
        angle_of_attack_next = (
            alive * angle_of_attack_next + (1.0 - alive) * state["angle_of_attack"]
        )
        vx_next = alive * vx_next + (1.0 - alive) * vx
        vy_next = alive * vy_next + (1.0 - alive) * vy
        vz_next = alive * vz_next + (1.0 - alive) * vz
        load_factor_next = alive * load_factor_next + (1.0 - alive) * state.get(
            "n", jnp.ones_like(alive)
        )

        return {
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
            "health": state["health"],
            "alive": alive,
            "type": state.get("type", jnp.ones_like(alive)),
            "tracked": state["tracked"],
            "ail_cmd": aileron_cmd,
            "ele_cmd": elevator_cmd,
            "thr_cmd": throttle_cmd,
            "n": load_factor_next,
        }

    def _step_agent_models(
        self,
        agent_state: dict,
        action: jax.Array,
        per_agent_thrust: float,
        is_team0: bool,
        is_team1: bool,
    ):
        return jax.lax.cond(
            (self.heuristic_model_team1 & is_team1) | (self.heuristic_model_team0 & is_team0),
            lambda _: self._heuristic_step_agents(agent_state, action, per_agent_thrust),
            lambda _: self._step_agents(agent_state, action, per_agent_thrust),
            operand=None,
        )

    # Main Environment API

    def step(self, states: tuple[dict, dict], actions: jax.Array | int, key: jax.Array):
        """Advance dynamics, combat, rewards, and observations by one timestep.

        Args:
            states: ``(aircraft, map)`` dictionaries from reset or a previous step.
            actions: Joint controls of shape ``(n_agents, 3)``, clipped to [-1, 1].
                Each team's flight model determines their meaning.
            key: Random key for sensing, communication, and waypoint sampling.

        Returns:
            ``(observation, next_states, reward, dones, episode_done)``. Observations
            have shape ``(n_agents, obs_dim)``; rewards and death flags have shape
            ``(n_agents,)``. Episode completion is a separate boolean scalar.
        """
        # Pre-process actions
        actions = jnp.clip(actions, -1.0, 1.0)

        # Step through individual agent physics models
        agent_states, map_state = states
        agent_states = self._v_step_models(
            agent_states,
            actions,
            self._per_agent_thrust,
            self._team0_mask,
            self._team1_mask,
        )

        num_agents = agent_states["x"].shape[0]
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        teams = self._per_agent_team
        tracked = agent_states["tracked"]

        # Get agents and teams that are alive going into this step
        alive_pre = agent_states["alive"]
        alive_team0_pre = jnp.sum(alive * (teams == 0))
        alive_team1_pre = jnp.sum(alive * (teams == 1))

        # Check waypoint status, if enabled
        hit_waypoint = 0
        waypoint_location = map_state["waypoint_location"]
        waypoint_enabled = map_state["waypoint_enabled"]
        if self.enable_waypoints:
            hit_waypoint = (map_state["waypoint_enabled"] > 0) * (
                (x >= waypoint_location[0])
                & (x <= waypoint_location[2])
                & (y >= waypoint_location[1])
                & (y <= waypoint_location[3])
            )

            key, waypoint_time_key, waypoint_location_key, waypoint_appear_key = jax.random.split(
                key, 4
            )
            waypoint_enabled = waypoint_enabled - self.time_delta
            waypoint_enabled = (jnp.sum(hit_waypoint) == 0).astype(jnp.float32) * waypoint_enabled
            waypoint_appear = (waypoint_enabled <= 0) & (
                jax.random.uniform(waypoint_appear_key) < 0.05
            )
            new_waypoint_location = jax.random.uniform(
                waypoint_location_key,
                shape=(2,),
                minval=jnp.zeros(2),
                maxval=jnp.array(self.limits) - self.waypoint_size,
            )
            new_waypoint_location = jnp.array(
                [
                    new_waypoint_location[0],
                    new_waypoint_location[1],
                    new_waypoint_location[0] + self.waypoint_size,
                    new_waypoint_location[1] + self.waypoint_size,
                ]
            )
            new_waypoint_time = jax.random.uniform(waypoint_time_key, minval=50, maxval=100)
            waypoint_location = (
                waypoint_appear * new_waypoint_location + (1 - waypoint_appear) * waypoint_location
            )
            waypoint_enabled = jnp.maximum(waypoint_enabled, 0)
            waypoint_enabled = waypoint_enabled + waypoint_appear * new_waypoint_time

        # Check if any agents are out of bounds
        out_of_bounds = (
            (x < 0)
            | (x > self.limits[0])
            | (y < 0)
            | (y > self.limits[1])
            | (z < 0)
            | (z > self.limits[2])
        )
        alive = alive * (1 - out_of_bounds)

        # Check collisions
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dz = z[:, None] - z[None, :]
        collided = (
            (jnp.square(dx) + jnp.square(dy) < self.collision_range)
            & (jnp.abs(dz) < self.collision_altitude)
            & (alive[:, None] == 1)
            & (alive[None, :] == 1)
        )
        collided = collided.astype(jnp.float32)
        collided = collided - jnp.diag(jnp.diag(collided))
        collided = jnp.sum(collided, axis=1) > 0
        alive = alive * (1 - collided)

        # Check obstacle collisions
        boxes = self._maps["boxes"][map_state["map_idx"]]
        hit_box = (
            (x[:, None] > boxes[None, :, 0])
            & (x[:, None] < boxes[None, :, 2])
            & (y[:, None] > boxes[None, :, 1])
            & (y[:, None] < boxes[None, :, 3])
        )
        hit_box = jnp.sum(hit_box.astype(jnp.float32), axis=1) > 0
        hit_box = hit_box.astype(jnp.float32)
        alive = alive * (1 - hit_box)

        # Check detection and damage
        dist_3d = dx * dx + dy * dy + dz * dz
        very_close = (dist_3d) < self.very_close_cone_depth

        # Build body-like frame for observer
        cos_pitch = jnp.cos(agent_states["pitch"])
        sin_pitch = jnp.sin(agent_states["pitch"])
        cos_heading = jnp.cos(agent_states["heading"])
        sin_heading = jnp.sin(agent_states["heading"])
        observer_forward = jnp.stack(
            [cos_pitch * cos_heading, cos_pitch * sin_heading, sin_pitch], axis=-1
        )

        world_up = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
        world_up = jnp.broadcast_to(world_up, observer_forward.shape)
        observer_right = jnp.cross(world_up, observer_forward)
        observer_right_norm = jnp.linalg.norm(observer_right, axis=-1, keepdims=True)
        observer_right = jnp.where(
            observer_right_norm > 1e-6,
            observer_right / observer_right_norm,
            jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
        )
        observer_up = jnp.cross(observer_forward, observer_right)

        # Apply roll rotation to body frame axes
        roll = agent_states["roll"]
        cos_roll = jnp.cos(roll)[:, None]
        sin_roll = jnp.sin(roll)[:, None]
        right_horizontal = observer_right
        up_horizontal = observer_up
        # Rotation matrix application: [right; up] = R(roll) * [right_h; up_h]
        observer_right = cos_roll * right_horizontal - sin_roll * up_horizontal
        observer_up = sin_roll * right_horizontal + cos_roll * up_horizontal

        observer_forward = observer_forward[None, :, :]
        observer_right = observer_right[None, :, :]
        observer_up = observer_up[None, :, :]

        # Compute unit line-of-sight vectors between all agent pairs
        los = jnp.stack([dx, dy, dz], axis=-1)
        los = los / (jnp.sqrt(jnp.maximum(dist_3d, 1e-6))[..., None])

        # Project line-of-sight vectors into each observer's body frame
        los_forward = jnp.sum(los * observer_forward, axis=-1)  # Along nose direction
        los_right = jnp.sum(los * observer_right, axis=-1)  # Along right wing
        los_up = jnp.sum(los * observer_up, axis=-1)  # Along dorsal direction

        # Compute bearing angles in body frame (for cone detection)
        yaw_error = jnp.arctan2(los_right, los_forward)
        pitch_error = jnp.arctan2(
            los_up,
            jnp.maximum(
                jnp.sqrt(jnp.maximum(0.0, los_forward * los_forward + los_right * los_right)),
                1e-6,
            ),
        )

        # Check if targets are within angular bounds of sensor/weapon cones
        in_view_cone = (jnp.abs(yaw_error) <= self.cone_horizontal_angle / 2) & (
            jnp.abs(pitch_error) <= self.cone_vertical_angle / 2
        )
        in_damage_cone = (jnp.abs(yaw_error) <= self.damage_cone_horizontal_angle / 2) & (
            jnp.abs(pitch_error) <= self.damage_cone_vertical_angle / 2
        )

        # Squared distance ratios: zero at the observer, one at the maximum range.
        distance_ratio_view = dist_3d / self.view_range_sq
        distance_ratio_damage = dist_3d / self.damage_range_sq

        if self.use_stochastic_obs:
            # Probabilistic detection: closer targets more likely to be detected
            # Targets outside cone get score > 1.0 (guaranteed miss)
            detection_probability = jnp.clip(distance_ratio_view, 0.0, 1.0) + (~in_view_cone) * 1.1
            key, stochastic_detection_key = jax.random.split(key)
            random_threshold = jax.random.uniform(
                stochastic_detection_key, shape=detection_probability.shape
            )
            stochastic_detected = detection_probability < random_threshold
            # Always detect targets in the weapon cone within sensor range.
            stochastic_detected = stochastic_detected | (
                (distance_ratio_view <= 1.0) & in_damage_cone
            )
        else:
            # Deterministic detection: binary in-range + in-cone check
            stochastic_detected = (distance_ratio_view <= 1.0) & in_view_cone

        # Check weapon engagement conditions
        can_shoot_target = (distance_ratio_damage <= 1.0) & in_damage_cone
        can_detect = (
            (teams[:, None] != teams[None, :]) & (alive[:, None] == 1) & (alive[None, :] == 1)
        )
        has_detected = can_detect & (very_close | stochastic_detected)

        # Damage requires detection AND weapon lock
        is_weapon_locked = can_detect & can_shoot_target & has_detected
        is_weapon_locked = is_weapon_locked.astype(jnp.float32)

        # Accumulate tracking time for sustained lock, reset when lock breaks
        tracked = jnp.where(is_weapon_locked, tracked + self.time_delta, 0.0)
        # Damage ramps linearly from min to max tracking time
        damage_multiplier = (
            jnp.clip(tracked, self.min_tracking_time, self.max_tracking_time)
            - self.min_tracking_time
        )
        damage_received_per_agent = jnp.sum(damage_multiplier, axis=1)

        # Update agent health
        has_detected = has_detected.astype(jnp.float32)
        detected_by_count = jnp.sum(has_detected, axis=1)  # How many enemies see me
        health = (
            agent_states["health"]
            - damage_received_per_agent * self.damage_per_second * self.time_delta
            + self.healing_per_second * self.time_delta
            + self._per_agent_max_health * hit_waypoint  # Full heal on waypoint
        ) * alive
        health = jnp.clip(health, 0, self._per_agent_max_health)

        # Aggregate detection and damage statistics for rewards
        enemies_detected_count = jnp.sum(has_detected, axis=0)  # How many enemies I see
        damage_dealt_to_enemies = jnp.sum(damage_multiplier, axis=0)

        alive = alive * (health > 0)
        alive_team0 = jnp.sum(alive * (teams == 0))
        alive_team1 = jnp.sum(alive * (teams == 1))

        map_state = {
            "map_idx": map_state["map_idx"],
            "waypoint_location": waypoint_location,
            "waypoint_enabled": waypoint_enabled,
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }
        episode_done = (alive_team0 == 0) & (alive_team1 == 0)
        if self.episode_ends_one_team_dead:
            episode_done = episode_done | (alive_team0 == 0) | (alive_team1 == 0)
        if self.max_episode_length is not None:
            episode_done = episode_done | (map_state["episode_length"] >= self.max_episode_length)

        reward_info = {
            "reward_game_won": jnp.zeros((num_agents,)),
            "reward_defeat_one_opponent": jnp.zeros((num_agents,)),
            "reward_detection": jnp.zeros((num_agents,)),
            "reward_damage": jnp.zeros((num_agents,)),
            "reward_idle": jnp.zeros((num_agents,)),
            "reward_agent_disabled": jnp.zeros((num_agents,)),
            "reward_collision_agent": jnp.zeros((num_agents,)),
            "reward_collision_obstacle": jnp.zeros((num_agents,)),
        }

        if self.reward_hit_waypoint > 0:
            reward = self.reward_hit_waypoint * hit_waypoint
        else:
            reward = jnp.zeros(num_agents)

        reward = reward + self._per_agent_idle_reward

        if self.reward_defeat_one_opponent > 0:
            reward_defeat_one_opponent = (
                (alive_team0 - alive_team0_pre) * (teams == 0) * alive / (alive_team0 + 1)
                - (alive_team1 - alive_team1_pre) * (teams == 0) * alive / (alive_team0 + 1)
                - (alive_team0 - alive_team0_pre) * (teams == 1) * alive / (alive_team1 + 1)
                + (alive_team1 - alive_team1_pre) * (teams == 1) * alive / (alive_team1 + 1)
            )
            reward = reward + self.reward_defeat_one_opponent * reward_defeat_one_opponent
            reward_info["reward_defeat_one_opponent"] = (
                self.reward_defeat_one_opponent * reward_defeat_one_opponent
            )

        if self.reward_detection > 0:
            # Reward detections and penalize exposure at a lower weight.
            reward_detection = (
                0.5 * enemies_detected_count * self.time_delta * alive
                - 0.2 * detected_by_count * self.time_delta * alive
            )
            reward = reward + self.reward_detection * reward_detection
            reward_info["reward_detection"] = self.reward_detection * reward_detection

        if self.reward_damage > 0:
            # Reward damage dealt and penalize damage received at half weight.
            reward_damage = (
                damage_dealt_to_enemies * self.time_delta * alive
                - 0.5 * damage_received_per_agent * self.time_delta * alive
            )
            reward = reward + self.reward_damage * reward_damage
            reward_info["reward_damage"] = self.reward_damage * reward_damage

        # Negative reward for being idle
        if self.reward_idle > 0:
            reward_idle = 0.01 * self.time_delta * alive
            reward = reward - self.reward_idle * reward_idle
            reward_info["reward_idle"] = -self.reward_idle * reward_idle

        if self.reward_collision_agent > 0:
            reward_collision_agent = collided
            reward = reward - self.reward_collision_agent * reward_collision_agent
            reward_info["reward_collision_agent"] = (
                -self.reward_collision_agent * reward_collision_agent
            )

        if self.reward_collision_obstacle > 0:
            reward_collision_obstacle = (out_of_bounds + hit_box) * alive
            reward = reward - self.reward_collision_obstacle * reward_collision_obstacle
            reward_info["reward_collision_obstacle"] = (
                -self.reward_collision_obstacle * reward_collision_obstacle
            )

        if self.reward_agent_disabled > 0:
            reward_agent_disabled = (1 - alive) * alive_pre
            reward = reward - self.reward_agent_disabled * reward_agent_disabled
            reward_info["reward_agent_disabled"] = (
                -self.reward_agent_disabled * reward_agent_disabled
            )

        # Award each surviving aircraft when the opposing team has been eliminated.
        game_won_reward = (alive_team1 == 0) * (teams == 0) * alive + (alive_team0 == 0) * (
            teams == 1
        ) * alive
        # Scale auxiliary terms separately from the elimination bonus.
        reward = map_state["aux_rewards_factor"] * reward + self.reward_game_won * game_won_reward
        reward_info["reward_game_won"] = self.reward_game_won * game_won_reward

        # Normalize by both teams' combined aircraft count.
        if self.divide_reward_by_team_size:
            reward = reward / num_agents
        reward = reward * alive_pre  # if agent was already dead, reward is zero

        agent_states = {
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
            "tracked": tracked,
            "ail_cmd": agent_states["ail_cmd"],
            "ele_cmd": agent_states["ele_cmd"],
            "thr_cmd": agent_states["thr_cmd"],
            "n": agent_states["n"],
        }
        if self.debug_reward:
            for k, v in reward_info.items():
                agent_states[k] = v

        next_states = (agent_states, map_state)

        key = jax.random.split(key, num_agents)
        obs = self.v_get_observation(
            next_states,
            has_detected,
            damage_received_per_agent > 0,
            key,
            jnp.arange(num_agents),
        )

        dones = (1 - alive).astype(jnp.bool_)

        return obs, next_states, reward, dones, episode_done

    def get_dones(self, states):
        """Return alive flags, despite the method name.

        For per-aircraft death flags, use the ``dones`` result returned by ``step``.
        """
        return states[0]["alive"]

    def get_observation(self, states: tuple[dict, dict], has_detected, took_damage, rng, agent_id):
        """Build one aircraft's observation, with ego first and contacts by distance.

        Each aircraft slot contains seen status, relative team, position, heading,
        speed, health, and one-hot type. Ego position, heading, and speed are absolute;
        contact positions use the ego body frame and visibility masking. Four ego
        attitude features follow the aircraft slots, then optional waypoint and
        obstacle features.

        Args:
            states: ``(aircraft, map)`` state dictionaries.
            has_detected: Detection matrix indexed by target row and observer column.
            took_damage: Accepted by the observation interface; currently unused.
            rng: Random key for communication.
            agent_id: Aircraft index whose observation is requested.

        Returns:
            A vector of shape ``(obs_dim,)`` after detection sharing.
        """
        agent_states, map_state = states
        num_agents = agent_states["x"].shape[0]
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        teams = self._per_agent_team

        # Get distances from current agent to other agents
        distance = jnp.sqrt(
            jnp.square(x[agent_id] - x) + jnp.square(y[agent_id] - y) + jnp.square(z[agent_id] - z)
        )

        # Determine comms
        if self.use_stochastic_comm:
            # Scale distance by max communication range, can be greater than 1 which is clipped
            rescaled_distance = distance / self.max_communication_range
            rescaled_distance = jnp.clip(rescaled_distance, 0, 1)

            # Dead and enemy agents are out of communication range (their distance is always > rand)
            rescaled_distance = (
                rescaled_distance + (1 - alive[None, :]) * 2 + (teams[agent_id] != teams[None, :])
            )
            rand = jax.random.uniform(rng, shape=rescaled_distance.shape, dtype=jnp.float32)
            communicate = rescaled_distance <= rand

            # Rows are targets and columns are observers. Add observer self-visibility,
            # then retain reports from living allies that can communicate with ego.
            seen = (has_detected + jnp.eye(has_detected.shape[0], dtype=jnp.float32)) * communicate
        else:
            # Combine all detections with living teammate self-visibility.
            seen = has_detected + jnp.eye(has_detected.shape[0], dtype=jnp.float32) * (
                teams[agent_id] == teams[None, :]
            ) * (alive[None, :] > 0)

        # A target is visible if any retained observer reports it.
        seen = jnp.sum(seen, axis=1) > 0

        # Sort indices so ego is first and nearest visible agents follow
        # Rank unseen aircraft after visible aircraft using a value beyond the arena diagonal.
        ranking = jnp.where(
            seen,
            distance,
            jnp.square(self.limits[0] + self.limits[1] + self.limits[2]) + 1,
        )
        # Ensure that the current ego agent gets placed first after sorting
        ranking = jnp.where(jnp.arange(num_agents) == agent_id, -1, ranking)
        # Sort agent rankings; order is ego -> seen agents by order of distance -> unseen agents
        sorted_indices = jnp.argsort(ranking).flatten()

        # Build relative features
        relative_team = (teams == teams[agent_id]).astype(jnp.float32)
        # Get positions of other agents relative to ego agent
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

        # Construct ego agent's body frame coordinate system
        forward = jnp.array(
            [cos_pitch * cos_heading, cos_pitch * sin_heading, sin_pitch],
            dtype=jnp.float32,
        )
        world_up = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
        right_horizontal = jnp.cross(world_up, forward)
        right_horizontal_norm = jnp.linalg.norm(right_horizontal)
        right_horizontal = jnp.where(
            right_horizontal_norm > 1e-6,
            right_horizontal / right_horizontal_norm,
            jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),  # Fallback for vertical flight
        )
        up_horizontal = jnp.cross(forward, right_horizontal)

        # Apply roll rotation to complete body frame
        cos_roll = jnp.cos(roll_ego)
        sin_roll = jnp.sin(roll_ego)
        right = cos_roll * right_horizontal - sin_roll * up_horizontal
        up = sin_roll * right_horizontal + cos_roll * up_horizontal

        # Transform world-frame relative positions into ego's body frame
        relative_position_world = jnp.stack([relative_x, relative_y, relative_z], axis=-1)
        relative_x = jnp.sum(relative_position_world * forward[None, :], axis=-1)  # Forward/aft
        relative_y = jnp.sum(relative_position_world * right[None, :], axis=-1)  # Right/left
        relative_z = jnp.sum(relative_position_world * up[None, :], axis=-1)  # Up/down

        relative_heading = agent_states["heading"] - agent_states["heading"][agent_id]
        relative_heading = (relative_heading + jnp.pi) % (2.0 * jnp.pi) - jnp.pi
        relative_v = agent_states["v"] - agent_states["v"][agent_id]

        relative_x = relative_x.at[agent_id].set(agent_states["x"][agent_id])
        relative_y = relative_y.at[agent_id].set(agent_states["y"][agent_id])
        relative_z = relative_z.at[agent_id].set(agent_states["z"][agent_id])
        relative_heading = relative_heading.at[agent_id].set(agent_states["heading"][agent_id])
        relative_v = relative_v.at[agent_id].set(agent_states["v"][agent_id])

        # Build observation vector for detected agents
        # Binary flag indicating whether agent is detected/known
        seen_obs = seen[sorted_indices][: self.max_agent_in_vec_obs][..., None]
        # Binary flag indicating whether detected agent is on same team
        relative_team_obs = (seen * relative_team)[sorted_indices][: self.max_agent_in_vec_obs][
            ..., None
        ]
        x_pos_obs = (seen * relative_x)[sorted_indices][: self.max_agent_in_vec_obs][
            ..., None
        ] / self.limits[0]
        y_pos_obs = (seen * relative_y)[sorted_indices][: self.max_agent_in_vec_obs][
            ..., None
        ] / self.limits[1]
        z_pos_obs = (seen * relative_z)[sorted_indices][: self.max_agent_in_vec_obs][
            ..., None
        ] / self.limits[2]

        absolute_heading_obs = (seen * relative_heading)[sorted_indices[0:1]] / jnp.pi
        relative_heading_obs = (seen * relative_heading)[sorted_indices[1:]] / jnp.pi
        heading_obs = jnp.concatenate([absolute_heading_obs, relative_heading_obs])[
            : self.max_agent_in_vec_obs
        ][..., None]

        absolute_speed_obs = ((seen * relative_v)[sorted_indices[0:1]] - self.v_min) / (
            self.v_max - self.v_min
        )
        relative_speed_obs = ((seen * relative_v)[sorted_indices[1:]]) / (self.v_max - self.v_min)
        speed_obs = jnp.concatenate([absolute_speed_obs, relative_speed_obs])[
            : self.max_agent_in_vec_obs
        ][..., None]

        health_obs = (seen * agent_states["health"])[sorted_indices][: self.max_agent_in_vec_obs][
            ..., None
        ] / self._per_agent_max_health[sorted_indices][: self.max_agent_in_vec_obs][..., None]

        agent_type_obs = (
            seen[..., None]
            * jax.nn.one_hot(agent_states["type"], num_classes=self._num_agent_types)
        )[sorted_indices][: self.max_agent_in_vec_obs]

        vector_obs = jnp.concatenate(
            [
                seen_obs,
                relative_team_obs,
                x_pos_obs,
                y_pos_obs,
                z_pos_obs,
                heading_obs,
                speed_obs,
                health_obs,
                agent_type_obs,
            ],
            axis=1,
        )
        vector_obs = vector_obs.flatten()

        # Build "ego-specific" observations
        ego_specific_obs = jnp.array(
            [
                (agent_states["angle_of_attack"][agent_id] - self.angle_of_attack_min)
                / (self.angle_of_attack_max - self.angle_of_attack_min),
                (agent_states["flight_path_angle"][agent_id] - self.flight_path_angle_min)
                / (self.flight_path_angle_max - self.flight_path_angle_min),
                (agent_states["pitch"][agent_id] - self.pitch_angle_min)
                / (self.pitch_angle_max - self.pitch_angle_min),
                (agent_states["roll"][agent_id] - self.roll_min) / (self.roll_max - self.roll_min),
            ]
        )
        vector_obs = jnp.concatenate([vector_obs, ego_specific_obs])

        # Build optional waypoint/box obs
        additional_obs = []
        if self.enable_waypoints:
            wp_normalizer_sub = jnp.array(
                [
                    agent_states["x"][agent_id],
                    agent_states["y"][agent_id],
                    agent_states["x"][agent_id],
                    agent_states["y"][agent_id],
                ]
            )
            wp_normalizer_div = jnp.array(
                [
                    self.limits[0],
                    self.limits[1],
                    self.limits[0],
                    self.limits[1],
                ]
            )
            relative_waypoint_loc = (
                map_state["waypoint_location"] - wp_normalizer_sub
            ) / wp_normalizer_div
            additional_obs.append(relative_waypoint_loc.flatten())
            additional_obs.append(jnp.array([map_state["waypoint_enabled"]]))
        if self._maps_names != "empty":
            boxes = self._maps["boxes"][map_state["map_idx"]]
            box_normalizer_div = jnp.array(
                [
                    [
                        self.limits[0],
                        self.limits[1],
                        self.limits[0],
                        self.limits[1],
                    ]
                ]
            )
            boxes = boxes / jnp.expand_dims(box_normalizer_div, axis=0)
            additional_obs.append(boxes.flatten())
        if len(additional_obs) > 0:
            vector_obs = jnp.concatenate([vector_obs] + additional_obs)

        return vector_obs

    # Utility Methods

    def get_render_data(self, states: tuple[dict, dict]):
        """Return aircraft IDs, teams, alive flags, positions, and headings.

        The resulting dictionary contains JAX arrays and can be produced under JIT.
        Positions are in kilometers and headings are in radians.
        """
        agent_states, _ = states
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        heading = agent_states["heading"]
        teams = self._per_agent_team

        meta = {
            "agent_id": jnp.arange(x.shape[0], dtype=jnp.int32),
            "team": teams.astype(jnp.uint8),
            "alive": alive.astype(jnp.uint8),
            "x": x.astype(jnp.float32),
            "y": y.astype(jnp.float32),
            "z": z.astype(jnp.float32),
            "heading": heading.astype(jnp.float32),
        }
        return meta

    def set_aux_reward_factor(self, state: tuple[dict, dict], aux_rewards_factor):
        """Update the map state's auxiliary reward multiplier and return the state.

        Mutates the supplied map dictionary. The multiplier scales all reward terms
        except the game-won term, before normalization and dead-aircraft masking.
        """
        agent_states, map_states = state
        map_states["aux_rewards_factor"] = aux_rewards_factor
        return (agent_states, map_states)

    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict]]:
        """Sample a map and initial aircraft state, then return observations and state.

        Positions and headings use team-specific spawn regions. Initial speeds are
        290--310 m/s, roll and flight-path angle are zero, and angle of attack uses
        the configured trim value. Three position-resampling passes reduce initial
        collisions. ``key`` controls all initialization and observation randomness.
        """

        # Select map
        key, map_key = jax.random.split(key, 2)
        n_maps = self._maps["boxes"].shape[0]  # number of map instances
        map_idx = jax.random.randint(map_key, shape=(), minval=0, maxval=n_maps)
        map_state = {
            "map_idx": map_idx,
            "waypoint_location": jnp.zeros(4),
            "waypoint_enabled": jnp.float32(0),
            "aux_rewards_factor": jnp.float32(1),
            "episode_length": jnp.int32(0),
        }

        # Initialize spawn positions
        key, x_key_team_a, x_key_team_b = jax.random.split(key, 3)
        x = self._per_agent_team * jax.random.uniform(
            x_key_team_a,
            shape=(self.n_agents,),
            minval=self._maps["start_pos_team_a"][map_idx][0],
            maxval=self._maps["start_pos_team_a"][map_idx][2],
            dtype=jnp.float32,
        ) + (1 - self._per_agent_team) * jax.random.uniform(
            x_key_team_b,
            shape=(self.n_agents,),
            minval=self._maps["start_pos_team_b"][map_idx][0],
            maxval=self._maps["start_pos_team_b"][map_idx][2],
            dtype=jnp.float32,
        )
        key, y_key_team_a, y_key_team_b = jax.random.split(key, 3)
        y = self._per_agent_team * jax.random.uniform(
            y_key_team_a,
            shape=(self.n_agents,),
            minval=self._maps["start_pos_team_a"][map_idx][1],
            maxval=self._maps["start_pos_team_a"][map_idx][3],
            dtype=jnp.float32,
        ) + (1 - self._per_agent_team) * jax.random.uniform(
            y_key_team_b,
            shape=(self.n_agents,),
            minval=self._maps["start_pos_team_b"][map_idx][1],
            maxval=self._maps["start_pos_team_b"][map_idx][3],
            dtype=jnp.float32,
        )
        key, z_key_team_a, z_key_team_b = jax.random.split(key, 3)
        z = self._per_agent_team * jax.random.uniform(
            z_key_team_a,
            shape=(self.n_agents,),
            minval=self._maps["start_height_team_a"][map_idx][0],
            maxval=self._maps["start_height_team_a"][map_idx][1],
            dtype=jnp.float32,
        ) + (1 - self._per_agent_team) * jax.random.uniform(
            z_key_team_b,
            shape=(self.n_agents,),
            minval=self._maps["start_height_team_b"][map_idx][0],
            maxval=self._maps["start_height_team_b"][map_idx][1],
            dtype=jnp.float32,
        )

        # Keep spawn altitudes safely away from the ground/ceiling.
        z = jnp.clip(z, self.spawn_altitude_min_km, self.spawn_altitude_max_km)

        # Initialize headings
        key, heading_key_team_a, heading_key_team_b = jax.random.split(key, 3)
        heading = self._per_agent_team * jax.random.uniform(
            heading_key_team_a,
            shape=(self.n_agents,),
            minval=self._maps["start_heading_a"][map_idx][0],
            maxval=self._maps["start_heading_a"][map_idx][1],
            dtype=jnp.float32,
        ) + (1 - self._per_agent_team) * jax.random.uniform(
            heading_key_team_b,
            shape=(self.n_agents,),
            minval=self._maps["start_heading_b"][map_idx][0],
            maxval=self._maps["start_heading_b"][map_idx][1],
            dtype=jnp.float32,
        )

        # Initialize speeds
        key, speed_key_team_a, speed_key_team_b = jax.random.split(key, 3)
        speed = self._per_agent_team * jax.random.uniform(
            speed_key_team_a,
            shape=(self.n_agents,),
            minval=290,
            maxval=310,
            dtype=jnp.float32,
        ) + (1 - self._per_agent_team) * jax.random.uniform(
            speed_key_team_b,
            shape=(self.n_agents,),
            minval=290,
            maxval=310,
            dtype=jnp.float32,
        )

        # Initialize angles
        roll = jnp.zeros(self.n_agents, dtype=jnp.float32)
        flight_path_angle = jnp.zeros(self.n_agents, dtype=jnp.float32)
        angle_of_attack = jnp.ones(self.n_agents, dtype=jnp.float32) * self.aoa_trim
        pitch = flight_path_angle + angle_of_attack
        # Initial velocity vector (m/s). Start aligned with flight-path direction
        # (flight_path_angle) and heading.
        vxy = speed * jnp.cos(flight_path_angle)
        vx = vxy * jnp.cos(heading)
        vy = vxy * jnp.sin(heading)
        vz = speed * jnp.sin(flight_path_angle)

        # Initialize starting Gs
        n = jnp.ones(self.n_agents, dtype=jnp.float32)

        # Initialize stick/throttle controls
        ail_cmd = jnp.zeros(self.n_agents, dtype=jnp.float32)
        ele_cmd = jnp.zeros(self.n_agents, dtype=jnp.float32)
        thr_cmd = (self.parasitic_drag * jnp.maximum(speed - self.v_min, 0.0)) / (
            self.accel_rate * self._per_agent_thrust
        )
        thr_cmd = jnp.clip(thr_cmd, 0.0, 1.0)
        thr_cmd = 2.0 * thr_cmd - 1.0

        # Anti-collision re-sampling
        # Iteratively resample colliding agents to prevent spawn-kill scenarios
        for _ in range(3):
            safety_margin = 0.2  # km - extra buffer beyond collision radius

            # Compute effective collision check radius (stored value is squared)
            base_radius = jnp.sqrt(self.collision_range)  # km
            effective_radius = base_radius + safety_margin  # km
            effective_radius_sq = effective_radius * effective_radius  # km^2

            # Check for agent-agent collisions
            xy_distance_sq = jnp.square(x[:, None] - x[None, :]) + jnp.square(
                y[:, None] - y[None, :]
            )
            z_distance = jnp.abs(z[:, None] - z[None, :])
            agent_collision_matrix = (xy_distance_sq < effective_radius_sq) & (
                z_distance < self.collision_altitude + safety_margin
            )
            agent_collision_matrix = agent_collision_matrix.astype(jnp.float32)
            agent_collision_matrix = agent_collision_matrix - jnp.diag(
                jnp.diag(agent_collision_matrix)
            )  # Remove self
            agent_collided = jnp.sum(agent_collision_matrix, axis=1) > 0

            # Check for agent-obstacle collisions
            boxes = self._maps["boxes"][map_state["map_idx"]]
            obstacle_collision = (
                (x[:, None] > boxes[None, :, 0] - safety_margin)
                & (x[:, None] < boxes[None, :, 2] + safety_margin)
                & (y[:, None] > boxes[None, :, 1] - safety_margin)
                & (y[:, None] < boxes[None, :, 3] + safety_margin)
            )
            obstacle_collided = jnp.sum(obstacle_collision.astype(jnp.float32), axis=1) > 0

            # Resample any agent in collision
            need_to_resample = agent_collided | obstacle_collided

            key, x_new_key_team_a, x_new_key_team_b = jax.random.split(key, 3)
            x_new = self._per_agent_team * jax.random.uniform(
                x_new_key_team_a,
                shape=(self.n_agents,),
                minval=self._maps["start_pos_team_a"][map_idx][0],
                maxval=self._maps["start_pos_team_a"][map_idx][2],
                dtype=jnp.float32,
            ) + (1 - self._per_agent_team) * jax.random.uniform(
                x_new_key_team_b,
                shape=(self.n_agents,),
                minval=self._maps["start_pos_team_b"][map_idx][0],
                maxval=self._maps["start_pos_team_b"][map_idx][2],
                dtype=jnp.float32,
            )

            key, y_new_key_team_a, y_new_key_team_b = jax.random.split(key, 3)
            y_new = self._per_agent_team * jax.random.uniform(
                y_new_key_team_a,
                shape=(self.n_agents,),
                minval=self._maps["start_pos_team_a"][map_idx][1],
                maxval=self._maps["start_pos_team_a"][map_idx][3],
                dtype=jnp.float32,
            ) + (1 - self._per_agent_team) * jax.random.uniform(
                y_new_key_team_b,
                shape=(self.n_agents,),
                minval=self._maps["start_pos_team_b"][map_idx][1],
                maxval=self._maps["start_pos_team_b"][map_idx][3],
                dtype=jnp.float32,
            )

            key, z_new_key_team_a, z_new_key_team_b = jax.random.split(key, 3)
            z_new = self._per_agent_team * jax.random.uniform(
                z_new_key_team_a,
                shape=(self.n_agents,),
                minval=self._maps["start_height_team_a"][map_idx][0],
                maxval=self._maps["start_height_team_a"][map_idx][1],
                dtype=jnp.float32,
            ) + (1 - self._per_agent_team) * jax.random.uniform(
                z_new_key_team_b,
                shape=(self.n_agents,),
                minval=self._maps["start_height_team_b"][map_idx][0],
                maxval=self._maps["start_height_team_b"][map_idx][1],
                dtype=jnp.float32,
            )

            x = jnp.where(need_to_resample, x_new, x)
            y = jnp.where(need_to_resample, y_new, y)
            z = jnp.where(need_to_resample, z_new, z)

        health = self._per_agent_max_health.astype(jnp.float32)
        alive = jnp.ones((self.n_agents,), dtype=jnp.float32)
        tracked = jnp.zeros((self.n_agents, self.n_agents), dtype=jnp.float32)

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
            "ail_cmd": ail_cmd,
            "ele_cmd": ele_cmd,
            "thr_cmd": thr_cmd,
            "n": n,
            "health": health,
            "alive": alive,
            "type": self._per_agent_type,
            "tracked": tracked,
        }
        if self.debug_reward:
            agent_state["reward_game_won"] = jnp.zeros((self.n_agents,), dtype=jnp.float32)
            agent_state["reward_defeat_one_opponent"] = jnp.zeros(
                (self.n_agents,), dtype=jnp.float32
            )
            agent_state["reward_detection"] = jnp.zeros((self.n_agents,), dtype=jnp.float32)
            agent_state["reward_damage"] = jnp.zeros((self.n_agents,), dtype=jnp.float32)
            agent_state["reward_idle"] = jnp.zeros((self.n_agents,), dtype=jnp.float32)
            agent_state["reward_agent_disabled"] = jnp.zeros((self.n_agents,), dtype=jnp.float32)
            agent_state["reward_collision_agent"] = jnp.zeros((self.n_agents,), dtype=jnp.float32)
            agent_state["reward_collision_obstacle"] = jnp.zeros(
                (self.n_agents,), dtype=jnp.float32
            )

        state = (agent_state, map_state)

        key = jax.random.split(key, x.shape[0])
        obs = self.v_get_observation(
            state,
            jnp.zeros((self.n_agents, self.n_agents), dtype=jnp.float32),
            jnp.zeros(self.n_agents, dtype=jnp.float32),
            key,
            jnp.arange(x.shape[0]),
        )

        return obs, state

    def reset_done_episodes(self, obs, states: tuple[dict, dict], ep_dones, rng_key):
        """Replace completed rows in a batch with fresh observations and states.

        A full batch of resets is sampled, then rows are selected using ``ep_dones``.
        Other rows retain their supplied observations and state. ``obs`` has shape
        ``(batch_size, n_agents, obs_dim)`` and state leaves have the same batch axis.
        ``rng_key`` is split into one reset key per row.
        """
        batch_size = ep_dones.shape[0]
        rng_key = jax.random.split(rng_key, batch_size)
        new_obs, new_states = self.v_reset(rng_key)

        reset_states = jax.tree_util.tree_map(
            lambda x, y: jnp.where(
                ep_dones.reshape(*([batch_size] + [1] * (x.ndim - 1))),
                x,
                y,
            ),
            new_states,
            states,
        )
        obs = jnp.where(ep_dones.reshape(batch_size, 1, 1), new_obs, obs)
        return obs, reset_states
