"""Gigastep: JAX-based multi-agent aerial combat environment with simplified 3D physics.

This module implements the core GigastepEnv class which simulates tactical aerial
combat scenarios with multiple agents, sensor modeling, damage mechanics, and
heterogeneous agent capabilities.
"""

from functools import partial

import chex
import jax
import jax.numpy as jnp

from gigastep.builtin_maps import get_builtin_maps
from gigastep.jax_utils import Box

# --- Main Environment Class --- #


class GigastepEnv:
    """Multi-agent aerial combat environment with simplified 3D flight dynamics.

    Gigastep is a low-fidelity, aerial-platform-based, multi-agent reinforcement
    learning environment with simplified 3D physics for tactical scenarios including
    within-visual-range (WVR) combat, beyond-visual-range (BVR) combat, hide-and-seek,
    and waypoint following.

    The environment features:
        - Simplified arcade-style flight physics with realistic 3D characteristics
        - Cone-based sensor modeling with stochastic detection
        - Lock-on damage mechanics requiring sustained tracking
        - Heterogeneous agent capabilities (thrust, health, range)
        - Partial observability and communication modeling
        - JAX-based implementation for fast parallel simulation

    Attributes:
        n_agents: Total number of agents in the environment.
        action_space: Box space defining valid action ranges.
        observation_space: Box space defining observation vector dimensions.
        limits: Tuple of (x, y, z) boundaries in km.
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
        damage_per_second: float = 0.1,
        min_tracking_time: float = 3,
        max_tracking_time: float = 10,
        communication_range: float = 8,
        healing_per_second: float = 0.01,
        use_stochastic_obs: bool = True,
        use_stochastic_comm: bool = True,
        enable_waypoints: bool = False,
        collision_range: float = 0.8,
        collision_altitude: float = 0.4,
        limit_x: float = 20,
        limit_y: float = 20,
        limit_z: float = 15,
        waypoint_size: float = 1.2,
        n_agents: int = 10,
        maps: str = "empty",
        per_agent_type: jax.Array = None,
        per_agent_thrust: jax.Array = None,
        per_agent_max_health: jax.Array = None,
        per_agent_range: jax.Array = None,
        per_agent_damage_range: jax.Array = None,
        per_agent_team: jax.Array = None,
        per_agent_idle_reward: jax.Array = None,
        num_agent_types: int = None,
        reward_game_won: float = 100,
        reward_defeat_one_opponent: float = 10,
        reward_detection: float = 0.01,
        reward_damage: float = 0.01,
        reward_idle: float = 0.001,
        reward_agent_disabled: float = 5,
        reward_collision_agent: float = 1,
        reward_collision_obstacle: float = 1,
        reward_hit_waypoint: float = 0,
        reward_altitude_limit_proximity: float = 0.005,
        altitude_limit_danger_zone: float = 2.0,
        divide_reward_by_team_size: bool = True,
        max_agent_in_vec_obs: int = 15,
        max_episode_length: int = 1000,
        episode_ends_one_team_dead: bool = True,
        heuristic_model_team0: bool = False,
        heuristic_model_team1: bool = False,
        jit: bool = True,
        debug_reward: bool = False,
    ):
        """Initialize the Gigastep environment with specified parameters.

        Args:
            very_close_cone_depth: Guaranteed detection range in km. Defaults to 1.0.
            cone_depth: View cone detection range in km. Defaults to 8.0.
            cone_horizontal_angle: View cone horizontal angle in radians. Defaults to 135°.
            cone_vertical_angle: View cone vertical angle in radians. Defaults to 60°.
            damage_cone_depth: Weapon range in km. Defaults to 4.0.
            damage_cone_horizontal_angle: Weapon cone horizontal angle in radians. Defaults to 60°.
            damage_cone_vertical_angle: Weapon cone vertical angle in radians. Defaults to 30°.
            damage_per_second: Damage rate per second. Defaults to 0.1.
            min_tracking_time: Minimum lock-on time before damage in seconds. Defaults to 3.
            max_tracking_time: Time for maximum damage in seconds. Defaults to 10.
            communication_range: Allied communication range in km. Defaults to 8.
            healing_per_second: Health regeneration rate per second. Defaults to 0.01.
            use_stochastic_obs: Enable stochastic detection. Defaults to True.
            use_stochastic_comm: Enable stochastic communication. Defaults to True.
            enable_waypoints: Enable waypoint objectives. Defaults to False.
            collision_range: Agent collision radius (x/y) in km. Defaults to 0.8.
            collision_altitude: Agent collision tolerance (z) in km. Defaults to 0.4.
            limit_x: Environment boundary in x dimension in km. Defaults to 20.
            limit_y: Environment boundary in y dimension in km. Defaults to 20.
            limit_z: Environment boundary in z dimension in km. Defaults to 15.
            waypoint_size: Waypoint capture box size in km. Defaults to 1.2.
            n_agents: Total number of agents. Defaults to 10.
            maps: Map configuration ("empty", "all", or specific map name). Defaults to "empty".
            per_agent_type: Array of agent type IDs. Defaults to all type 1.
            per_agent_thrust: Array of thrust multipliers. Defaults to all 1.0.
            per_agent_max_health: Array of max health values. Defaults to all 1.0.
            per_agent_range: Array of detection range multipliers. Defaults to all 1.0.
            per_agent_damage_range: Array of weapon range multipliers. Defaults to all 1.0.
            per_agent_team: Array of team assignments (0 or 1). Defaults to split evenly.
            per_agent_idle_reward: Array of per-timestep idle rewards. Defaults to all 0.0.
            num_agent_types: Number of unique agent types for observation encoding. Auto-detected if None.
            reward_game_won: Reward for eliminating enemy team. Defaults to 100.
            reward_defeat_one_opponent: Reward for destroying enemy agent. Defaults to 10.
            reward_detection: Dense reward for detecting enemies. Scales to ~0.01-0.1 for balanced impact.
                Detects naturally scale with team size, normalized by division. Defaults to 0.01.
            reward_damage: Dense reward for dealing damage. Scales to ~0.01-0.1 for balanced impact.
                Damage naturally scales with team size, normalized by division. Defaults to 0.01.
            reward_idle: Dense penalty per timestep for idle behavior. Use small values like 0.0001-0.001
                to accumulate 0.05-0.5 total over episode. Defaults to 0.001.
            reward_agent_disabled: Sparse penalty when agent is destroyed. Scaled by num_agents
                for consistency across team sizes. Defaults to 5 (→ 5 per agent after scaling/division).
            reward_collision_agent: Sparse penalty for agent collisions. Scaled by num_agents
                for consistency across team sizes. Defaults to 1 (→ 1 per agent after scaling/division).
            reward_collision_obstacle: Sparse penalty for obstacle/boundary collisions. Scaled by num_agents
                for consistency across team sizes. Defaults to 1 (→ 1 per agent after scaling/division).
            reward_hit_waypoint: Sparse reward for reaching waypoints. Defaults to 0 (disabled).
            reward_altitude_limit_proximity: Dense penalty for proximity to altitude limits. Use values
                like 0.001-0.1 to accumulate 0.05-5 total over episode. Defaults to 0.005.
            altitude_limit_danger_zone: Distance in km from altitude limits where proximity penalty
                begins. Defaults to 2.0 km.
            divide_reward_by_team_size: Normalize rewards by total agent count. Defaults to True.
            max_agent_in_vec_obs: Maximum agents in observation vector. Defaults to 15.
            max_episode_length: Maximum timesteps per episode. Defaults to 500.
            episode_ends_one_team_dead: End episode when one team eliminated. Defaults to True.
            heuristic_model_team0: Use heuristic physics for team 0. Defaults to False.
            heuristic_model_team1: Use heuristic physics for team 1. Defaults to False.
            jit: Enable JIT compilation for step/reset. Defaults to True.
            debug_reward: Include detailed reward breakdown in state. Defaults to False.
        """
        # --- Basic Environment Parameters --- #
        self.n_agents = n_agents
        self.max_agent_in_vec_obs = min(self.n_agents, max_agent_in_vec_obs)
        self.max_episode_length = max_episode_length
        self.episode_ends_one_team_dead = episode_ends_one_team_dead
        self.debug_reward = debug_reward

        # --- Sensor and Detection Parameters --- #
        self.very_close_cone_depth = jnp.square(very_close_cone_depth)
        self.cone_depth = jnp.square(cone_depth)
        self.cone_horizontal_angle = jnp.clip(cone_horizontal_angle, 0.0, jnp.pi)
        self.cone_vertical_angle = jnp.clip(cone_vertical_angle, 0.0, 0.5 * jnp.pi)
        self.use_stochastic_obs = use_stochastic_obs

        # --- Weapon and Damage Parameters --- #
        self.damage_cone_depth = jnp.square(damage_cone_depth)
        self.damage_cone_horizontal_angle = jnp.clip(damage_cone_horizontal_angle, 0.0, jnp.pi)
        self.damage_cone_vertical_angle = jnp.clip(damage_cone_vertical_angle, 0.0, 0.5 * jnp.pi)
        self.damage_per_second = damage_per_second
        self.min_tracking_time = min_tracking_time
        self.max_tracking_time = max_tracking_time
        self.healing_per_second = healing_per_second

        # --- Communication Parameters --- #
        self.max_communication_range = communication_range
        self.use_stochastic_comm = use_stochastic_comm

        # --- Collision Parameters --- #
        self.collision_range = jnp.square(collision_range)
        self.collision_altitude = collision_altitude

        # --- Waypoint Parameters --- #
        self.enable_waypoints = enable_waypoints
        self.waypoint_size = waypoint_size

        # --- Physics Model Selection --- #
        self.heuristic_model_team0 = heuristic_model_team0
        self.heuristic_model_team1 = heuristic_model_team1

        # --- Reward Parameters --- #
        self.reward_game_won = reward_game_won
        self.reward_defeat_one_opponent = reward_defeat_one_opponent
        self.reward_detection = reward_detection
        self.reward_damage = reward_damage
        self.reward_idle = reward_idle
        self.reward_agent_disabled = reward_agent_disabled
        self.reward_collision_agent = reward_collision_agent
        self.reward_collision_obstacle = reward_collision_obstacle
        self.reward_hit_waypoint = reward_hit_waypoint
        self.reward_altitude_limit_proximity = reward_altitude_limit_proximity
        self.altitude_limit_danger_zone = altitude_limit_danger_zone
        self.divide_reward_by_team_size = divide_reward_by_team_size

        # --- Heterogeneous Agent Configuration --- #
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

        # --- Team Configuration --- #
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

        # --- Time Parameters --- #
        # Environment simulation timestep in seconds (10 Hz update rate).
        # NOTE: Reward parameters, tracking timers, and waypoint timers are all specified
        # in real-time seconds and automatically scale with this timestep.
        self.time_delta = 0.1  # seconds per timestep (10 Hz)

        # --- Map Configuration --- #
        self.limits = (limit_x, limit_y, limit_z)  # Environment boundaries in km (x, y, z)
        self.z_max = limit_z
        # Spawn safety margins: keep initial positions away from ground/ceiling to prevent immediate collisions
        self.spawn_altitude_min_km = 0.15 * self.z_max  # 15% above ground
        self.spawn_altitude_max_km = 0.85 * self.z_max  # 85% below ceiling
        self._maps_names = maps
        self._maps = get_builtin_maps(maps, self.limits)

        # --- Simplified Physics Parameters --- #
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

        # Neutral trim angle of attack for stable level flight initialization.
        # Slightly positive (nose-up) for natural equilibrium. Policies learn their own trim.
        self.aoa_trim = jnp.deg2rad(2.0)  # rad
        # Derived pitch angle limits: sum of flight path angle and AoA, avoiding gimbal lock
        self.pitch_angle_max = jnp.minimum(
            self.flight_path_angle_max + self.angle_of_attack_max, jnp.deg2rad(90.0) - 1e-3
        )
        self.pitch_angle_min = jnp.maximum(
            self.flight_path_angle_min + self.angle_of_attack_min, -jnp.deg2rad(90.0) + 1e-3
        )

        # Control response parameters
        self.max_roll_rate = jnp.deg2rad(180.0)  # rad/s - roll rate at full stick
        self.max_g = 9.0  # Maximum positive G load factor
        self.min_g = -1.0  # Minimum negative G load factor
        self.accel_rate = 9.0  # m/s^2 - maximum acceleration/deceleration

        # --- Arcade attitude + decoupled velocity parameters (learnable, future-proof) --- #
        # Actions are interpreted as: aileron -> roll rate, elevator -> angle_of_attack rate (Option 2),
        # throttle -> target speed. Orientation can change faster than velocity direction, enabling
        # "pointing" maneuvers (nose/attitude decoupled from flight path).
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
        # Helps prevent heading/track divergence artifacts at higher frame rates, while still allowing pointing.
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

        # --- Observation Space Configuration --- #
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

        # --- Action Space Configuration --- #
        self.action_space = Box(low=-jnp.ones(3), high=jnp.ones(3))

        # --- Initialize Vectorized and JIT-Compiled Functions --- #
        self._v_step_agents = jax.vmap(self._step_agents)
        self.v_step = jax.jit(jax.vmap(self.step))
        self.v_reset = jax.jit(jax.vmap(self.reset))
        self.v_set_aux_reward_factor = jax.vmap(self.set_aux_reward_factor, in_axes=(0, None))
        if jit:
            self.v_reset = jax.jit(self.v_reset)
            self.v_step = jax.jit(self.v_step)

    # --- Properties and Configuration Methods --- #

    @property
    def teams(self):
        """Get array of team assignments for all agents.

        Returns:
            Array of shape (n_agents,) with team IDs (0 or 1).
        """
        return self._per_agent_team

    def set_heuristic_model_team0(self, enabled: bool = True) -> None:
        """Enable or disable heuristic physics model for team 0.

        Args:
            enabled: Whether to use heuristic physics. Defaults to True.
        """
        self.heuristic_model_team0 = enabled

    def set_heuristic_model_team1(self, enabled: bool = True) -> None:
        """Enable or disable heuristic physics model for team 1.

        Args:
            enabled: Whether to use heuristic physics. Defaults to True.
        """
        self.heuristic_model_team1 = enabled

    # --- Physics Models --- #

    @partial(jax.jit, static_argnums=(0,))
    def _heuristic_step_agents(
        self, state: dict, action: jax.Array, _max_thrust_unused: float
    ) -> dict:
        """Apply heuristic setpoint-based autopilot physics for scripted agents.

        This physics model implements a simplified autopilot system where actions directly
        command desired heading, speed, and altitude setpoints. First-order controllers
        with rate limits drive the aircraft toward these setpoints, making it easier to
        script rule-based opponent behaviors without worrying about detailed control inputs.

        Physics Model Overview:
            Unlike the learnable physics model (_step_agents), this heuristic model:
            - **Direct setpoints**: Actions specify target heading [-180°, 180°], target speed
              [v_min, v_max], and target altitude [0, z_max] rather than control surface rates.
            - **Automatic control**: Built-in controllers handle the details of achieving
              setpoints while respecting rate limits and physical constraints.
            - **Coordinated flight**: Automatically computes proper bank angle and load factor
              for coordinated turns based on desired heading rate.
            - **Energy management**: Gravity effects on speed are handled automatically during
              climbs and dives.

            This model is preserved for backward compatibility and for implementing simple
            rule-based/scripted opponents (e.g., "fly toward nearest enemy at constant altitude").

        Control Scheme (actions in [-1, 1]):
            - **Heading setpoint**: Maps to absolute heading command [-π, π] radians
            - **Speed setpoint**: Maps to desired speed [v_min, v_max] m/s
            - **Altitude setpoint**: Maps to desired altitude [0, z_max] km

        Controller Architecture:
            1. **Heading controller**: Proportional controller with rate limits
               - Computes heading error and commands turn rate
               - Rate-limited to realistic yaw rates

            2. **Altitude controller**: Cascaded altitude → flight path angle controller
               - Altitude error → desired climb rate (with limits)
               - Climb rate → desired flight path angle via arctan
               - First-order lag filter for smooth transitions

            3. **Speed controller**: First-order speed tracking with gravity compensation
               - Exponential convergence to target speed
               - Gravity component: lose speed climbing, gain speed diving

            4. **Load factor inference**: Derives bank angle and G-load from kinematics
               - Uses turn coordination equations to compute required roll
               - Calculates load factor from vertical and lateral accelerations

        Design Goals:
            - Simple scripted behaviors: Easy to command "fly to waypoint" or "intercept target"
            - Stable at 10 Hz: Properly scaled dynamics for dt=0.1s timesteps
            - Backward compatible: Maintains behavior of older checkpoint agents
            - Automatic coordination: Handles turn coordination without manual control

        Physics Verification (10 Hz):
            ✓ All time constants use exponential blends: (1 - exp(-dt/τ))
            ✓ Rate integrations properly scaled by dt
            ✓ Gravity acceleration properly scaled by dt
            ✓ Position kinematics properly scaled by dt
            → Confirmed stable and correct at dt=0.1s (10 Hz)

        Args:
            state: Agent state dictionary with position, velocity, angles, health, alive status.
            action: Action array [heading_setpoint, speed_setpoint, altitude_setpoint] in [-1, 1].
            _max_thrust_unused: Thrust parameter (unused in this autopilot model).

        Returns:
            Updated state dictionary with new positions, velocities, angles, and derived quantities.
        """

        # --- Helper Functions --- #

        def wrap_pi(angle):
            """Wrap angle to [-π, π] for continuous angle representation."""
            return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

        # --- Environment Parameters (with fallbacks for backward compatibility) --- #

        dt = getattr(self, "time_delta", 1.0)  # s - timestep (should be 0.1s for 10 Hz)
        g = getattr(self, "g", 9.81)  # m/s² - gravitational acceleration
        v_min = getattr(self, "v_min", 100.0)  # m/s - minimum airspeed
        v_max = getattr(self, "v_max", 480.0)  # m/s - maximum airspeed
        z_max = getattr(self, "z_max", 15.0)  # km - maximum altitude

        # --- State Unpacking --- #

        # Position (km)
        x, y, z = state["x"], state["y"], state["z"]

        # Velocity and orientation
        v = state["v"]  # m/s - speed magnitude
        heading = state["heading"]  # rad - horizontal heading
        flight_path_angle = state.get("flight_path_angle", jnp.zeros_like(x))  # rad - climb angle
        alive = state["alive"]  # 1.0 if alive, 0.0 if dead

        # Previous throttle command for smooth throttle transitions
        throttle_prev = state.get("thr_cmd", jnp.full_like(x, 0.5))

        # --- Action Decoding (Setpoints) --- #

        action_clipped = jnp.clip(action, -1.0, 1.0)

        # Heading setpoint: [-1, 1] → [-π, π] radians
        heading_setpoint = jnp.pi * action_clipped[..., 0]

        # Speed setpoint: [-1, 1] → [v_min, v_max] m/s
        speed_setpoint = v_min + 0.5 * (action_clipped[..., 1] + 1.0) * (v_max - v_min)

        # Altitude setpoint: [-1, 1] → [0, z_max] km
        altitude_setpoint = 0.5 * (action_clipped[..., 2] + 1.0) * z_max

        # --- Heading Controller (Proportional with Rate Limits) --- #
        # Proportional controller: commands turn rate proportional to heading error
        # Rate-limited to prevent unrealistic instantaneous turns

        heading_gain = jnp.asarray(1.2)  # 1/s - proportional gain
        max_heading_rate = jnp.asarray(0.8)  # rad/s - maximum turn rate (~46°/s)

        # Compute shortest-path heading error (wrapped to [-π, π])
        heading_error = wrap_pi(heading_setpoint - heading)

        # Command heading rate (proportional control with saturation)
        heading_rate_cmd = jnp.clip(
            heading_gain * heading_error, -max_heading_rate, max_heading_rate
        )

        # Integrate heading rate
        heading_next = wrap_pi(heading + dt * heading_rate_cmd)

        # --- Altitude Controller (Cascaded: Altitude → Climb Rate → Flight Path Angle) --- #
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

        # Apply kinematic constraint: climb rate cannot exceed what's achievable at current speed
        # w = V·sin(γ), so γ_max determines w_max
        # Use a safety factor (0.90) to keep within comfortable flight path angle limits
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

        # --- Speed Controller (First-Order Tracking with Gravity Compensation) --- #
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

        # --- Load Factor and Bank Angle (Kinematic Inference) --- #
        # Infer the required bank angle and load factor from the commanded maneuver
        # using coordinated turn equations. This ensures realistic G-loads and roll angles.

        # For coordinated turn with changing flight path angle:
        # Vertical acceleration component: a_z = g·[cos(γ) + (V/g)·γ̇]
        # Lateral acceleration component: a_y = (V·cos(γ)/g)·ψ̇
        # Load factor: n = √(a_z² + a_y²) / g
        # Bank angle: φ = arctan(a_y / a_z)

        V_safe = jnp.maximum(v_next, 1.0)  # Avoid division by zero

        # Vertical acceleration component (in g's, excluding gravity)
        accel_z_component = jnp.cos(flight_path_angle_next) + (V_safe / g) * flight_path_angle_rate

        # Lateral acceleration component (in g's) from turn rate
        accel_y_component = (V_safe * jnp.cos(flight_path_angle_next) / g) * heading_rate_cmd

        # Total load factor (Pythagorean combination)
        load_factor = jnp.clip(jnp.sqrt(accel_z_component**2 + accel_y_component**2), 0.1, 12.0)

        # Bank angle (roll) from lateral vs vertical acceleration
        roll_angle = jnp.arctan2(accel_y_component, accel_z_component)

        # --- Angle of Attack (Estimated from Load Factor) --- #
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

        # --- Kinematics (Position Integration) --- #
        # Compute velocity components and integrate position

        # Horizontal velocity component (m/s)
        velocity_horizontal = v_next * jnp.cos(flight_path_angle_next)

        # Velocity components in body axes (m/s)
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

        # --- Control Surface Indicators (for visualization/logging) --- #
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

        # --- Dead Agent Masking --- #
        # Freeze state of dead agents (alive=0) to their previous values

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

        # --- Return Updated State --- #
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

    @partial(jax.jit, static_argnums=(0,))
    def _step_agents(self, state: dict, action: jax.Array, max_thrust: float) -> dict:
        """Apply arcade-style 3D flight physics with decoupled attitude and velocity.

        This physics model implements a simplified yet intuitive flight dynamics system where
        the aircraft's nose direction (attitude) can temporarily diverge from its velocity
        direction (flight path), enabling realistic pointing maneuvers and post-stall dynamics.

        Physics Model Overview:
            The model separates two key concepts:
            - **Attitude (nose direction)**: Controlled by roll, pitch, and heading angles.
              Represents where the aircraft is pointing.
            - **Velocity direction (flight path)**: The actual direction of motion through space.
              Gradually aligns with attitude via aerodynamic forces.

            Key state variables:
            - flight_path_angle (γ): Vertical angle of velocity vector (climb/dive angle)
            - angle_of_attack (α): Nose pitch offset from flight path (lift-generating angle)
            - pitch (θ): Absolute nose pitch = flight_path_angle + angle_of_attack
            - roll (φ): Bank angle for coordinated turns
            - heading (ψ): Horizontal nose direction

        Control Scheme (actions in [-1, 1]):
            - **Aileron**: Commands roll rate (rad/s). Controls bank angle for turning.
            - **Elevator**: Commands angle_of_attack rate (rad/s). Controls pull/push relative
              to flight path, generating lift and normal acceleration.
            - **Throttle**: Commands thrust fraction [0, 1]. Controls longitudinal acceleration.

        Energy Management:
            Speed changes due to:
            - Thrust: Propulsion force (scaled by max_thrust for heterogeneous agents)
            - Parasitic drag: Baseline aerodynamic resistance
            - Induced drag: Energy bleed from sustained high-G turns (proportional to load factor)
            - Gravity: Energy gain when diving, loss when climbing

        Dynamics:
            1. Roll dynamics: Direct rate integration with bank limits
            2. Speed dynamics: Energy equation with thrust, drag, and gravity
            3. Heading dynamics: Coordinated turn approximation from bank angle
            4. Velocity direction: Gradual alignment toward nose + gravity pull + flight limits
            5. Position: Kinematic integration of velocity vector

        Design Goals:
            - Arcade-friendly: Stable, learnable controls for RL agents
            - Physically motivated: Key flight concepts (energy, lift, turns) are represented
            - Smooth at 10 Hz: Numerically stable with dt=0.1s timesteps
            - Pointing allowed: Nose can lead velocity for realistic combat maneuvering

        Args:
            state: Agent state dictionary with position, velocity, angles, health, alive status.
            action: Action array [aileron, elevator, throttle] with values in [-1, 1].
            max_thrust: Per-agent thrust multiplier for heterogeneous capabilities.

        Returns:
            Updated state dictionary with new positions, velocities, angles, and derived quantities.
        """

        # --- Helper Functions --- #

        def wrap_pi(angle):
            """Wrap angle to [-π, π] for continuous angle representation."""
            return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

        def normalize(vec, eps: float = 1e-8):
            """Normalize vector to unit length, avoiding division by zero."""
            norm = jnp.linalg.norm(vec, axis=-1, keepdims=True)
            return vec / (norm + eps)

        # --- State Unpacking --- #

        # Position (km)
        x, y, z = state["x"], state["y"], state["z"]

        # Speed magnitude (m/s) and angles (rad)
        v = state["v"]
        heading = state["heading"]
        roll = state["roll"]
        pitch = state["pitch"]
        alive = state["alive"]

        # Velocity vector (m/s) - backward compatible with older checkpoints
        if "vx" in state:
            vx, vy, vz = state["vx"], state["vy"], state["vz"]
        else:
            # Reconstruct from speed and angles
            flight_path_angle = state["flight_path_angle"]
            v_horizontal = v * jnp.cos(flight_path_angle)
            vx = v_horizontal * jnp.cos(heading)
            vy = v_horizontal * jnp.sin(heading)
            vz = v * jnp.sin(flight_path_angle)

        # --- Action Decoding --- #

        action_clipped = jnp.clip(action, -1.0, 1.0)
        aileron_cmd = action_clipped[..., 0]  # Roll rate command
        elevator_cmd = action_clipped[..., 1]  # Angle of attack rate command
        throttle_cmd = action_clipped[..., 2]  # Thrust command

        # --- Control Command Processing --- #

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

        # --- Roll Dynamics (Bank Angle) --- #
        # Integrate roll rate and clamp to maximum bank angle
        roll_next = wrap_pi(roll + roll_rate_cmd * self.time_delta)
        roll_next = jnp.clip(roll_next, -self.roll_cmd_max, self.roll_cmd_max)

        # --- Speed Dynamics (Energy Equation) --- #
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

        # --- Heading Dynamics (Yaw from Coordinated Turn) --- #
        # Arcade approximation: heading rate from bank angle (coordinated turn)
        # For banked turn: ψ̇ = (g·tan(φ)) / V
        v_safe = jnp.maximum(v_next, 1.0)  # Avoid division by zero
        heading_rate = -self.turn_gain * self.g * jnp.tan(roll_next) / v_safe
        heading_rate = jnp.clip(heading_rate, -self.max_yaw_rate, self.max_yaw_rate)
        heading_next = wrap_pi(heading + heading_rate * self.time_delta)

        # --- Velocity Direction Evolution --- #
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
            flight_path_angle_unclamped, self.flight_path_angle_min, self.flight_path_angle_max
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

        # --- Angle of Attack Dynamics --- #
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

        # --- Nose Direction (Forward Vector from Attitude) --- #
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

        # --- Velocity Alignment Toward Nose (Aerodynamic Coupling) --- #
        # Velocity gradually aligns with nose direction (simulates aerodynamic forces)
        # Uses exponential blend for smooth, dt-consistent behavior
        alignment_blend = 1.0 - jnp.exp(-self.align_rate * self.time_delta)
        velocity_dir = normalize(velocity_dir + alignment_blend * (forward_vector - velocity_dir))

        # --- Misalignment Clamping (Prevent Excessive Divergence) --- #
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

        # --- Re-enforce Flight Path Angle Limits (Part 2) --- #
        # After alignment/clamping, re-apply flight path limits to maintain consistency

        velocity_horizontal_norm2 = jnp.linalg.norm(velocity_dir[..., :2], axis=-1)
        velocity_track2 = jnp.where(
            velocity_horizontal_norm2 > 1e-6,
            jnp.arctan2(velocity_dir[..., 1], velocity_dir[..., 0]),
            heading_next,
        )
        flight_path_angle_unclamped2 = jnp.arcsin(jnp.clip(velocity_dir[..., 2], -1.0, 1.0))
        flight_path_angle_clamped2 = jnp.clip(
            flight_path_angle_unclamped2, self.flight_path_angle_min, self.flight_path_angle_max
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

        # --- Heading-Track Coupling --- #
        # Softly pull nose heading toward velocity track to reduce drift at 10 Hz
        # Still allows pointing maneuvers, just prevents excessive divergence
        heading_track_blend = 1.0 - jnp.exp(-self.hdg_track_rate * self.time_delta)
        heading_next = jnp.where(
            velocity_horizontal_norm2 > 1e-6,
            wrap_pi(heading_next + heading_track_blend * wrap_pi(velocity_track2 - heading_next)),
            heading_next,
        )

        # --- Final Misalignment Check (After Heading Coupling) --- #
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

        # --- Velocity Vector Reconstruction --- #
        # Combine speed magnitude with finalized velocity direction
        velocity_vector_next = v_next[..., None] * velocity_dir
        vx_next = velocity_vector_next[..., 0]
        vy_next = velocity_vector_next[..., 1]
        vz_next = velocity_vector_next[..., 2]

        # --- Position Integration --- #
        # Integrate velocity to update position (convert m/s to km/s with 0.001 factor)
        x_next = x + vx_next * self.time_delta * 0.001  # km
        y_next = y + vy_next * self.time_delta * 0.001  # km
        z_next = z + vz_next * self.time_delta * 0.001  # km

        # --- Derived State Variables --- #
        # Compute flight path angle and angle of attack from final velocity and pitch
        flight_path_angle_next = jnp.arcsin(
            jnp.clip(vz_next / jnp.maximum(v_next, 1e-6), -1.0, 1.0)
        )
        angle_of_attack_next = wrap_pi(pitch_next - flight_path_angle_next)

        # Load factor for observations and logging (from coordinated turn model)
        load_factor_next = load_factor

        # --- Dead Agent Masking --- #
        # Freeze state of dead agents (alive=0) to their previous values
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

        # --- Return Updated State --- #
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

    # --- Main Environment API --- #

    # @partial(jax.jit, static_argnums=(0,))
    def step(self, states: tuple[dict, dict], actions: jax.Array | int, key: chex.PRNGKey):
        """Execute one timestep of the environment dynamics.

        This method advances the environment by one timestep, updating agent physics,
        checking for detections/damage/collisions, computing rewards, and generating
        new observations.

        Args:
            states: Tuple of (agent_states, map_state) dictionaries containing full
                environment state.
            actions: Action array of shape (n_agents, 3) with values in [-1, 1].
            key: JAX random key for stochastic elements.

        Returns:
            Tuple of (obs, next_states, reward, dones, episode_done):
                - obs: Observation array of shape (n_agents, obs_dim)
                - next_states: Updated (agent_states, map_state) tuple
                - reward: Reward array of shape (n_agents,)
                - dones: Boolean array of shape (n_agents,) indicating dead agents
                - episode_done: Boolean scalar indicating episode termination
        """
        # --- Pre-process actions --- #
        actions = jnp.clip(actions, -1.0, 1.0)

        # --- Step through individual agent physics models --- #
        def _step_agent_models(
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

        v_step = jax.vmap(_step_agent_models, in_axes=(0, 0, 0, 0, 0))
        agent_states, map_state = states
        agent_states = v_step(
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

        # --- Check waypoint status, if enabled --- #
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

        # --- Check if any agents are out of bounds --- #
        out_of_bounds = (
            (x < 0)
            | (x > self.limits[0])
            | (y < 0)
            | (y > self.limits[1])
            | (z < 0)
            | (z > self.limits[2])
        )
        alive = alive * (1 - out_of_bounds)

        # --- Check collisions --- #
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

        # --- Check obstacle collisions --- #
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

        # --- Check detection and damage --- #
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

        # Per-agent sensor and weapon ranges (squared distances for efficiency)
        view_range_sq = (self.cone_depth * (self._per_agent_range**2))[None, :]
        damage_range_sq = (self.damage_cone_depth * (self._per_agent_damage_range**2))[None, :]

        # Check if targets are within angular bounds of sensor/weapon cones
        in_view_cone = (jnp.abs(yaw_error) <= self.cone_horizontal_angle / 2) & (
            jnp.abs(pitch_error) <= self.cone_vertical_angle / 2
        )
        in_damage_cone = (jnp.abs(yaw_error) <= self.damage_cone_horizontal_angle / 2) & (
            jnp.abs(pitch_error) <= self.damage_cone_vertical_angle / 2
        )

        # Normalized distance scores: 0 = at sensor/weapon, 1 = at max range
        distance_ratio_view = dist_3d / view_range_sq
        distance_ratio_damage = dist_3d / damage_range_sq

        if self.use_stochastic_obs:
            # Probabilistic detection: closer targets more likely to be detected
            # Targets outside cone get score > 1.0 (guaranteed miss)
            detection_probability = jnp.clip(distance_ratio_view, 0.0, 1.0) + (~in_view_cone) * 1.1
            key, stochastic_detection_key = jax.random.split(key)
            random_threshold = jax.random.uniform(
                stochastic_detection_key, shape=detection_probability.shape
            )
            stochastic_detected = detection_probability < random_threshold
            # Always detect targets in weapon cone within range (high fidelity)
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

        # --- Rewards --- #
        # Reward scaling philosophy:
        #   All rewards are divided by num_agents at the end (if divide_by_team_size=True).
        #   To maintain consistent ratios across scenario sizes, we use two approaches:
        #     - Team-level rewards (kills, detection, damage): naturally scale with counts, then divide
        #     - Individual rewards (dying, collisions, idle, altitude): multiply by num_agents first
        #
        # Expected episode totals for 10v10 (20 agents), perfect win:
        #   1. Win game: 100/20 = 5 per agent (TOP PRIORITY)
        #   2. Kill all 10 enemies: (10*10)/20 = 5 per agent
        #   3. Total sparse: ~10 per agent
        #   4. Dense rewards (if enabled with scaling 0.01-0.1): ~0.5-5 per agent over episode
        #
        # This scaling maintains consistent ratios regardless of scenario size (5v5, 10v10, 20v20).
        #
        # Team cooperation incentives:
        #   - All alive teammates share kill rewards (encourages coordination)
        #   - All alive teammates share ally death penalties (discourages reckless play)
        #   - Detection/damage rewards scale with team situational awareness
        #
        # Design goals:
        #   ✓ Winning with all agents alive >> Winning with few agents alive
        #   ✓ Winning >> Trading kills evenly
        #   ✓ Survival >> Risky solo plays
        #   ✓ Dense rewards guide without dominating sparse rewards
        #   ✓ Consistent scaling across 5v5, 10v10, 20v20, etc.
        reward_info = {
            "reward_game_won": jnp.zeros((num_agents,)),
            "reward_defeat_one_opponent": jnp.zeros((num_agents,)),
            "reward_detection": jnp.zeros((num_agents,)),
            "reward_damage": jnp.zeros((num_agents,)),
            "reward_idle": jnp.zeros((num_agents,)),
            "reward_agent_disabled": jnp.zeros((num_agents,)),
            "reward_collision_agent": jnp.zeros((num_agents,)),
            "reward_collision_obstacle": jnp.zeros((num_agents,)),
            "reward_altitude_limit_proximity": jnp.zeros((num_agents,)),
        }

        if self.reward_hit_waypoint > 0:
            reward = self.reward_hit_waypoint * hit_waypoint
        else:
            reward = jnp.zeros(num_agents)

        reward = reward + self._per_agent_idle_reward

        if self.reward_defeat_one_opponent > 0:
            # Reward for eliminating enemies, penalty for losing allies
            # Team 0: +1 for each enemy (team 1) eliminated, -1 for each ally lost
            # Team 1: +1 for each enemy (team 0) eliminated, -1 for each ally lost
            reward_defeat_one_opponent = (
                (alive_team0 - alive_team0_pre) * (teams == 0) * alive
                - (alive_team1 - alive_team1_pre) * (teams == 0) * alive
                - (alive_team0 - alive_team0_pre) * (teams == 1) * alive
                + (alive_team1 - alive_team1_pre) * (teams == 1) * alive
            )
            reward = reward + self.reward_defeat_one_opponent * reward_defeat_one_opponent
            reward_info["reward_defeat_one_opponent"] = (
                self.reward_defeat_one_opponent * reward_defeat_one_opponent
            )

        if self.reward_detection > 0:
            # Dense reward for maintaining sensor contact on enemies
            # Positive: detecting enemies, Negative: being detected by enemies
            # The count naturally scales with scenario size, normalized by final division
            # Use small values like 0.1-1.0 to keep this as shaping, not dominance
            reward_detection = (
                enemies_detected_count * self.time_delta * alive
                - 0.5 * detected_by_count * self.time_delta * alive
            )
            reward = reward + self.reward_detection * reward_detection
            reward_info["reward_detection"] = self.reward_detection * reward_detection

        if self.reward_damage > 0:
            # Dense reward for weapon effectiveness
            # Positive: damaging enemies, Negative: taking damage from enemies
            # Naturally scales with scenario size, normalized by final division
            # Use small values like 0.1-1.0 to keep this as shaping, not dominance
            reward_damage = (
                damage_dealt_to_enemies * self.time_delta * alive
                - 0.5 * damage_received_per_agent * self.time_delta * alive
            )
            reward = reward + self.reward_damage * reward_damage
            reward_info["reward_damage"] = self.reward_damage * reward_damage

        if self.reward_idle > 0:
            # Individual behavior penalty. Multiply by num_agents so the per-agent penalty
            # stays consistent across scenario sizes after final division.
            reward_idle = self.time_delta * alive * num_agents
            reward = reward - self.reward_idle * reward_idle
            reward_info["reward_idle"] = -self.reward_idle * reward_idle

        if self.reward_collision_agent > 0:
            # Individual penalty. Multiply by num_agents so the per-agent penalty
            # stays consistent across scenario sizes after final division.
            reward_collision_agent = collided * num_agents
            reward = reward - self.reward_collision_agent * reward_collision_agent
            reward_info["reward_collision_agent"] = (
                -self.reward_collision_agent * reward_collision_agent
            )

        if self.reward_collision_obstacle > 0:
            # Individual penalty. Multiply by num_agents so the per-agent penalty
            # stays consistent across scenario sizes after final division.
            reward_collision_obstacle = (out_of_bounds + hit_box) * alive_pre * num_agents
            reward = reward - self.reward_collision_obstacle * reward_collision_obstacle
            reward_info["reward_collision_obstacle"] = (
                -self.reward_collision_obstacle * reward_collision_obstacle
            )

        if self.reward_agent_disabled > 0:
            # Individual penalty. Multiply by num_agents so the per-agent penalty
            # stays consistent across scenario sizes after final division.
            reward_agent_disabled = (1 - alive) * alive_pre * num_agents
            reward = reward - self.reward_agent_disabled * reward_agent_disabled
            reward_info["reward_agent_disabled"] = (
                -self.reward_agent_disabled * reward_agent_disabled
            )

        if self.reward_altitude_limit_proximity > 0:
            # Individual safety penalty. Scale by num_agents for consistency across scenarios.
            # Calculate distance from upper and lower altitude limits
            dist_from_lower = z  # Distance from z=0
            dist_from_upper = self.limits[2] - z  # Distance from z_max

            # Find the minimum distance to either limit
            dist_to_nearest_limit = jnp.minimum(dist_from_lower, dist_from_upper)

            # Calculate penalty: 0 when far, increases quadratically as approaching limit
            # Penalty is 1.0 at the limit, 0.0 beyond danger_zone distance
            proximity_factor = jnp.clip(
                1.0 - (dist_to_nearest_limit / self.altitude_limit_danger_zone), 0.0, 1.0
            )
            # Quadratic ramp for smoother gradient, scaled by num_agents for consistency
            reward_altitude_proximity = (
                proximity_factor * proximity_factor * self.time_delta * alive * num_agents
            )
            reward = reward - self.reward_altitude_limit_proximity * reward_altitude_proximity
            reward_info["reward_altitude_limit_proximity"] = (
                -self.reward_altitude_limit_proximity * reward_altitude_proximity
            )

        game_won_reward = (alive_team1 == 0) * (teams == 0) * alive + (alive_team0 == 0) * (
            teams == 1
        ) * alive
        reward = map_state["aux_rewards_factor"] * reward + self.reward_game_won * game_won_reward
        reward_info["reward_game_won"] = self.reward_game_won * game_won_reward

        if self.divide_reward_by_team_size:
            reward = reward / num_agents
        reward = reward * alive_pre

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

        v_get_observation = jax.vmap(self.get_observation, in_axes=(None, None, None, 0, 0))
        key = jax.random.split(key, num_agents)
        obs = v_get_observation(
            next_states, has_detected, damage_received_per_agent > 0, key, jnp.arange(num_agents)
        )

        dones = (1 - alive).astype(jnp.bool_)

        return obs, next_states, reward, dones, episode_done

    def get_dones(self, states):
        """Get agent alive status from states.

        Args:
            states: Tuple of (agent_states, map_state).

        Returns:
            Array of alive flags for all agents.
        """
        return states[0]["alive"]

    # @partial(jax.jit, static_argnums=(0,))
    def get_observation(self, states: tuple[dict, dict], has_detected, took_damage, rng, agent_id):
        """Generate observation vector for a single agent.

        Constructs the observation in the agent's body frame, including:
            - Sorted list of detected agents (closest first, then by distance)
            - Position, velocity, heading, health of detected agents
            - Agent type one-hot encoding
            - Ego-specific features (attitude angles, roll)
            - Optional waypoint and obstacle information

        Args:
            states: Tuple of (agent_states, map_state).
            has_detected: Detection matrix of shape (n_agents, n_agents).
            took_damage: Boolean array indicating which agents took damage this step.
            rng: JAX random key for stochastic communication.
            agent_id: Index of the agent to generate observation for.

        Returns:
            Observation vector of shape (obs_dim,) in agent's body frame.
        """
        agent_states, map_state = states
        num_agents = agent_states["x"].shape[0]
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        teams = self._per_agent_team

        # --- Determine comms --- #
        if self.use_stochastic_comm:
            # Get distance from current agent to other agents
            distance = jnp.sqrt(
                jnp.square(x[agent_id, None] - x[None, :])
                + jnp.square(y[agent_id, None] - y[None, :])
                + jnp.square(z[agent_id, None] - z[None, :])
            )

            # Scale distance by max communication range, can be greater than 1 which is clipped
            distance = distance / self.max_communication_range
            distance = jnp.clip(distance, 0, 1)

            # Dead and enemy agents are out of communication range (their distance is always > rand)
            distance = distance + (1 - alive[None, :]) * 2 + (teams[agent_id] != teams[None, :])
            rand = jax.random.uniform(rng, shape=distance.shape, dtype=jnp.float32)
            communicate = distance <= rand

            # Only pass through detections from allies that you can communicate with
            # `has_detected + eye` is saying take all direct detections, and also treat
            # each observer as if they at least ‘detect themselves’ on their own column
            # Remember, columns are observers, rows are targets
            # Multiplying this by `communicate` therefore gives us both direct ally info
            # and whatever that ally is seeing, if they're within communication range
            seen = (has_detected + jnp.eye(has_detected.shape[0], dtype=jnp.float32)) * communicate
        else:
            # Only pass through detections from allies that you can communicate with
            seen = has_detected + jnp.eye(has_detected.shape[0], dtype=jnp.float32) * (
                teams[agent_id] == teams[None, :]
            ) * (alive[None, :] > 0)

        # This collapses the matrix to "which targets do I know about right now, either
        # because I saw them myself, or an in-comms ally told me". This is because we sum
        # over columns, which is the observer axis that's already been filtered by `communicate`,
        # making sure the sum operation only takes into account comms-range observers and
        # their visibility status on their targets.
        seen = jnp.sum(seen, axis=1) > 0

        # --- Sort indices so ego is first and nearest visible agents follow --- #
        # Get distances from current agent to other agents
        distance = jnp.sqrt(
            jnp.square(x[agent_id] - x) + jnp.square(y[agent_id] - y) + jnp.square(z[agent_id] - z)
        )
        # Use the "seen" status to set unseen agents' distances as infinite so they get placed last after sorting
        ranking = jnp.where(
            seen,
            distance,
            jnp.square(self.limits[0] + self.limits[1] + self.limits[2]) + 1,
        )
        # Ensure that the current ego agent gets placed first after sorting
        ranking = jnp.where(jnp.arange(num_agents) == agent_id, -1, ranking)
        # Sort agent rankings; order is ego -> seen agents by order of distance -> unseen agents
        sorted_indices = jnp.argsort(ranking).flatten()

        # --- Build relative features --- #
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

        # --- Build observation vector for detected agents --- #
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

        # --- Build "ego-specific" observations --- #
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

        # --- Build optional waypoint/box obs --- #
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

    # --- Utility Methods --- #

    @partial(jax.jit, static_argnums=(0,))
    def get_render_data(self, states: tuple[dict, dict]):
        """Extract lightweight snapshot of agent states for visualization.

        Returns minimal data needed for rendering: positions, headings, teams, alive status.
        This method is JIT-compiled and returns only serializable arrays.

        Args:
            states: Tuple of (agent_states, map_state).

        Returns:
            Dictionary with keys:
                - agent_id: Agent indices
                - team: Team assignments
                - alive: Alive status
                - x, y, z: 3D positions
                - heading: Agent headings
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

    @partial(jax.jit, static_argnums=(0,))
    def set_aux_reward_factor(self, state: tuple[dict, dict], aux_rewards_factor):
        """Set auxiliary reward scaling factor in map state.

        This allows dynamic adjustment of auxiliary rewards (detection, damage, idle)
        during training without affecting game-won rewards.

        Args:
            state: Tuple of (agent_states, map_state).
            aux_rewards_factor: Scaling factor for auxiliary rewards.

        Returns:
            Updated state tuple with modified aux_rewards_factor.
        """
        agent_states, map_states = state
        map_states["aux_rewards_factor"] = aux_rewards_factor
        return (agent_states, map_states)

    # @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> tuple[jax.Array, tuple[dict, dict]]:
        """Reset the environment to initial conditions.

        Randomly initializes:
            - Agent positions within team-specific spawn regions
            - Agent headings based on map configuration
            - Agent speeds near cruise velocity (290-310 m/s)
            - Agent attitudes (level flight: roll=0, flight_path_angle=0)
            - Map selection from available maps
            - Performs anti-collision resampling (3 iterations)

        Args:
            key: JAX random key for stochastic initialization.

        Returns:
            Tuple of (obs, states):
                - obs: Initial observation array of shape (n_agents, obs_dim)
                - states: Initial (agent_states, map_state) tuple
        """

        # --- Select map --- #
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

        # --- Initialize spawn positions --- #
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

        # --- Initialize headings --- #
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

        # --- Initialize speeds --- #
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

        # --- Initialize angles --- #
        roll = jnp.zeros(self.n_agents, dtype=jnp.float32)
        flight_path_angle = jnp.zeros(self.n_agents, dtype=jnp.float32)
        angle_of_attack = jnp.ones(self.n_agents, dtype=jnp.float32) * self.aoa_trim
        pitch = flight_path_angle + angle_of_attack
        # Initial velocity vector (m/s). Start aligned with flight-path direction (flight_path_angle) and heading.
        vxy = speed * jnp.cos(flight_path_angle)
        vx = vxy * jnp.cos(heading)
        vy = vxy * jnp.sin(heading)
        vz = speed * jnp.sin(flight_path_angle)

        # --- Initialize starting Gs --- #
        n = jnp.ones(self.n_agents, dtype=jnp.float32)

        # --- Initialize stick/throttle controls --- #
        ail_cmd = jnp.zeros(self.n_agents, dtype=jnp.float32)
        ele_cmd = jnp.zeros(self.n_agents, dtype=jnp.float32)
        thr_cmd = (self.parasitic_drag * jnp.maximum(speed - self.v_min, 0.0)) / (
            self.accel_rate * self._per_agent_thrust
        )
        thr_cmd = jnp.clip(thr_cmd, 0.0, 1.0)
        thr_cmd = 2.0 * thr_cmd - 1.0

        # --- Anti-collision re-sampling --- #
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
        v_get_observation = jax.vmap(self.get_observation, in_axes=(None, None, None, 0, 0))
        obs = v_get_observation(
            state,
            jnp.zeros((self.n_agents, self.n_agents), dtype=jnp.float32),
            jnp.zeros(self.n_agents, dtype=jnp.float32),
            key,
            jnp.arange(x.shape[0]),
        )

        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def reset_done_episodes(self, obs, states: tuple[dict, dict], ep_dones, rng_key):
        """Reset only the episodes that have terminated in a vectorized batch.

        Used for efficient parallel training where multiple environment instances
        run simultaneously. Only resets environments where ep_dones is True.

        Args:
            obs: Current observation array of shape (batch_size, n_agents, obs_dim).
            states: Current states tuple for batch.
            ep_dones: Boolean array of shape (batch_size,) indicating which
                episodes are done.
            rng_key: JAX random key for reset randomization.

        Returns:
            Tuple of (obs, reset_states):
                - obs: Observation array with done episodes reset
                - reset_states: State tuple with done episodes reset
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
