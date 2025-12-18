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


# ============================================================================ #
# --- Main Environment Class --- #
# ============================================================================ #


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
        reward_game_won: float = 10,
        reward_defeat_one_opponent: float = 100,
        reward_detection: float = 0,
        reward_damage: float = 0,
        reward_idle: float = 0,
        reward_agent_disabled: float = 0,
        reward_collision_agent: float = 0,
        reward_collision_obstacle: float = 0,
        reward_hit_waypoint: float = 0,
        divide_reward_by_team_size: bool = True,
        max_agent_in_vec_obs: int = 15,
        max_episode_length: int = 500,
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
            cone_horizontal_angle: View cone horizontal half-angle in radians. Defaults to 135°.
            cone_vertical_angle: View cone vertical half-angle in radians. Defaults to 60°.
            damage_cone_depth: Weapon range in km. Defaults to 4.0.
            damage_cone_horizontal_angle: Weapon cone horizontal half-angle in radians. Defaults to 60°.
            damage_cone_vertical_angle: Weapon cone vertical half-angle in radians. Defaults to 30°.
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
            reward_game_won: Reward for eliminating enemy team. Defaults to 10.
            reward_defeat_one_opponent: Reward for destroying enemy agent. Defaults to 100.
            reward_detection: Reward scaling for detection events. Defaults to 0.
            reward_damage: Reward scaling for damage dealt/taken. Defaults to 0.
            reward_idle: Penalty scaling for idle behavior. Defaults to 0.
            reward_agent_disabled: Penalty for being destroyed. Defaults to 0.
            reward_collision_agent: Penalty for agent collisions. Defaults to 0.
            reward_collision_obstacle: Penalty for obstacle collisions. Defaults to 0.
            reward_hit_waypoint: Reward for reaching waypoints. Defaults to 0.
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

        # Create team masks for efficient vmapping
        self._team0_mask = self._per_agent_team == 0
        self._team1_mask = self._per_agent_team == 1

        # --- Time Parameters --- #
        self.time_delta = 1.0  # seconds per timestep

        # --- Map Configuration --- #
        self.limits = (limit_x, limit_y, limit_z)  # km
        self.z_max = limit_z
        self._maps_names = maps
        self._maps = get_builtin_maps(maps, self.limits)

        # --- Simplified Physics Parameters --- #
        # Gravity constant
        self.g = 9.81  # m/s^2

        # Speed envelope
        self.v_max = 480.0  # m/s - maximum speed
        self.v_min = 150.0  # m/s - minimum speed (stall speed)
        self.v_nom = 300.0  # m/s - nominal cruise speed for initialization

        # Angular limits
        self.roll_max = jnp.deg2rad(180.0)  # rad - maximum roll angle
        self.roll_min = jnp.deg2rad(-180.0)  # rad - minimum roll angle
        self.gamma_max = jnp.deg2rad(60.0)  # rad - maximum flight path angle
        self.gamma_min = jnp.deg2rad(-60.0)  # rad - minimum flight path angle

        # Angle of attack limits
        self.alpha_max = jnp.deg2rad(25.0)  # rad - maximum AoA
        self.alpha_min = jnp.deg2rad(-12.0)  # rad - minimum AoA

        # Derived pitch angle limits (gamma + alpha, clamped to avoid singularities)
        self.theta_max = jnp.minimum(
            self.gamma_max + self.alpha_max, jnp.deg2rad(90.0) - 1e-3
        )
        self.theta_min = jnp.maximum(
            self.gamma_min + self.alpha_min, -jnp.deg2rad(90.0) + 1e-3
        )

        # Control response parameters
        self.max_roll_rate = jnp.deg2rad(180.0)  # rad/s - roll rate at full stick
        self.max_g = 9.0  # Maximum positive G load factor
        self.min_g = -1.0  # Minimum negative G load factor
        self.accel_rate = 10.0  # m/s^2 - maximum acceleration/deceleration
        self.induced_drag_factor = 4.0  # m/s^2 - energy bleed per G above 1.0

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

    # ======================================================================== #
    # --- Properties and Configuration Methods --- #
    # ======================================================================== #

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

    # ======================================================================== #
    # --- Physics Models --- #
    # ======================================================================== #

    @partial(jax.jit, static_argnums=(0,))
    def _heuristic_step_agents(
        self, state: dict, action: jax.Array, _max_thrust_unused: float
    ) -> dict:
        """Apply heuristic physics model with setpoint-based control.

        This physics model uses absolute setpoints for heading, speed, and altitude
        with first-order controllers. Preserved for backward compatibility when
        heuristic_model_teamX is enabled.

        Args:
            state: Agent state dictionary containing position, velocity, and angles.
            action: Action array [heading_cmd, speed_cmd, altitude_cmd] in [-1, 1].
            _max_thrust_unused: Thrust parameter (unused in this model).

        Returns:
            Updated state dictionary with new positions, velocities, and angles.
        """

        def wrap_pi(a):
            return (a + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

        dt = getattr(self, "time_delta", 1.0)
        g = getattr(self, "g", 9.81)
        vmin = getattr(self, "v_min", 100.0)
        vmax = getattr(self, "v_max", 480.0)
        zmax = getattr(self, "z_max", 15.0)

        # state
        x, y, z = state["x"], state["y"], state["z"]
        v, psi = state["v"], state["heading"]
        gamma = state.get("gamma", jnp.zeros_like(x))
        alive = state["alive"]
        thr_prev = state.get("thr_cmd", jnp.full_like(x, 0.5))

        # decode absolute setpoints
        u = jnp.clip(action, -1.0, 1.0)
        psi_cmd = jnp.pi * u[..., 0]
        v_cmd = vmin + 0.5 * (u[..., 1] + 1.0) * (vmax - vmin)
        z_cmd = 0.5 * (u[..., 2] + 1.0) * zmax

        # heading controller
        k_hdg = jnp.asarray(1.2)  # 1/s
        psi_dot_max = jnp.asarray(0.8)  # rad/s
        psi_err = wrap_pi(psi_cmd - psi)
        psi_dot_des = jnp.clip(k_hdg * psi_err, -psi_dot_max, psi_dot_max)
        psi_next = wrap_pi(psi + dt * psi_dot_des)

        # altitude -> γ controller
        k_alt = jnp.asarray(1.6)  # 1/s
        w_max_km = jnp.asarray(0.08)  # km/s ≈ 80 m/s
        tau_gam = jnp.asarray(0.9)  # s
        w_des_kms = jnp.clip(k_alt * (z_cmd - z), -w_max_km, w_max_km)
        v_for_gamma = jnp.maximum(v, 150.0)
        gamma_cap = 0.90 * self.gamma_max
        w_cap_kms = (v_for_gamma * jnp.tan(gamma_cap)) / 1000.0
        w_des_kms = jnp.clip(w_des_kms, -w_cap_kms, +w_cap_kms)
        gamma_des = jnp.arctan2(1000.0 * w_des_kms, v_for_gamma)
        lam_gam = 1.0 - jnp.exp(-dt / jnp.maximum(tau_gam, 1e-6))
        gamma_next = jnp.clip(gamma + lam_gam * (gamma_des - gamma), self.gamma_min, self.gamma_max)
        gamma_dot = (gamma_next - gamma) / jnp.maximum(dt, 1e-6)

        # speed controller
        tau_v = jnp.asarray(1.0)
        lam_v = 1.0 - jnp.exp(-dt / jnp.maximum(tau_v, 1e-6))
        v_cmd = jnp.clip(v_cmd, vmin, vmax)
        v_grav = -g * jnp.sin(gamma_next) * dt
        v_next = jnp.clip(v + lam_v * (v_cmd - v) + v_grav, vmin, vmax)

        # infer roll & load factor
        V = jnp.maximum(v_next, 1.0)
        B = jnp.cos(gamma_next) + (V / g) * gamma_dot
        C = (V * jnp.cos(gamma_next) / g) * psi_dot_des
        n = jnp.clip(jnp.sqrt(B * B + C * C), 0.1, 12.0)
        roll = jnp.arctan2(C, B)

        # angles for sensors
        alpha_gain = jnp.asarray(0.08)
        alpha_next = jnp.clip(alpha_gain * (n - 1.0), self.alpha_min, self.alpha_max)
        theta = jnp.clip(gamma_next + alpha_next, self.theta_min, self.theta_max)

        # kinematics
        vxy = v_next * jnp.cos(gamma_next)
        vx_kms = 0.001 * vxy * jnp.cos(psi_next)
        vy_kms = 0.001 * vxy * jnp.sin(psi_next)
        vz_kms = 0.001 * v_next * jnp.sin(gamma_next)
        x_next = x + dt * vx_kms
        y_next = y + dt * vy_kms
        z_next = z + dt * vz_kms

        # UI/compat
        lam_thr = 1.0 - jnp.exp(-dt / 0.8)
        thr_tgt = jnp.clip((v_cmd - vmin) / jnp.maximum(vmax - vmin, 1e-6), 0.0, 1.0)
        thr_cmd = jnp.clip(thr_prev + lam_thr * (thr_tgt - thr_prev), 0.0, 1.0)
        ail_cmd = jnp.clip(roll / jnp.deg2rad(60.0), -1.0, 1.0)
        ele_cmd = jnp.clip((n - 1.0) / 5.0, -1.0, 1.0)

        # freeze dead
        x_next = alive * x_next + (1.0 - alive) * state["x"]
        y_next = alive * y_next + (1.0 - alive) * state["y"]
        z_next = alive * z_next + (1.0 - alive) * state["z"]
        v_next = alive * v_next + (1.0 - alive) * state["v"]
        psi_next = alive * psi_next + (1.0 - alive) * state["heading"]
        roll = alive * roll + (1.0 - alive) * state["roll"]
        gamma_next = alive * gamma_next + (1.0 - alive) * state["gamma"]
        alpha_next = alive * alpha_next + (1.0 - alive) * state["alpha"]
        thr_cmd = alive * thr_cmd + (1.0 - alive) * thr_prev

        return {
            "x": x_next,
            "y": y_next,
            "z": z_next,
            "v": v_next,
            "heading": psi_next,
            "roll": roll,
            "pitch": theta,
            "gamma": gamma_next,
            "alpha": alpha_next,
            "health": state["health"],
            "alive": alive,
            "type": state.get("type", jnp.ones_like(alive)),
            "tracked": state["tracked"],
            "ail_cmd": ail_cmd,
            "ele_cmd": ele_cmd,
            "thr_cmd": thr_cmd,
            "n": n,
        }

    @partial(jax.jit, static_argnums=(0,))
    def _step_agents(self, state: dict, action: jax.Array, max_thrust: float) -> dict:
        """Apply simplified arcade physics model with direct rate control.

        This is the main physics model implementing simplified 3D flight dynamics
        with explicit Euler integration. Controls directly command roll rate, G-load,
        and target speed.

        Physics features:
            - Direct roll rate control via aileron
            - G-load control via elevator (asymmetric: 8G pull, 2G push)
            - Target speed control via throttle
            - Energy management (drag from G-loading, gravity effects)
            - Heterogeneous thrust scaling for agent diversity

        Args:
            state: Agent state dictionary with position, velocity, attitude angles.
            action: Action array [aileron, elevator, throttle] in [-1, 1]:
                - action[0]: Roll rate command (rad/s)
                - action[1]: G-load command (asymmetric mapping)
                - action[2]: Target speed command (m/s)
            max_thrust: Thrust multiplier for heterogeneous agents.

        Returns:
            Updated state dictionary with integrated dynamics.
        """
        dt = self.time_delta

        # --- 1. Current State (t) ---
        x, y, z = state["x"], state["y"], state["z"]
        v = state["v"]
        hdg = state["heading"]
        roll = state["roll"]
        gamma = state["gamma"]
        alive = state["alive"]

        # --- 2. Heterogeneous Parameters ---
        # Thrust scales acceleration capability (F=ma).
        # High thrust = able to gain speed faster & sustain higher G turns without bleeding energy.
        # Speed limits remain global (aerodynamic limit of the airframe).
        agent_accel_rate = self.accel_rate * max_thrust

        # --- 3. Controls (Forces at t) ---
        action = jnp.clip(action, -1.0, 1.0)

        # Action 0: Aileron -> Roll Rate
        roll_cmd = action[..., 0]
        roll_rate = roll_cmd * self.max_roll_rate

        # Action 1: Elevator -> G-Load (Asymmetric)
        ele_cmd = action[..., 1]
        # Gain is 8.0 for pulling (1..9G), 2.0 for pushing (-1..1G)
        g_gain = jnp.where(ele_cmd >= 0, self.max_g - 1.0, 1.0 - self.min_g)
        n_current = 1.0 + ele_cmd * g_gain
        n_current = jnp.clip(n_current, self.min_g, self.max_g)

        # Action 2: Throttle -> Target Speed
        thr_cmd = action[..., 2]
        # Maps [-1, 1] to [v_min, v_max]
        v_target = self.v_min + 0.5 * (thr_cmd + 1.0) * (self.v_max - self.v_min)

        # --- 4. Calculate Derivatives (based on state at t) ---

        # dV/dt (Acceleration)
        v_err = v_target - v
        # Thrust limits how fast we can close the gap to target speed
        accel = jnp.clip(v_err, -agent_accel_rate * dt, agent_accel_rate * dt) / dt

        # Drag & Gravity (Energy Bleed)
        drag_loss = (jnp.abs(n_current) - 1.0) * self.induced_drag_factor
        grav_loss = self.g * jnp.sin(gamma)

        # Net Acceleration
        v_dot = accel - drag_loss - grav_loss

        # dGamma/dt (Vertical Turn Rate)
        gamma_dot = (self.g * (n_current * jnp.cos(roll) - jnp.cos(gamma))) / jnp.maximum(v, 1.0)

        # dPsi/dt (Horizontal Turn Rate)
        psi_dot = (self.g * n_current * jnp.sin(roll)) / jnp.maximum(v * jnp.cos(gamma), 1.0)

        # --- 5. Integration (t -> t+1) ---

        # Update Velocity
        new_v = v + v_dot * dt
        new_v = jnp.clip(new_v, self.v_min, self.v_max)

        # Update Roll (with Wrapping)
        new_roll = roll + roll_rate * dt
        new_roll = (new_roll + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

        # Update Flight Path Angle (Clamped)
        new_gamma = gamma + gamma_dot * dt
        new_gamma = jnp.clip(new_gamma, self.gamma_min, self.gamma_max)

        # Update Heading (with Wrapping)
        new_hdg = hdg + psi_dot * dt
        new_hdg = (new_hdg + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

        # Update Position (Kinematics)
        # Using new angles/velocity ensures the agent moves exactly where it is pointing this step
        v_horizontal = new_v * jnp.cos(new_gamma)
        vx = v_horizontal * jnp.cos(new_hdg)
        vy = v_horizontal * jnp.sin(new_hdg)
        vz = new_v * jnp.sin(new_gamma)

        new_x = x + vx * dt * 0.001  # Convert m/s to km/s
        new_y = y + vy * dt * 0.001
        new_z = z + vz * dt * 0.001

        # Masking for Dead Agents
        x = alive * new_x + (1.0 - alive) * x
        y = alive * new_y + (1.0 - alive) * y
        z = alive * new_z + (1.0 - alive) * z
        v = alive * new_v + (1.0 - alive) * v
        hdg = alive * new_hdg + (1.0 - alive) * hdg
        roll = alive * new_roll + (1.0 - alive) * roll
        gamma = alive * new_gamma + (1.0 - alive) * gamma

        # Cosmetic Alpha (Visual Pitch = Gamma + Alpha)
        alpha = (n_current - 1.0) * jnp.deg2rad(5.0)
        pitch = gamma + alpha

        return {
            "x": x,
            "y": y,
            "z": z,
            "v": v,
            "heading": hdg,
            "roll": roll,
            "pitch": pitch,
            "gamma": gamma,
            "alpha": alpha,
            "health": state["health"],
            "alive": alive,
            "type": state["type"],
            "tracked": state["tracked"],
            "ail_cmd": action[..., 0],
            "ele_cmd": action[..., 1],
            "thr_cmd": action[..., 2],
            "n": n_current,
        }

    # ======================================================================== #
    # --- Main Environment API --- #
    # ======================================================================== #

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
        alive_team1_pre = jnp.sum(alive * (teams == 0))
        alive_team2_pre = jnp.sum(alive * (teams == 1))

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

        # Apply roll
        roll = agent_states["roll"]
        c = jnp.cos(roll)[:, None]
        s = jnp.sin(roll)[:, None]
        right_h = observer_right
        up_h = observer_up
        observer_right = c * right_h - s * up_h
        observer_up = s * right_h + c * up_h

        observer_forward = observer_forward[None, :, :]
        observer_right = observer_right[None, :, :]
        observer_up = observer_up[None, :, :]

        # Unit LOS
        los = jnp.stack([dx, dy, dz], axis=-1)
        los = los / (jnp.sqrt(jnp.maximum(dist_3d, 1e-6))[..., None])

        # Project LOS to body frame
        los_x_body = jnp.sum(los * observer_forward, axis=-1)
        los_y_body = jnp.sum(los * observer_right, axis=-1)
        los_z_body = jnp.sum(los * observer_up, axis=-1)

        yaw_err = jnp.arctan2(los_y_body, los_x_body)
        pitch_err = jnp.arctan2(
            los_z_body,
            jnp.maximum(
                jnp.sqrt(jnp.maximum(0.0, los_x_body * los_x_body + los_y_body * los_y_body)),
                1e-6,
            ),
        )

        view_range = (self.cone_depth * (self._per_agent_range**2))[None, :]
        damage_range = (self.damage_cone_depth * (self._per_agent_damage_range**2))[None, :]

        in_view_cone = (jnp.abs(yaw_err) <= self.cone_horizontal_angle / 2) & (
            jnp.abs(pitch_err) <= self.cone_vertical_angle / 2
        )
        in_damage_cone = (jnp.abs(yaw_err) <= self.damage_cone_horizontal_angle / 2) & (
            jnp.abs(pitch_err) <= self.damage_cone_vertical_angle / 2
        )

        closeness_score = dist_3d / view_range
        closeness_score_damage = dist_3d / damage_range

        if self.use_stochastic_obs:
            in_cone_score = jnp.clip(closeness_score, 0.0, 1.0) + (~in_view_cone) * 1.1
            key, stochastic_detection_key = jax.random.split(key)
            thresh = jax.random.uniform(stochastic_detection_key, shape=in_cone_score.shape)
            stochastic_detected = in_cone_score < thresh
            stochastic_detected = stochastic_detected | ((closeness_score <= 1.0) & in_damage_cone)
        else:
            stochastic_detected = (closeness_score <= 1.0) & in_view_cone

        shoot_target = (closeness_score_damage <= 1.0) & in_damage_cone
        can_detect = (
            (teams[:, None] != teams[None, :]) & (alive[:, None] == 1) & (alive[None, :] == 1)
        )
        has_detected = can_detect & (very_close | stochastic_detected)

        deal_damage = can_detect & shoot_target & has_detected
        deal_damage = deal_damage.astype(jnp.float32)

        tracked = jnp.where(deal_damage, tracked + 1.0, 0.0)
        deal_damage = (
            jnp.clip(tracked, self.min_tracking_time, self.max_tracking_time)
            - self.min_tracking_time
        )
        takes_damage = jnp.sum(deal_damage, axis=1)

        # Update health
        has_detected = has_detected.astype(jnp.float32)
        seen = jnp.sum(has_detected, axis=1)
        health = (
            agent_states["health"]
            - takes_damage * self.damage_per_second * self.time_delta
            + self.healing_per_second * self.time_delta
            + self._per_agent_max_health * hit_waypoint
        ) * alive
        health = jnp.clip(health, 0, self._per_agent_max_health)

        detected_other_agent = jnp.sum(has_detected, axis=0)
        damages_other_agent = jnp.sum(deal_damage, axis=0)

        alive = alive * (health > 0)
        alive_team1 = jnp.sum(alive * (teams == 0))
        alive_team2 = jnp.sum(alive * (teams == 1))

        map_state = {
            "map_idx": map_state["map_idx"],
            "waypoint_location": waypoint_location,
            "waypoint_enabled": waypoint_enabled,
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }
        episode_done = (alive_team1 == 0) & (alive_team2 == 0)
        if self.episode_ends_one_team_dead:
            episode_done = episode_done | (alive_team1 == 0) | (alive_team2 == 0)
        if self.max_episode_length is not None:
            episode_done = episode_done | (map_state["episode_length"] >= self.max_episode_length)

        # --- Rewards --- #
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
                (alive_team1 - alive_team1_pre) * (teams == 0) * alive / (alive_team1 + 1)
                - (alive_team2 - alive_team2_pre) * (teams == 0) * alive / (alive_team1 + 1)
                - (alive_team1 - alive_team1_pre) * (teams == 1) * alive / (alive_team2 + 1)
                + (alive_team2 - alive_team2_pre) * (teams == 1) * alive / (alive_team2 + 1)
            )
            reward = reward + self.reward_defeat_one_opponent * reward_defeat_one_opponent
            reward_info["reward_defeat_one_opponent"] = (
                self.reward_defeat_one_opponent * reward_defeat_one_opponent
            )

        if self.reward_detection > 0:
            reward_detection = (
                0.05 * detected_other_agent * self.time_delta * alive
                - 0.02 * seen * self.time_delta * alive
            )
            reward = reward + self.reward_detection * reward_detection
            reward_info["reward_detection"] = self.reward_detection * reward_detection

        if self.reward_damage > 0:
            reward_damage = (
                0.1 * damages_other_agent * self.time_delta * alive
                - 0.05 * takes_damage * self.time_delta * alive
            )
            reward = reward + self.reward_damage * reward_damage
            reward_info["reward_damage"] = self.reward_damage * reward_damage

        if self.reward_idle > 0:
            reward_idle = 0.001 * self.time_delta * alive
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

        game_won_reward = (alive_team2 == 0) * (teams == 0) * alive + (alive_team1 == 0) * (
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
            "heading": agent_states["heading"],
            "roll": agent_states["roll"],
            "pitch": agent_states["pitch"],
            "gamma": agent_states["gamma"],
            "alpha": agent_states["alpha"],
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
            next_states, has_detected, takes_damage > 0, key, jnp.arange(num_agents)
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

        fwd = jnp.array(
            [cos_pitch * cos_heading, cos_pitch * sin_heading, sin_pitch], dtype=jnp.float32
        )
        world_up = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
        right_h = jnp.cross(world_up, fwd)
        right_h_norm = jnp.linalg.norm(right_h)
        right_h = jnp.where(
            right_h_norm > 1e-6,
            right_h / right_h_norm,
            jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
        )
        up_h = jnp.cross(fwd, right_h)

        c = jnp.cos(roll_ego)
        s = jnp.sin(roll_ego)
        right = c * right_h - s * up_h
        up = s * right_h + c * up_h

        rel_world = jnp.stack([relative_x, relative_y, relative_z], axis=-1)
        relative_x = jnp.sum(rel_world * fwd[None, :], axis=-1)
        relative_y = jnp.sum(rel_world * right[None, :], axis=-1)
        relative_z = jnp.sum(rel_world * up[None, :], axis=-1)

        relative_heading = agent_states["heading"] - agent_states["heading"][agent_id]
        relative_heading = (relative_heading + jnp.pi) % (2.0 * jnp.pi) - jnp.pi
        relative_v = agent_states["v"] - agent_states["v"][agent_id]

        relative_x = relative_x.at[agent_id].set(agent_states["x"][agent_id])
        relative_y = relative_y.at[agent_id].set(agent_states["y"][agent_id])
        relative_z = relative_z.at[agent_id].set(agent_states["z"][agent_id])
        relative_heading = relative_heading.at[agent_id].set(agent_states["heading"][agent_id])
        relative_v = relative_v.at[agent_id].set(agent_states["v"][agent_id])

        # --- Build "common" observations --- #
        seen_obs = seen[sorted_indices][: self.max_agent_in_vec_obs][..., None]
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
                (agent_states["alpha"][agent_id] - self.alpha_min)
                / (self.alpha_max - self.alpha_min),
                (agent_states["gamma"][agent_id] - self.gamma_min)
                / (self.gamma_max - self.gamma_min),
                (agent_states["pitch"][agent_id] - self.theta_min)
                / (self.theta_max - self.theta_min),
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

    # ======================================================================== #
    # --- Utility Methods --- #
    # ======================================================================== #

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
            - Agent attitudes (level flight: roll=0, gamma=0)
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
        map_idx = jax.random.randint(map_key, shape=(), minval=0, maxval=len(self._maps))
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
        gamma = jnp.zeros(self.n_agents, dtype=jnp.float32)
        alpha = jnp.zeros(self.n_agents, dtype=jnp.float32)
        pitch = gamma + alpha

        # --- Initialize starting Gs --- #
        n = jnp.ones(self.n_agents, dtype=jnp.float32)

        # --- Initialize stick/throttle controls --- #
        ail_cmd = jnp.zeros(self.n_agents, dtype=jnp.float32)
        ele_cmd = jnp.zeros(self.n_agents, dtype=jnp.float32)

        # Initialize throttle based on target speed mapping:
        # thr_cmd = (speed - v_min) / (v_max - v_min)
        thr_cmd = (speed - self.v_min) / (self.v_max - self.v_min)
        thr_cmd = jnp.clip(thr_cmd, 0.0, 1.0)

        # --- Anti-collision re-sampling --- #
        for _ in range(3):
            collision_enlarge = 0.2

            collided = (
                jnp.square(x[:, None] - x[None, :]) + jnp.square(y[:, None] - y[None, :])
                < self.collision_range + collision_enlarge
            ) & (jnp.abs(z[:, None] - z[None, :]) < self.collision_altitude + collision_enlarge)
            collided = collided.astype(jnp.float32)
            collided = collided - jnp.diag(jnp.diag(collided))
            collided = jnp.sum(collided, axis=1) > 0

            boxes = self._maps["boxes"][map_state["map_idx"]]
            hit_box = (
                (x[:, None] > boxes[None, :, 0] - collision_enlarge)
                & (x[:, None] < boxes[None, :, 2] + collision_enlarge)
                & (y[:, None] > boxes[None, :, 1] - collision_enlarge)
                & (y[:, None] < boxes[None, :, 3] + collision_enlarge)
            )
            hit_box = jnp.sum(hit_box.astype(jnp.float32), axis=1) > 0
            need_to_resample = collided | hit_box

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
            "heading": heading,
            "roll": roll,
            "pitch": pitch,
            "gamma": gamma,
            "alpha": alpha,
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
