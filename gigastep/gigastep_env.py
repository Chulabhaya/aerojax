from functools import partial

import chex
import jax
import jax.numpy as jnp
import type_enforced

from gigastep.builtin_maps import get_builtin_maps, prerender_maps
from gigastep.jax_utils import Box, Discrete


def stack_agents(*args):
    """Stack agents along the first axis."""
    num_agents = len(args)
    agents = []
    for agent in args:
        agent = dict(agent)
        agent["tracked"] = jnp.zeros((num_agents,), dtype=jnp.float32)
        agents.append(agent)
    agents = jax.tree_map(lambda *xs: jnp.stack(xs, axis=0), *agents)

    map_state = {
        "map_idx": jnp.int32(0),
        "waypoint_location": jnp.zeros(4),
        "waypoint_enabled": jnp.float32(0),
        "aux_rewards_factor": jnp.float32(1),
        "episode_length": jnp.int32(0),
    }
    return (agents, map_state)


def draw_all_agents(obs, x, y, z, teams, alive, sprite):
    """Used for the global observation"""
    team1 = (teams == 1) * 255 * alive
    team2 = (teams == 0) * 255 * alive
    r = team1
    b = team2
    g = (z * alive).astype(jnp.uint8)  # // 2
    color = jnp.stack([r, g, b], axis=-1)
    sprite1_color = color * ((sprite & 1)[:, None] > 0)
    sprite2_color = color * ((sprite & 2)[:, None] > 0)
    sprite3_color = color * ((sprite & 4)[:, None] > 0)
    # Draw agents with different sprite
    obs = obs.at[x, y].max(sprite1_color, mode="drop")
    obs = obs.at[x + 1, y].max(sprite2_color, mode="drop")
    obs = obs.at[x - 1, y].max(sprite2_color, mode="drop")
    obs = obs.at[x, y + 1].max(sprite2_color, mode="drop")
    obs = obs.at[x, y - 1].max(sprite2_color, mode="drop")
    obs = obs.at[x + 1, y + 1].max(sprite3_color, mode="drop")
    obs = obs.at[x + 1, y - 1].max(sprite3_color, mode="drop")
    obs = obs.at[x - 1, y + 1].max(sprite3_color, mode="drop")
    obs = obs.at[x - 1, y - 1].max(sprite3_color, mode="drop")

    return obs


def draw_agents_from_ego(obs, x, y, z, teams, seen, agent_id, sprite):
    """Draws the agents from the perspective of the agent with id agent_id."""
    team1 = (teams != teams[agent_id]) * 255 * seen
    team2 = (teams == teams[agent_id]) * 255 * seen
    seen_or_same_team = (seen > 0) | (teams == teams[agent_id])

    is_ego = jnp.arange(x.shape[0]) == agent_id
    r = team1 + is_ego * (255 - z)
    b = team2 * (1 - is_ego) + is_ego * (255 - z)
    g = z * seen * seen_or_same_team * (1 - is_ego) + 255 * is_ego
    color = jnp.stack([r, g, b], axis=-1)
    sprite1_color = color * ((sprite & 1)[:, None] > 0)
    sprite2_color = color * ((sprite & 2)[:, None] > 0)
    sprite3_color = color * ((sprite & 4)[:, None] > 0)

    # reset color at center of ego
    obs = obs.at[x[agent_id], y[agent_id], :].set(jnp.zeros(3, dtype=jnp.uint8))

    # Draw agents with different sprite
    obs = obs.at[x, y].max(sprite1_color, mode="drop")
    obs = obs.at[x + 1, y].max(sprite2_color, mode="drop")
    obs = obs.at[x - 1, y].max(sprite2_color, mode="drop")
    obs = obs.at[x, y + 1].max(sprite2_color, mode="drop")
    obs = obs.at[x, y - 1].max(sprite2_color, mode="drop")
    obs = obs.at[x + 1, y + 1].max(sprite3_color, mode="drop")
    obs = obs.at[x + 1, y - 1].max(sprite3_color, mode="drop")
    obs = obs.at[x - 1, y + 1].max(sprite3_color, mode="drop")
    obs = obs.at[x - 1, y - 1].max(sprite3_color, mode="drop")

    return obs


class GigastepEnv:
    """Gigastep is a low-fidelity, aerial-platform-based, multi-agent reinforement learning environment with 3D physics that contains several tactical scenarios such as within-visual-range (WVR) combat, beyond-visual-range (BVR) combat, hide-and-seek, and waypoint following."""

    def __init__(
        self,
        very_close_cone_depth: float = 1.0,
        cone_depth: float = 8.0,
        cone_horizontal_angle: float = jnp.deg2rad(60.0),
        cone_vertical_angle: float = jnp.deg2rad(30.0),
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
        resolution_x: int = 84,
        resolution_y: int = 84,
        n_agents: int = 10,
        maps: str = "empty",
        per_agent_sprites: jax.Array = None,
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
        discrete_actions: bool = False,
        obs_type: str = "vector",
        max_agent_in_vec_obs: int = 15,
        max_episode_length: int = 500,
        episode_ends_one_team_dead: bool = True,
        heuristic_model_team1: bool = False,
        jit: bool = True,
        debug_reward: bool = False,
        enable_view_cone_overlay: bool = False,
    ):
        """_summary_

        Args:
            very_close_cone_depth (float, optional): Guaranteed detection slant range, in km. Defaults to 1.0.
            cone_depth (float, optional): View cone range, in km. Defaults to 8.0.
            cone_horizontal_angle (float, optional): View cone horizontal angle, in radians. Defaults to jnp.deg2rad(60.0).
            cone_vertical_angle (float, optional): View cone vertical angle, in radians. Defaults to jnp.deg2rad(30.0).
            damage_cone_depth (float, optional): Damage cone range, in km. Defaults to 4.0.
            damage_cone_horizontal_angle (float, optional): Damage cone horizontal angle, in radians. Defaults to jnp.deg2rad(60.0).
            damage_cone_vertical_angle (float, optional): Damage cone vertical angle, in radians. Defaults to jnp.deg2rad(30.0).
            damage_per_second (float, optional): Damage taken per timestep unit. Defaults to 1.
            min_tracking_time (float, optional): Minimum tracking time required before damage, in seconds. Defaults to 3.
            max_tracking_time (float, optional): Maximum tracking time at which damage maxes out, in seconds. Defaults to 10.
            communication_range (float, optional): Communication range to allies, in km. Defaults to 8.
            healing_per_second (float, optional): Healing given per timestep unit. Defaults to 0.1.
            use_stochastic_obs (bool, optional): Whether sensor cones have stochasticity in detections. Defaults to True.
            use_stochastic_comm (bool, optional): Whether allied communications have stochasticity. Defaults to True.
            enable_waypoints (bool, optional): Whether to enable waypoints. Defaults to False.
            collision_range (float, optional): Collision threshold with other agents in x/y, in km. Defaults to 1.5.
            collision_altitude (float, optional): Collision threshold with other agents in z, in km. Defaults to 0.4.
            limit_x (float, optional): Maximum size of x dimension in maps, in km. Defaults to 20.
            limit_y (float, optional): Maximum size of y dimension in maps, in km. Defaults to 20.
            limit_z (float, optional): Maximum size of z dimension in maps, in km. Defaults to 15.
            waypoint_size (float, optional): Size of side of waypoint square, in km. Defaults to 0.6.
            resolution_x (int, optional): Size of x dimension in pixel renderings, in pixels. Defaults to 84.
            resolution_y (int, optional): Size of y dimension in pixel renderings, in pixels. Defaults to 84.
            n_agents (int, optional): Number of agents. Defaults to 10.
            maps (str, optional): What kind of maps to use. Defaults to "empty".
            per_agent_sprites (jax.Array, optional): Sprites of each agent. Defaults to None.
            per_agent_thrust (jax.Array, optional): Thrust of each agent. Defaults to None.
            per_agent_max_health (jax.Array, optional): Max health of each agent. Defaults to None.
            per_agent_range (jax.Array, optional): Range of each agent. Defaults to None.
            per_agent_damage_range (jax.Array, optional): Damage range of each agent. Defaults to None.
            per_agent_team (jax.Array, optional): Team of each agent. Defaults to None.
            per_agent_idle_reward (jax.Array, optional): Idle reward of each agent. Defaults to None.
            reward_game_won (float, optional): Reward for winning the game. Defaults to 10.
            reward_defeat_one_opponent (float, optional): Reward for defeating an opponent. Defaults to 100.
            reward_detection (float, optional): Reward for detections. Defaults to 0.
            reward_damage (float, optional): Reward for doing damage. Defaults to 0.
            reward_idle (float, optional): Reward for being idle. Defaults to 0.
            reward_agent_disabled (float, optional): Reward for being disabled. Defaults to 0.
            reward_collision_agent (float, optional): Reward for colliding with another agent. Defaults to 0.
            reward_collision_obstacle (float, optional): Reward for colliding with an obstacle. Defaults to 0.
            reward_hit_waypoint (float, optional): Reward for hitting a waypoint. Defaults to 0.
            divide_reward_by_team_size (bool, optional): Normalize rewards by team size. Defaults to True.
            discrete_actions (bool, optional): Discrete actions if true, continuous actions otherwise. Defaults to False.
            obs_type (str, optional): Specify vector observations or RGB image observations. Defaults to "vector".
            max_agent_in_vec_obs (int, optional): Limit the number of agents that can appear in observation. Defaults to 15.
            max_episode_length (int, optional): Maximum episode length. Defaults to 500.
            episode_ends_one_team_dead (bool, optional): Specify whether episode ends if a team is dead. Defaults to True.
            heuristic_model_team1 (bool, optional): Whether opponents (always team1) uses a simpler physics model intended for heuristic agents. Defaults to False.
            jit (bool, optional): Whether to jit compile. Defaults to True.
            debug_reward (bool, optional): Whether to enable reward debug data. Defaults to False.
            enable_view_cone_overlay (bool, optional): Whether to enable view cone overlay in 2D image renderings. Defaults to False.

        Raises:
            ValueError: If unknown type of observation format is specified.
        """
        self.n_agents = n_agents
        self.very_close_cone_depth = jnp.square(very_close_cone_depth)
        self.cone_depth = jnp.square(cone_depth)
        self.damage_cone_depth = jnp.square(damage_cone_depth)
        self.cone_horizontal_angle = jnp.clip(cone_horizontal_angle, 0.0, jnp.pi)
        self.cone_vertical_angle = jnp.clip(cone_vertical_angle, 0.0, 0.5 * jnp.pi)
        self.min_tracking_time = min_tracking_time
        self.max_tracking_time = max_tracking_time
        self.damage_cone_horizontal_angle = jnp.clip(damage_cone_horizontal_angle, 0.0, jnp.pi)
        self.damage_cone_vertical_angle = jnp.clip(damage_cone_vertical_angle, 0.0, 0.5 * jnp.pi)
        self.damage_per_second = damage_per_second
        self.healing_per_second = healing_per_second
        self.collision_range = jnp.square(collision_range)
        self.collision_altitude = collision_altitude
        self.debug_reward = debug_reward
        self.use_stochastic_obs = use_stochastic_obs
        self.use_stochastic_comm = use_stochastic_comm
        self.max_communication_range = communication_range
        self.waypoint_size = waypoint_size
        self.enable_waypoints = enable_waypoints
        self.max_agent_in_vec_obs = min(self.n_agents, max_agent_in_vec_obs)
        self.max_episode_length = max_episode_length
        self.episode_ends_one_team_dead = episode_ends_one_team_dead
        self.heuristic_model_team1 = heuristic_model_team1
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

        # --- Used for visualization ---
        self.enable_view_cone_overlay = enable_view_cone_overlay

        # --- Set up heterogeneous agents --- #
        if per_agent_sprites is None:
            per_agent_sprites = jnp.ones(n_agents, dtype=jnp.int32)
        self._per_agent_sprites = per_agent_sprites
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

        # --- Set observation type --- #
        if obs_type not in ("rgb", "vector", "rgb_vector"):
            raise ValueError(f"Unknown obs_type {obs_type} (options: rgb, vector, rgb_vector)")
        self._obs_type = obs_type

        # --- Set teams --- #
        # For RGB obs/rendering, team 0 is mapped to blue, team 1 is mapped to red;
        # for ego-centric versions, blue are allies, red are enemies from the PoV of any ego agent
        if per_agent_team is None:
            team0_count = self.n_agents // 2
            team1_count = self.n_agents - team0_count
            per_agent_team = jnp.concatenate(
                [jnp.zeros((team0_count,)), jnp.ones((team1_count,))], axis=0
            )
        self._per_agent_team = per_agent_team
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

        # Build mask for selecting team1/opponent agents in case heuristic model is being used
        self._team1_mask = self._per_agent_team == 1

        # --- Setup maps --- #
        self.limits = (limit_x, limit_y, limit_z)  # km
        self.z_max = 15  # km
        self.resolution = (resolution_x, resolution_y)  # pixels
        self.time_delta = 1.0  # seconds

        self._maps_names = maps
        self._maps = get_builtin_maps(maps, self.limits)
        # maps need to be prerendered because range indexing is not supported in jax.jit
        self._prerendered_maps = prerender_maps(self._maps["boxes"], self.resolution, self.limits)

        # --- Set up learned agent physics model parameters --- #
        self.v_max = 480  # m/s
        self.v_min = 100  # m/s
        self.roll_max = jnp.deg2rad(180.0)  # rad
        self.roll_min = jnp.deg2rad(-180.0)  # rad
        self.gamma_max = jnp.deg2rad(60.0)  # limit on max flight-path angle, rad
        self.gamma_min = jnp.deg2rad(-60.0)  # limit on min flight-path angle, rad
        self.alpha_max = jnp.deg2rad(25.0)  # limit on max angle of attack, rad
        self.alpha_min = jnp.deg2rad(-10.0)  # limit on min angle of attack, rad
        self.theta_max = jnp.minimum(
            self.gamma_max + self.alpha_max, jnp.deg2rad(90.0) - 1e-3
        )  # limit on max pitch, rad
        self.theta_min = jnp.maximum(
            self.gamma_min + self.alpha_min, -jnp.deg2rad(90.0) + 1e-3
        )  # limit on min pitch, rad

        # --- Set up observation spaces --- #
        # How many variables we need to represent the map
        rgb_obs_spec = Box(
            low=jnp.zeros([self.resolution[0], self.resolution[1], 3], dtype=jnp.uint8),
            high=255 * jnp.ones([self.resolution[0], self.resolution[1], 3], dtype=jnp.uint8),
        )
        # 8 shared variables per agents + shared one-hot agent type (so +1 if only one agent type,
        # +2 if there's two unique agent types in the scenario, etc.)
        obs_var_count = (
            8 * self.max_agent_in_vec_obs + self._num_agent_types * self.max_agent_in_vec_obs
        )
        # 4 ego-specific variables
        obs_var_count += 4
        if self.enable_waypoints:
            # 5 variables for the waypoint (location + active flag)
            obs_var_count += 5
        if self._maps_names != "empty":
            # 4 variables per obstacle (location)
            obs_var_count += self._maps["boxes"][0].shape[0] * 4

        vector_obs_spec = Box(
            low=-jnp.inf
            * jnp.ones(
                obs_var_count,
                dtype=jnp.float32,
            ),
            high=jnp.inf
            * jnp.ones(
                obs_var_count,
                dtype=jnp.float32,
            ),
        )
        if obs_type == "rgb":
            self.observation_space = rgb_obs_spec
        elif obs_type == "vector":
            self.observation_space = vector_obs_spec
        elif obs_type == "rgb_vector":
            self.observation_space = (rgb_obs_spec, vector_obs_spec)

        # --- Set up action spaces --- #
        self.discrete_actions = discrete_actions
        self.action_lut = jnp.array(
            jnp.meshgrid(
                jnp.array([-1.0, 0.0, 1.0]),
                jnp.array([-1.0, 0.0, 1.0]),
                jnp.array([-1.0, 0.0, 1.0]),
            )
        ).T.reshape(-1, 3)
        if self.discrete_actions:
            # 3x3x3 = 27 actions {+1, 0, -1}^3
            self.action_space = Discrete(3**3)
        else:
            self.action_space = Box(low=-jnp.ones(3), high=jnp.ones(3))

        # --- Set up internal step functions
        self._v_step_agents = jax.vmap(self._step_agents)
        self.v_step = jax.jit(jax.vmap(self.step))
        self.v_reset = jax.jit(jax.vmap(self.reset))
        self.v_get_global_observation = jax.jit(jax.vmap(self.get_global_observation))
        self.v_set_aux_reward_factor = jax.vmap(self.set_aux_reward_factor, in_axes=(0, None))
        if jit:
            self.v_reset = jax.jit(self.v_reset)
            self.v_step = jax.jit(self.v_step)

    @property
    def teams(self):
        return self._per_agent_team

    @property
    def n_actions(self):
        if not self.discrete_actions:
            raise ValueError("n_actions is only defined for discrete actions")
        return self.action_space.n

    @partial(jax.jit, static_argnums=(0,))
    def _heuristic_step_agents(self, state: dict, action: jax.Array, max_thrust: float) -> dict:
        """
        Simple, stable, wall-aware 3D kinematics for heuristic (non-learned) agents.

        Action u = [turn, climb, speed] in [-1, 1]^3:
        - turn  : desired heading rate proxy (rad/s scale)
        - climb : desired vertical speed proxy (km/s scale)
        - speed : throttle-like target in [0,1] (after remap), used in a light dv/dt model

        Notes:
        * Units: x,y,z in km; v in m/s; dt in s (matches the rest of the env).
        * We compute roll and normal-load n from kinematics so your observation
            normalizations remain consistent (theta = gamma + alpha).
        """

        # --- helpers ---
        def wrap_pi(a):  # keep heading ψ in (-π, π]
            return (a + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

        # --- pull env constants you already define ---
        dt = getattr(self, "time_delta", 1.0)  # [s]  (your env uses seconds)
        g = getattr(self, "g", 9.81)  # [m/s^2]
        v_min = getattr(self, "v_min", 100.0)  # [m/s]
        v_max = getattr(self, "v_max", 480.0)  # [m/s]
        z_max = getattr(self, "z_max", 15.0)  # [km] (hard clamp matches rest of env)
        limx, limy, _ = self.limits  # map bounds in km  :contentReference[oaicite:4]{index=4}

        # --- unpack current per-agent state ---
        x = state["x"]  # km
        y = state["y"]  # km
        z = state["z"]  # km
        v = state["v"]  # m/s
        hdg = state["heading"]
        gamma = state.get("gamma", jnp.zeros_like(x))
        alpha = state.get("alpha", jnp.zeros_like(x))
        alive = state["alive"]

        # --- decode heuristic actions and basic scales ---
        u = jnp.clip(action, -1.0, 1.0)
        u_turn, u_climb, u_speed = u[..., 0], u[..., 1], u[..., 2]

        # Heading-rate scale (wide, smooth circles without needing big banks)
        # Choose a gentle value so orbits are stable at cruise speeds:
        k_turn = jnp.asarray(0.6)  # rad/s at u_turn=1

        # Vertical speed scale (km/s). 0.06 km/s = 60 m/s climb/desc limit.
        w_max_kms = jnp.asarray(0.06)  # km/s

        # Map speed control into a throttle-like setpoint with a tiny lag
        thr_tgt = 0.5 * (u_speed + 1.0)  # [-1,1] -> [0,1]
        thr_cmd_prev = state.get("thr_cmd", jnp.full_like(x, 0.5))
        tau_thr = jnp.asarray(0.8)  # s
        lam_thr = 1.0 - jnp.exp(-dt / jnp.maximum(tau_thr, 1e-6))
        thr_cmd = jnp.clip(thr_cmd_prev + lam_thr * (thr_tgt - thr_cmd_prev), 0.0, 1.0)

        # --- boundary avoidance (steer to center near walls) ---
        margin = jnp.asarray(0.8)  # km
        cx, cy = 0.5 * limx, 0.5 * limy
        near_wall = (x < margin) | (x > limx - margin) | (y < margin) | (y > limy - margin)

        center_ang = jnp.arctan2(cy - y, cx - x)
        psi_bias = jnp.where(near_wall, wrap_pi(center_ang - hdg), 0.0)

        # desired heading rate (add small center bias near walls)
        psi_dot_des = k_turn * jnp.clip(u_turn + 0.8 * (psi_bias / jnp.pi), -1.0, 1.0)

        # --- altitude guard bands (strong push off floor/ceiling) ---
        band = jnp.asarray(0.30)  # km
        u_climb = jnp.where(z < band, jnp.maximum(u_climb, 0.9), u_climb)
        u_climb = jnp.where(z > z_max - band, jnp.minimum(u_climb, -0.9), u_climb)

        # desired vertical speed (km/s) -> desired flight-path angle
        w_des_kms = w_max_kms * u_climb
        # convert to desired gamma using current v (avoid div by 0)
        v_h = jnp.maximum(v, 1.0)  # m/s
        # gamma_des ~= atan( (w_des [km/s] * 1000) / v )
        gamma_des = jnp.arctan2(1000.0 * w_des_kms, v_h)
        # relax gamma toward gamma_des
        tau_gam = jnp.asarray(0.8)  # s
        lam_gam = 1.0 - jnp.exp(-dt / jnp.maximum(tau_gam, 1e-6))
        gamma = jnp.clip(gamma + lam_gam * (gamma_des - gamma), self.gamma_min, self.gamma_max)

        # --- speed/energy: simple thrust v. drag + gravity along path (exact discrete) ---
        # very light altitude lapse and gentle extra drag:
        def density_scale(z_km):
            return jnp.clip(jnp.exp(-z_km / 7.5), 0.3, 1.0)

        rho_sf = density_scale(z)
        k_accel = jnp.asarray(1.4)  # m/s^2 per (thr * max_thrust * rho_sf)
        thrust = thr_cmd * k_accel * max_thrust * rho_sf

        # small linear damping around a nominal; add a tiny cost when turning/climbing
        v_nom = jnp.asarray(280.0)  # nominal speed (m/s)
        alpha_base = jnp.asarray(1.0 / 120.0)  # 1/s
        alpha_extra = 0.06 * (u_climb**2 + u_turn**2)

        speed_err = (jnp.maximum(v, 1.0) - v_nom) / v_nom  # use *current* v, not v_next
        alpha_damp = alpha_base * (1.0 + alpha_extra + 0.8 * speed_err**2)

        grav_along = g * jnp.sin(gamma)
        F = thrust - grav_along

        exp_a = jnp.exp(-alpha_damp * dt)
        v_next = jnp.where(
            alpha_damp > 1e-6, exp_a * v + (F / alpha_damp) * (1.0 - exp_a), v + dt * F
        )
        v_next = jnp.clip(v_next, v_min, v_max)

        # --- infer n and roll from the turn/climb for consistency with sensors/obs ---
        Veff = jnp.maximum(v_next, 1.0)
        Vh = jnp.maximum(v_next * jnp.cos(gamma), 1.0)

        # vertical balance gives gamma_dot ≈ g (n cosφ − cosγ) / V
        # For a simple proxy, estimate gamma_dot by the discrete change we just made:
        gamma_dot = (lam_gam * (gamma_des - (gamma - lam_gam * (gamma_des - gamma)))) / jnp.maximum(
            dt, 1e-6
        )

        # assume moderate bank so cosφ ~ 1 when estimating n, then refine roll:
        n_est = jnp.clip(jnp.cos(gamma) + (Veff / g) * gamma_dot, 0.1, 12.0)

        # turn kinematics: ψ̇ = (g n sinφ)/(V cosγ)  -> sinφ = ψ̇ V cosγ / (g n)
        sin_phi = jnp.clip((psi_dot_des * Vh) / (g * n_est), -1.0, 1.0)
        roll = jnp.arcsin(sin_phi)

        # finalize n with cosφ:
        n = jnp.clip(jnp.cos(roll) * (jnp.cos(gamma) + (Veff / g) * gamma_dot), 0.1, 12.0)

        # simple AoA proxy and body pitch θ = γ + α
        alpha_gain = jnp.asarray(0.08)  # rad per (g−1)
        alpha = jnp.clip(alpha_gain * (n - 1.0), self.alpha_min, self.alpha_max)
        theta = jnp.clip(gamma + alpha, self.theta_min, self.theta_max)

        # --- integrate heading and positions (convert m/s → km/s) ---
        hdg = wrap_pi(hdg + dt * psi_dot_des)
        vxy_mps = v_next * jnp.cos(gamma)
        vx_kms = 0.001 * vxy_mps * jnp.cos(hdg)
        vy_kms = 0.001 * vxy_mps * jnp.sin(hdg)
        vz_kms = 0.001 * v_next * jnp.sin(gamma)

        x = x + dt * vx_kms
        y = y + dt * vy_kms
        z = jnp.clip(z + dt * vz_kms, 0.0, z_max)

        # --- freeze dead agents (same pattern as your main step) ---
        x = alive * x + (1.0 - alive) * state["x"]
        y = alive * y + (1.0 - alive) * state["y"]
        z = alive * z + (1.0 - alive) * state["z"]
        v_next = alive * v_next + (1.0 - alive) * state["v"]
        hdg = alive * hdg + (1.0 - alive) * state["heading"]
        roll = alive * roll + (1.0 - alive) * state["roll"]
        gamma = alive * gamma + (1.0 - alive) * state["gamma"]
        alpha = alive * alpha + (1.0 - alive) * state["alpha"]

        # Populate controller-like fields for compatibility (not actually used by this model).
        # Map back to "stick" ideas so downstream code expecting these keys isn't broken.
        ail_cmd = jnp.clip(roll / jnp.deg2rad(60.0), -1.0, 1.0)
        ele_cmd = jnp.clip((n - 1.0) / 5.0, -1.0, 1.0)

        return {
            "x": x,
            "y": y,
            "z": z,
            "v": v_next,
            "heading": hdg,
            "roll": roll,
            "pitch": theta,
            "gamma": gamma,
            "alpha": alpha,
            "health": state["health"],
            "alive": alive,
            "sprite": state["sprite"],
            "tracked": state["tracked"],
            "ail_cmd": ail_cmd,
            "ele_cmd": ele_cmd,
            "thr_cmd": thr_cmd,
            "n": n,
        }

    @partial(jax.jit, static_argnums=(0,))
    def _step_agents(self, state: dict, action: jax.Array, max_thrust: float) -> dict:
        """
        Low-fidelity fighter point-mass physics.

        # 0) Conventions and state:

        ## Positions:

        x, y, z in km; speed v in m/s; angles in radians; timestep dt in s.

        ## Angles:

        Heading psi (yaw around vertical); roll phi (bank); flight-path angle gamma (angle
        of the velocity vector above the horizon); angle of attack (AoA) alpha (nose above the flight
        path), body pitch theta (the nose attitude, theta = gamma + alpha).

        Gamma is used for physics, theta is exported as pitch for sensor/FoV calculations.

        ## Load factor:

        Load factor is n = L / (mg); how many g's of lift you're making (vertical if wings are level).

        # 1) Input filters (how raw policy actions become commands):

        ## Delta sticks (aileron & elevator):

        Stick is NOT set instantly, it's moved at a maximum rate.
        If u = {aileron, elevator}, then u^{t+1}_{cmd} = clip(u^{t}_{cmd} + u_dot_{max} * dt * u^{t}_{raw}, [-1, 1]),
        in other words, the next aileron/elevator command is the previous aileron/elevator command (u^{t}_{cmd}) modified by
        a scaled (u_dot_{max}) version of the policy's raw requested change in aileron/elevator (u^{t}_{raw}).

        ## Throttle setpoint with lag:

        Throttle is an absolute target in [0, 1] with a first-order actuator lag.
        thr^{t+1}_{cmd} = thr^{t}_{cmd} + (1 - e^(-dt/tau))(thr^{t}_{tgt} - thr^{t}_{cmd}), where
        thr^{t}_{tgt} is the raw throttle command requested by the policy.

        # 2) Attitude & g-command

        ## Roll dynamics

        Aileron stick produces roll rate; we integrate and limit:

        phi_dot = k_{roll_rate} * ail_{cmd}; phi^{t+1} = clip(phi^{t} + dt * phi_dot, [-phi_{max}, +phi_{max}])
        We also cap abs(phi_dot) to a max roll-rate.

        Intuition: Roll tilts the lift vector sideways; more bank -> more lateral g available to turn.

        ## Elevator -> load factor n (fighter FBW proxy)

        Elevator doesn't set pitch, it asks for a g level (pull):

        n_{cmd} = 1 + k_{n} * ele_{cmd}
        n_{cmd} = clip(n_{cmd}, [n_{min}, n_{struct}])

        This requested pull is then limited as a function of speed to make high-g pulls impossible if you're too slow.
        scale_{v} = smoothstep(v; V_{min}, V_{corner}) in [0, 1]; n_{max}(v) = 1 + scale_{v}(n_{struct} - 1)
        n_{cmd} <- min(n_{cmd}, n_{max}(v))

        Interpretation: If v <= V_{min g} -> scale_{v} ~ 0 -> n_{max} ~ 1 -> n_{cmd} ~ 1, can't pull > 1 g, jet is near stall/AoA limit.
        If v >= V_{corner} -> scale_{v} ~ 1 -> n_{max} ~ n_{struct} (e.g. 9 g) -> n_{cmd} ~ n_{struct}, full g is available.
        Between those speeds the available gs ramps up smoothly.

        After requested pull is limited, we apply g-onset (finite g/s) so n doesn't jump to the limit in one step.
        n = n_{prev} + clip(n_{cmd} - n_{prev}, [-n_dot_{max} * dt, +n_dot_{max} * dt])

        # 3) AoA & body pitch
        The nose can point above or below the flight path. AoA is related to how hard you're pulling g's,
        with a small lag so the angle doesn't jump immediately.

        alpha_{cmd} = clip(k_{alpha} * (n - 1), [alpha_{min}, alpha_{max}]),
        alpha^{t+1} = alpha^{t} + (1 - e^{-dt / tau_{alpha}}) * (alpha_{cmd} - alpha^{t})

        The body pitch is then theta = gamma + alpha.

        Intuition: Pulling more g lifts the nose above the flight path (positive alpha).

        # 4) Speed/energy model

        A simple linear damping model around a nominal speed is used and integrated exactly each step.

        ## Forces along the velocity

        Thrust acceleration is a_{T} = thr_{cmd} * k_{T} * T_{max} * lapse(z, v)

        Lapse(z, v) = (exp(-z/7.5 km) clamped) / (1 + K_{v} max(v/v_{nom} - 1, 0) reduces available thrust with altitude and with very high speed.

        Gravity along the path is a_{g} = g * sin(gamma) (this slows you when climbing, speeds you when descending)

        Net force along V is F = a_{T} - g * sin(gamma)

        ## Speed damping (drag surrogate)

        Baseline damping alpha_{0} = 2 * drag_q_per_m * v_{nom} is for parasite drag near v_{nom},
        at low speeds this is small damping, and at high speeds there's much higher damping

        Induced drag multiplier + K_{ind} * n^2 makes high-g pulls bleed speed

        Bank multiplier +K_{bank} * sin^2(phi) adds a tiny, bounded extra cost at large bank.

        This gives the overall v_dot = F - alpha * v

        # 5) Heading & flight-path dynamics (point-mass turn)

        ## Heading rate (yaw)

        Lateral (horizontal) acceleration produced by the tilt of the lift: a_{lat} = g * n * sin(phi)
        The turn rate is "curvature" = lateral acceleration over horizontal speed -> psi_dot = a_{lat} / V_{h} = (g * n * sin(phi)) / (V * cos(gamma))

        Intuition: Roll aims the lift sideways; more bank or more g -> tighter turn; less horizontal speed -> tighter turn for the same g

        ## Flight-path (climb/descent) rate

        Balance vertical forces along the normal:
        Component of lift keeping you from falling: L * cos(phi) = n * m * g * cos(phi)
        Component of weight acting normal to path: m * g * cos(gamma)
        The difference changes your flight-path angle: gamma_dot = (g * (n * cos(phi) - cos(gamma))) / V
        If n * cos(phi) > cos(gamma) -> path bends upward (climb), otherwise the plane sinks

        Intuition: wings-level (phi = 0), level flight (gamma = 0) requires n = 1. Bank 60 degrees (cos(phi) = 0.5)
        and keep gamma = 0: you need n = 2 to hold level, if you pull less you'll descend

        # 6) Kinematics (update positions)

        Updated speed and flight-path are used to move in space, where we move along the velocity
        vector set by v, psi, and gamma.
        """

        # --- Small helpers ---
        def wrap_pi(x):  # keep heading ψ in (-π, π]
            return jnp.fmod(x + jnp.pi, 2.0 * jnp.pi) - jnp.pi

        def smooth_ramp(v, v0, v1):  # 0 at v<=v0, 1 at v>=v1 (S-curve)
            t = jnp.clip((v - v0) / jnp.maximum(v1 - v0, 1e-6), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        def density_scale(z_km):  # very light thrust lapse with altitude
            return jnp.clip(jnp.exp(-z_km / 7.5), 0.3, 1.0)

        # --- Time step ---
        dt = getattr(self, "time_delta", 1.0)

        # --- Core physical constants & bounds (SI unless noted) ---
        g = getattr(self, "g", 9.81)  # gravity [m/s^2]
        v_min = getattr(self, "v_min", 100.0)  # min speed [m/s]
        v_max = getattr(self, "v_max", 480.0)  # max speed [m/s]
        eps_v = getattr(self, "eps_v", 1.0)  # numeric floor [m/s]

        # --- Stick (pilot) input filtering ---
        # Aileron/Elevator are *delta* controls: the commanded stick moves gradually.
        aileron_rate = getattr(self, "aileron_rate", 0.2)  # max stick change per second
        elevator_rate = getattr(self, "elevator_rate", 0.2)

        # Throttle is an absolute setpoint with a small actuator/engine lag.
        throttle_tau = getattr(self, "throttle_tau", 1.0)  # time constant [s]

        # --- Attitude & angle limits ---
        # Roll integrates a roll-rate proportional to stick (no self-centering).
        k_roll_rate = getattr(self, "k_roll_rate", 0.60)  # rad/s per stick unit
        roll_rate_cap = getattr(self, "roll_rate_cap", jnp.deg2rad(120.0))  # optional cap

        # --- Thrust & drag (speed model) ---
        # Baseline linearized drag slope around v_nom: alpha0 = 2 * drag_q * v_nom  [1/s]
        v_nom = getattr(self, "v_nom", 300.0)  # reference speed [m/s]
        drag_q = getattr(self, "drag_q", 2e-4)  # baseline factor [1/m]

        # Induced drag grows with lift (~ n^2). Bank adds a small extra penalty.
        induced_k = getattr(self, "induced_drag_k", 0.10)  # induced drag ~ n^2
        bank_drag_k = getattr(self, "bank_drag_k", 0.10)  # tiny extra with tan^2(roll)

        # Thrust model: scale by throttle setpoint, then lapse with altitude and high speed.
        k_thrust = getattr(self, "k_thrust", 1.6)  # accel per unit (thr * max_thrust)
        thrust_speed_k = getattr(
            self, "thrust_speed_k", 0.6
        )  # how quickly thrust drops above v_nom

        # --- Load-factor (g) mapping & safety limits ---
        # Elevator stick → commanded normal load factor n (g’s), with:
        #   - structural limit (n_struct), min (n_min) to allow “push-over”,
        #   - speed-based availability (corner-speed),
        #   - finite g-onset (rate-limit change of n).
        n_struct = getattr(self, "n_struct", 9.0)  # max g
        n_min = getattr(self, "n_min", 0.0)  # allow unload (0 g)
        n_gain = getattr(self, "n_gain", 5.0)  # n_cmd = 1 + n_gain * ele_cmd
        g_onset = getattr(self, "g_onset", 6.0)  # g per second

        corner_v = getattr(self, "corner_speed", 230.0)  # ~corner speed [m/s]
        min_g_v = getattr(self, "min_g_speed", 120.0)  # ~stallish region [m/s]

        # --- AoA (alpha) -> body pitch theta = gamma + alpha ---
        alpha_gain = getattr(self, "alpha_gain", 0.08)  # rad per (g−1)
        alpha_tau = getattr(self, "alpha_tau", 0.30)  # s

        # --- Unpack current state (per-agent vectors) ---
        # Positions
        x = state["x"]  # km
        y = state["y"]  # km
        z = state["z"]  # km

        # Speed
        v = state["v"]  # m/s

        # Angles
        hdg = state["heading"]  # rad (psi)
        roll = state["roll"]  # rad (phi)
        gamma = state["gamma"]  # rad (gamma = flight-path angle)
        alpha = state["alpha"]  # rad (alpha = angle of attack)

        # Agent status
        alive = state["alive"]  # 1.0 or 0.0

        # Persistent “commanded” inputs (for delta-stick & throttle lag).
        ail_cmd = state.get("ail_cmd")  # [-1, 1]
        ele_cmd = state.get("ele_cmd")  # [-1, 1]
        thr_cmd = state.get("thr_cmd")  # [0, 1]
        n_prev = state.get("n")  # last applied g

        # --- Decode actions (supports discrete via LUT or continuous in [-1,1]) ---
        if getattr(self, "discrete_actions", False):
            action = self.action_lut[action]  # shape (..., 3)
        action = jnp.clip(action, -1.0, 1.0)
        aileron = action[..., 0]  # delta aileron  (move stick left/right)
        elevator = action[..., 1]  # delta elevator (move stick forward/backward) -> n
        thr_raw = action[..., 2]  # absolute throttle target in [-1,1]

        # --------------------------------------------------------------
        # 1) INPUT FILTERS (what the pilot “means” each second)
        #    - Aileron/Elevator: delta → commanded sticks (rate-limited)
        #    - Throttle: absolute setpoint with a tiny lag
        # --------------------------------------------------------------
        ail_cmd = jnp.clip(ail_cmd + aileron_rate * dt * aileron, -1.0, 1.0)
        ele_cmd = jnp.clip(ele_cmd + elevator_rate * dt * elevator, -1.0, 1.0)

        thr_target = 0.5 * (thr_raw + 1.0)  # [-1,1] → [0,1]
        lam_t = 1.0 - jnp.exp(-dt / jnp.maximum(throttle_tau, 1e-6))  # 1 − e^(−dt/τ)
        thr_cmd = thr_cmd + lam_t * (thr_target - thr_cmd)  # stays in [0,1]

        # ---------------------------------------------------------------------
        # 2) ATTITUDE & LOAD FACTOR
        #    - Roll integrates roll-rate from aileron stick (no self-centering)
        #    - Elevator stick maps to commanded normal load factor n (g’s)
        #      with structural limit, speed-availability ("corner" gating)
        #      and finite g-onset (can’t jump to 9g in one step)
        # ---------------------------------------------------------------------
        # Roll dynamics
        roll_rate = jnp.clip(k_roll_rate * ail_cmd, -roll_rate_cap, roll_rate_cap)
        roll = jnp.clip(roll + dt * roll_rate, self.roll_min, self.roll_max)

        # Elevator → commanded g
        n_cmd = 1.0 + n_gain * ele_cmd  # raw g command
        n_cmd = jnp.clip(n_cmd, n_min, n_struct)  # structural clamp

        # Corner-speed availability: at low V you can’t pull full g.
        scale_v = smooth_ramp(v, min_g_v, corner_v)  # 0..1
        n_max_v = 1.0 + scale_v * (n_struct - 1.0)
        n_cmd = jnp.minimum(n_cmd, n_max_v)

        # g-onset: limit how fast g can change per second
        dn = jnp.clip(n_cmd - n_prev, -g_onset * dt, g_onset * dt)
        n = n_prev + dn

        # AoA follows (n-1) with tiny lag; body pitch θ = γ + α
        alpha_cmd = jnp.clip(alpha_gain * (n - 1.0), self.alpha_min, self.alpha_max)
        lam_a = 1.0 - jnp.exp(-dt / jnp.maximum(alpha_tau, 1e-6))
        alpha = alpha + lam_a * (alpha_cmd - alpha)
        theta = jnp.clip(gamma + alpha, self.theta_min, self.theta_max)  # body pitch (nose)

        # ---------------------------------------------------------------
        # 3) SPEED (ENERGY) MODEL
        #    dv/dt = F - α v    with a closed-form “exact-discrete” step:
        #    v_next = e^(−α dt) v + (F/α) (1 − e^(−α dt))
        #
        #    F (forward accel) = thrust − gravity_along_path
        #    α (damping) grows with:
        #      - baseline drag slope around v_nom
        #      - induced drag ~ n^2  (pulling harder costs energy)
        #      - a small bank term (optional)
        #    Thrust lapses with altitude and gently with high speed.
        # ---------------------------------------------------------------
        alpha0 = 2.0 * drag_q * v_nom
        bank_term = bank_drag_k * jnp.sin(roll) ** 2
        alpha_damp = alpha0 * (1.0 + induced_k * (jnp.maximum(n, 1.0) ** 2) + bank_term)  # [1/s]

        rho_sf = density_scale(z)  # 0.3..1.0
        over_nom = jnp.maximum(v / jnp.maximum(v_nom, 1e-6) - 1.0, 0.0)
        thrust_sf = rho_sf / (1.0 + thrust_speed_k * over_nom)
        thrust_acc = thr_cmd * k_thrust * max_thrust * thrust_sf  # [m/s^2]
        force = thrust_acc - g * jnp.sin(gamma)  # [m/s^2]

        exp_a = jnp.exp(-alpha_damp * dt)
        v_next = jnp.where(
            alpha_damp > 1e-6, exp_a * v + (force / alpha_damp) * (1.0 - exp_a), v + dt * force
        )
        v_next = jnp.clip(v_next, v_min, v_max)

        # ------------------------------------------------------------------------------
        # 4) HEADING & FLIGHT-PATH (point-mass load-factor model)
        #    ψ̇ = (g n sinφ) / (V cosγ)          ← lateral accel over horizontal speed
        #    γ̇ = g (n cosφ − cosγ) / V          ← vertical force balance (climb/descent)
        # ------------------------------------------------------------------------------
        V_eff = jnp.maximum(v_next, eps_v)  # total speed [m/s]
        Vh = jnp.maximum(jnp.abs(v_next * jnp.cos(gamma)), eps_v)  # horizontal [m/s]

        psi_dot = (g * n * jnp.sin(roll)) / Vh
        gamma_dot = (g * (n * jnp.cos(roll) - jnp.cos(gamma))) / V_eff

        hdg = wrap_pi(hdg + dt * psi_dot)
        gamma = jnp.clip(gamma + dt * gamma_dot, self.gamma_min, self.gamma_max)

        # -------------------------------------------
        # 5) KINEMATICS (position integration in km)
        #    Convert m/s → km/s when updating x,y,z.
        # -------------------------------------------
        vxy_mps = v_next * jnp.cos(gamma)
        vx_kms = 0.001 * vxy_mps * jnp.cos(hdg)
        vy_kms = 0.001 * vxy_mps * jnp.sin(hdg)
        vz_kms = 0.001 * v_next * jnp.sin(gamma)

        x = x + dt * vx_kms
        y = y + dt * vy_kms
        z = jnp.clip(z + dt * vz_kms, 0.0, self.z_max)  # z_max is in km

        # --- Alive mask (dead agents freeze) ---
        x = alive * x + (1.0 - alive) * state["x"]
        y = alive * y + (1.0 - alive) * state["y"]
        z = alive * z + (1.0 - alive) * state["z"]
        v_next = alive * v_next + (1.0 - alive) * state["v"]
        hdg = alive * hdg + (1.0 - alive) * state["heading"]
        roll = alive * roll + (1.0 - alive) * state["roll"]
        gamma = alive * gamma + (1.0 - alive) * state["gamma"]
        alpha = alive * alpha + (1.0 - alive) * state["alpha"]
        ail_cmd = alive * ail_cmd + (1.0 - alive) * state["ail_cmd"]
        ele_cmd = alive * ele_cmd + (1.0 - alive) * state["ele_cmd"]
        thr_cmd = alive * thr_cmd + (1.0 - alive) * state["thr_cmd"]
        n = alive * n + (1.0 - alive) * state["n"]

        # --- Return next state ---
        return {
            # Positions in km; speed in m/s
            "x": x,
            "y": y,
            "z": z,
            "v": v_next,
            # Angles: export θ as 'pitch' (nose); keep γ and α explicitly
            "heading": hdg,
            "roll": roll,
            "pitch": theta,
            "gamma": gamma,
            "alpha": alpha,
            # Game/env passthrough
            "health": state["health"],
            "alive": alive,
            "sprite": state["sprite"],
            "tracked": state["tracked"],
            # Persisted control states
            "ail_cmd": ail_cmd,
            "ele_cmd": ele_cmd,
            "thr_cmd": thr_cmd,
            "n": n,
        }

    # @partial(jax.jit, static_argnums=(0,))
    @type_enforced.Enforcer
    def step(self, states: tuple[dict, dict], actions: jax.Array | int, key: chex.PRNGKey):
        """returns obs, next_states, reward, dones, episode_done"""
        # --- Pre-process actions --- #
        if self.discrete_actions:
            actions = self.action_lut[actions]
        actions = jnp.clip(actions, -1.0, 1.0)

        # --- Step through individual agent physics models --- #
        def _step_agent_models(
            agent_state: dict, action: jax.Array, per_agent_thrust: float, is_team1: bool
        ):
            return jax.lax.cond(
                self.heuristic_model_team1 & is_team1,
                lambda _: self._heuristic_step_agents(agent_state, action, per_agent_thrust),
                lambda _: self._step_agents(agent_state, action, per_agent_thrust),
                operand=None,
            )

        v_step = jax.vmap(_step_agent_models, in_axes=(0, 0, 0, 0))
        agent_states, map_state = states
        agent_states = v_step(agent_states, actions, self._per_agent_thrust, self._team1_mask)

        # --- Get current agent states --- #
        # x, y, z, v, heading, health, seen, alive, teams = next_states.T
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
            # Check which agents are currently in the waypoint box
            hit_waypoint = (map_state["waypoint_enabled"] > 0) * (
                (x >= waypoint_location[0])
                & (x <= waypoint_location[2])
                & (y >= waypoint_location[1])
                & (y <= waypoint_location[3])
            )

            # Generate RNG keys
            key, waypoint_time_key, waypoint_location_key, waypoint_appear_key = jax.random.split(
                key, 4
            )

            # Waypoints last for a certain period of time, this ticks the current waypoint's timer down
            waypoint_enabled = waypoint_enabled - self.time_delta

            # Waypoint disappears when the time runs up or if it is collected (`hit_waypoint` has any 1s)
            waypoint_enabled = (jnp.sum(hit_waypoint) == 0).astype(jnp.float32) * waypoint_enabled

            # If there's no waypoint active currently, then there's a 5% chance for a new one to pop up
            waypoint_appear = (waypoint_enabled <= 0) & (
                jax.random.uniform(waypoint_appear_key) < 0.05
            )

            # Sample new waypoint's location and duration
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

            # Refresh with new waypoint location and timer or keep the existing ones
            waypoint_location = (
                waypoint_appear * new_waypoint_location + (1 - waypoint_appear) * waypoint_location
            )
            waypoint_enabled = jnp.maximum(waypoint_enabled, 0)
            waypoint_enabled = waypoint_enabled + waypoint_appear * new_waypoint_time

        # --- Check if any agents are out of bounds in XY geographic space --- #
        out_of_bounds = (x < 0) | (x > self.limits[0]) | (y < 0) | (y > self.limits[1])
        alive = alive * (1 - out_of_bounds)

        # --- Check if any agents have collided in 3D cylindrical game space --- #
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

        # --- Check if any agents have collided with obstacles --- #
        # A box is an array of [x1, y1, x2, y2]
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

        # --- Check which agents are within guaranteed detection range --- #
        # Very close agents are surely detected
        dist_3d = dx * dx + dy * dy + dz * dz
        very_close = (dist_3d) < self.very_close_cone_depth

        # --- Build body-like frame for observer (forward, right, up) --- #
        # Observer forward unit vector in world frame coordinates (ignore roll): f = [cos p cos h, cos p sin h, sin p]
        # Intuition: Pitch tilts the nose up/down (z-component `sin p`); heading spins you around z
        # This is where the nose of the plane is pointing in 3D space
        cos_pitch = jnp.cos(agent_states["pitch"])
        sin_pitch = jnp.sin(agent_states["pitch"])
        cos_heading = jnp.cos(agent_states["heading"])
        sin_heading = jnp.sin(agent_states["heading"])
        observer_forward = jnp.stack(
            [cos_pitch * cos_heading, cos_pitch * sin_heading, sin_pitch], axis=-1
        )

        # Build roll-invariant right and up unit vectors, world up is used as reference for "vertical"
        world_up = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
        world_up = jnp.broadcast_to(world_up, observer_forward.shape)

        # Calculate observer right unit vector in world frame coordinates
        # This is considered horizon-stabilized because we define observer right and observer up
        # based on world up, rather than using the aircraft's roll to tilt the frame in any way
        observer_right = jnp.cross(world_up, observer_forward)
        observer_right_norm = jnp.linalg.norm(observer_right, axis=-1, keepdims=True)

        # Handles degenerate case if the nose of the plane points straight up or down when we'd have a divide-by-zero
        observer_right = jnp.where(
            observer_right_norm > 1e-6,
            observer_right / observer_right_norm,
            jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
        )

        # Calculate observer up unit vector in world frame coordinates
        observer_up = jnp.cross(observer_forward, observer_right)

        # [1,N,3] -> broadcast to [N,N,3]
        observer_forward = observer_forward[None, :, :]
        observer_right = observer_right[None, :, :]
        observer_up = observer_up[None, :, :]

        # --- Unit Line of Sight (LOS) from observer -> target ---
        los = jnp.stack([dx, dy, dz], axis=-1)
        # Convert the line of sight vector to be unit line of sight by dividing by length
        los = los / (jnp.sqrt(jnp.maximum(dist_3d, 1e-6))[..., None])

        # Project LOS to observer's body frame coordinates
        los_x_body = jnp.sum(los * observer_forward, axis=-1)
        los_y_body = jnp.sum(los * observer_right, axis=-1)
        los_z_body = jnp.sum(los * observer_up, axis=-1)

        # --- Calculate horizontal (yaw) and vertical (pitch) angular errors --- #
        # Because LOS from observer to target is in body frame, the angular errors here
        # tell us how much the observer needs to yaw or pitch to put nose on LOS vector
        yaw_err = jnp.arctan2(los_y_body, los_x_body)  # ∈ (-π, π]
        pitch_err = jnp.arctan2(
            los_z_body,
            jnp.maximum(
                jnp.sqrt(jnp.maximum(0.0, los_x_body * los_x_body + los_y_body * los_y_body)), 1e-6
            ),
        )  # ∈ (-π/2, π/2]

        # --- Set view and damage ranges ---
        view_range = (self.cone_depth * self._per_agent_range)[None, :]
        damage_range = (self.damage_cone_depth * self._per_agent_damage_range)[None, :]

        # --- Check if target is within observer's cones ---
        in_view_cone = (jnp.abs(yaw_err) <= self.cone_horizontal_angle / 2) & (
            jnp.abs(pitch_err) <= self.cone_vertical_angle / 2
        )
        in_damage_cone = (jnp.abs(yaw_err) <= self.damage_cone_horizontal_angle / 2) & (
            jnp.abs(pitch_err) <= self.damage_cone_vertical_angle / 2
        )

        # --- Stochastic detection tied to 3D slant-range ---
        closeness_score = dist_3d / view_range
        closeness_score_damage = dist_3d / damage_range

        if self.use_stochastic_obs:
            # Outside FOV -> force score > 1 so it never triggers by luck
            in_cone_score = jnp.clip(closeness_score, 0.0, 1.0) + (~in_view_cone) * 1.1
            key, stochastic_detection_key = jax.random.split(key)
            thresh = jax.random.uniform(stochastic_detection_key, shape=in_cone_score.shape)
            stochastic_detected = in_cone_score < thresh
            # Inside weapon FOV always qualifies as "seen" once in view-range
            # This is gated by the view range because you can't fire at what you can't see
            stochastic_detected = stochastic_detected | ((closeness_score <= 1.0) & in_damage_cone)
        else:
            stochastic_detected = (closeness_score <= 1.0) & in_view_cone

        # --- Deal damage based on view cone and damage cone information --- #
        # Able to shoot if target is within the damage cone and within damage range
        shoot_target = (closeness_score_damage <= 1.0) & in_damage_cone
        # Check if agents can see each other (not same team and alive)
        can_detect = (
            (teams[:, None] != teams[None, :]) & (alive[:, None] == 1) & (alive[None, :] == 1)
        )
        has_detected = can_detect & (very_close | stochastic_detected)

        # Determine whether agent can deal damage based on detection status
        deal_damage = can_detect & shoot_target & has_detected
        deal_damage = deal_damage.astype(jnp.float32)

        # Update consecutive tracking time of opponent if it fits within damage criteria, otherwise reset tracking time
        tracked = jnp.where(deal_damage, tracked + 1.0, 0.0)

        # Damage is proportional to the number of times an agent has been tracked
        # Damage starts at 3 and increases by 1 for each time an agent is tracked up to 10
        deal_damage = (
            jnp.clip(tracked, self.min_tracking_time, self.max_tracking_time)
            - self.min_tracking_time
        )
        # Because we're following row = target, col = observer convention, sum over col
        # to get damage each target took from all the observers
        takes_damage = jnp.sum(deal_damage, axis=1)

        # --- Update agent health based on damage taken --- #
        # Check if agents are in the cone of vision of another agent
        has_detected = has_detected.astype(jnp.float32)
        seen = jnp.sum(has_detected, axis=1)  # can be greater than 1
        health = (
            agent_states["health"]
            - takes_damage * self.damage_per_second * self.time_delta
            + self.healing_per_second * self.time_delta  # automatic healing over time
            + self._per_agent_max_health * hit_waypoint  # waypoint recharges health
        ) * alive
        health = jnp.clip(health, 0, self._per_agent_max_health)  # max health is agent dependent

        # Get status of self detecting or damaging other agents, sum
        # over rows because cols represent observers
        detected_other_agent = jnp.sum(has_detected, axis=0)
        damages_other_agent = jnp.sum(deal_damage, axis=0)

        # Check if agents are dead
        alive = alive * (health > 0)

        # Check if episode is done (all agents of one team dead)
        alive_team1 = jnp.sum(alive * (teams == 0))
        alive_team2 = jnp.sum(alive * (teams == 1))

        map_state = {
            "map_idx": map_state["map_idx"],
            "waypoint_location": waypoint_location,
            "waypoint_enabled": waypoint_enabled,
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }
        # Both teams are dead
        episode_done = (alive_team1 == 0) & (alive_team2 == 0)
        if self.episode_ends_one_team_dead:
            # if episode_ends_one_team_dead is set then episode ends when one team is dead
            episode_done = episode_done | (alive_team1 == 0) | (alive_team2 == 0)
        if self.max_episode_length is not None:
            # if max_episode_length is not set then episode continues until all agents of one team are dead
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

        # Waypoint reward
        if self.reward_hit_waypoint > 0:
            reward = self.reward_hit_waypoint * hit_waypoint
        else:
            reward = jnp.zeros(num_agents)

        # Idling reward per-agent
        reward = reward + self._per_agent_idle_reward

        # Reward for killing an opponent
        if self.reward_defeat_one_opponent > 0:
            reward_defeat_one_opponent = (
                (alive_team1 - alive_team1_pre)  #  * 0.5
                * (teams == 0)
                * alive
                / (alive_team1 + 1)
                - (alive_team2 - alive_team2_pre) * (teams == 0) * alive / (alive_team1 + 1)
                - (alive_team1 - alive_team1_pre) * (teams == 1) * alive / (alive_team2 + 1)
                + (alive_team2 - alive_team2_pre)  #  * 0.5
                * (teams == 1)
                * alive
                / (alive_team2 + 1)
            )
            reward = reward + self.reward_defeat_one_opponent * reward_defeat_one_opponent
            reward_info["reward_defeat_one_opponent"] = (
                self.reward_defeat_one_opponent * reward_defeat_one_opponent
            )

        # Detection reward
        if self.reward_detection > 0:
            # Positive reward for detecting other agents
            # Negative reward for being detected (weighted less than detecting to encourage exploration)
            reward_detection = (
                0.05 * detected_other_agent * self.time_delta * alive
                - 0.02 * seen * self.time_delta * alive
            )
            reward = reward + self.reward_detection * reward_detection
            reward_info["reward_detection"] = self.reward_detection * reward_detection

        # Damage reward
        if self.reward_damage > 0:
            # Positive reward for dealing damage to other agents
            # Negative reward for taking damage from other agents
            reward_damage = (
                0.1 * damages_other_agent * self.time_delta * alive
                - 0.05 * takes_damage * self.time_delta * alive
            )
            reward = reward + self.reward_damage * reward_damage
            reward_info["reward_damage"] = self.reward_damage * reward_damage

        # Negative reward for being idle
        if self.reward_idle > 0:
            reward_idle = 0.001 * self.time_delta * alive
            reward = reward - self.reward_idle * reward_idle
            reward_info["reward_idle"] = -self.reward_idle * reward_idle

        # Negative reward for collisions, going out of bounds and hitting boxes
        # Negative reward for dying (health drops to 0)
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

        # Positive reward for winning the game (weighted by number of agents alive)
        game_won_reward = (alive_team2 == 0) * (teams == 0) * alive + (alive_team1 == 0) * (
            teams == 1
        ) * alive
        # Enable curriculum learning by scaling the auxiliary reward
        # if aux factor is set to zero only the end of the winning of the game will give a reward
        reward = map_state["aux_rewards_factor"] * reward + self.reward_game_won * game_won_reward
        reward_info["reward_game_won"] = self.reward_game_won * game_won_reward

        # Normalize reward to number of agents. Make the reward in a similar level for different number of agents
        if self.divide_reward_by_team_size:
            reward = reward / num_agents
        reward = reward * alive_pre  # if agent was already dead, reward is zero

        agent_states = {
            # Positions
            "x": x,
            "y": y,
            "z": z,
            "v": agent_states["v"],
            # Angles
            "heading": agent_states["heading"],
            "roll": agent_states["roll"],
            "pitch": agent_states["pitch"],
            "gamma": agent_states["gamma"],
            "alpha": agent_states["alpha"],
            # Game/env
            "health": health,
            "alive": alive,
            "sprite": agent_states["sprite"],
            "tracked": tracked,
            # Controls
            "ail_cmd": agent_states["ail_cmd"],
            "ele_cmd": agent_states["ele_cmd"],
            "thr_cmd": agent_states["thr_cmd"],
            "n": agent_states["n"],
        }
        if self.debug_reward:
            for k, v in reward_info.items():
                agent_states[k] = v

        # --- Set up next state --- #
        next_states = (agent_states, map_state)

        # --- Get agent observations from state --- #
        v_get_observation = jax.vmap(self.get_observation, in_axes=(None, None, None, 0, 0))
        key = jax.random.split(key, num_agents)
        obs = v_get_observation(
            next_states, has_detected, takes_damage > 0, key, jnp.arange(num_agents)
        )

        # --- Set up agent done status --- #
        dones = (1 - alive).astype(jnp.bool_)

        return obs, next_states, reward, dones, episode_done

    def get_dones(self, states):
        return states[0]["alive"]

    # @partial(jax.jit, static_argnums=(0,))
    @type_enforced.Enforcer
    def get_observation(self, states: tuple[dict, dict], has_detected, took_damage, rng, agent_id):
        """
        if self._obs_type == "rgb":
            return rgb_obs
        elif self._obs_type == "vector":
            return vector_obs
        elif self._obs_type == "rgb_vector":
            return rgb_obs, vector_obs
        """
        agent_states, map_state = states
        num_agents = agent_states["x"].shape[0]
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        teams = self._per_agent_team
        heading = agent_states["heading"]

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

        # --- RGB observations --- #
        rgb_obs, vector_obs = None, None
        if "rgb" in self._obs_type:
            x = jnp.round(x * self.resolution[0] / self.limits[0]).astype(jnp.int32)
            y = jnp.round(y * self.resolution[1] / self.limits[1]).astype(jnp.int32)
            z = jnp.round(z * 255 / self.z_max).astype(jnp.uint8)
            # alive = alive.astype(jnp.uint8)
            teams = teams.astype(jnp.uint8)
            rgb_obs = self._prerendered_maps[map_state["map_idx"]]

            # Border is red
            rgb_obs = rgb_obs.at[:, 0, 0].max(255)
            rgb_obs = rgb_obs.at[0, :, 0].max(255)
            rgb_obs = rgb_obs.at[self.resolution[0] - 1, :, 0].max(255)
            # Border is white if agent is not taken damage
            not_taken_damage = (1 - took_damage[agent_id]).astype(jnp.uint8)
            rgb_obs = rgb_obs.at[:, 0, :].max(255 * not_taken_damage)
            rgb_obs = rgb_obs.at[0, :, :].max(255 * not_taken_damage)
            rgb_obs = rgb_obs.at[self.resolution[0] - 1, :, :].max(255 * not_taken_damage)

            if self.enable_waypoints:
                waypoint_num_pixels_x = max(
                    int(self.waypoint_size * self.resolution[0] / self.limits[0]), 1
                )
                waypoint_num_pixels_y = max(
                    int(self.waypoint_size * self.resolution[1] / self.limits[1]), 1
                )
                waypoint_start_x = jnp.round(
                    map_state["waypoint_location"][0] * self.resolution[0] / self.limits[0]
                ).astype(jnp.int32)
                waypoint_start_y = jnp.round(
                    map_state["waypoint_location"][1] * self.resolution[1] / self.limits[1]
                ).astype(jnp.int32)
                waypoint_color = (
                    (map_state["waypoint_enabled"] > 0) * jnp.array([127, 0, 127])
                ).astype(jnp.uint8)
                for ix in range(waypoint_num_pixels_x):
                    for iy in range(waypoint_num_pixels_y):
                        rgb_obs = rgb_obs.at[waypoint_start_x + ix, waypoint_start_y + iy].set(
                            waypoint_color
                        )

            # Health bar is green
            rgb_obs = rgb_obs.at[:, self.resolution[1] - 1, 1].max(255)
            health_cutoff = jnp.int32(
                self.resolution[1]
                * agent_states["health"][agent_id]
                / self._per_agent_max_health[agent_id]
            )
            rb_channel = jnp.where(jnp.arange(self.resolution[1]) < health_cutoff, 0, 255)
            rgb_obs = rgb_obs.at[:, self.resolution[1] - 1, 0].set(rb_channel)
            rgb_obs = rgb_obs.at[:, self.resolution[1] - 1, 2].set(rb_channel)
            # rgb_obs = rgb_obs.at[:, self.resolution[1] - 1, 0].max(255)

            tail_length = 5
            own_team = (teams == teams[agent_id]).astype(jnp.uint8)

            # Draw tails first
            for i in range(1, tail_length):
                intensity = jnp.uint8(255 - 255 * i / tail_length)
                xi = x - i * jnp.cos(heading)
                yi = y - i * jnp.sin(heading)
                xi = jnp.clip(xi, 0, self.resolution[0] - 1).astype(jnp.int32)
                yi = jnp.clip(yi, 0, self.resolution[1] - 1).astype(jnp.int32)
                # Own team tail is blue
                rgb_obs = rgb_obs.at[xi, yi, 2].add(intensity * own_team * seen, mode="drop")
                # Other team tail is red
                rgb_obs = rgb_obs.at[xi, yi, 0].add(intensity * (1 - own_team) * seen, mode="drop")
                # Ego tail is white
                rgb_obs = rgb_obs.at[xi[agent_id], yi[agent_id], :].max(intensity)

            # Draw agents
            rgb_obs = draw_agents_from_ego(
                rgb_obs, x, y, z, teams, seen, agent_id, agent_states["sprite"]
            )
            # rgb_obs = jnp.maximum(
            #     rgb_obs, 255 * (1 - alive[agent_id].astype(jnp.uint8))
            # )

        # --- Vector observations --- #
        if "vector" in self._obs_type:
            # --- Sort indices so ego is first and nearest visible agents follow --- #
            # Get distances from current agent to other agents
            distance = jnp.sqrt(
                jnp.square(x[agent_id] - x)
                + jnp.square(y[agent_id] - y)
                + jnp.square(z[agent_id] - z)
            )
            # Use the "seen" status to set unseen agents' distances as infinite so they get placed last after sorting
            ranking = jnp.where(
                seen, distance, jnp.square(self.limits[0] + self.limits[1] + self.limits[2]) + 1
            )
            # Ensure that the current ego agent gets placed first after sorting
            ranking = jnp.where(jnp.arange(num_agents) == agent_id, -1, ranking)
            # Sort agent rankings; order is ego -> seen agents by order of distance -> unseen agents
            sorted_indices = jnp.argsort(ranking).flatten()

            # --- Build relative features (then overwrite ego row with absolutes) --- #
            # Create same-team flag relative to ego agent
            relative_team = (teams == teams[agent_id]).astype(jnp.float32)
            # Get positions of other agents relative to ego agent
            relative_x = agent_states["x"] - agent_states["x"][agent_id]
            relative_y = agent_states["y"] - agent_states["y"][agent_id]
            relative_z = agent_states["z"] - agent_states["z"][agent_id]
            # Get headings of other agents relative to ego agent, wrapped from (-pi, pi]
            relative_heading = agent_states["heading"] - agent_states["heading"][agent_id]
            relative_heading = jnp.fmod(relative_heading + jnp.pi, 2 * jnp.pi) - jnp.pi
            # Get speeds of other agents relative to ego agent
            relative_v = agent_states["v"] - agent_states["v"][agent_id]

            # Overwrite ego row with absolutes (since its relative values to itself are 0)
            relative_x = relative_x.at[agent_id].set(agent_states["x"][agent_id])
            relative_y = relative_y.at[agent_id].set(agent_states["y"][agent_id])
            relative_z = relative_z.at[agent_id].set(agent_states["z"][agent_id])
            relative_heading = relative_heading.at[agent_id].set(agent_states["heading"][agent_id])
            relative_v = relative_v.at[agent_id].set(agent_states["v"][agent_id])

            # --- Build feature blocks in sorted order --- #
            # Build "common" observations: observations ego agent sees of itself, AND it sees of other agents
            # Order is ego -> seen agents by order of distance -> unseen agents
            vector_obs = jnp.concatenate(
                [
                    # Seen status, [0, 1]
                    seen[sorted_indices][: self.max_agent_in_vec_obs][..., None],
                    # Relative teams, [0, 1]
                    (seen * relative_team)[sorted_indices][: self.max_agent_in_vec_obs][..., None],
                    # Relative x positions, normalized to [0, 1]
                    (seen * relative_x)[sorted_indices][: self.max_agent_in_vec_obs][..., None]
                    / self.limits[0],
                    # Relative y positions, normalized to [0, 1]
                    (seen * relative_y)[sorted_indices][: self.max_agent_in_vec_obs][..., None]
                    / self.limits[1],
                    # Relative z positions, normalized to [0, 1]
                    (seen * relative_z)[sorted_indices][: self.max_agent_in_vec_obs][..., None]
                    / self.limits[2],
                    # Relative headings, (-1, 1]
                    (seen * relative_heading)[sorted_indices][: self.max_agent_in_vec_obs][
                        ..., None
                    ]
                    / jnp.pi,
                    # Relative speeds, normalized to [0, 1]
                    (
                        (seen * relative_v)[sorted_indices][: self.max_agent_in_vec_obs][..., None]
                        - self.v_min
                    )
                    / (self.v_max - self.v_min),
                    # Health levels, normalized to [0, 1]
                    (seen * agent_states["health"])[sorted_indices][: self.max_agent_in_vec_obs][
                        ..., None
                    ]
                    / self._per_agent_max_health[sorted_indices][: self.max_agent_in_vec_obs][
                        ..., None
                    ],
                    # Sprite/agent type, one-hot encoded so [0, 1]
                    (
                        seen[..., None]
                        * jax.nn.one_hot(
                            agent_states["sprite"] - 1, num_classes=self._num_agent_types
                        )
                    )[sorted_indices][: self.max_agent_in_vec_obs],
                ],
                axis=1,  # Stack along the second dimension so we get num_agents x 10 matrix
            )

            # This makes a long vector of [ego absolute obs, what ego sees of nearest agents, unseen agents have zero data at the end]
            vector_obs = vector_obs.flatten()

            # Build "ego-specific" observations that only the ego agent has (i.e. it can't see this data on other agents)
            ego_specific_obs = jnp.array(
                [
                    (agent_states["alpha"][agent_id] - self.alpha_min)
                    / (self.alpha_max - self.alpha_min),  # Angle of attack, normalized to [0, 1]
                    (agent_states["gamma"][agent_id] - self.gamma_min)
                    / (self.gamma_max - self.gamma_min),  # Flight-path angle, normalized to [0, 1]
                    (agent_states["pitch"][agent_id] - self.theta_min)
                    / (self.theta_max - self.theta_min),  # Pitch, normalized to [0, 1]
                    (agent_states["roll"][agent_id] - self.roll_min)
                    / (self.roll_max - self.roll_min),  # Roll, normalized to [0, 1]
                ]
            )
            vector_obs = jnp.concatenate([vector_obs, ego_specific_obs])

            additional_obs = []
            if self.enable_waypoints:
                # normalize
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
                # append obstacles and waypoints to the end of the vector

        if self._obs_type == "rgb":
            return rgb_obs
        elif self._obs_type == "vector":
            return vector_obs
        elif self._obs_type == "rgb_vector":
            return rgb_obs, vector_obs
        else:
            raise ValueError(
                f"Unknown observation type {self._obs_type}! This code should not be reached"
            )

    @partial(jax.jit, static_argnums=(0,))
    @type_enforced.Enforcer
    def get_global_observation(self, states: tuple[dict, dict]):
        """return obs with FOV cones overlaid by team color"""
        agent_states, map_state = states
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        teams = self._per_agent_team
        heading = agent_states["heading"]

        # --- Convert to pixel-space for drawing ---
        x_pix = jnp.round(x * self.resolution[0] / self.limits[0]).astype(jnp.int32)
        y_pix = jnp.round(y * self.resolution[1] / self.limits[1]).astype(jnp.int32)
        z_u8 = jnp.round(z * 255 / self.z_max).astype(jnp.uint8)
        alive_u8 = alive.astype(jnp.uint8)
        teams_u8 = teams.astype(jnp.uint8)
        obs = self._prerendered_maps[map_state["map_idx"]]

        # --- Draw borders --- #
        obs = obs.at[:, 0, :].max(255)
        obs = obs.at[:, self.resolution[1] - 1, :].max(255)
        obs = obs.at[0, :, :].max(255)
        obs = obs.at[self.resolution[0] - 1, :, :].max(255)

        # --- Draw waypoints --- #
        if self.enable_waypoints:
            waypoint_num_pixels_x = max(
                int(self.waypoint_size * self.resolution[0] / self.limits[0]), 1
            )
            waypoint_num_pixels_y = max(
                int(self.waypoint_size * self.resolution[1] / self.limits[1]), 1
            )
            waypoint_start_x = jnp.round(
                map_state["waypoint_location"][0] * self.resolution[0] / self.limits[0]
            ).astype(jnp.int32)
            waypoint_start_y = jnp.round(
                map_state["waypoint_location"][1] * self.resolution[1] / self.limits[1]
            ).astype(jnp.int32)
            waypoint_color = (
                (map_state["waypoint_enabled"] > 0) * jnp.array([127, 0, 127])
            ).astype(jnp.uint8)
            for ix in range(waypoint_num_pixels_x):
                for iy in range(waypoint_num_pixels_y):
                    obs = obs.at[waypoint_start_x + ix, waypoint_start_y + iy].set(waypoint_color)

        # --- Draw tails --- #
        team1 = teams_u8
        team2 = 1 - teams_u8
        tail_length = 5
        for i in range(1, tail_length):
            intensity = jnp.uint8(255 - 255 * i / tail_length)
            xi = x_pix - i * jnp.cos(heading)
            yi = y_pix - i * jnp.sin(heading)
            xi = jnp.clip(xi, 0, self.resolution[0] - 1).astype(jnp.int32)
            yi = jnp.clip(yi, 0, self.resolution[1] - 1).astype(jnp.int32)
            obs = obs.at[xi, yi, 0].add(intensity * team1 * alive_u8, mode="drop")
            obs = obs.at[xi, yi, 2].add(intensity * team2 * alive_u8, mode="drop")

        # --- Draw agents --- #
        obs = draw_all_agents(obs, x_pix, y_pix, z_u8, teams_u8, alive_u8, agent_states["sprite"])

        # --- View cone overlay (not damage cone) --- #
        if self.enable_view_cone_overlay:
            # Pixel grid (X first dimension = height, Y second = width)
            gx = jnp.arange(self.resolution[0], dtype=jnp.float32)[None, :, None]  # [1, H, 1]
            gy = jnp.arange(self.resolution[1], dtype=jnp.float32)[None, None, :]  # [1, 1, W]

            # Agents broadcast
            xi = x_pix.astype(jnp.float32)[:, None, None]  # [N, 1, 1]
            yi = y_pix.astype(jnp.float32)[:, None, None]  # [N, 1, 1]
            hi = heading[:, None, None]  # [N, 1, 1]
            alive_mask = alive[:, None, None] > 0  # [N, 1, 1]
            team1_mask = teams_u8[:, None, None]  # [N, 1, 1]
            team2_mask = (1 - teams_u8)[:, None, None]  # [N, 1, 1]

            # Pixel deltas in PIXELS -> broadcast to [N, H, W]
            dx_pix = jnp.broadcast_to(
                gx - xi, (x_pix.shape[0], self.resolution[0], self.resolution[1])
            )
            dy_pix = jnp.broadcast_to(
                gy - yi, (y_pix.shape[0], self.resolution[0], self.resolution[1])
            )

            # Convert to ENV units before distance/angle checks (preserves cone size)
            sx = self.limits[0] / self.resolution[0]
            sy = self.limits[1] / self.resolution[1]
            dx_env = dx_pix * sx
            dy_env = dy_pix * sy

            dist2 = dx_env * dx_env + dy_env * dy_env
            dirx = jnp.cos(hi)
            diry = jnp.sin(hi)
            dot = dx_env * dirx + dy_env * diry

            # Angle check via cosine threshold (use HALF-FOV)
            half = (
                0.5 * self.cone_horizontal_angle
            )  # radians; if using degrees, do: 0.5 * jnp.deg2rad(self.cone_horizontal_angle)
            cosang = dot / jnp.sqrt(jnp.maximum(dist2, 1e-6))
            cos_thresh = jnp.cos(half)
            ang_ok = cosang >= cos_thresh

            # Front-gate only when FoV <= 180° (half <= 90°)
            # Equivalent to: front_ok = jnp.where(half <= jnp.pi/2, dot > 0, True)
            front_ok = (dot > 0) | (half > (jnp.pi / 2))

            # Per-agent range in ENV units
            # cone_depth is squared; effective range^2 = cone_depth * per_agent_range
            range2_env = (self.cone_depth * self._per_agent_range).astype(jnp.float32)[
                :, None, None
            ]
            in_range = dist2 <= range2_env

            fov_mask = (ang_ok & front_ok & in_range & alive_mask).astype(jnp.uint16)  # [N, H, W]

            # Accumulate by team and overlay with modest opacity
            opacity = jnp.uint16(64)  # tweak 32..96 for lighter/darker cones
            r_overlay = jnp.clip(
                jnp.sum(fov_mask * team1_mask.astype(jnp.uint16), axis=0) * opacity, 0, 255
            ).astype(jnp.uint8)
            b_overlay = jnp.clip(
                jnp.sum(fov_mask * team2_mask.astype(jnp.uint16), axis=0) * opacity, 0, 255
            ).astype(jnp.uint8)

            # Blend by taking the max so cones are visible but don't remove existing features
            obs = obs.at[:, :, 0].max(r_overlay)
            obs = obs.at[:, :, 2].max(b_overlay)

        # Always return the image (even if overlay disabled)
        return obs

    @partial(jax.jit, static_argnums=(0,))
    @type_enforced.Enforcer
    def get_render_data(self, states: tuple[dict, dict]):
        """Lightweight, JIT-safe snapshot of per-agent state for plotting.

        Returns (pytree of arrays):
        {
            'agent_id': (N,) int32
            'team':     (N,) uint8          # 0 = blue, 1 = red
            'alive':    (N,) uint8
            'x':        (N,) float32        # world coords
            'y':        (N,) float32
            'z':        (N,) float32
            'heading':  (N,) float32        # radians
        }
        """
        agent_states, _ = states
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        heading = agent_states["heading"]
        teams = self._per_agent_team  # assumed constant per agent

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
    @type_enforced.Enforcer
    def set_aux_reward_factor(self, state: tuple[dict, dict], aux_rewards_factor):
        agent_states, map_states = state
        map_states["aux_rewards_factor"] = aux_rewards_factor
        return (agent_states, map_states)

    # @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng):
        """return obs, state"""
        rng = jax.random.split(rng, 7)

        map_idx = jax.random.randint(rng[5], shape=(), minval=0, maxval=len(self._maps))

        map_state = {
            "map_idx": map_idx,
            "waypoint_location": jnp.zeros(4),
            "waypoint_enabled": jnp.float32(0),
            "aux_rewards_factor": jnp.float32(1),
            "episode_length": jnp.int32(0),
        }
        x = self._per_agent_team * jax.random.uniform(
            rng[0],
            shape=(self.n_agents,),
            minval=self._maps["start_pos_team_a"][map_idx][0],
            maxval=self._maps["start_pos_team_a"][map_idx][2],
            dtype=jnp.float32,
        ) + (1 - self._per_agent_team) * jax.random.uniform(
            rng[0],
            shape=(self.n_agents,),
            minval=self._maps["start_pos_team_b"][map_idx][0],
            maxval=self._maps["start_pos_team_b"][map_idx][2],
            dtype=jnp.float32,
        )
        y = self._per_agent_team * jax.random.uniform(
            rng[1],
            shape=(self.n_agents,),
            minval=self._maps["start_pos_team_a"][map_idx][1],
            maxval=self._maps["start_pos_team_a"][map_idx][3],
            dtype=jnp.float32,
        ) + (1 - self._per_agent_team) * jax.random.uniform(
            rng[1],
            shape=(self.n_agents,),
            minval=self._maps["start_pos_team_b"][map_idx][1],
            maxval=self._maps["start_pos_team_b"][map_idx][3],
            dtype=jnp.float32,
        )
        z = jax.random.uniform(
            rng[2],
            shape=(self.n_agents,),
            minval=self._maps["start_height"][map_idx][0],
            maxval=self._maps["start_height"][map_idx][1],
            dtype=jnp.float32,
        )
        v = jnp.ones(self.n_agents, dtype=jnp.float32)
        heading = self._per_agent_team * jax.random.uniform(
            rng[4],
            shape=(self.n_agents,),
            minval=self._maps["start_heading_a"][map_idx][0],
            maxval=self._maps["start_heading_a"][map_idx][1],
            dtype=jnp.float32,
        ) + (1 - self._per_agent_team) * jax.random.uniform(
            rng[4],
            shape=(self.n_agents,),
            minval=self._maps["start_heading_b"][map_idx][0],
            maxval=self._maps["start_heading_b"][map_idx][1],
            dtype=jnp.float32,
        )
        roll = jnp.zeros(self.n_agents, dtype=jnp.float32)
        pitch = jnp.zeros(self.n_agents, dtype=jnp.float32)
        gamma = jnp.zeros(self.n_agents, dtype=jnp.float32)
        alpha = jnp.zeros(self.n_agents, dtype=jnp.float32)
        ail_cmd = jnp.zeros(self.n_agents, dtype=jnp.float32)
        ele_cmd = jnp.zeros(self.n_agents, dtype=jnp.float32)
        thr_cmd = 0.5 * jnp.ones(self.n_agents, dtype=jnp.float32)
        n = jnp.ones(self.n_agents, dtype=jnp.float32)

        # To avoid collisions in the reset step, we resample agents that are too close to each other or to boxes
        # up to 3 times
        for i in range(3):
            # slightly enlarge collision radius to avoid collisions in the first steps
            collision_enlarge = 0.1

            # Resample agents if there is a collision (with other agents or boxes)
            rng = jax.random.split(rng[-1], 4)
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
            x_new = self._per_agent_team * jax.random.uniform(
                rng[0],
                shape=(self.n_agents,),
                minval=self._maps["start_pos_team_a"][map_idx][0],
                maxval=self._maps["start_pos_team_a"][map_idx][2],
                dtype=jnp.float32,
            ) + (1 - self._per_agent_team) * jax.random.uniform(
                rng[0],
                shape=(self.n_agents,),
                minval=self._maps["start_pos_team_b"][map_idx][0],
                maxval=self._maps["start_pos_team_b"][map_idx][2],
                dtype=jnp.float32,
            )
            y_new = self._per_agent_team * jax.random.uniform(
                rng[1],
                shape=(self.n_agents,),
                minval=self._maps["start_pos_team_a"][map_idx][1],
                maxval=self._maps["start_pos_team_a"][map_idx][3],
                dtype=jnp.float32,
            ) + (1 - self._per_agent_team) * jax.random.uniform(
                rng[1],
                shape=(self.n_agents,),
                minval=self._maps["start_pos_team_b"][map_idx][1],
                maxval=self._maps["start_pos_team_b"][map_idx][3],
                dtype=jnp.float32,
            )
            z_new = jax.random.uniform(
                rng[2],
                shape=(self.n_agents,),
                minval=self._maps["start_height"][map_idx][0],
                maxval=self._maps["start_height"][map_idx][1],
                dtype=jnp.float32,
            )
            x = jnp.where(need_to_resample, x_new, x)
            y = jnp.where(need_to_resample, y_new, y)
            z = jnp.where(need_to_resample, z_new, z)

        health = jnp.ones((self.n_agents,), dtype=jnp.float32)
        alive = jnp.ones((self.n_agents,), dtype=jnp.float32)
        tracked = jnp.zeros((self.n_agents, self.n_agents), dtype=jnp.float32)
        # TODO: Some values are static, and does not need to be in the state

        agent_state = {
            # Positions
            "x": x,
            "y": y,
            "z": z,
            "v": v,
            # Angles
            "heading": heading,
            "roll": roll,
            "pitch": pitch,
            "gamma": gamma,
            "alpha": alpha,
            # Controls
            "ail_cmd": ail_cmd,
            "ele_cmd": ele_cmd,
            "thr_cmd": thr_cmd,
            "n": n,
            # Game/env
            "health": health,
            "alive": alive,
            "sprite": self._per_agent_sprites,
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

        v_get_observation = jax.vmap(self.get_observation, in_axes=(None, None, None, 0, 0))
        rng = jax.random.split(rng[-1], x.shape[0])
        obs = v_get_observation(
            state,
            jnp.zeros((self.n_agents, self.n_agents), dtype=jnp.float32),
            jnp.zeros(self.n_agents, dtype=jnp.float32),
            rng,
            jnp.arange(x.shape[0]),
        )

        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    @type_enforced.Enforcer
    def reset_done_episodes(self, obs, states: tuple[dict, dict], ep_dones, rng_key):
        """return obs, reset_states"""
        batch_size = ep_dones.shape[0]
        rng_key = jax.random.split(rng_key, batch_size)
        new_obs, new_states = self.v_reset(rng_key)

        reset_states = jax.tree_util.tree_map(
            lambda x, y: jnp.where(
                # Create a tuple of (batch_size, 1, ... 1) to broadcast
                ep_dones.reshape(*([batch_size] + [1] * (x.ndim - 1))),
                x,
                y,
            ),
            new_states,
            states,
        )
        if self._obs_type == "vector":
            obs = jnp.where(ep_dones.reshape(batch_size, 1, 1), new_obs, obs)
        elif self._obs_type == "rgb":
            obs = jnp.where(ep_dones.reshape(batch_size, 1, 1, 1, 1), new_obs, obs)
        else:
            # "vector_rgb" -> obs is a tuple of (obs0, obs1)
            obs0 = jnp.where(ep_dones.reshape(batch_size, 1, 1, 1, 1), new_obs[0], obs[0])
            obs1 = jnp.where(ep_dones.reshape(batch_size, 1, 1), new_obs[1], obs[1])
            obs = (obs0, obs1)
        return obs, reset_states


class EnvFrameStack:
    """
    Stack the observation frames along the height
    Only support RGB observation, since the vector observations have speed information
    """

    def __init__(self, env, nstack):
        self.env = env
        self.nstack = nstack

        obs_space = env.observation_space  # wrapped ob space
        self.shape_dim_last = obs_space.shape[0]
        if len(obs_space.shape) == 3:
            low = jnp.repeat(obs_space.low, self.nstack, axis=0)
            high = jnp.repeat(obs_space.high, self.nstack, axis=0)
        else:
            raise NotImplementedError("Stack env only support RGB observation")

        self.stacked_obs = None

        self.observation_space = Box(low=low, high=high)

    def v_step(self, states, actions, key):
        """return self.stacked_obs, states, r, d, ep_dones"""
        obs, states, r, d, ep_dones = self.env.v_step(states, actions, key)

        if self.stacked_obs is None:
            self.stacked_obs = jnp.zeros(
                (
                    obs.shape[0],
                    obs.shape[1],
                    self.nstack * obs.shape[2],
                    *obs.shape[3:],
                ),
                dtype=obs.dtype,
            )

        self.stacked_obs = self.stacked_obs.at[:, :, : -self.shape_dim_last, :, :].set(
            self.stacked_obs[:, :, self.shape_dim_last :, :, :]
        )

        self.obs = obs

        self.stacked_obs = self.stacked_obs.at[:, :, -self.shape_dim_last :, :, :].set(obs)

        return self.stacked_obs, states, r, d, ep_dones

    @type_enforced.Enforcer
    def reset_done_episodes(self, obs, states: tuple[dict, dict], ep_dones, key):
        """return self.stacked_obs, states"""
        _, states = self.env.reset_done_episodes(self.obs, states, ep_dones, key)
        batch_size = self.stacked_obs.shape[0]
        new_obs = jnp.zeros_like(self.stacked_obs)
        self.stacked_obs = jnp.where(
            ep_dones.reshape(batch_size, 1, 1, 1, 1), new_obs, self.stacked_obs
        )

        return self.stacked_obs, states

    def v_reset(self, key):
        """return obs, states"""
        obs, states = self.env.v_reset(key)
        self.obs = obs

        return obs, states

    def reset(self):
        """return self.stacked_obs"""
        obs = self.env.reset()
        self.stacked_obs[:, -self.shape_dim_last :] = obs
        self.obs = obs
        return self.stacked_obs
