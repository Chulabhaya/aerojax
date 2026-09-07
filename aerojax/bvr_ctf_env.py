"""BVR capture-the-flag AeroJAX environment.

This environment reuses the BVR radar and missile subsystem, then replaces the
standard elimination objective with an asymmetric capture-the-flag objective:
team 0 attacks a fixed flag zone and team 1 defends it until timeout or until all
team-0 aircraft are eliminated.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionBlock, ActionSpec
from aerojax.bvr_env import AeroJAXBVR


class AeroJAXBVRCaptureFlag(AeroJAXBVR):
    """BVR missile-combat environment with a team-0 flag-capture objective.

    The action interface is the same compact BVR interface for every aircraft:
    ``[aileron, elevator, throttle, fire]``. Observations also share one schema for
    attackers and defenders so the same policy architecture can be trained for
    either role and later used in role-swapped self-play.
    """

    def __init__(
        self,
        *args,
        flag_zone_center_x_frac: float = 0.1,
        flag_zone_center_y_frac: float = 0.5,
        flag_zone_half_width: float = 6.0,
        flag_zone_half_height: float = 18.0,
        reward_ctf_win: float = 10.0,
        reward_ctf_loss: float = 10.0,
        **kwargs,
    ):
        """Initialize BVR CTF with fixed flag-zone and BVR missile state schemas.

        Args:
            flag_zone_center_x_frac: Flag-zone x center as a fraction of map width.
            flag_zone_center_y_frac: Flag-zone y center as a fraction of map height.
            flag_zone_half_width: Half-width of the rectangular flag zone in km.
            flag_zone_half_height: Half-height of the rectangular flag zone in km.
            reward_ctf_win: Team-level terminal reward for satisfying a role objective.
            reward_ctf_loss: Team-level terminal penalty for failing a role objective.
            **kwargs: Forwarded to :class:`AeroJAXBVR` and then :class:`AeroJAXBase`.
        """
        # CTF terminal rewards should dominate combat shaping, so keep default kill
        # rewards modest unless a scenario explicitly overrides them.
        kwargs.setdefault("reward_defeat_one_opponent", 1.0)
        kwargs.setdefault("episode_ends_one_team_dead", False)
        super().__init__(*args, **kwargs)

        # CTF is asymmetric: the flag belongs on the defenders' side, but the
        # mirrored spawn variants that WVR/BVR use for data augmentation swap
        # which physical side each team spawns on. Rather than restrict CTF to a
        # single map, anchor the flag to the defenders' spawn box per map variant
        # so both left-spawn and right-spawn maps stay valid CTF layouts (flag
        # always behind the defenders, attackers always crossing to reach it).
        center_y = flag_zone_center_y_frac * self.limits[1]
        # Defenders (team 1) always spawn in the team-A box, so its x-center tells
        # us which side is the defended side for each map variant.
        team_a_box = self._maps["start_pos_team_a"]  # (n_maps, 4) in km
        defender_center_x = 0.5 * (team_a_box[:, 0] + team_a_box[:, 2])
        center_x_low = flag_zone_center_x_frac * self.limits[0]
        center_x_high = (1.0 - flag_zone_center_x_frac) * self.limits[0]
        center_x = jnp.where(
            defender_center_x > 0.5 * self.limits[0], center_x_high, center_x_low
        )  # (n_maps,)
        # Per-map flag zones as [x_min, y_min, x_max, y_max] rows.
        self._flag_zones = jnp.stack(
            [
                jnp.maximum(center_x - flag_zone_half_width, 0.0),
                jnp.full_like(center_x, jnp.maximum(center_y - flag_zone_half_height, 0.0)),
                jnp.minimum(center_x + flag_zone_half_width, self.limits[0]),
                jnp.full_like(
                    center_x, jnp.minimum(center_y + flag_zone_half_height, self.limits[1])
                ),
            ],
            axis=1,
        )
        # Retain scalar attributes for the first map variant so tests and helpers
        # that reference a canonical flag position keep working.
        self.flag_zone = self._flag_zones[0]
        self.flag_zone_center = jnp.array(
            [
                0.5 * (self.flag_zone[0] + self.flag_zone[2]),
                0.5 * (self.flag_zone[1] + self.flag_zone[3]),
                0.5 * self.limits[2],
            ],
            dtype=jnp.float32,
        )
        self.flag_zone_size = jnp.array(
            [
                self.flag_zone[2] - self.flag_zone[0],
                self.flag_zone[3] - self.flag_zone[1],
            ],
            dtype=jnp.float32,
        )
        self.reward_ctf_win = reward_ctf_win
        self.reward_ctf_loss = reward_ctf_loss
        self.obs_var_ctf_ego_count = 9

        observation_dim = (
            self.obs_var_shared_count
            + self.obs_var_ego_count
            + self.obs_var_bvr_ego_count
            + self.obs_var_inbound_missile_count
            + self.obs_var_ctf_ego_count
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

    def _empty_ctf_state(self, map_idx: jax.Array | int = 0) -> dict:
        """Return the flag-zone state for the sampled map variant.

        The flag is anchored to the defenders' side of the selected map, so
        keeping it in state (rather than reading a Python-side attribute) makes
        the observation and terminal logic correct under mirrored spawn maps.
        """
        return {
            "flag_zone": self._flag_zones[map_idx],
            "capture_occurred": jnp.bool_(False),
        }

    def _inside_flag_zone(self, agent_states: dict, ctf_state: dict) -> jax.Array:
        """Return a per-agent mask for aircraft inside the defended flag zone."""
        flag = ctf_state["flag_zone"]
        return (
            (agent_states["x"] >= flag[0])
            & (agent_states["x"] <= flag[2])
            & (agent_states["y"] >= flag[1])
            & (agent_states["y"] <= flag[3])
        )

    def flag_captured(self, states: tuple[dict, ...]) -> jax.Array:
        """Whether a live attacker (team 0) occupies the defended flag zone.

        This is the environment's win condition, so a training harness can read the
        objective from a state instead of inferring a winner from attrition.
        """
        agent_states, _, _, ctf_state = states
        inside = self._inside_flag_zone(agent_states, ctf_state)
        capture_now = jnp.any(inside & (self._per_agent_team == 0) & (agent_states["alive"] == 1))
        return ctf_state["capture_occurred"] | capture_now

    def _build_ctf_observation(
        self, agent_states: dict, map_state: dict, ctf_state: dict, agent_id
    ) -> jax.Array:
        """Build role and flag-zone features shared by attacker and defender policies."""
        ego_xyz = jnp.array(
            [
                agent_states["x"][agent_id],
                agent_states["y"][agent_id],
                agent_states["z"][agent_id],
            ],
            dtype=jnp.float32,
        )
        flag = ctf_state["flag_zone"]
        flag_center = jnp.array(
            [0.5 * (flag[0] + flag[2]), 0.5 * (flag[1] + flag[3]), 0.5 * self.limits[2]],
            dtype=jnp.float32,
        )
        flag_size = jnp.array([flag[2] - flag[0], flag[3] - flag[1]], dtype=jnp.float32)
        rel_world = flag_center - ego_xyz

        # Express flag direction in the aircraft body frame so the feature is useful
        # to both attacking and defending policies regardless of map orientation.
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
        world_up = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
        right_horizontal = jnp.cross(world_up, forward)
        right_horizontal_norm = jnp.linalg.norm(right_horizontal)
        right_horizontal = jnp.where(
            right_horizontal_norm > 1e-6,
            right_horizontal / right_horizontal_norm,
            jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
        )
        up_horizontal = jnp.cross(forward, right_horizontal)
        cos_roll = jnp.cos(roll_ego)
        sin_roll = jnp.sin(roll_ego)
        right = cos_roll * right_horizontal - sin_roll * up_horizontal
        up = sin_roll * right_horizontal + cos_roll * up_horizontal

        rel_x_body = jnp.sum(rel_world * forward) / self.limits[0]
        rel_y_body = jnp.sum(rel_world * right) / self.limits[1]
        rel_z_body = jnp.sum(rel_world * up) / self.limits[2]
        xy_distance = jnp.sqrt(rel_world[0] * rel_world[0] + rel_world[1] * rel_world[1])
        map_diagonal = jnp.sqrt(self.limits[0] * self.limits[0] + self.limits[1] * self.limits[1])
        inside_flag = self._inside_flag_zone(agent_states, ctf_state)[agent_id].astype(jnp.float32)
        attacker_role = (self._per_agent_team[agent_id] == 0).astype(jnp.float32)
        defender_role = 1.0 - attacker_role
        time_remaining = 1.0 - map_state["episode_length"] / jnp.maximum(
            jnp.asarray(self.max_episode_length, dtype=jnp.float32), 1.0
        )

        return jnp.array(
            [
                attacker_role,
                defender_role,
                rel_x_body,
                rel_y_body,
                rel_z_body,
                xy_distance / jnp.maximum(map_diagonal, 1e-6),
                inside_flag,
                flag_size[0] / self.limits[0],
                jnp.clip(time_remaining, 0.0, 1.0),
            ],
            dtype=jnp.float32,
        )

    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict, dict, dict]]:
        """Reset aircraft, BVR missile/radar state, and the CTF flag state."""
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        bvr_state = self._empty_bvr_state()
        ctf_state = self._empty_ctf_state(map_state["map_idx"])
        state = (agent_state, map_state, bvr_state, ctf_state)
        obs_key = jax.random.split(key, self.n_agents)
        obs = self.v_get_observation(
            state,
            bvr_state["radar_track"],
            jnp.zeros(self.n_agents, dtype=jnp.float32),
            obs_key,
            self._agent_indices,
        )
        return obs, state

    def step(self, states: tuple[dict, dict, dict, dict], actions: jax.Array | int, key: jax.Array):
        """Advance the BVR CTF game by one fixed JAX-friendly timestep."""
        actions = self.action_spec.sanitize(actions)
        flight_actions = actions[:, self.action_spec.slots("flight_controls")]
        agent_states, map_state, bvr_state, ctf_state = states

        # Fire requests use pre-movement tracks, matching the observation that produced
        # the action. Capture is checked after aircraft movement but before missile kills.
        radar_track_pre = bvr_state["radar_track"]
        target_for_agent, has_target, _ = self._select_auto_targets(agent_states, radar_track_pre)
        bvr_state, launch_count_by_agent = self._launch_missiles(
            agent_states, bvr_state, actions, target_for_agent, has_target
        )

        agent_states_before_motion = agent_states
        agent_states = self._step_agent_models(agent_states, flight_actions)
        num_agents = agent_states["x"].shape[0]
        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]
        teams = self._per_agent_team
        alive_pre = alive
        alive_team0_pre = jnp.sum(alive * (teams == 0))
        alive_team1_pre = jnp.sum(alive * (teams == 1))

        out_of_bounds = (
            (x < 0)
            | (x > self.limits[0])
            | (y < 0)
            | (y > self.limits[1])
            | (z < 0)
            | (z > self.limits[2])
        )
        alive = alive * (1 - out_of_bounds)
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dz = z[:, None] - z[None, :]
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

        pre_missile_agent_states = {
            **agent_states,
            "alive": alive,
            "health": agent_states["health"] * alive,
        }
        capture_now = jnp.any(
            self._inside_flag_zone(pre_missile_agent_states, ctf_state)
            & (teams == 0)
            & (alive == 1)
        )
        flag_captured = ctf_state["capture_occurred"] | capture_now
        ctf_state = {**ctf_state, "capture_occurred": flag_captured}

        bvr_state, hit_by_missile, miss_by_owner = self._step_missiles(
            bvr_state, pre_missile_agent_states, agent_states_before_motion
        )
        alive = alive * (1 - hit_by_missile.astype(jnp.float32))
        health = jnp.where(hit_by_missile, 0.0, agent_states["health"]) * alive
        alive_team0 = jnp.sum(alive * (teams == 0))
        alive_team1 = jnp.sum(alive * (teams == 1))

        radar_track_next = self._compute_radar_track(
            {**agent_states, "alive": alive}, radar_track_pre
        )
        map_state = {
            "map_idx": map_state["map_idx"],
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }
        bvr_state = {**bvr_state, "radar_track": radar_track_next}

        team0_eliminated = alive_team0 == 0
        time_limit_reached = map_state["episode_length"] >= self.max_episode_length
        defender_win = (~flag_captured) & (team0_eliminated | time_limit_reached)
        episode_done = flag_captured | defender_win

        reward = jnp.zeros(num_agents, dtype=jnp.float32)
        if self.reward_defeat_one_opponent > 0:
            team0_losses = alive_team0_pre - alive_team0
            team1_losses = alive_team1_pre - alive_team1
            team0_scale = (
                1.0 / max(self.n_agents_team0, 1) if self.divide_reward_by_team_size else 1.0
            )
            team1_scale = (
                1.0 / max(self.n_agents_team1, 1) if self.divide_reward_by_team_size else 1.0
            )
            reward_defeat_one_opponent = (team1_losses - team0_losses) * team0_scale * (
                teams == 0
            ) * alive + (team0_losses - team1_losses) * team1_scale * (teams == 1) * alive
            reward = reward + self.reward_defeat_one_opponent * reward_defeat_one_opponent
        if self.reward_idle > 0:
            reward = reward - self.reward_idle * 0.01 * self.time_delta * alive
        if self.reward_collision_agent > 0:
            reward = reward - self.reward_collision_agent * collided
        if self.reward_collision_obstacle > 0:
            reward = reward - self.reward_collision_obstacle * (out_of_bounds + hit_box) * alive_pre
        if self.reward_agent_disabled > 0:
            reward = reward - self.reward_agent_disabled * (1 - alive) * alive_pre
        reward = reward - self.reward_missile_fire * launch_count_by_agent
        reward = reward - self.reward_missile_miss * miss_by_owner

        # Terminal CTF win/loss rewards are the objective signal and stay outside the
        # auxiliary shaping scale, matching how BVR keeps `reward_game_won` unscaled.
        attacker_win_reward = flag_captured * (teams == 0) * alive_pre
        attacker_loss_penalty = defender_win * (teams == 0) * alive_pre
        defender_win_reward = defender_win * (teams == 1) * alive_pre
        defender_loss_penalty = flag_captured * (teams == 1) * alive_pre
        terminal_team_scale = jnp.where(
            teams == 0,
            1.0 / max(self.n_agents_team0, 1),
            1.0 / max(self.n_agents_team1, 1),
        )
        if not self.divide_reward_by_team_size:
            terminal_team_scale = jnp.ones_like(alive)
        terminal_reward = terminal_team_scale * (
            self.reward_ctf_win * (attacker_win_reward + defender_win_reward)
            - self.reward_ctf_loss * (attacker_loss_penalty + defender_loss_penalty)
        )
        reward = map_state["aux_rewards_factor"] * reward + terminal_reward
        reward = reward * alive_pre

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
        next_states = (agent_states, map_state, bvr_state, ctf_state)
        obs_key = jax.random.split(key, num_agents)
        obs = self.v_get_observation(
            next_states,
            radar_track_next,
            hit_by_missile,
            obs_key,
            jnp.arange(num_agents),
        )
        dones = (1 - alive).astype(jnp.bool_)
        return obs, next_states, reward, dones, episode_done

    def get_observation(
        self, states: tuple[dict, dict, dict, dict], has_detected, took_damage, rng, agent_id
    ):
        """Build one shared attacker/defender BVR CTF observation vector."""
        agent_states, map_state, bvr_state, ctf_state = states
        bvr_obs = AeroJAXBVR.get_observation(
            self,
            (agent_states, map_state, bvr_state),
            has_detected,
            took_damage,
            rng,
            agent_id,
        )
        ctf_obs = self._build_ctf_observation(agent_states, map_state, ctf_state, agent_id)
        if self.obs_var_obstacle_count == 0:
            return jnp.concatenate([bvr_obs, ctf_obs])
        obstacle_tail = bvr_obs[-self.obs_var_obstacle_count :]
        bvr_without_tail = bvr_obs[: -self.obs_var_obstacle_count]
        return jnp.concatenate([bvr_without_tail, ctf_obs, obstacle_tail])

    def get_render_data(self, states: tuple[dict, dict, dict, dict]):
        """Return BVR render metadata plus the defended flag-zone rectangle."""
        agent_states, map_state, bvr_state, ctf_state = states
        meta = super().get_render_data((agent_states, map_state, bvr_state))
        meta["flag_zone"] = ctf_state["flag_zone"].astype(jnp.float32)
        return meta
