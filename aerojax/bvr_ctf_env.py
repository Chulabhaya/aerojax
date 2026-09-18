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
from aerojax.locality import tiled_collision_mask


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
        flag_zone_half_width: float = 5.0,
        flag_zone_half_height: float = 12.0,
        capture_quorum_fraction: float = 0.5,
        capture_hold_time: float = 1.0,
        capture_quorum_max: int = 8,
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
            capture_quorum_fraction: Fraction of the initial attacker roster that must
                simultaneously occupy the flag zone. Rounded up; multi-aircraft attacker
                teams always require at least two aircraft, while 1v1 requires one. The
                resulting quorum is capped by ``capture_quorum_max``.
            capture_hold_time: Seconds the quorum must continuously hold the flag zone.
            capture_quorum_max: Maximum simultaneous attackers required for capture.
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
        if not (0.0 < capture_quorum_fraction <= 1.0):
            raise ValueError("capture_quorum_fraction must be in (0, 1].")
        if capture_hold_time < 0.0:
            raise ValueError("capture_hold_time must be non-negative.")
        self.capture_quorum_fraction = float(capture_quorum_fraction)
        if capture_quorum_max <= 0:
            raise ValueError("capture_quorum_max must be positive.")
        self.capture_quorum_max = int(capture_quorum_max)
        minimum_quorum = 1 if self.n_agents_team0 <= 1 else 2
        self.capture_quorum = min(
            self.n_agents_team0,
            self.capture_quorum_max,
            max(
                minimum_quorum,
                int(jnp.ceil(self.n_agents_team0 * self.capture_quorum_fraction)),
            ),
        )
        self.capture_hold_time = float(capture_hold_time)
        self.reward_ctf_win = reward_ctf_win
        self.reward_ctf_loss = reward_ctf_loss
        self.obs_var_ctf_ego_count = 10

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
            "capture_progress": jnp.float32(0.0),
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
        """Whether the cooperative attacker capture objective has been completed."""
        return states[3]["capture_occurred"]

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
                jnp.clip(
                    ctf_state["capture_progress"] / jnp.maximum(self.capture_hold_time, 1e-6),
                    0.0,
                    1.0,
                ),
            ],
            dtype=jnp.float32,
        )

    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict, dict, dict]]:
        """Reset aircraft, finite BVR state, and the CTF flag state."""
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        bvr_state = self._empty_bvr_state()
        ctf_state = self._empty_ctf_state(map_state["map_idx"])
        state = (agent_state, map_state, bvr_state, ctf_state)
        obs_key = jax.random.split(key, self.n_agents)
        obs = self._build_observations(state, obs_key)
        return obs, state

    def step(self, states: tuple[dict, dict, dict, dict], actions: jax.Array | int, key: jax.Array):
        """Advance the BVR CTF game by one fixed JAX-friendly timestep."""
        actions = self.action_spec.sanitize(actions)
        flight_actions = actions[:, self.action_spec.slots("flight_controls")]
        agent_states, map_state, bvr_state, ctf_state = states
        alive_pre = agent_states["alive"]

        # Fire requests use pre-movement tracks, matching the observation that produced
        # the action. Capture is checked after aircraft movement but before missile kills.
        target_for_agent, has_target, _ = self._select_auto_targets(agent_states, bvr_state)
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
        alive_team0_pre = jnp.sum(alive_pre * (teams == 0))
        alive_team1_pre = jnp.sum(alive_pre * (teams == 1))

        out_of_bounds = (
            (x < 0)
            | (x > self.limits[0])
            | (y < 0)
            | (y > self.limits[1])
            | (z < 0)
            | (z > self.limits[2])
        )
        alive = alive * (1 - out_of_bounds)
        collided = tiled_collision_mask(
            agent_states,
            alive,
            collision_range_sq=self.collision_range,
            collision_altitude=self.collision_altitude,
            block_size=self.interaction_tile_size,
        )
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

        bvr_state, hit_by_missile, miss_by_owner = self._step_missiles(
            bvr_state, pre_missile_agent_states, agent_states_before_motion
        )
        bvr_state = {
            **bvr_state,
            "missile_launch_cooldown_steps": jnp.maximum(
                bvr_state["missile_launch_cooldown_steps"] - 1, 0
            ),
        }
        alive = alive * (1 - hit_by_missile.astype(jnp.float32))
        health = jnp.where(hit_by_missile, 0.0, agent_states["health"]) * alive
        alive_team0 = jnp.sum(alive * (teams == 0))
        alive_team1 = jnp.sum(alive * (teams == 1))

        # Cooperative capture: a fraction of the initial attacker roster must survive
        # inside the zone continuously for the configured hold time, up to the bounded
        # quorum cap. This prevents a lone sacrificial flag rush without making the
        # simultaneous-occupancy requirement grow without bound at large team sizes.
        post_combat_states = {**agent_states, "alive": alive, "health": health}
        inside_attackers = (
            self._inside_flag_zone(post_combat_states, ctf_state) & (teams == 0) & (alive == 1)
        )
        quorum_held = jnp.sum(inside_attackers.astype(jnp.int32)) >= self.capture_quorum
        capture_progress = jnp.where(
            quorum_held, ctf_state["capture_progress"] + self.time_delta, 0.0
        )
        capture_now = quorum_held & (capture_progress >= self.capture_hold_time)
        flag_captured = ctf_state["capture_occurred"] | capture_now
        ctf_state = {
            **ctf_state,
            "capture_occurred": flag_captured,
            "capture_progress": capture_progress,
        }

        bvr_state = self._update_radar_track_file(
            {**pre_missile_agent_states, "alive": alive}, bvr_state
        )
        map_state = {
            "map_idx": map_state["map_idx"],
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }

        capture_impossible = alive_team0 < self.capture_quorum
        time_limit_reached = map_state["episode_length"] >= self.max_episode_length
        defender_win = (~flag_captured) & (capture_impossible | time_limit_reached)
        episode_done = flag_captured | defender_win

        # Sparse common-payoff CTF reward. Combat attrition is a small team event;
        # objective completion/failure is the dominant terminal signal.
        auxiliary_reward = jnp.zeros(num_agents, dtype=jnp.float32)
        team0_losses = alive_team0_pre - alive_team0
        team1_losses = alive_team1_pre - alive_team1
        if self.reward_defeat_one_opponent > 0:
            team0_attrition, team1_attrition = self._normalized_attrition_values(
                team0_losses, team1_losses
            )
            auxiliary_reward = (
                auxiliary_reward
                + self.reward_defeat_one_opponent
                * self._share_team_scalars(team0_attrition, team1_attrition, alive_pre)
            )
        if self.reward_idle > 0:
            idle_scalar = -self.reward_idle * 0.01 * self.time_delta
            auxiliary_reward = auxiliary_reward + self._share_team_scalars(
                idle_scalar, idle_scalar, alive_pre
            )
        if self.reward_collision_agent > 0:
            team0_collisions = self._team_sum(
                collided.astype(jnp.float32), 0
            ) * self._team_event_scale(0)
            team1_collisions = self._team_sum(
                collided.astype(jnp.float32), 1
            ) * self._team_event_scale(1)
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_collision_agent
                * self._share_team_scalars(team0_collisions, team1_collisions, alive_pre)
            )
        if self.reward_collision_obstacle > 0:
            obstacle_events = (out_of_bounds + hit_box) * alive_pre
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_collision_obstacle
                * self._share_team_scalars(
                    self._team_sum(obstacle_events, 0) * self._team_event_scale(0),
                    self._team_sum(obstacle_events, 1) * self._team_event_scale(1),
                    alive_pre,
                )
            )
        if self.reward_agent_disabled > 0:
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_agent_disabled
                * self._share_team_scalars(
                    team0_losses * self._team_event_scale(0),
                    team1_losses * self._team_event_scale(1),
                    alive_pre,
                )
            )
        if self.reward_missile_fire > 0:
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_missile_fire
                * self._share_team_scalars(
                    self._team_sum(launch_count_by_agent, 0) * self._team_event_scale(0),
                    self._team_sum(launch_count_by_agent, 1) * self._team_event_scale(1),
                    alive_pre,
                )
            )
        if self.reward_missile_miss > 0:
            auxiliary_reward = (
                auxiliary_reward
                - self.reward_missile_miss
                * self._share_team_scalars(
                    self._team_sum(miss_by_owner, 0) * self._team_event_scale(0),
                    self._team_sum(miss_by_owner, 1) * self._team_event_scale(1),
                    alive_pre,
                )
            )

        team0_terminal = self.reward_ctf_win * flag_captured.astype(
            jnp.float32
        ) - self.reward_ctf_loss * defender_win.astype(jnp.float32)
        team1_terminal = self.reward_ctf_win * defender_win.astype(
            jnp.float32
        ) - self.reward_ctf_loss * flag_captured.astype(jnp.float32)
        terminal_reward = self._share_team_scalars(team0_terminal, team1_terminal, alive_pre)
        reward = map_state["aux_rewards_factor"] * auxiliary_reward + terminal_reward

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
            "tracked_ids": bvr_state["radar_track_ids"],
            "tracked": bvr_state["radar_track"],
            "contact_ids": agent_states["contact_ids"],
            "contact_valid": agent_states["contact_valid"],
            "ail_cmd": agent_states["ail_cmd"],
            "ele_cmd": agent_states["ele_cmd"],
            "thr_cmd": agent_states["thr_cmd"],
            "n": agent_states["n"],
        }
        next_states = (agent_states, map_state, bvr_state, ctf_state)
        obs_key = jax.random.split(key, num_agents)
        obs = self._build_observations(next_states, obs_key)
        dones = (1 - alive).astype(jnp.bool_)
        return obs, next_states, reward, dones, episode_done

    def team_won(self, states: tuple[dict, ...], team_id: int) -> jax.Array:
        """Return the asymmetric task outcome for attackers or defenders."""
        if team_id not in (0, 1):
            raise ValueError("team_id must be 0 or 1")
        captured = self.flag_captured(states)
        if team_id == 0:
            return captured
        alive_team0 = jnp.sum(states[0]["alive"] * (self._per_agent_team == 0))
        capture_impossible = alive_team0 < self.capture_quorum
        timed_out = states[1]["episode_length"] >= self.max_episode_length
        return (~captured) & (capture_impossible | timed_out)

    def _build_observations(
        self,
        states: tuple[dict, dict, dict, dict],
        obs_keys: jax.Array,
    ) -> jax.Array:
        """Build finite BVR observations, then append the CTF role/objective tail."""
        agent_states, map_state, bvr_state, ctf_state = states
        bvr_obs = AeroJAXBVR._build_observations(
            self, (agent_states, map_state, bvr_state), obs_keys
        )
        ctf_obs = jax.vmap(
            lambda agent_id: self._build_ctf_observation(
                agent_states, map_state, ctf_state, agent_id
            )
        )(self._agent_indices)
        if self.obs_var_obstacle_count == 0:
            return jnp.concatenate([bvr_obs, ctf_obs], axis=1)
        obstacle_tail = bvr_obs[:, -self.obs_var_obstacle_count :]
        bvr_without_tail = bvr_obs[:, : -self.obs_var_obstacle_count]
        return jnp.concatenate([bvr_without_tail, ctf_obs, obstacle_tail], axis=1)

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
