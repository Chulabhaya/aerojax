"""BVR capture-the-flag: team 0 attacks; team 1 defends until capture is impossible or time
expires.
"""

from __future__ import annotations

import math
from numbers import Integral

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionBlock, ActionSpec
from aerojax.bvr_env import AeroJAXBVR
from aerojax.locality import aircraft_body_basis


class AeroJAXBVRCaptureFlag(AeroJAXBVR):
    """BVR combat with cooperative attacker capture and defender prevention objectives."""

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
        """Set the rectangular flag zone and capture quorum. Half-widths are km; hold time is
        seconds.
        """
        # CTF terminal rewards should dominate combat shaping, so keep default kill
        # rewards modest unless a scenario explicitly overrides them.
        kwargs.setdefault("reward_defeat_one_opponent", 1.0)
        kwargs.setdefault("episode_ends_one_team_dead", False)
        super().__init__(*args, **kwargs)

        if self.n_agents_team0 == 0 or self.n_agents_team1 == 0:
            raise ValueError("BVR CTF requires non-empty attacker and defender teams")
        if not all(
            0.0 <= value <= 1.0 for value in (flag_zone_center_x_frac, flag_zone_center_y_frac)
        ):
            raise ValueError("flag center fractions must be in [0, 1]")
        if not all(
            math.isfinite(value) and value > 0
            for value in (flag_zone_half_width, flag_zone_half_height)
        ):
            raise ValueError("flag half-width and half-height must be finite and positive")

        # Map A hosts team 1. Mirror flag x with its spawn x; y stays configured.
        center_y = flag_zone_center_y_frac * self.limits[1]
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
        # Canonical geometry for the first spawn orientation.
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
        if not math.isfinite(capture_hold_time) or capture_hold_time < 0.0:
            raise ValueError("capture_hold_time must be finite and non-negative.")
        self.capture_quorum_fraction = float(capture_quorum_fraction)
        if not isinstance(capture_quorum_max, Integral) or capture_quorum_max <= 0:
            raise ValueError("capture_quorum_max must be a positive integer.")
        self.capture_quorum_max = int(capture_quorum_max)
        minimum_quorum = 1 if self.n_agents_team0 <= 1 else 2
        self.capture_quorum = min(
            self.n_agents_team0,
            self.capture_quorum_max,
            max(
                minimum_quorum,
                math.ceil(self.n_agents_team0 * self.capture_quorum_fraction),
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
                ActionBlock.categorical("target", num_categories=self.target_choice_count),
                ActionBlock.categorical("fire", num_categories=2),
            ),
            observation_dim=observation_dim,
            observation_vmap_in_axes=(None, None, None, 0, 0),
        )

    def _empty_ctf_state(self, map_idx: jax.Array | int = 0) -> dict:
        """Store the flag zone for the sampled spawn orientation and zero capture progress."""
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
        forward, left, up = aircraft_body_basis(heading_ego, pitch_ego, roll_ego)

        rel_x_body = jnp.sum(rel_world * forward) / self.limits[0]
        rel_y_body = jnp.sum(rel_world * left) / self.limits[1]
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
        obs = self._build_observations(state)
        return obs, state

    def step(self, states: tuple[dict, dict, dict, dict], actions: jax.Array | int, key: jax.Array):
        """Advance the BVR CTF game by one fixed JAX-friendly timestep."""
        actions = self.action_spec.sanitize(actions)
        agent_states, map_state, bvr_state, ctf_state = states
        alive_pre = agent_states["alive"]
        teams = self._per_agent_team
        agent_states, bvr_state, events = self._advance_combat(
            agent_states, map_state, bvr_state, actions
        )
        alive = agent_states["alive"]
        alive_team0 = jnp.sum(alive * (teams == 0))

        # Capture needs a continuous surviving quorum; falling below it resets progress.
        inside_attackers = (
            self._inside_flag_zone(agent_states, ctf_state) & (teams == 0) & (alive == 1)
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

        map_state = {
            "map_idx": map_state["map_idx"],
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }

        capture_impossible = alive_team0 < self.capture_quorum
        time_limit_reached = map_state["episode_length"] >= self.max_episode_length
        defender_win = (~flag_captured) & (capture_impossible | time_limit_reached)
        episode_done = flag_captured | defender_win

        terms = self._combat_reward_terms(alive_pre, alive, events)

        team0_terminal = self.reward_ctf_win * flag_captured.astype(
            jnp.float32
        ) - self.reward_ctf_loss * defender_win.astype(jnp.float32)
        team1_terminal = self.reward_ctf_win * defender_win.astype(
            jnp.float32
        ) - self.reward_ctf_loss * flag_captured.astype(jnp.float32)
        terminal_reward = self._share_team_scalars(team0_terminal, team1_terminal, alive_pre)
        terms = {name: map_state["aux_rewards_factor"] * value for name, value in terms.items()}
        terms["reward_game_won"] = terminal_reward
        reward, agent_states = self._finish_rewards(agent_states, terms)

        next_states = (agent_states, map_state, bvr_state, ctf_state)
        obs = self._build_observations(next_states)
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
    ) -> jax.Array:
        """Build finite BVR observations, then append the CTF role/objective tail."""
        agent_states, map_state, bvr_state, ctf_state = states
        bvr_obs = AeroJAXBVR._build_observations(self, (agent_states, map_state, bvr_state))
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
