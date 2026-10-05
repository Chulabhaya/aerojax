"""Waypoint-navigation AeroJAX environment.

Waypoint training is a navigation/control task rather than a combat task. This
module keeps waypoint state, waypoint rewards, and waypoint observations separate
from WVR and BVR so those combat environments do not carry unrelated branches in
their hot paths.
"""

import jax
import jax.numpy as jnp

from aerojax.action_spec import ActionBlock, ActionSpec
from aerojax.base_env import AeroJAXBase
from aerojax.locality import compose_local_slots, tiled_collision_mask, tiled_nearest_agents


class AeroJAXWaypoint(AeroJAXBase):
    """Navigation environment where aircraft fly through randomly sampled waypoints."""

    def __init__(
        self,
        *args,
        waypoint_size: float = 1.2,
        reward_hit_waypoint: float = 10.0,
        reward_step: float = 0.0,
        reward_team_failure: float = 5.0,
        **kwargs,
    ):
        """Initialize the 3D aircraft-control waypoint environment.

        Args:
            *args: Positional arguments forwarded to :class:`AeroJAXBase`.
            waypoint_size: Width/height of each square waypoint in km.
            reward_hit_waypoint: Shared sparse reward when the team completes a checkpoint.
            reward_step: Optional shared per-step shaping reward. Defaults to zero.
            reward_team_failure: Sparse team penalty when any aircraft is lost.
            **kwargs: Shared aircraft/map/reward arguments forwarded to the base class.
        """
        kwargs.setdefault("episode_ends_one_team_dead", False)
        super().__init__(*args, **kwargs)
        self.waypoint_size = waypoint_size
        if not 0.0 < waypoint_size < min(self.limits[:2]):
            raise ValueError("waypoint_size must be positive and smaller than the XY map limits")
        self._prepare_waypoint_regions()
        self.reward_hit_waypoint = reward_hit_waypoint
        self.reward_step = reward_step
        self.reward_team_failure = reward_team_failure
        if self.n_agents_team1 != 0:
            raise ValueError(
                "AeroJAXWaypoint is a single-team cooperative task; all aircraft must be team 0."
            )
        self.obs_var_waypoint_count = 6
        self._waypoint_normalizer = jnp.array(
            [self.limits[0], self.limits[1], self.limits[0], self.limits[1]],
            dtype=jnp.float32,
        )
        observation_dim = (
            self.obs_var_shared_count
            + self.obs_var_ego_count
            + self.obs_var_waypoint_count
            + self.obs_var_obstacle_count
        )
        self._configure_environment_api(
            action_spec=ActionSpec.of(ActionBlock.continuous("flight_controls", 3)),
            observation_dim=observation_dim,
            observation_vmap_in_axes=(None, None, None, 0, 0),
        )

    def _prepare_waypoint_regions(self) -> None:
        """Partition legal lower-left positions once, outside the JAX step kernel.

        Obstacle columns exclude rectangles in waypoint-placement space. Splitting
        at their boundaries gives disjoint cells that are either wholly legal or
        wholly excluded. Area-weighted sampling is uniform over legal placements,
        requires no rejection loop, and fails at construction if a map cannot fit
        a checkpoint. Padded tensors keep the runtime shape fixed across maps.
        """
        if self._maps["boxes"].shape[1] == 0:
            return
        size = self.waypoint_size
        max_x, max_y = (float(limit) - size for limit in self.limits[:2])
        regions = []
        for map_boxes in jax.device_get(self._maps["boxes"]).tolist():
            boxes = [box for box in map_boxes if box[2] > box[0] and box[3] > box[1]]
            xs = sorted(
                {0.0, max_x}
                | {min(max(edge, 0.0), max_x) for box in boxes for edge in (box[0] - size, box[2])}
            )
            ys = sorted(
                {0.0, max_y}
                | {min(max(edge, 0.0), max_y) for box in boxes for edge in (box[1] - size, box[3])}
            )
            cells = []
            for x0, x1 in zip(xs[:-1], xs[1:], strict=True):
                for y0, y1 in zip(ys[:-1], ys[1:], strict=True):
                    x, y = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    overlaps = any(
                        x < box[2] and x + size > box[0] and y < box[3] and y + size > box[1]
                        for box in boxes
                    )
                    if not overlaps:
                        cells.append([x0, y0, x1, y1])
            if not cells:
                raise ValueError("waypoint_size leaves no obstacle-free placement on a map")
            regions.append(cells)
        capacity = max(len(cells) for cells in regions)
        self._waypoint_regions = jnp.asarray(
            [cells + [[0.0] * 4] * (capacity - len(cells)) for cells in regions],
            dtype=jnp.float32,
        )
        extents = self._waypoint_regions[:, :, 2:] - self._waypoint_regions[:, :, :2]
        areas = jnp.prod(extents, axis=-1)
        cumulative = jnp.cumsum(areas, axis=-1)
        self._waypoint_region_cdf = cumulative / cumulative[:, -1:]

    def _sample_waypoint_state(self, key: jax.Array, map_idx: jax.Array) -> dict:
        """Sample an active square wholly outside the selected map's obstacle columns."""
        if self._maps["boxes"].shape[1] == 0:
            lower_left = jax.random.uniform(
                key,
                shape=(2,),
                minval=jnp.zeros(2, dtype=jnp.float32),
                maxval=self._limits_xy - self.waypoint_size,
                dtype=jnp.float32,
            )
        else:
            uniform = jax.random.uniform(key, shape=(3,), dtype=jnp.float32)
            index = jnp.sum(uniform[0] >= self._waypoint_region_cdf[map_idx])
            region = self._waypoint_regions[map_idx, index]
            lower_left = region[:2] + uniform[1:] * (region[2:] - region[:2])
        return {
            "location": jnp.array(
                [
                    lower_left[0],
                    lower_left[1],
                    lower_left[0] + self.waypoint_size,
                    lower_left[1] + self.waypoint_size,
                ],
                dtype=jnp.float32,
            ),
            "enabled": jnp.float32(1.0),
            "reached": jnp.zeros((self.n_agents,), dtype=jnp.bool_),
        }

    def reset(self, key: jax.Array) -> tuple[jax.Array, tuple[dict, dict, dict]]:
        """Reset aircraft, map and waypoint state, then build bounded local observations."""
        key, waypoint_key = jax.random.split(key)
        key, agent_state, map_state = self._sample_initial_agent_and_map_state(key)
        waypoint_state = self._sample_waypoint_state(waypoint_key, map_state["map_idx"])
        state = (agent_state, map_state, waypoint_state)
        obs_keys = jax.random.split(key, self.n_agents)
        obs = self._build_observations(state, obs_keys)
        return obs, state

    def step(self, states: tuple[dict, dict, dict], actions: jax.Array, key: jax.Array):
        """Advance one cooperative checkpoint-navigation transition.

        By default a waypoint is a *team checkpoint*: every initial aircraft must
        safely enter it once before the team receives reward and a new waypoint is
        sampled. Check-ins may occur at different times, so the task scales to large
        teams without requiring an unsafe simultaneous pile-up. Any aircraft loss
        terminates the default cooperative benchmark.
        """
        actions = self.action_spec.sanitize(actions)
        agent_states, map_state, waypoint_state = states
        alive_pre = agent_states["alive"]
        agent_states = self._step_agent_models(agent_states, actions)

        x = agent_states["x"]
        y = agent_states["y"]
        z = agent_states["z"]
        alive = agent_states["alive"]

        out_of_bounds = (
            (x < 0)
            | (x > self.limits[0])
            | (y < 0)
            | (y > self.limits[1])
            | (z < 0)
            | (z > self.limits[2])
        )
        alive = alive * (1.0 - out_of_bounds.astype(jnp.float32))

        collided = tiled_collision_mask(
            agent_states,
            alive,
            collision_range_sq=self.collision_range,
            collision_altitude=self.collision_altitude,
            block_size=self.interaction_tile_size,
        )
        alive = alive * (1.0 - collided.astype(jnp.float32))

        if self._maps_names != "empty":
            boxes = self._maps["boxes"][map_state["map_idx"]]
            hit_box = (
                (x[:, None] > boxes[None, :, 0])
                & (x[:, None] < boxes[None, :, 2])
                & (y[:, None] > boxes[None, :, 1])
                & (y[:, None] < boxes[None, :, 3])
            )
            hit_box = jnp.any(hit_box, axis=1).astype(jnp.float32)
        else:
            hit_box = jnp.zeros_like(alive)
        alive = alive * (1.0 - hit_box)

        wp = waypoint_state["location"]
        reached_pre = waypoint_state["reached"]
        entered_waypoint = (
            (waypoint_state["enabled"] > 0)
            & (alive_pre == 1)
            & (alive == 1)
            & (~reached_pre)
            & (x >= wp[0])
            & (x <= wp[2])
            & (y >= wp[1])
            & (y <= wp[3])
        )
        reached_next = reached_pre | entered_waypoint
        newly_dead = jnp.maximum(alive_pre - alive, 0.0)
        any_new_death = jnp.any(newly_dead > 0)

        checkpoint_complete = jnp.all(reached_next) & (~any_new_death)

        key, waypoint_key = jax.random.split(key)
        sampled_waypoint = self._sample_waypoint_state(waypoint_key, map_state["map_idx"])
        waypoint_state = {
            "location": jnp.where(checkpoint_complete, sampled_waypoint["location"], wp),
            "enabled": jnp.float32(1.0),
            "reached": jnp.where(
                checkpoint_complete,
                jnp.zeros_like(reached_next),
                reached_next,
            ),
        }

        # Sparse common reward for the cooperative benchmark. A checkpoint only
        # pays after every initial team member has safely checked in. Real safety
        # failures are shared discrete events; already-dead agents remain inert.
        team_scalar = self.reward_hit_waypoint * checkpoint_complete.astype(jnp.float32)
        if self.reward_step != 0.0:
            team_scalar = team_scalar + self.reward_step
        team_scalar = team_scalar - self.reward_team_failure * any_new_death.astype(jnp.float32)
        reward = self._share_team_scalars(team_scalar, 0.0, alive_pre)

        if self.reward_collision_agent > 0:
            collision_count = self._team_sum(
                collided.astype(jnp.float32), 0
            ) * self._team_event_scale(0)
            reward = reward - self.reward_collision_agent * self._share_team_scalars(
                collision_count, 0.0, alive_pre
            )
        if self.reward_collision_obstacle > 0:
            obstacle_events = (out_of_bounds + hit_box) * alive_pre
            obstacle_count = self._team_sum(obstacle_events, 0) * self._team_event_scale(0)
            reward = reward - self.reward_collision_obstacle * self._share_team_scalars(
                obstacle_count, 0.0, alive_pre
            )

        map_state = {
            "map_idx": map_state["map_idx"],
            "aux_rewards_factor": map_state["aux_rewards_factor"],
            "episode_length": map_state["episode_length"] + 1,
        }
        health = agent_states["health"] * alive
        agent_states = {**agent_states, "alive": alive, "health": health}
        next_states = (agent_states, map_state, waypoint_state)

        obs_keys = jax.random.split(key, self.n_agents)
        obs = self._build_observations(next_states, obs_keys)
        dones = (1.0 - alive).astype(jnp.bool_)
        episode_done = any_new_death | (map_state["episode_length"] >= self.max_episode_length)
        return obs, next_states, reward, dones, episode_done

    def _build_observations(
        self,
        states: tuple[dict, dict, dict],
        obs_keys: jax.Array,
    ) -> jax.Array:
        """Build ego + nearest communicating teammates for every aircraft jointly."""
        agent_states, map_state, waypoint_state = states
        k = max(self.local_aircraft_capacity, 1)
        friend_ids, _, friend_valid = tiled_nearest_agents(
            agent_states,
            self._per_agent_team,
            capacity=k,
            block_size=self.interaction_tile_size,
            relation="friendly",
            max_range=self.max_communication_range,
            rng_keys=obs_keys,
            stochastic_range=self.use_stochastic_comm,
        )
        empty_ids = jnp.full_like(friend_ids, -1)
        empty_valid = jnp.zeros_like(friend_valid)
        selected_ids, selected_valid = compose_local_slots(
            self._agent_indices,
            empty_ids,
            empty_valid,
            friend_ids,
            friend_valid,
            other_capacity=self.local_aircraft_capacity,
            total_slots=self.max_agent_in_vec_obs,
        )
        rows, attitude = self._build_selected_aircraft_observation_rows(
            agent_states, selected_ids, selected_valid
        )
        vector = jnp.concatenate([rows, attitude], axis=1)
        tail = jax.vmap(
            lambda agent_id: jnp.concatenate(
                self._observation_tail(agent_states, map_state, waypoint_state, agent_id)
            )
        )(self._agent_indices)
        return jnp.concatenate([vector, tail], axis=1)

    def _observation_tail(
        self,
        agent_states: dict,
        map_state: dict,
        waypoint_state: dict,
        agent_id: int | jax.Array,
    ) -> list[jax.Array]:
        """Return waypoint and optional obstacle features for one agent."""
        waypoint_origin = jnp.array(
            [
                agent_states["x"][agent_id],
                agent_states["y"][agent_id],
                agent_states["x"][agent_id],
                agent_states["y"][agent_id],
            ],
            dtype=jnp.float32,
        )
        waypoint_obs = (waypoint_state["location"] - waypoint_origin) / self._waypoint_normalizer
        reached = waypoint_state["reached"]
        own_reached = reached[agent_id].astype(jnp.float32)
        additional_obs = [
            waypoint_obs,
            jnp.array([waypoint_state["enabled"], own_reached], dtype=jnp.float32),
        ]
        if self._maps_names != "empty":
            boxes = self._maps["boxes"][map_state["map_idx"]]
            additional_obs.append((boxes / self._box_normalizer).flatten())
        return additional_obs

    def get_observation(
        self, states: tuple[dict, dict, dict], sensor_state, auxiliary_state, rng, agent_id
    ):
        """Return one agent observation from the finite joint waypoint builder."""
        del sensor_state, auxiliary_state
        keys = jax.random.split(rng, self.n_agents)
        return self._build_observations(states, keys)[agent_id]

    def get_render_data(self, states: tuple[dict, dict, dict]):
        """Return aircraft render metadata plus the active waypoint box."""
        agent_states, map_state, waypoint_state = states
        meta = super().get_render_data((agent_states, map_state))
        meta["waypoint_location"] = waypoint_state["location"].astype(jnp.float32)
        meta["waypoint_enabled"] = waypoint_state["enabled"].astype(jnp.float32)
        meta["waypoint_reached"] = waypoint_state["reached"].astype(jnp.uint8)
        return meta
