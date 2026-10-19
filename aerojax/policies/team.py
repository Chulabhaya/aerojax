"""Team-policy adapters for AeroJAX's tactical controllers."""

from typing import Any

import jax
import jax.numpy as jnp

from aerojax.aerojax_env import AeroJAX

from .base import AircraftControlMode
from .heuristic import HeuristicPolicy


class HeuristicTeamPolicy:
    """Observation-based pursuit and flanking with setpoint flight controls."""

    control_mode = AircraftControlMode.SETPOINT

    def __init__(self, env: AeroJAX, team_id: int):
        env.team_indices(team_id)
        self.team_id = team_id
        self._controller = HeuristicPolicy(env)

    def initial_state(self, params: Any, observation: jax.Array, key: jax.Array) -> tuple:
        """The tactical controller has no recurrent state."""
        del params, observation, key
        return ()

    def act(
        self,
        params: Any,
        policy_state: Any,
        observation: jax.Array,
        action_mask: jax.Array,
        done: jax.Array,
        step: jax.Array,
        key: jax.Array,
    ) -> tuple[jax.Array, Any]:
        del params, action_mask, done
        action = self._controller.observation_action(
            key, observation, jnp.empty((0, 3)), step, ({}, {}), ({}, {})
        )
        return action, policy_state


class PrivilegedHeuristicTeamPolicy:
    """Full-state pursuit and flanking with setpoint flight controls."""

    control_mode = AircraftControlMode.SETPOINT

    def __init__(self, env: AeroJAX, team_id: int):
        self.team_id = team_id
        self._own_indices = env.team_indices(team_id)
        self._enemy_indices = env.team_indices(1 - team_id)
        self._controller = HeuristicPolicy(env)

    def initial_state(self, params: Any, observation: jax.Array, key: jax.Array) -> tuple:
        """The tactical controller has no recurrent state."""
        del params, observation, key
        return ()

    def act_with_state(
        self,
        params: Any,
        policy_state: Any,
        observation: jax.Array,
        action_mask: jax.Array,
        done: jax.Array,
        step: jax.Array,
        key: jax.Array,
        env_state: tuple[dict, dict],
    ) -> tuple[jax.Array, Any]:
        del params, action_mask, done
        own = jax.tree.map(lambda x: x[self._own_indices], env_state[0])
        enemy = jax.tree.map(lambda x: x[self._enemy_indices], env_state[0])
        action = self._controller.privileged_action(
            key, observation, jnp.empty((0, 3)), step, (own, env_state[1]), (enemy, env_state[1])
        )
        return action, policy_state


def make_heuristic_policy(
    env: AeroJAX, team_id: int, *, privileged: bool = False
) -> HeuristicTeamPolicy | PrivilegedHeuristicTeamPolicy:
    """Construct an observation-based or explicitly privileged team controller."""
    policy_type = PrivilegedHeuristicTeamPolicy if privileged else HeuristicTeamPolicy
    return policy_type(env, team_id)
