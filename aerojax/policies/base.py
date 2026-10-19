"""Functional policy interfaces for JAX-native AeroJAX match composition."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Protocol

import jax


class AircraftControlMode(StrEnum):
    """Aircraft-control semantics expected by a team policy."""

    RAW = "raw"
    SETPOINT = "setpoint"


class _Policy(Protocol):
    """Static team configuration with explicit parameters and episode state."""

    team_id: int
    control_mode: AircraftControlMode

    def initial_state(self, params: Any, observation: jax.Array, key: jax.Array) -> Any:
        """Return a JAX PyTree containing the policy's per-episode state."""
        ...


class TeamPolicy(_Policy, Protocol):
    """Observation-based policy with parameters and recurrent state as runtime PyTrees."""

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
        """Return one action per controlled aircraft and the next policy state."""
        ...


class PrivilegedTeamPolicy(_Policy, Protocol):
    """Policy that explicitly requests the full simulator state."""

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
        """Return actions and policy state using an explicit full-state input."""
        ...
