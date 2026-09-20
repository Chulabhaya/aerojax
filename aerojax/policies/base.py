"""Functional policy interfaces for JAX-native AeroJAX match composition."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Protocol

import jax


class AircraftControlMode(StrEnum):
    """Aircraft-control semantics expected by a team policy."""

    RAW = "raw"
    SETPOINT = "setpoint"


class TeamPolicy(Protocol):
    """Minimal functional policy interface consumed by :mod:`aerojax.match`.

    Policy objects contain static configuration; parameters and episode state are
    explicit JAX PyTrees passed to ``initial_state`` and ``act``.
    """

    team_id: int
    control_mode: AircraftControlMode

    def initial_state(self, params: Any, observation: jax.Array, key: jax.Array) -> Any:
        """Return a JAX PyTree containing the policy's per-episode state."""
        ...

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
