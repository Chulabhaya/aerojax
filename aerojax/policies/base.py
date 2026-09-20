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

    Policy objects contain only static Python configuration. Trainable parameters and
    all episode-varying data are explicit JAX PyTrees passed into ``initial_state`` and
    ``act``. That separation keeps the interface natural to ``jax.jit``, ``jax.vmap``
    and ``jax.lax.scan`` and allows a future league manager to swap parameter PyTrees
    without changing AeroJAX itself.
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
