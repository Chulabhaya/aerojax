"""Pytest fixtures for AeroJAX tests."""

from __future__ import annotations

import jax
import pytest


@pytest.fixture
def key() -> jax.Array:
    """Canonical deterministic PRNG key used by tests."""
    return jax.random.PRNGKey(0)
