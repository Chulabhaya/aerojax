"""Pytest fixtures for AeroJAX tests."""

from __future__ import annotations

# The real project depends on chex. The execution sandbox used for these tests may
# not have chex installed, and AeroJAX only needs chex for type annotations at
# import time. Install a tiny fallback module so local test validation remains
# possible without weakening normal environments that do have chex.
import sys
import types

if "chex" not in sys.modules:
    try:
        import chex  # noqa: F401
    except ModuleNotFoundError:
        chex_stub = types.ModuleType("chex")
        chex_stub.PRNGKey = object
        chex_stub.Array = object
        sys.modules["chex"] = chex_stub


import jax
import pytest


@pytest.fixture
def key() -> jax.Array:
    """Canonical deterministic PRNG key used by tests."""
    return jax.random.PRNGKey(0)
