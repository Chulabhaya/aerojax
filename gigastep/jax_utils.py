"""Utility classes for JAX-based action and observation spaces.

This module provides lightweight implementations of Box and Discrete spaces
compatible with JAX's functional programming paradigm.
"""

from typing import Tuple

import jax
import jax.numpy as jnp
from jax import Array
from chex import PRNGKey


# ============================================================================ #
# --- Space Classes --- #
# ============================================================================ #


class Box:
    """Continuous multi-dimensional space bounded by low and high values.

    Represents a space where each dimension is bounded by [low, high] values,
    typically used for continuous control actions or observations.

    Attributes:
        low: Lower bounds for each dimension (jax.Array).
        high: Upper bounds for each dimension (jax.Array).
    """

    def __init__(self, low: Array, high: Array) -> None:
        """Initialize a Box space.

        Args:
            low: Array of lower bounds for each dimension.
            high: Array of upper bounds for each dimension.
        """
        self.low = low
        self.high = high

    @property
    def shape(self) -> Tuple[int, ...]:
        """Get the shape of the space.

        Returns:
            Tuple representing the dimensionality of the space.
        """
        return self.low.shape

    @property
    def dtype(self) -> jnp.dtype:
        """Get the data type of the space.

        Returns:
            The dtype of the low array.
        """
        return self.low.dtype

    def sample(self, rng: PRNGKey) -> Array:
        """Sample uniformly from the box space.

        Args:
            rng: JAX random number generator key.

        Returns:
            Random sample from the space with shape matching self.shape.
        """
        return (
            jax.random.uniform(rng, self.low.shape, self.low.dtype) * (self.high - self.low)
            + self.low
        )


class Discrete:
    """Discrete space with n possible integer values [0, n-1].

    Represents a space with a finite number of discrete choices,
    typically used for discrete actions.

    Attributes:
        n: Number of discrete values (int).
    """

    def __init__(self, n: int) -> None:
        """Initialize a Discrete space.

        Args:
            n: Number of discrete values in the space.
        """
        self.n = n

    @property
    def shape(self) -> Tuple:
        """Get the shape of the space.

        Returns:
            Empty tuple (scalar space).
        """
        return ()

    @property
    def dtype(self) -> jnp.dtype:
        """Get the data type of the space.

        Returns:
            jnp.int32 dtype.
        """
        return jnp.int32

    def sample(self, rng: PRNGKey) -> Array:
        """Sample uniformly from the discrete space.

        Args:
            rng: JAX random number generator key.

        Returns:
            Random integer in range [0, n-1].
        """
        return jax.random.randint(rng, (), 0, self.n)
