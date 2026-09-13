"""Lightweight JAX-compatible continuous space used by AeroJAX APIs."""

import jax
import jax.numpy as jnp
from jax import Array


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
    def shape(self) -> tuple[int, ...]:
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

    def sample(self, rng: jax.Array) -> Array:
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
