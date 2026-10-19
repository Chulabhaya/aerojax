"""Lightweight JAX action and observation spaces."""

import jax
import jax.numpy as jnp
from jax import Array


class Box:
    """An array-valued space with elementwise lower and upper bounds."""

    def __init__(self, low: Array, high: Array) -> None:
        """Store the space parameters without validation or conversion."""
        self.low = low
        self.high = high

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of a sample, taken from the lower-bound array."""
        return self.low.shape

    @property
    def dtype(self) -> jnp.dtype:
        """Dtype used when sampling."""
        return self.low.dtype

    def sample(self, rng: Array) -> Array:
        """Draw a uniform sample using the supplied random key."""
        return (
            jax.random.uniform(rng, self.low.shape, self.low.dtype) * (self.high - self.low)
            + self.low
        )


class Discrete:
    """Integer choices from zero up to, but excluding, ``n``."""

    def __init__(self, n: int) -> None:
        """Store the space parameters without validation or conversion."""
        self.n = n

    @property
    def shape(self) -> tuple[()]:
        """Empty shape for scalar samples."""
        return ()

    @property
    def dtype(self) -> type[jnp.int32]:
        """Dtype used when sampling."""
        return jnp.int32

    def sample(self, rng: Array) -> Array:
        """Draw a uniform sample using the supplied random key."""
        return jax.random.randint(rng, (), 0, self.n)
