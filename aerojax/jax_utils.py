"""Small JAX-compatible bounded spaces."""

import jax
import jax.numpy as jnp


class Box:
    """Per-slot bounds, optionally marking integer categorical action slots."""

    def __init__(self, low: jax.Array, high: jax.Array, *, is_categorical=None) -> None:
        self.low = low
        self.high = high
        self.is_categorical = is_categorical

    @property
    def shape(self) -> tuple[int, ...]:
        return self.low.shape

    @property
    def dtype(self) -> jnp.dtype:
        return self.low.dtype

    def sample(self, rng: jax.Array) -> jax.Array:
        """Uniform commands and equally likely integer categories, encoded as floats."""
        uniform = jax.random.uniform(rng, self.shape, self.dtype)
        continuous = self.low + uniform * (self.high - self.low)
        if self.is_categorical is None:
            return continuous
        categorical = self.low + jnp.floor(uniform * (self.high - self.low + 1.0))
        return jnp.where(self.is_categorical, categorical, continuous)
