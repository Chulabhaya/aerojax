"""Structured description of the flat action vector an environment consumes.

Every AeroJAX environment takes actions as one ``(n_agents, action_dim)`` float array so
the vectorized physics kernels keep a single homogeneous shape. The slots of that array
are not all the same kind of quantity: aileron/elevator/throttle are continuous commands,
while BVR target selection and weapon release are categorical. ``ActionSpec`` records
which slots are which, so

* the environment can bound and interpret each slot correctly, and
* a learner can place an appropriate distribution on each block instead of squashing
  everything through one Gaussian and thresholding.

Blocks are ordered and named, and any mix is expressible, so adding a second weapon, a
discrete sensor mode, or another n-way selector only means declaring another block.
"""

from __future__ import annotations

import dataclasses
from functools import cached_property

import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class ActionBlock:
    """One contiguous, named run of slots in the flat action vector.

    A block is continuous when ``num_categories`` is ``None``: its slots are commands in
    ``[-1, 1]``. Otherwise its slots each carry a category index in
    ``[0, num_categories - 1]``, encoded as a float so the action array stays homogeneous.
    """

    name: str
    size: int = 1
    num_categories: int | None = None

    def __post_init__(self) -> None:
        """Reject block shapes that cannot describe a slot range."""
        if self.size < 1:
            raise ValueError(f"action block {self.name!r} needs size >= 1, got {self.size}")
        if self.num_categories is not None and self.num_categories < 2:
            raise ValueError(
                f"categorical action block {self.name!r} needs num_categories >= 2, "
                f"got {self.num_categories}"
            )

    @classmethod
    def continuous(cls, name: str, size: int = 1) -> ActionBlock:
        """Declare ``size`` continuous command slots bounded to ``[-1, 1]``."""
        return cls(name=name, size=size)

    @classmethod
    def categorical(cls, name: str, num_categories: int, size: int = 1) -> ActionBlock:
        """Declare ``size`` categorical slots, each an index in ``[0, num_categories - 1]``."""
        return cls(name=name, size=size, num_categories=num_categories)

    @property
    def is_categorical(self) -> bool:
        """Whether this block's slots hold category indices rather than commands."""
        return self.num_categories is not None


@dataclasses.dataclass(frozen=True)
class ActionSpec:
    """Ordered blocks describing one environment's flat action vector."""

    blocks: tuple[ActionBlock, ...]

    def __post_init__(self) -> None:
        """Reject empty specs and duplicate block names."""
        if not self.blocks:
            raise ValueError("an action spec needs at least one block")
        names = [block.name for block in self.blocks]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate action block names: {duplicates}")

    @classmethod
    def of(cls, *blocks: ActionBlock) -> ActionSpec:
        """Build a spec from blocks given in slot order."""
        return cls(tuple(blocks))

    @cached_property
    def size(self) -> int:
        """Total number of slots in the flat action vector."""
        return sum(block.size for block in self.blocks)

    @cached_property
    def _slices(self) -> dict[str, slice]:
        """Slot slice of every block, keyed by name."""
        slices: dict[str, slice] = {}
        start = 0
        for block in self.blocks:
            slices[block.name] = slice(start, start + block.size)
            start += block.size
        return slices

    @cached_property
    def is_categorical_slot(self) -> jax.Array:
        """Boolean mask over slots marking categorical entries."""
        flags: list[bool] = []
        for block in self.blocks:
            flags.extend([block.is_categorical] * block.size)
        return jnp.asarray(flags, dtype=jnp.bool_)

    @cached_property
    def low(self) -> jax.Array:
        """Per-slot lower bound: ``-1`` for commands, ``0`` for category indices."""
        bounds = []
        for block in self.blocks:
            bounds.extend([0.0 if block.is_categorical else -1.0] * block.size)
        return jnp.asarray(bounds, dtype=jnp.float32)

    @cached_property
    def high(self) -> jax.Array:
        """Per-slot upper bound: ``1`` for commands, ``num_categories - 1`` otherwise."""
        bounds = []
        for block in self.blocks:
            limit = 1.0 if not block.is_categorical else float(block.num_categories - 1)
            bounds.extend([limit] * block.size)
        return jnp.asarray(bounds, dtype=jnp.float32)

    def slots(self, name: str) -> slice:
        """Return the slot slice of a named block."""
        try:
            return self._slices[name]
        except KeyError:
            raise KeyError(f"unknown action block {name!r}; have {list(self._slices)}") from None

    def slot(self, name: str) -> int:
        """Return the single slot index of a size-one block."""
        block_slice = self.slots(name)
        if block_slice.stop - block_slice.start != 1:
            raise ValueError(f"action block {name!r} spans more than one slot")
        return block_slice.start

    def sanitize(self, actions: jax.Array) -> jax.Array:
        """Clip a batch of action vectors into each slot's own valid range."""
        return jnp.clip(actions, self.low, self.high)

    def categories(self, actions: jax.Array, name: str) -> jax.Array:
        """Read a categorical block as integer indices."""
        block = next(block for block in self.blocks if block.name == name)
        if not block.is_categorical:
            raise ValueError(f"action block {name!r} is continuous, not categorical")
        indices = jnp.round(actions[..., self.slots(name)])
        return jnp.clip(indices, 0, block.num_categories - 1).astype(jnp.int32)
