"""Action metadata, named slots, and static specification validation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import ActionBlock, ActionSpec, make_dogfight


def test_flight_metadata_preserves_space_shape_bounds_and_sampling():
    env = make_dogfight(2)
    assert env.action_dim == env.action_spec.size == 3
    assert env.action_spec.slots("flight") == slice(0, 3)
    np.testing.assert_array_equal(env.action_spec.low, env.action_space.low)
    np.testing.assert_array_equal(env.action_spec.high, env.action_space.high)
    assert not bool(jnp.any(env.action_spec.is_categorical_slot))
    sample = env.action_space.sample(jax.random.PRNGKey(0))
    assert sample.shape == (3,)
    assert sample.dtype == jnp.float32


def test_named_blocks_expose_bounds_and_category_decoding_under_jit():
    spec = ActionSpec.of(ActionBlock.continuous("flight", 3), ActionBlock.categorical("choice", 4))
    assert spec.size == 4
    assert spec.slot("choice") == 3
    np.testing.assert_array_equal(spec.low, [-1, -1, -1, 0])
    np.testing.assert_array_equal(spec.high, [1, 1, 1, 3])
    np.testing.assert_array_equal(spec.is_categorical_slot, [False, False, False, True])
    actions = jnp.array([[2.0, -2.0, 0.0, 2.2], [0.0, 0.0, 0.0, 8.0]])
    np.testing.assert_array_equal(
        jax.jit(spec.sanitize)(actions), jnp.array([[1, -1, 0, 2.2], [0, 0, 0, 3]])
    )
    np.testing.assert_array_equal(
        jax.jit(lambda x: spec.categories(x, "choice"))(actions), [[2], [3]]
    )
    with pytest.raises(ValueError, match="continuous"):
        spec.categories(actions, "flight")
    with pytest.raises(ValueError, match="more than one"):
        spec.slot("flight")
    with pytest.raises(KeyError, match="unknown"):
        spec.slots("missing")


@pytest.mark.parametrize("size,categories", [(0, None), (1.5, None), (1, 1), (1, 2.5)])
def test_invalid_action_blocks_are_rejected(size, categories):
    with pytest.raises(ValueError):
        ActionBlock("invalid", size, categories)


def test_empty_specs_and_duplicate_names_are_rejected():
    with pytest.raises(ValueError, match="at least one"):
        ActionSpec.of()
    with pytest.raises(ValueError, match="duplicate"):
        ActionSpec.of(ActionBlock.continuous("flight"), ActionBlock.continuous("flight"))


def test_first_metadata_access_inside_jit_does_not_retain_tracers():
    spec = ActionSpec.of(ActionBlock.continuous("flight", 3))
    action = jnp.array([2.0, -2.0, 0.5])
    with jax.checking_leaks():
        result = jax.jit(spec.sanitize)(action)
    np.testing.assert_array_equal(result, [1, -1, 0.5])
    np.testing.assert_array_equal(spec.low, [-1, -1, -1])
    np.testing.assert_array_equal(jax.jit(jax.vmap(spec.sanitize))(action[None]), result[None])
