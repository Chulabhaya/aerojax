"""Regression checks for finite joint/local observation construction."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import AeroJAXBVR, AeroJAXBVRCaptureFlag, AeroJAXWVR


def _teams(n: int) -> jax.Array:
    half = n // 2
    return jnp.concatenate([jnp.zeros(half, dtype=jnp.int32), jnp.ones(n - half, dtype=jnp.int32)])


def _assert_numerically_equivalent(left: jax.Array, right: jax.Array) -> None:
    np.testing.assert_allclose(np.asarray(left), np.asarray(right), rtol=2e-5, atol=2e-7)


@pytest.mark.parametrize("n", [4, 8, 24])
def test_wvr_scalar_accessor_matches_finite_joint_builder(n: int) -> None:
    env = AeroJAXWVR(
        n_agents=n,
        per_agent_team=_teams(n),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
    )
    _, state = env.reset(jax.random.key(100 + n))
    root_key = jax.random.key(701 + n)
    obs_keys = jax.random.split(root_key, n)
    joint = env._build_local_observations(state, obs_keys)
    scalar = jnp.stack(
        [env.get_observation(state, None, None, root_key, i) for i in range(n)],
        axis=0,
    )
    _assert_numerically_equivalent(joint, scalar)
    assert joint.shape == (n, env.observation_space.shape[0])
    assert env.max_agent_in_vec_obs == min(n, 9)


def test_wvr_stochastic_local_observations_are_key_deterministic() -> None:
    env = AeroJAXWVR(
        n_agents=24,
        per_agent_team=_teams(24),
        maps="empty",
        use_stochastic_obs=True,
        use_stochastic_comm=True,
    )
    _, state = env.reset(jax.random.key(811))
    keys = jax.random.split(jax.random.key(812), env.n_agents)
    first = env._build_local_observations(state, keys)
    second = env._build_local_observations(state, keys)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))


@pytest.mark.parametrize("env_cls", [AeroJAXBVR, AeroJAXBVRCaptureFlag])
@pytest.mark.parametrize("n", [4, 8])
def test_bvr_scalar_accessor_matches_finite_builder_during_rollout(env_cls, n: int) -> None:
    env = env_cls(
        n_agents=n,
        per_agent_team=_teams(n),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        max_episode_length=200,
    )
    obs, state = env.reset(jax.random.key(900 + n))
    assert obs.shape == (n, env.observation_space.shape[0])

    for step_index in range(6):
        key = jax.random.key(1200 + 31 * n + step_index)
        flight = jax.random.uniform(jax.random.fold_in(key, 1), (n, 3), minval=-0.45, maxval=0.45)
        target = jnp.mod(jnp.arange(n) + step_index, 4).astype(jnp.float32)[:, None]
        fire = ((jnp.arange(n) + step_index) % 3 == 0).astype(jnp.float32)[:, None]
        actions = jnp.concatenate([flight, target, fire], axis=1)
        obs, state, _, _, _ = env.step(state, actions, key)
        expected = env._build_observations(state)
        _assert_numerically_equivalent(obs, expected)

        scalar = jnp.stack(
            [env.get_observation(state, None, None, key, i) for i in range(n)],
            axis=0,
        )
        _assert_numerically_equivalent(expected, scalar)


def test_finite_paths_jit_and_outer_vmap() -> None:
    env = AeroJAXBVR(
        n_agents=8,
        per_agent_team=_teams(8),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
    )
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    obs, state = reset(jax.random.key(17))
    actions = jnp.zeros((8, env.action_dim), dtype=jnp.float32)
    obs, state, reward, done, episode_done = step(state, actions, jax.random.key(18))
    assert obs.shape == (8, env.observation_space.shape[0])
    assert reward.shape == (8,)
    assert done.shape == (8,)
    assert episode_done.shape == ()

    keys = jax.random.split(jax.random.key(19), 3)
    batched_obs, _ = jax.vmap(env.reset)(keys)
    assert batched_obs.shape == (3, 8, env.observation_space.shape[0])
