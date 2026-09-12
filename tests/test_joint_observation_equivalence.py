"""Temporary old-vs-new observation checks for the joint hot-path refactor."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import AeroJAXBVR, AeroJAXBVRCaptureFlag, AeroJAXWVR
from aerojax.base_env import _pairwise_agent_geometry


def _teams(n: int) -> jax.Array:
    half = n // 2
    return jnp.concatenate(
        [jnp.zeros(half, dtype=jnp.int32), jnp.ones(n - half, dtype=jnp.int32)]
    )


def _assert_numerically_equivalent(left: jax.Array, right: jax.Array) -> None:
    np.testing.assert_allclose(np.asarray(left), np.asarray(right), rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("n", [4, 8, 24])
@pytest.mark.parametrize("stochastic_comm", [False, True])
def test_wvr_joint_builder_matches_scalar_vmap(n: int, stochastic_comm: bool) -> None:
    env = AeroJAXWVR(
        n_agents=n,
        per_agent_team=_teams(n),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=stochastic_comm,
        max_agent_in_vec_obs=min(n, 15),
    )
    _, state = env.reset(jax.random.key(100 + n))
    agent_state, _ = state
    geometry = _pairwise_agent_geometry(agent_state)

    idx = jnp.arange(n)
    target = idx[:, None]
    observer = idx[None, :]
    has_detected = (
        (env._per_agent_team[:, None] != env._per_agent_team[None, :])
        & (((target + 2 * observer) % 3) != 0)
    ).astype(jnp.float32)
    keys = jax.random.split(jax.random.key(701 + n), n)
    distance = geometry["distance"].T

    joint_seen = env._get_seen_masks_all(has_detected, agent_state["alive"], distance, keys)
    scalar_seen = jax.vmap(env._get_seen_mask, in_axes=(None, None, 0, 0, 0))(
        has_detected,
        agent_state["alive"],
        distance,
        keys,
        env._agent_indices,
    )
    np.testing.assert_array_equal(np.asarray(joint_seen), np.asarray(scalar_seen))

    joint = env._build_observations(state, has_detected, geometry, keys)
    legacy = env.v_get_observation(
        state,
        has_detected,
        distance,
        keys,
        env._agent_indices,
    )
    _assert_numerically_equivalent(joint, legacy)


@pytest.mark.parametrize("env_cls", [AeroJAXBVR, AeroJAXBVRCaptureFlag])
@pytest.mark.parametrize("n", [4, 8])
def test_bvr_joint_builder_matches_scalar_vmap_during_rollout(env_cls, n: int) -> None:
    env = env_cls(
        n_agents=n,
        per_agent_team=_teams(n),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        max_agent_in_vec_obs=n,
        max_episode_length=200,
    )
    obs, state = env.reset(jax.random.key(900 + n))
    assert obs.shape == (n, env.observation_space.shape[0])

    for step in range(6):
        key = jax.random.key(1200 + 31 * n + step)
        flight = jax.random.uniform(
            jax.random.fold_in(key, 1), (n, 3), minval=-0.45, maxval=0.45
        )
        fire = jnp.where((jnp.arange(n) + step) % 3 == 0, 1.0, -1.0)[:, None]
        actions = jnp.concatenate([flight, fire], axis=1)
        obs, state, _, _, _ = env.step(state, actions, key)

        bvr_state = state[2]
        obs_keys = jax.random.split(key, n)
        legacy = env.v_get_observation(
            state,
            bvr_state["radar_track"],
            jnp.zeros(n, dtype=jnp.float32),
            obs_keys,
            env._agent_indices,
        )
        _assert_numerically_equivalent(obs, legacy)


def test_joint_paths_jit_and_vmap() -> None:
    env = AeroJAXBVR(
        n_agents=8,
        per_agent_team=_teams(8),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        max_agent_in_vec_obs=8,
    )
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    obs, state = reset(jax.random.key(17))
    actions = jnp.zeros((8, 4), dtype=jnp.float32).at[:, 3].set(-1.0)
    obs, state, reward, done, episode_done = step(state, actions, jax.random.key(18))
    assert obs.shape == (8, env.observation_space.shape[0])
    assert reward.shape == (8,)
    assert done.shape == (8,)
    assert episode_done.shape == ()

    keys = jax.random.split(jax.random.key(19), 3)
    batched_obs, _ = jax.vmap(env.reset)(keys)
    assert batched_obs.shape == (3, 8, env.observation_space.shape[0])
