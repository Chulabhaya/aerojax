"""JAX-native reference-policy and match-composition tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import AeroJAXBVR, AeroJAXBVRCaptureFlag, AeroJAXWVR
from aerojax.match import PolicyMatch, make_heuristic_match, with_heuristic_opponent
from aerojax.policies import AircraftControlMode


def _teams() -> jax.Array:
    return jnp.array([0, 0, 1, 1], dtype=jnp.int32)


def _wvr(**kwargs) -> AeroJAXWVR:
    defaults = dict(
        n_agents=4,
        per_agent_team=_teams(),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        max_episode_length=4,
    )
    defaults.update(kwargs)
    return AeroJAXWVR(**defaults)


def _bvr(**kwargs) -> AeroJAXBVR:
    defaults = dict(
        n_agents=4,
        per_agent_team=_teams(),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        max_episode_length=4,
        end_on_missiles_exhausted=False,
    )
    defaults.update(kwargs)
    return AeroJAXBVR(**defaults)


def test_heuristic_match_reset_step_and_rollout_are_jittable():
    env = _wvr()
    match = make_heuristic_match(env)

    state = jax.jit(match.reset)(jax.random.PRNGKey(0))
    state, transition = jax.jit(match.step)(state, jax.random.PRNGKey(1))
    assert transition.action.shape == (4, 3)
    assert transition.reward.shape == (4,)
    assert np.isfinite(np.asarray(transition.action)).all()
    assert env.heuristic_model_team0
    assert env.heuristic_model_team1

    final_state, trajectory = jax.jit(match.rollout)(jax.random.PRNGKey(2))
    jax.block_until_ready(trajectory.reward)
    assert final_state.step <= env.max_episode_length
    assert trajectory.action.shape == (env.max_episode_length, 4, 3)
    assert trajectory.reward.shape == (env.max_episode_length, 4)


def test_heuristic_match_run_is_jittable_without_trajectory_materialization():
    env = _wvr(max_episode_length=3)
    match = make_heuristic_match(env)

    final_state = jax.jit(match.run)(jax.random.PRNGKey(10))
    jax.block_until_ready(final_state.observation)

    assert final_state.observation.shape == (4, env.observation_space.shape[0])
    assert final_state.step <= env.max_episode_length


def test_heuristic_match_can_be_vmapped_across_episodes():
    env = _wvr(max_episode_length=3)
    match = make_heuristic_match(env)
    keys = jax.random.split(jax.random.PRNGKey(3), 3)

    _, trajectories = jax.jit(jax.vmap(match.rollout))(keys)
    jax.block_until_ready(trajectories.reward)

    assert trajectories.action.shape == (3, 3, 4, 3)
    assert trajectories.reward.shape == (3, 3, 4)


def test_opponent_env_exposes_only_learner_team_and_keeps_full_observation():
    env = _bvr()
    learner_env = with_heuristic_opponent(env, learner_team=0)

    observation, state = jax.jit(learner_env.reset)(jax.random.PRNGKey(4))
    assert observation.shape == (2, env.observation_space.shape[0])
    assert state.observation.shape == (4, env.observation_space.shape[0])
    assert learner_env.action_availability(state).shape == (2, env.action_dim)
    assert not env.heuristic_model_team0
    assert env.heuristic_model_team1

    action = jnp.zeros((2, env.action_dim), dtype=jnp.float32)
    observation, state, reward, dones, episode_done = jax.jit(learner_env.step)(
        state, action, jax.random.PRNGKey(5)
    )
    assert observation.shape[0] == 2
    assert state.observation.shape[0] == 4
    assert reward.shape == (2,)
    assert dones.shape == (2,)
    assert episode_done.shape == ()


def test_policy_match_accepts_explicit_parameter_pytrees():
    class ParamPolicy:
        control_mode = AircraftControlMode.SETPOINT

        def __init__(self, team_id: int):
            self.team_id = team_id

        def initial_state(self, params, observation, key):
            del params, observation, key
            return ()

        def act(self, params, policy_state, observation, action_mask, done, step, key):
            del action_mask, done, step, key
            action = jnp.broadcast_to(params[None, :], (observation.shape[0], params.shape[0]))
            return action, policy_state

    env = _wvr(max_episode_length=2)
    match = PolicyMatch(env, ParamPolicy(0), ParamPolicy(1))
    params0 = jnp.array([0.1, -0.2, 0.0], dtype=jnp.float32)
    params1 = jnp.array([-0.1, 0.2, 0.0], dtype=jnp.float32)

    state = jax.jit(match.reset)(jax.random.PRNGKey(6), params0, params1)
    _, transition = jax.jit(match.step)(state, jax.random.PRNGKey(7), params0, params1)
    expected0 = jnp.broadcast_to(params0[None, :], (2, 3))
    expected1 = jnp.broadcast_to(params1[None, :], (2, 3))
    np.testing.assert_allclose(np.asarray(transition.action[:2]), np.asarray(expected0))
    np.testing.assert_allclose(np.asarray(transition.action[2:]), np.asarray(expected1))


def test_ctf_heuristic_match_supports_both_native_roles():
    env = AeroJAXBVRCaptureFlag(
        n_agents=4,
        per_agent_team=_teams(),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        max_episode_length=3,
        end_on_missiles_exhausted=False,
    )
    match = make_heuristic_match(env)
    state = jax.jit(match.reset)(jax.random.PRNGKey(8))
    _, transition = jax.jit(match.step)(state, jax.random.PRNGKey(9))

    assert transition.action.shape == (4, env.action_dim)
    fire_values = np.unique(np.asarray(transition.action[:, env.action_spec.slot("fire")])).tolist()
    assert set(fire_values).issubset({0.0, 1.0})
    assert np.isfinite(np.asarray(transition.action)).all()


def test_opponent_view_rejects_empty_learner_and_unknown_control_mode():
    with pytest.raises(ValueError, match="learner team is empty"):
        with_heuristic_opponent(_wvr(per_agent_team=jnp.ones(4)), learner_team=0)
    from aerojax.match import _set_team_control_mode

    with pytest.raises(ValueError):
        _set_team_control_mode(_wvr(), 0, "unknown")
