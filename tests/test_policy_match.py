"""Native policy state, team routing, explicit parameters, and match evaluation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import (
    AircraftControlMode,
    OpponentEnv,
    PolicyMatch,
    make_dogfight,
    make_heuristic_match,
    make_heuristic_policy,
    with_heuristic_opponent,
)


def assert_tree_equal(actual, expected):
    a, ta = jax.tree.flatten(actual)
    b, tb = jax.tree.flatten(expected)
    assert ta == tb
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


class ConstantPolicy:
    control_mode = AircraftControlMode.RAW

    def __init__(self, team_id):
        self.team_id = team_id

    def initial_state(self, params, observation, key):
        return jnp.int32(0)

    def act(self, params, policy_state, observation, action_mask, done, step, key):
        action = jnp.broadcast_to(params, (observation.shape[0], 3))
        return action, policy_state + 1


class RecurrentPolicy(ConstantPolicy):
    def initial_state(self, params, observation, key):
        return {"hidden": jax.random.normal(key, (observation.shape[0], 3)), "calls": jnp.int32(0)}

    def act(self, params, policy_state, observation, action_mask, done, step, key):
        hidden = jnp.where(done[:, None], 0, policy_state["hidden"])
        action = jnp.tanh(params + hidden + jax.random.normal(key, hidden.shape) * 0.01)
        return action, {"hidden": action, "calls": policy_state["calls"] + 1}


@pytest.mark.parametrize("learner_team", [0, 1])
def test_opponent_routes_interleaved_unequal_rosters_without_changing_raw_transition(learner_team):
    raw = make_dogfight(
        2,
        n_agents=5,
        per_agent_team=jnp.array([1, 0, 1, 0, 1]),
        per_agent_type=jnp.zeros(5, dtype=jnp.int32),
        per_agent_thrust=jnp.ones(5),
        per_agent_max_health=jnp.ones(5),
        per_agent_range=jnp.ones(5),
        per_agent_damage_range=jnp.ones(5),
        per_agent_idle_reward=jnp.zeros(5),
        max_episode_length=2,
    )
    env = OpponentEnv(raw, ConstantPolicy(1 - learner_team), learner_team)
    params = jnp.array([0.2, -0.1, 0.3])
    key = jax.random.PRNGKey(2)
    observation, state = jax.jit(env.reset)(key, params)
    raw_observation, raw_state = jax.jit(raw.reset)(jax.random.split(key, 3)[1])
    assert_tree_equal(state.env_state, raw_state)
    np.testing.assert_array_equal(observation, raw_observation[env.learner_indices])
    np.testing.assert_array_equal(state.key, jax.random.split(key, 3)[0])
    assert int(state.opponent_policy_state) == 0
    assert bool(jnp.all(env.action_availability(state)))

    learner_action = jnp.full((env.n_agents, 3), -0.2)
    joint = jnp.zeros((5, 3)).at[env.learner_indices].set(learner_action)
    joint = joint.at[env.opponent_indices].set(params)
    continuation_key, env_key, _ = jax.random.split(state.key, 3)
    expected = jax.jit(raw.step)(state.env_state, joint, env_key)
    obs, next_state, reward, dones, done = jax.jit(env.step)(
        state, learner_action, opponent_params=params
    )
    assert_tree_equal(next_state.env_state, expected[1])
    np.testing.assert_array_equal(obs, expected[0][env.learner_indices])
    np.testing.assert_array_equal(reward, expected[2][env.learner_indices])
    np.testing.assert_array_equal(dones, expected[3][env.learner_indices])
    np.testing.assert_array_equal(done, expected[4])
    np.testing.assert_array_equal(next_state.key, continuation_key)
    assert int(next_state.opponent_policy_state) == 1


def test_runtime_opponent_parameters_apply_to_the_current_transition():
    env = OpponentEnv(make_dogfight(2, max_episode_length=3), ConstantPolicy(1))
    old_params = jnp.array([0.1, -0.2, 0.3])
    new_params = -old_params
    _, state = jax.jit(env.reset)(jax.random.PRNGKey(0), old_params)
    action = jnp.zeros((2, 3))
    step = jax.jit(env.step)
    first = step(state, action, opponent_params=old_params)
    changed = step(state, action, opponent_params=new_params)
    assert not np.array_equal(first[1].env_state[0]["roll"], changed[1].env_state[0]["roll"])
    joint = jnp.zeros((4, 3)).at[env.opponent_indices].set(new_params)
    env_key = jax.random.split(state.key, 3)[1]
    expected = jax.jit(env.unwrapped.step)(state.env_state, joint, env_key)
    assert_tree_equal(changed[1].env_state, expected[1])
    assert int(changed[1].opponent_policy_state) == 1


@pytest.mark.parametrize("typed_key", [False, True])
def test_opponent_policy_keys_and_recurrent_state_advance_once_per_transition(typed_key):
    policy = RecurrentPolicy(1)
    env = OpponentEnv(make_dogfight(2, max_episode_length=3), policy)
    params = jnp.array([0.1, -0.2, 0.3])
    key = jax.random.key(2) if typed_key else jax.random.PRNGKey(2)
    _, state = jax.jit(env.reset)(key, params)
    init_key = jax.random.split(key, 3)[2]
    expected_policy_state = policy.initial_state(
        params, state.observation[env.opponent_indices], init_key
    )
    assert_tree_equal(state.opponent_policy_state, expected_policy_state)
    learner_action = jnp.zeros((2, 3))
    act = jax.jit(policy.act)
    step = jax.jit(env.step)
    for index in range(3):
        continuation_key, _, action_key = jax.random.split(state.key, 3)
        _, expected_policy_state = act(
            params,
            expected_policy_state,
            state.observation[env.opponent_indices],
            env.action_availability(state),
            state.dones[env.opponent_indices],
            state.step,
            action_key,
        )
        _, state, _, _, done = step(state, learner_action, opponent_params=params)
        assert_tree_equal(state.opponent_policy_state, expected_policy_state)
        np.testing.assert_array_equal(
            jax.random.key_data(state.key), jax.random.key_data(continuation_key)
        )
        assert int(state.opponent_policy_state["calls"]) == index + 1
        assert bool(done) == (index == 2)


def test_explicit_opponent_key_replaces_the_rng_stream():
    env = OpponentEnv(make_dogfight(2), RecurrentPolicy(1))
    params = jnp.zeros(3)
    _, state = jax.jit(env.reset)(jax.random.PRNGKey(1), params)
    key = jax.random.PRNGKey(19)
    action = jnp.zeros((2, 3))
    explicit = jax.jit(env.step)(state, action, key, params)
    continued = jax.jit(env.step)(state._replace(key=key), action, opponent_params=params)
    assert_tree_equal(explicit, continued)
    assert int(explicit[1].opponent_policy_state["calls"]) == 1
    default = jax.jit(env.step)(state, action, opponent_params=params)
    assert not np.array_equal(
        explicit[1].opponent_policy_state["hidden"], default[1].opponent_policy_state["hidden"]
    )


def test_policy_match_keeps_parameters_and_recurrent_states_independent():
    env = make_dogfight(2, max_episode_length=2)
    match = PolicyMatch(env, RecurrentPolicy(0), RecurrentPolicy(1))
    params0, params1 = jnp.full(3, 0.3), jnp.full(3, -0.3)
    state = jax.jit(match.reset)(jax.random.PRNGKey(8), params0, params1)
    step = jax.jit(match.step)
    next_state, transition = step(state, jax.random.PRNGKey(9), params0, params1)
    changed_state, changed = step(state, jax.random.PRNGKey(9), -params0, params1)
    assert int(next_state.team0_policy_state["calls"]) == 1
    assert int(next_state.team1_policy_state["calls"]) == 1
    assert not np.array_equal(transition.action[:2], changed.action[:2])
    np.testing.assert_array_equal(transition.action[2:], changed.action[2:])
    assert_tree_equal(next_state.team1_policy_state, changed_state.team1_policy_state)
    expected = jax.jit(env.step)(
        state.env_state, transition.action, jax.random.split(jax.random.PRNGKey(9), 3)[2]
    )
    assert_tree_equal(next_state.env_state, expected[1])
    assert_tree_equal(
        (transition.observation, transition.reward, transition.dones, transition.episode_done),
        (expected[0], *expected[2:]),
    )


@pytest.mark.parametrize("privileged", [False, True])
def test_heuristic_matches_run_rollout_and_batch_consistently(privileged):
    match = make_heuristic_match(make_dogfight(2, max_episode_length=3), privileged=privileged)
    key = jax.random.PRNGKey(4)
    final, trajectory = jax.jit(match.rollout)(key)
    assert_tree_equal(final, jax.jit(match.run)(key))
    assert trajectory.action.shape == (3, 4, 3)
    assert trajectory.reward.shape == (3, 4)
    assert int(final.step) == 3
    np.testing.assert_array_equal(trajectory.dones[-1], final.dones)
    keys = jax.random.split(key, 2)
    batched = jax.jit(jax.vmap(match.run))(keys)
    for i in range(2):
        assert_tree_equal(
            jax.tree.map(lambda x, index=i: x[index], batched), jax.jit(match.run)(keys[i])
        )


def test_match_padding_preserves_terminal_state_without_advancing_policies():
    env = make_dogfight(1, limit_x=0.01, limit_y=0.01, max_episode_length=4)
    match = PolicyMatch(env, ConstantPolicy(0), ConstantPolicy(1))
    params = jnp.zeros(3)
    key = jax.random.PRNGKey(0)
    final, trajectory = jax.jit(match.rollout)(key, params, params)
    assert int(final.step) < 4
    count = int(final.step)
    assert int(final.team0_policy_state) == count
    assert int(final.team1_policy_state) == count
    assert bool(jnp.all(trajectory.episode_done[count - 1 :]))
    np.testing.assert_array_equal(trajectory.reward[count:], 0)
    np.testing.assert_array_equal(trajectory.action[count:], 0)
    for row in range(count, 4):
        np.testing.assert_array_equal(trajectory.observation[row], final.observation)
        np.testing.assert_array_equal(trajectory.dones[row], final.dones)
    assert_tree_equal(final, jax.jit(match.run)(key, params, params))


def test_team_outcomes_keep_strict_survivor_count_semantics():
    raw = make_dogfight(2)
    _, state = raw.reset(jax.random.PRNGKey(1))
    for alive, wins in [
        ([1, 1, 1, 0], (True, False)),
        ([1, 0, 1, 0], (False, False)),
        ([0, 0, 0, 0], (False, False)),
    ]:
        changed = ({**state[0], "alive": jnp.array(alive)}, state[1])
        assert (bool(raw.team_won(changed, 0)), bool(raw.team_won(changed, 1))) == wins


def test_composition_validates_team_assignment_control_mode_and_horizon():
    env = make_dogfight(2)
    with pytest.raises(ValueError, match="team 0 and team 1"):
        PolicyMatch(env, ConstantPolicy(1), ConstantPolicy(0))
    with pytest.raises(ValueError, match="non-learning team"):
        OpponentEnv(env, ConstantPolicy(0))
    with pytest.raises(ValueError, match="team_id"):
        make_heuristic_policy(env, 2)
    policy = ConstantPolicy(1)
    policy.control_mode = "invalid"
    with pytest.raises(ValueError):
        OpponentEnv(env, policy)
    with pytest.raises(ValueError, match="finite"):
        make_heuristic_match(make_dogfight(2, max_episode_length=None)).rollout(
            jax.random.PRNGKey(0)
        )


def test_opponent_preserves_the_learners_configured_control_mode():
    raw = make_dogfight(2, heuristic_model_team0=True)
    with_heuristic_opponent(raw)
    assert raw.heuristic_model_team0 and raw.heuristic_model_team1


def test_native_opponent_accepts_typed_random_keys():
    env = with_heuristic_opponent(make_dogfight(2, max_episode_length=1))
    key = jax.random.key(7)
    _, state = jax.jit(env.reset)(key)
    _, next_state, _, _, done = jax.jit(env.step)(state, jnp.zeros((2, 3)))
    assert bool(done)
    np.testing.assert_array_equal(
        jax.random.key_data(next_state.key), jax.random.key_data(jax.random.split(state.key, 3)[0])
    )
