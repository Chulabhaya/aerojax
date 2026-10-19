"""Environment defaults, episode boundaries, batching, and standalone execution."""

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import AeroJAX, HeuristicPolicy, make_dogfight, with_heuristic_opponent


def assert_trees_equal(actual, expected):
    actual_leaves = jax.tree.leaves(actual)
    expected_leaves = jax.tree.leaves(expected)
    assert len(actual_leaves) == len(expected_leaves)
    for a, b in zip(actual_leaves, expected_leaves, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_dogfight_defaults(size):
    env = make_dogfight(size)
    assert env.n_agents == 2 * size
    assert env.time_delta == 0.1
    assert env.max_episode_length == 5000
    assert env.action_space.shape == (3,)
    assert env.limits == (20, 20, 15)
    assert env.v_min == 150
    assert env.use_stochastic_obs and env.use_stochastic_comm
    assert env.reward_game_won == 10
    assert env.reward_defeat_one_opponent == 100
    assert env.max_agent_in_vec_obs == min(2 * size, 15)
    assert not env.heuristic_model_team0
    assert not env.heuristic_model_team1


@pytest.mark.parametrize(
    "boundary",
    ["horizon", "learner_eliminated", "enemy_eliminated", "mutual_destruction", "partial_death"],
)
def test_outcome_boundaries(boundary):
    kwargs = {"max_episode_length": 1} if boundary == "horizon" else {}
    env = with_heuristic_opponent(make_dogfight(2, **kwargs))
    key = jax.random.PRNGKey(79)
    _, state = env.reset(key)
    indices = {
        "horizon": [],
        "learner_eliminated": [0, 1],
        "enemy_eliminated": [2, 3],
        "mutual_destruction": [0, 1, 2, 3],
        "partial_death": [0],
    }[boundary]
    if indices:
        agents = {
            **state.env_state[0],
            "x": state.env_state[0]["x"].at[jnp.array(indices)].set(-10),
        }
        raw = (agents, state.env_state[1])
        state = state._replace(env_state=raw)
    action = jnp.zeros((2, 3), dtype=jnp.float32)
    obs, state, reward, dones, done = jax.jit(env.step)(state, action)
    assert obs.shape[0] == reward.shape[0] == dones.shape[0] == 2
    assert bool(jnp.all(jnp.isfinite(obs)))
    assert bool(jnp.all(jnp.isfinite(reward)))
    assert bool(done) == (boundary != "partial_death")
    assert bool(done & env.learner_won(state)) == (boundary == "enemy_eliminated")
    if boundary == "horizon":
        np.testing.assert_array_equal(1.0 - dones, [1, 1])
    if boundary == "partial_death":
        np.testing.assert_array_equal(1.0 - dones, [0, 1])


def test_win_is_strict_survivor_comparison():
    env = with_heuristic_opponent(make_dogfight(2))
    _, state = env.reset(jax.random.PRNGKey(1))
    for alive, expected in [
        ([1, 1, 1, 1], False),
        ([1, 0, 0, 0], True),
        ([0, 0, 0, 0], False),
        ([1, 0, 1, 0], False),
    ]:
        modified = state._replace(
            env_state=({**state.env_state[0], "alive": jnp.array(alive)}, state.env_state[1])
        )
        assert bool(env.learner_won(modified)) == expected


def test_reward_normalization_and_dead_aircraft_mask():
    env = make_dogfight(2, reward_defeat_one_opponent=0)
    env.set_heuristic_model_team1(True)
    _, state = env.reset(jax.random.PRNGKey(7))
    agents = {**state[0], "x": state[0]["x"].at[2:].set(-10)}
    _, _, reward, _, done = jax.jit(env.step)(
        (agents, state[1]), jnp.zeros((4, 3)), jax.random.PRNGKey(8)
    )
    assert bool(done)
    np.testing.assert_array_equal(reward[:2], [10.0 / 4, 10.0 / 4])
    agents = {**agents, "alive": agents["alive"].at[0].set(0)}
    _, _, reward, _, _ = jax.jit(env.step)(
        (agents, state[1]), jnp.zeros((4, 3)), jax.random.PRNGKey(8)
    )
    assert float(reward[0]) == 0


def test_native_jit_vmap_matches_independent_episodes():
    env = with_heuristic_opponent(make_dogfight(2, max_episode_length=8))
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    obs, states = jax.jit(jax.vmap(env.reset))(keys)
    for i in range(3):
        single_obs, single_state = jax.jit(env.reset)(keys[i])
        assert_trees_equal(
            (obs[i], jax.tree.map(lambda x, index=i: x[index], states)), (single_obs, single_state)
        )
    actions = jnp.zeros((3, 2, 3), dtype=jnp.float32)
    batch = jax.jit(jax.vmap(env.step))(states, actions)
    single_step = jax.jit(env.step)
    for i in range(3):
        assert_trees_equal(
            jax.tree.map(lambda x, index=i: x[index], batch),
            single_step(jax.tree.map(lambda x, index=i: x[index], states), actions[i]),
        )


def test_runtime_does_not_import_training_frameworks():
    code = """
import importlib.abc, sys
blocked = {'mapx', 'mava', 'flax', 'chex', 'jumanji', 'distrax', 'gymnax', 'optax', 'pygame'}
class BlockImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in blocked:
            raise AssertionError('Unexpected runtime dependency: ' + fullname)
sys.meta_path.insert(0, BlockImports())
import jax
from aerojax import HeuristicPolicy, make_dogfight, with_heuristic_opponent
env = with_heuristic_opponent(make_dogfight(2))
jax.jit(env.reset)(jax.random.PRNGKey(0))
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_empty_team_composition_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        with_heuristic_opponent(AeroJAX(n_agents=4, per_agent_team=jnp.array([0, 0, 0, 0])))
    assert callable(HeuristicPolicy(make_dogfight(2)).observation_action)


@pytest.mark.parametrize("size", [1, 3])
def test_custom_positive_team_sizes(size):
    env = make_dogfight(size)
    assert env.n_agents_team0 == env.n_agents_team1 == size


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_team_sizes(size):
    with pytest.raises(ValueError, match="positive integer"):
        make_dogfight(size)


@pytest.mark.parametrize("privileged", [False, True])
def test_standalone_controllers_are_jittable(privileged):
    env = make_dogfight(2)
    observation, state = jax.jit(env.reset)(jax.random.PRNGKey(1))
    own = jax.tree.map(lambda x: x[2:], state[0])
    enemy = jax.tree.map(lambda x: x[:2], state[0])
    policy = HeuristicPolicy(env)
    action_fn = policy.privileged_action if privileged else policy.observation_action
    team_states = (own, enemy) if privileged else ()
    actions = jax.jit(action_fn)(observation[2:], jnp.int32(0), *team_states)
    assert actions.shape == (2, 3)
    assert actions.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(actions)))
    assert bool(jnp.all(jnp.abs(actions) <= 1))


def test_observation_controller_ignores_hidden_contacts():
    env = make_dogfight(2)
    observation, _ = env.reset(jax.random.PRNGKey(1))
    slots = jnp.arange(1, env.max_agent_in_vec_obs) * (8 + env._num_agent_types)
    observation = observation[2:].at[:, slots].set(0)
    act = jax.jit(HeuristicPolicy(env).observation_action)
    actions = act(observation, jnp.int32(0))
    changed = observation.at[:, slots + 2].set(0.7).at[:, slots + 3].set(-0.4)
    np.testing.assert_array_equal(actions, act(changed, jnp.int32(0)))
    visible = changed.at[:, slots[0]].set(1).at[:, slots[0] + 1].set(0)
    assert not np.array_equal(actions, act(visible, jnp.int32(0)))


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("privileged", [False, True])
def test_complete_episode_is_deterministic(size, privileged):
    env = with_heuristic_opponent(make_dogfight(size), privileged=privileged)

    @jax.jit
    def rollout(key):
        observation, state = env.reset(key)

        def body(carry):
            _, state, total_reward, _ = carry
            action = jax.random.uniform(jax.random.fold_in(key, state.step), (size, 3), minval=-1)
            obs, state, reward, _, done = env.step(state, action)
            return obs, state, total_reward + reward, done

        return jax.lax.while_loop(
            lambda carry: ~carry[3],
            body,
            (observation, state, jnp.zeros(size), jnp.asarray(False)),
        )

    key = jax.random.PRNGKey(17)
    actual = rollout(key)
    repeated = rollout(key)
    assert_trees_equal(actual, repeated)
    assert bool(actual[3])
    assert 0 < int(actual[1].step) <= env.max_episode_length
    assert bool(jnp.all(jnp.isfinite(actual[2])))


def test_raw_joint_action_api_is_seeded_and_jittable():
    env = make_dogfight(2)
    key = jax.random.PRNGKey(10)
    reset = jax.jit(env.reset)
    observation, state = reset(key)
    assert observation.shape[0] == 4
    assert_trees_equal((observation, state), reset(key))
    step = jax.jit(env.step)
    action = jnp.zeros((4, 3), dtype=jnp.float32)
    transition = step(state, action, key)
    assert_trees_equal(transition, step(state, action, key))
    assert transition[2].shape == transition[3].shape == (4,)
    assert transition[4].shape == ()


@pytest.mark.parametrize("privileged", [False, True])
def test_policy_boundary_avoidance_turns_inward_and_reduces_speed(privileged):
    env = make_dogfight(2)
    observation, state = env.reset(jax.random.PRNGKey(3))
    own = jax.tree.map(lambda x: x[2:], state[0])
    enemy = jax.tree.map(lambda x: x[:2], state[0])
    enemy = {**enemy, "x": jnp.full(2, 10.0), "y": jnp.full(2, 10.0)}
    obs = jnp.zeros_like(observation[2:])
    obs = obs.at[:, 2:5].set(0.5)
    policy = HeuristicPolicy(env)
    action_fn = policy.privileged_action if privileged else policy.observation_action
    team_states = (own, enemy) if privileged else ()

    @jax.jit
    def commands(obs):
        return action_fn(obs, jnp.int32(0), *team_states)

    interior_action = commands(obs)
    boundary_obs = obs.at[:, 2].set(jnp.array([0.01, 0.99]))
    boundary_action = commands(boundary_obs)
    assert bool(jnp.all(boundary_action[:, 1] < interior_action[:, 1]))
    heading = boundary_action[:, 0] * jnp.pi
    inward_component = jnp.cos(heading) * jnp.array([1, -1])
    assert bool(jnp.all(inward_component > 0.95))
