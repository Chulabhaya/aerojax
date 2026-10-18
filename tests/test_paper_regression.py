"""Full-transition regression against the submitted MARS benchmark and opponents."""

import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import make_paper_scenario, with_heuristic_opponent
from tests.paper_oracle import REFERENCE, paper_reference


def assert_equal(actual, expected):
    actual_leaves = jax.tree.leaves(actual)
    expected_leaves = jax.tree.leaves(expected)
    assert len(actual_leaves) == len(expected_leaves)
    for a, b in zip(actual_leaves, expected_leaves, strict=True):
        np.testing.assert_array_equal(a, b)


def make_reference(size, *, privileged=False, **kwargs):
    reference = paper_reference()
    builder = reference.scenarios.ScenarioBuilder.from_config(
        {"team_0": {"default": size}, "team_1": {"default": size}, "kwargs": {"maps": "empty"}}
    )
    raw = builder.make(**({"max_episode_length": 5000} | kwargs))
    cls = (
        reference.mava_wrapper.HeuristicEnemyPriviledgedAeroJAXWrapper
        if privileged
        else reference.mava_wrapper.HeuristicEnemyObservationAeroJAXWrapper
    )
    return cls(raw, has_global_state=True)


def test_reference_archive_hashes():
    manifest = json.loads((REFERENCE / "manifest.json").read_text())
    for source_path, expected_hash in manifest["sha256"].items():
        name = source_path.rsplit("/", 1)[-1]
        if name == "aerojax.py":
            name = "mava_wrapper.py"
        assert hashlib.sha256((REFERENCE / f"{name}.txt").read_bytes()).hexdigest() == expected_hash


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("seed", [0, 17])
def test_reset_and_raw_transitions_match_submission(size, seed):
    maintained = make_paper_scenario(size)
    reference = make_reference(size)._env
    maintained.set_heuristic_model_team1(True)
    key = jax.random.PRNGKey(seed)
    observation, state = jax.jit(maintained.reset)(key)
    ref_observation, ref_state = jax.jit(reference.reset)(key)
    assert_equal((observation, state), (ref_observation, ref_state))
    step = jax.jit(maintained.step)
    ref_step = jax.jit(reference.step)
    for t in range(12):
        action = jax.random.uniform(jax.random.PRNGKey(seed + t + 100), (size * 2, 3), minval=-1)
        key = jax.random.fold_in(key, t)
        actual = step(state, action, key)
        expected = ref_step(ref_state, action, key)
        assert_equal(actual, expected)
        state, ref_state = actual[1], expected[1]


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("privileged", [False, True])
def test_native_scripted_wrapper_matches_submission(size, privileged):
    env = with_heuristic_opponent(make_paper_scenario(size), privileged=privileged)
    ref = make_reference(size, privileged=privileged)
    key = jax.random.PRNGKey(43)
    obs, state = jax.jit(env.reset)(key)
    ref_state, ts = jax.jit(ref.reset)(key)
    assert_equal(obs, ts.observation.agents_view)
    assert_equal(state.state, ref_state.state)
    assert_equal(state.action_team1, ref_state.action_team1)
    assert_equal(state.key, ref_state.key)
    step = jax.jit(env.step)
    ref_step = jax.jit(ref.step)
    for t in range(32):
        action = jax.random.uniform(jax.random.PRNGKey(t), (size, 3), minval=-1)
        obs, state, reward, dones, done = step(state, action)
        ref_state, ts = ref_step(ref_state, action)
        assert_equal(
            (obs, state.state, state.action_team1, state.key),
            (ts.observation.agents_view, ref_state.state, ref_state.action_team1, ref_state.key),
        )
        assert_equal(reward, ts.reward)
        assert_equal(1.0 - dones, ts.discount)
        assert_equal(done, ts.last())
        assert_equal(done & env.learner_won(state), ts.extras["env_metrics"]["won_episode"])


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("seed", [0, 17])
def test_complete_deterministic_rollout_matches_submission(size, seed):
    """Compare every state leaf and output until natural termination or step 5000."""
    env = with_heuristic_opponent(make_paper_scenario(size))
    ref = make_reference(size)
    key = jax.random.PRNGKey(seed)
    _, state = env.reset(key)
    ref_state, _ = ref.reset(key)

    def mismatch(a, b):
        comparisons = [
            jnp.any(x != y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
        ]
        return jnp.any(jnp.stack(comparisons))

    def condition(carry):
        _, _, t, done, bad = carry
        return (t < 5000) & ~done & ~bad

    def body(carry):
        state, ref_state, t, _, bad = carry
        action = jax.random.uniform(jax.random.fold_in(key, t), (size, 3), minval=-1)
        obs, state, reward, dones, done = env.step(state, action)
        ref_state, ts = ref.step(ref_state, action)
        bad |= mismatch(
            (
                obs,
                state.state,
                state.key,
                state.action_team1,
                reward,
                1.0 - dones,
                done,
                done & env.learner_won(state),
            ),
            (
                ts.observation.agents_view,
                ref_state.state,
                ref_state.key,
                ref_state.action_team1,
                ts.reward,
                ts.discount,
                ts.last(),
                ts.extras["env_metrics"]["won_episode"],
            ),
        )
        return state, ref_state, t + 1, done, bad

    rollout = jax.jit(lambda carry: jax.lax.while_loop(condition, body, carry))
    state, ref_state, length, done, bad = rollout(
        (state, ref_state, jnp.int32(0), jnp.asarray(False), jnp.asarray(False))
    )
    assert not bool(bad)
    assert bool(done)
    assert 0 < int(length) <= 5000
    assert_equal(state.state, ref_state.state)
    print(
        f"paper rollout {size}v{size} seed={seed}: length={int(length)}, "
        f"survivors={np.asarray(state.state[0]['alive']).tolist()}"
    )
