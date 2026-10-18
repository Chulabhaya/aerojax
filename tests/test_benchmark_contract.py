"""Legacy behavior at outcome boundaries and framework-independent execution."""

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import AeroJAX, PaperHeuristic, make_paper_scenario, with_heuristic_opponent
from tests.paper_oracle import REFERENCE
from tests.test_paper_regression import assert_equal, make_reference


@pytest.mark.parametrize("size", [2, 4, 8])
def test_paper_defaults(size):
    env = make_paper_scenario(size)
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
def test_outcome_boundaries_match_original_wrapper(boundary):
    kwargs = {"max_episode_length": 1} if boundary == "horizon" else {}
    env = with_heuristic_opponent(make_paper_scenario(2, **kwargs))
    ref = make_reference(2, **kwargs)
    key = jax.random.PRNGKey(79)
    _, state = env.reset(key)
    ref_state, _ = ref.reset(key)
    indices = {
        "horizon": [],
        "learner_eliminated": [0, 1],
        "enemy_eliminated": [2, 3],
        "mutual_destruction": [0, 1, 2, 3],
        "partial_death": [0],
    }[boundary]
    if indices:
        agents = {**state.state[0], "x": state.state[0]["x"].at[jnp.array(indices)].set(-10)}
        raw = (agents, state.state[1])
        state = state._replace(state=raw)
        ref_state = ref_state.replace(state=raw)
    action = jnp.zeros((2, 3), dtype=jnp.float32)
    obs, state, reward, dones, done = jax.jit(env.step)(state, action)
    ref_state, ts = jax.jit(ref.step)(ref_state, action)
    assert_equal(
        (obs, state.state, reward, 1.0 - dones, done),
        (ts.observation.agents_view, ref_state.state, ts.reward, ts.discount, ts.last()),
    )
    assert_equal(done & env.learner_won(state), ts.extras["env_metrics"]["won_episode"])
    assert bool(done) == (boundary != "partial_death")
    assert bool(done & env.learner_won(state)) == (boundary == "enemy_eliminated")
    if boundary == "horizon":
        np.testing.assert_array_equal(1.0 - dones, [1, 1])
    if boundary == "partial_death":
        np.testing.assert_array_equal(1.0 - dones, [0, 1])


def test_win_is_strict_survivor_comparison():
    env = with_heuristic_opponent(make_paper_scenario(2))
    _, state = env.reset(jax.random.PRNGKey(1))
    for alive, expected in [
        ([1, 1, 1, 1], False),
        ([1, 0, 0, 0], True),
        ([0, 0, 0, 0], False),
        ([1, 0, 1, 0], False),
    ]:
        modified = state._replace(
            state=({**state.state[0], "alive": jnp.array(alive)}, state.state[1])
        )
        assert bool(env.learner_won(modified)) == expected


def test_reward_normalization_and_dead_aircraft_mask_are_original():
    env = make_paper_scenario(2, reward_defeat_one_opponent=0)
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
    env = with_heuristic_opponent(make_paper_scenario(2, max_episode_length=8))
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    obs, states = jax.jit(jax.vmap(env.reset))(keys)
    for i in range(3):
        single_obs, single_state = jax.jit(env.reset)(keys[i])
        assert_equal(
            (obs[i], jax.tree.map(lambda x, index=i: x[index], states)), (single_obs, single_state)
        )
    actions = jnp.zeros((3, 2, 3), dtype=jnp.float32)
    batch = jax.jit(jax.vmap(env.step))(states, actions)
    single_step = jax.jit(env.step)
    for i in range(3):
        assert_equal(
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
from aerojax import PaperHeuristic, make_paper_scenario, with_heuristic_opponent
env = with_heuristic_opponent(make_paper_scenario(2))
jax.jit(env.reset)(jax.random.PRNGKey(0))
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_core_calculations_match_original_ast():
    """Packaging, annotations, imports, and docstrings may change; executable code may not."""

    class Normalize(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            node.returns = None
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                arg.annotation = None
            if node.args.vararg:
                node.args.vararg.annotation = None
            if node.args.kwarg:
                node.args.kwarg.annotation = None
            return self.generic_visit(node)

        def visit_Expr(self, node):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return None
            return self.generic_visit(node)

        def visit_Import(self, node):
            return None

        def visit_ImportFrom(self, node):
            return None

    original = ast.parse((REFERENCE / "aerojax_env.py.txt").read_text())
    maintained = ast.parse(Path(importlib.util.find_spec("aerojax.aerojax_env").origin).read_text())
    assert ast.dump(Normalize().visit(maintained)) == ast.dump(Normalize().visit(original))


def test_invalid_team_composition_rejected():
    with pytest.raises(ValueError, match="contiguous"):
        with_heuristic_opponent(AeroJAX(n_agents=4, per_agent_team=jnp.array([0, 1, 0, 1])))
    with pytest.raises(ValueError, match="Paper team sizes"):
        make_paper_scenario(3)
    assert callable(PaperHeuristic(make_paper_scenario(2)).observation_action)
