"""Shared public contracts, exercised once for each concrete task."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import (
    ActionBlock,
    ActionSpec,
    AeroJAXBVR,
    AeroJAXBVRCaptureFlag,
    AeroJAXWaypoint,
    AeroJAXWVR,
)
from aerojax.base_env import AeroJAXBase
from tests.helpers import assert_tree_allclose


@pytest.mark.parametrize(
    "env_cls", [AeroJAXWVR, AeroJAXBVR, AeroJAXBVRCaptureFlag, AeroJAXWaypoint]
)
def test_public_api_jit_vmap_accessors_reset_done_and_render(env_cls):
    teams = jnp.array([0, 0, 0, 0] if env_cls is AeroJAXWaypoint else [0, 0, 1, 1])
    extra = {"reward_step": 0.25} if env_cls is AeroJAXWaypoint else {"reward_idle": 2.0}
    env = env_cls(
        debug_reward=True,
        **extra,
        n_agents=4,
        per_agent_team=teams,
        maps="all",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        max_episode_length=50,
    )
    key = jax.random.key(17)
    obs, state = jax.jit(env.reset)(key)
    repeated_obs, repeated_state = env.reset(key)
    assert_tree_allclose((obs, state), (repeated_obs, repeated_state))
    agents = state[0]
    for i, axis in enumerate(("x", "y", "z")):
        assert np.all(agents[axis] >= 0.0) and np.all(agents[axis] <= env.limits[i])
    assert np.all(agents["z"] >= env.spawn_altitude_min_km)
    assert np.all(agents["z"] <= env.spawn_altitude_max_km)
    np.testing.assert_array_equal(agents["health"], env._per_agent_max_health)
    assert np.all(agents["alive"] == 1.0)
    assert agents["contact_ids"].shape == agents["contact_valid"].shape
    assert agents["tracked_ids"].shape == (4, env.local_track_capacity)
    if isinstance(env, AeroJAXBVR):
        assert state[2]["radar_fresh"].shape == (4, env.max_radar_tracks)
        assert state[2]["missile_alive"].shape == (env.n_missiles,)
    if env_cls is AeroJAXWaypoint:
        assert "radar_track" not in state[2] and "missile_alive" not in state[2]
    actions = jnp.zeros((4, env.action_dim))
    obs, state, reward, dones, done = jax.jit(env.step)(state, actions, key)
    assert obs.shape == (4, env.obs_var_count)
    assert reward.shape == dones.shape == (4,)
    assert dones.dtype == jnp.bool_ and done.shape == ()
    assert np.isfinite(obs).all() and np.isfinite(reward).all()
    assert int(state[1]["episode_length"]) == 1
    np.testing.assert_allclose(
        sum(value for name, value in state[0].items() if name.startswith("reward_")),
        reward,
        atol=1e-6,
    )
    for i in range(4):
        np.testing.assert_allclose(
            env.get_observation(state, None, None, key, i), obs[i], atol=2e-6
        )
    keys = jax.random.split(key, 2)
    batch_obs, batch_state = env.v_reset(keys)
    stepped_obs, stepped_state, *_ = env.v_step(
        batch_state, jnp.broadcast_to(actions, (2, 4, env.action_dim)), keys
    )
    reset_obs, reset_state = env.reset_done_episodes(
        stepped_obs, stepped_state, jnp.array([True, False]), key
    )
    assert_tree_allclose(
        jax.tree.map(lambda x: x[1], (reset_obs, reset_state)),
        jax.tree.map(lambda x: x[1], (stepped_obs, stepped_state)),
    )
    assert int(reset_state[1]["episode_length"][0]) == 0
    render = env.get_render_data(state)
    assert render["x"].shape == (4,)
    if isinstance(env, AeroJAXBVR):
        assert render["missile_x"].shape == (env.n_missiles,)
        assert render["missile_team"].shape == (env.n_missiles,)
    assert "step" in env_cls.__dict__ and "get_observation" in env_cls.__dict__


def test_base_environment_is_abstract():
    with pytest.raises(TypeError):
        AeroJAXBase()


def test_no_opponent_does_not_count_as_an_elimination_win():
    key = jax.random.key(5)
    for env_cls in (AeroJAXWVR, AeroJAXBVR):
        env = env_cls(n_agents=1, per_agent_team=[0], episode_ends_one_team_dead=False)
        _, state = env.reset(key)
        _, state, reward, _, done = jax.jit(env.step)(state, jnp.zeros((1, env.action_dim)), key)
        np.testing.assert_array_equal(reward, [0])
        assert not bool(done)
        assert not bool(env.team_won(state, 0))
        assert not bool(env.team_won(state, 1))


def test_changing_model_refreshes_a_previously_compiled_vectorized_step():
    env = AeroJAXWVR(n_agents=2, use_stochastic_obs=False, use_stochastic_comm=False)
    keys = jax.random.split(jax.random.key(11), 1)
    _, state = env.v_reset(keys)
    actions = jnp.broadcast_to(jnp.array([0.2, 0.0, 0.0]), (1, 2, 3))
    _, learned, *_ = env.v_step(state, actions, keys)
    env.set_heuristic_model_team0(True)
    env.set_heuristic_model_team1(True)
    _, heuristic, *_ = env.v_step(state, actions, keys)
    assert not np.allclose(learned[0]["heading"], heuristic[0]["heading"])
    expected = env._v_heuristic_step_agents(jax.tree.map(lambda x: x[0], state[0]), actions[0])
    np.testing.assert_allclose(heuristic[0]["heading"][0], expected["heading"], atol=1e-6)


def test_hybrid_action_samples_are_integer_and_uniform():
    env = AeroJAXBVR(n_agents=2)
    sample = jax.jit(jax.vmap(env.action_space.sample))(jax.random.split(jax.random.key(3), 16384))
    categories = np.asarray(sample[:, 3:])
    np.testing.assert_array_equal(categories, np.round(categories))
    for slot, count in ((0, 4), (1, 2)):
        frequencies = np.bincount(categories[:, slot].astype(int), minlength=count) / len(sample)
        np.testing.assert_allclose(frequencies, 1.0 / count, atol=0.015)
    assert np.all(np.abs(sample[:, :3]) <= 1.0)


def test_bvr_can_disable_inbound_rows_and_change_radar_capacity_without_changing_aircraft_state():
    env = AeroJAXBVR(
        n_agents=2, max_inbound_missiles_in_obs=0, max_radar_tracks=3, local_track_capacity=8
    )
    obs, state = env.reset(jax.random.key(5))
    obs, state, *_ = jax.jit(env.step)(state, jnp.zeros((2, 5)), jax.random.key(6))
    assert np.isfinite(obs).all()
    assert state[0]["tracked_ids"].shape == (2, 8)
    assert state[2]["radar_track_ids"].shape == (2, 3)
    assert env.obs_var_inbound_missile_count == 0
    ego = obs[:, env.obs_var_shared_count + env.obs_var_ego_count :]
    assert np.all(ego[:, 3] == 0.0) and np.all(ego[:, 4] == 1.0)


def test_stochastic_observations_and_steps_are_key_deterministic():
    env = AeroJAXWVR(n_agents=8, maps="empty", use_stochastic_obs=True, use_stochastic_comm=True)
    key = jax.random.key(8)
    obs, state = env.reset(key)
    actions = jnp.zeros((8, 3))
    assert_tree_allclose(env.step(state, actions, key), env.step(state, actions, key))
    keys = jax.random.split(key, 8)
    assert_tree_allclose(
        env._build_local_observations(state, keys), env._build_local_observations(state, keys)
    )
    assert obs.shape == (8, env.obs_var_count)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_agents": 0},
        {"limit_x": 0.0},
        {"limit_z": float("nan")},
        {"max_episode_length": None},
        {"max_episode_length": 0},
        {"max_episode_length": 1.5},
        {"per_agent_team": [0.5] * 10},
        {"per_agent_type": [0.5] * 10},
        {"communication_range": -1.0},
        {"cone_depth": float("nan")},
        {"min_tracking_time": 2.0, "max_tracking_time": 1.0},
    ],
)
def test_invalid_world_shapes_and_horizons_fail_at_construction(kwargs):
    with pytest.raises(ValueError):
        AeroJAXWVR(**kwargs)


def test_hybrid_specs_reject_fractional_shapes_and_report_unknown_blocks():
    for kwargs in ({"size": 1.5}, {"num_categories": 2.5}):
        with pytest.raises(ValueError):
            ActionBlock("invalid", **kwargs)
    spec = ActionSpec.of(ActionBlock.continuous("flight", 3))
    with pytest.raises(KeyError, match="unknown action block"):
        spec.categories(jnp.zeros(3), "missing")
