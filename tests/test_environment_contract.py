"""Regressions for cooperative returns, physics configuration and valid objectives."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import AeroJAXBVR, AeroJAXWVR, make_heuristic_match, with_heuristic_opponent
from tests.bvr_helpers import make_bvr_env, make_bvr_state
from tests.helpers import make_env, make_state
from tests.test_waypoint_env import add_waypoint_state, make_waypoint_env


@pytest.mark.parametrize("env_class", [AeroJAXWVR, AeroJAXBVR])
def test_already_dead_teammate_receives_later_team_win(env_class):
    factory, state_factory = (
        (make_env, make_state) if env_class is AeroJAXWVR else (make_bvr_env, make_bvr_state)
    )
    env = factory(
        n_agents=3,
        per_agent_team=jnp.array([0, 0, 1]),
        reward_game_won=5,
        reward_defeat_one_opponent=2,
        divide_reward_by_team_size=True,
        episode_ends_one_team_dead=True,
    )
    state = state_factory(
        env, x=[5, 10, -1], y=[5, 10, 15], z=[5, 6, 7], alive=[0, 1, 1], health=[0, 1, 1]
    )
    observation, updated, reward, aircraft_dones, done = jax.jit(env.step)(
        state, jnp.ones((3, env.action_dim)), jax.random.PRNGKey(0)
    )
    assert bool(done)
    np.testing.assert_allclose(reward, [7, 7, -7])
    assert bool(aircraft_dones[0])
    np.testing.assert_array_equal(env.return_continuation(done), [0, 0, 0])
    np.testing.assert_array_equal(env.return_continuation(jnp.asarray(False)), [1, 1, 1])
    for name in (
        "x",
        "y",
        "z",
        "v",
        "vx",
        "vy",
        "vz",
        "heading",
        "roll",
        "pitch",
        "flight_path_angle",
        "angle_of_attack",
        "ail_cmd",
        "ele_cmd",
        "thr_cmd",
        "n",
    ):
        np.testing.assert_array_equal(updated[0][name][0], state[0][name][0])
    assert np.isfinite(observation).all()


def test_physics_model_changes_after_jit_raise_instead_of_using_stale_cache():
    env = make_env(n_agents=1, per_agent_team=jnp.array([0]))
    state = make_state(env, x=[5], y=[5], z=[5])[0]
    actions = jnp.ones((1, 3))
    compiled = jax.jit(env._step_agent_models)
    raw = compiled(state, actions)
    with pytest.raises(RuntimeError, match="frozen"):
        env.set_heuristic_model_team0(True)
    with pytest.raises(RuntimeError, match="frozen"):
        env.heuristic_model_team0 = True
    env.set_heuristic_model_team0(False)  # Reasserting the same static mode is safe.
    np.testing.assert_array_equal(compiled(state, actions)["heading"], raw["heading"])
    fresh = make_env(n_agents=1, per_agent_team=jnp.array([0]), heuristic_model_team0=True)
    scripted = jax.jit(fresh._step_agent_models)(state, actions)
    assert not np.allclose(scripted["heading"], raw["heading"])


def test_composition_cannot_change_another_matchs_physics_modes():
    env = make_bvr_env()
    opponent_env = with_heuristic_opponent(env)
    with pytest.raises(RuntimeError, match="frozen"):
        make_heuristic_match(env)
    assert not opponent_env.env.heuristic_model_team0
    assert opponent_env.env.heuristic_model_team1


def test_heuristic_climb_angle_uses_total_airspeed_and_reports_actual_load():
    env = make_env(n_agents=1, per_agent_team=jnp.array([0]))
    state = make_state(env, x=[5], y=[5], z=[5], speed=[300])[0]
    speed_action = 2 * (300 - env.v_min) / (env.v_max - env.v_min) - 1
    result = env._heuristic_step_agents(state, jnp.array([0, speed_action, 1]))
    expected = (1 - math.exp(-float(env.time_delta) / 0.9)) * math.asin(80 / 300)
    assert float(result["flight_path_angle"][0]) == pytest.approx(expected, abs=1e-6)
    fast = make_state(env, x=[5], y=[5], z=[5], speed=[env.v_max])[0]
    level_altitude = 2 * 5 / env.limits[2] - 1
    turning = env._heuristic_step_agents(fast, jnp.array([1, 1, level_altitude]))
    expected_load = math.sqrt(1 + (env.v_max * 0.8 / env.g) ** 2)
    assert float(turning["n"][0]) == pytest.approx(expected_load, rel=1e-5)
    assert turning["n"][0] > 12  # Kinematic setpoint model has no enforced 12g cap.


def _assert_free(locations, boxes):
    overlap = (
        (locations[..., None, 0] < boxes[..., 2])
        & (locations[..., None, 2] > boxes[..., 0])
        & (locations[..., None, 1] < boxes[..., 3])
        & (locations[..., None, 3] > boxes[..., 1])
        & (boxes[..., 2] > boxes[..., 0])
        & (boxes[..., 3] > boxes[..., 1])
    )
    assert not bool(jnp.any(overlap))


def test_waypoint_reset_sampling_and_checkpoint_respawn_avoid_obstacles():
    env = make_waypoint_env(maps="all")
    keys = jax.random.split(jax.random.PRNGKey(3), 256)
    _, states = jax.jit(jax.vmap(env.reset))(keys)
    locations = states[2]["location"]
    boxes = env._maps["boxes"][states[1]["map_idx"]]
    _assert_free(locations, boxes)
    assert bool(jnp.all(locations[:, :2] >= 0))
    assert bool(jnp.all(locations[:, 2:] <= jnp.asarray(env.limits[:2])))
    # Complete a safe hand-authored checkpoint on an actual obstacle map.
    env = make_waypoint_env(maps="center_block", n_agents=1, per_agent_team=jnp.array([0]))
    env.time_delta = 0
    state = add_waypoint_state(make_state(env, x=[1.5], y=[1.5], z=[5]), [1, 1, 2, 2])
    _, updated, reward, _, _ = jax.jit(env.step)(state, jnp.zeros((1, 3)), jax.random.PRNGKey(4))
    assert reward[0] == 10
    _assert_free(updated[2]["location"], env._maps["boxes"][0])


def test_waypoint_bounded_sampler_has_a_valid_fallback(monkeypatch):
    env = make_waypoint_env(maps="center_block")
    # Every proposal lands in the obstacle; fixed-cost fallback still succeeds.
    monkeypatch.setattr(jax.random, "uniform", lambda *args, **kwargs: jnp.full((16, 2), 10.0))
    waypoint = env._sample_waypoint_state(jax.random.PRNGKey(0))
    _assert_free(waypoint["location"], env._maps["boxes"][0])
    np.testing.assert_array_equal(waypoint["location"][:2], env._waypoint_fallbacks[0])


@pytest.mark.parametrize("size", [0, -1, float("nan"), 21])
def test_invalid_waypoint_size_fails_at_construction(size):
    with pytest.raises(ValueError, match="waypoint_size"):
        make_waypoint_env(waypoint_size=size)


def test_impossible_waypoint_placement_fails_at_construction():
    with pytest.raises(ValueError, match="No obstacle-free"):
        make_waypoint_env(maps="center_block", waypoint_size=20)
