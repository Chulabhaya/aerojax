"""Independent flight invariants and hand-checkable control responses."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax.base_env import _limit_nose_angle, _wrap_pi
from tests.helpers import make_env, make_state


def test_learned_physics_throttle_roll_and_elevator_have_expected_signs():
    env = make_env(n_agents=1, per_agent_team=jnp.array([0], dtype=jnp.int32))
    state = make_state(env, x=[5.0], y=[5.0], z=[5.0])[0]

    full_throttle = env._step_agents(
        state, jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32), max_thrust=1.0
    )
    idle_throttle = env._step_agents(
        state, jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32), max_thrust=1.0
    )
    roll_right = env._step_agents(
        state, jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32), max_thrust=1.0
    )
    pull_up = env._step_agents(state, jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32), max_thrust=1.0)

    assert full_throttle["v"] > state["v"]
    assert idle_throttle["v"] < state["v"]
    assert roll_right["roll"] > state["roll"]
    assert pull_up["angle_of_attack"] > state["angle_of_attack"]
    assert pull_up["pitch"] > state["pitch"]


def _speed_action(env, speed: float) -> float:
    return float(2.0 * (speed - env.v_min) / (env.v_max - env.v_min) - 1.0)


def _altitude_action(env, altitude: float) -> float:
    return float(2.0 * altitude / env.z_max - 1.0)


def test_heuristic_climb_conversion_uses_total_airspeed() -> None:
    """Altitude control converts its vertical-speed command using w = V sin(gamma)."""
    env = make_env(n_agents=1, per_agent_team=jnp.array([0], dtype=jnp.int32))
    state = make_state(env, x=[10.0], y=[10.0], z=[6.0], heading=[0.0], speed=[150.0])[0]
    blend = 1.0 - np.exp(-env.time_delta / 0.9)
    for target in (4.0, 8.0):
        action = jnp.asarray([0.0, _speed_action(env, 150.0), _altitude_action(env, target)])
        stepped = env._heuristic_step_agents(state, action)
        desired_vertical_speed = np.clip(1600.0 * (target - 6.0), -80.0, 80.0)
        expected_gamma = blend * np.arcsin(desired_vertical_speed / 150.0)
        np.testing.assert_allclose(stepped["flight_path_angle"], expected_gamma, atol=1e-6)


def test_heuristic_bank_matches_learned_turn_sign_without_changing_setpoint_turn() -> None:
    """Both models report negative bank for a positive heading change."""
    env = make_env(n_agents=1, per_agent_team=jnp.array([0], dtype=jnp.int32))
    state = make_state(env, x=[10.0], y=[10.0], z=[6.0], heading=[0.0], speed=[300.0])[0]
    for direction in (-1.0, 1.0):
        target = direction * 0.1
        action = jnp.asarray(
            [target / jnp.pi, _speed_action(env, 300.0), _altitude_action(env, 6.0)]
        )
        heuristic = env._heuristic_step_agents(state, action)
        np.testing.assert_allclose(heuristic["heading"], 1.2 * target * env.time_delta, atol=1e-6)
        assert float(heuristic["roll"][0]) * direction < 0.0
        assert float(heuristic["ail_cmd"][0]) * direction < 0.0
        learned = env._step_agents(state, jnp.asarray([-direction * 0.01, 0.0, 0.0]), 1.0)
        assert float(learned["roll"][0]) * direction < 0.0
        assert float(_wrap_pi(learned["heading"][0])) * direction > 0.0


def test_heuristic_autopilot_reduces_heading_speed_and_altitude_errors() -> None:
    """Repeated setpoint tracking must move all three controlled quantities toward target."""
    env = make_env(n_agents=1, per_agent_team=jnp.array([0], dtype=jnp.int32))
    state = make_state(
        env,
        x=[20.0],
        y=[20.0],
        z=[4.0],
        heading=[-1.0],
        speed=[230.0],
    )[0]
    heading_target = 0.55 * jnp.pi
    speed_target = 390.0
    altitude_target = 8.0
    action = jnp.asarray(
        [
            heading_target / jnp.pi,
            _speed_action(env, speed_target),
            _altitude_action(env, altitude_target),
        ],
        dtype=jnp.float32,
    )
    initial_heading_error = abs(float(_wrap_pi(heading_target - state["heading"][0])))
    initial_speed_error = abs(speed_target - float(state["v"][0]))
    initial_altitude_error = abs(altitude_target - float(state["z"][0]))

    state = jax.jit(
        lambda s: jax.lax.fori_loop(
            0, 25, lambda _, current: env._heuristic_step_agents(current, action), s
        )
    )(state)

    assert abs(float(_wrap_pi(heading_target - state["heading"][0]))) < initial_heading_error
    assert abs(speed_target - float(state["v"][0])) < initial_speed_error
    assert abs(altitude_target - float(state["z"][0])) < initial_altitude_error


def test_heuristic_heading_controller_takes_shortest_path_across_pi_wrap() -> None:
    """A +179 to -179 degree command must turn two degrees through the wrap, not 358."""
    env = make_env(n_agents=1, per_agent_team=jnp.array([0], dtype=jnp.int32))
    start = jnp.deg2rad(179.0)
    target = jnp.deg2rad(-179.0)
    state = make_state(
        env,
        x=[10.0],
        y=[10.0],
        z=[6.0],
        heading=[start],
        speed=[300.0],
    )[0]
    action = jnp.asarray(
        [target / jnp.pi, _speed_action(env, 300.0), _altitude_action(env, 6.0)],
        dtype=jnp.float32,
    )
    before = float(_wrap_pi(target - start))
    stepped = env._heuristic_step_agents(state, action)
    delta = float(_wrap_pi(stepped["heading"][0] - start))
    after = float(_wrap_pi(target - stepped["heading"][0]))

    assert before > 0.0
    assert delta > 0.0
    assert abs(after) < abs(before)
    assert abs(delta) <= 0.8 * env.time_delta + 1e-6


@pytest.mark.parametrize("heuristic", [False, True])
def test_dead_aircraft_freezes_all_dynamic_fields_and_receives_no_reward(heuristic):
    env = make_env(heuristic_model_team0=heuristic, heuristic_model_team1=heuristic)
    state, map_state = make_state(
        env, x=[5.0, 10.0], y=[5.0, 10.0], z=[5.0, 5.0], alive=[0.0, 1.0], health=[0.0, 1.0]
    )
    state = {
        **state,
        "ail_cmd": jnp.array([-0.35, 0.0]),
        "ele_cmd": jnp.array([0.25, 0.0]),
        "thr_cmd": jnp.array([-0.15, 0.0]),
        "n": jnp.array([1.45, 1.0]),
    }
    _, next_state, reward, *_ = env.step((state, map_state), jnp.ones((2, 3)), jax.random.key(2))
    for name in state.keys() - {"contact_ids", "contact_valid", "tracked_ids", "tracked"}:
        np.testing.assert_array_equal(next_state[0][name][0], state[name][0])
    assert reward[0] == 0.0


@pytest.mark.parametrize("heuristic", [False, True])
def test_random_control_rollout_preserves_kinematics_and_bounds(heuristic):
    n = 16
    env = make_env(n_agents=n, per_agent_team=jnp.zeros(n, dtype=jnp.int32))
    initial = make_state(
        env,
        x=jnp.full(n, 10.0),
        y=jnp.full(n, 10.0),
        z=jnp.full(n, 7.0),
        speed=jnp.linspace(env.v_min, env.v_max, n),
    )[0]
    actions = jax.random.uniform(jax.random.key(15), (256, n, 3), minval=-1.0, maxval=1.0)

    def advance(state, action):
        next_state = (
            env._v_heuristic_step_agents(state, action)
            if heuristic
            else env._v_step_agents(state, action, jnp.ones(n))
        )
        return next_state, next_state

    _, history = jax.jit(lambda s: jax.lax.scan(advance, s, actions))(initial)
    h = jax.tree.map(np.asarray, history)
    for value in h.values():
        assert np.isfinite(value).all()
    velocity = np.stack([h[k] for k in ("vx", "vy", "vz")], axis=-1)
    np.testing.assert_allclose(np.linalg.norm(velocity, axis=-1), h["v"], rtol=2e-5, atol=2e-3)
    for i, name in enumerate(("x", "y", "z")):
        positions = np.concatenate([np.asarray(initial[name])[None, :], h[name]])
        np.testing.assert_allclose(
            np.diff(positions, axis=0),
            velocity[..., i] * env.time_delta * 0.001,
            rtol=2e-5,
            atol=2e-6,
        )
    np.testing.assert_allclose(
        h["flight_path_angle"],
        np.arctan2(velocity[..., 2], np.linalg.norm(velocity[..., :2], axis=-1)),
        atol=2e-6,
    )
    np.testing.assert_allclose(h["angle_of_attack"], h["pitch"] - h["flight_path_angle"], atol=2e-6)
    for name, lower, upper in (
        ("v", env.v_min, env.v_max),
        ("flight_path_angle", env.flight_path_angle_min, env.flight_path_angle_max),
        ("angle_of_attack", env.angle_of_attack_min, env.angle_of_attack_max),
        ("pitch", env.pitch_angle_min, env.pitch_angle_max),
        ("thr_cmd", -1.0, 1.0),
        ("n", 0.1, 12.0),
    ):
        assert np.all(h[name] >= float(lower) - 2e-6)
        assert np.all(h[name] <= float(upper) + 2e-6)


@pytest.mark.parametrize("team0_heuristic", [False, True])
def test_mixed_dispatch_matches_each_model_and_jits_at_scale(team0_heuristic):
    n = 200
    teams = jnp.arange(n) % 2
    env = make_env(
        n_agents=n,
        per_agent_team=teams,
        heuristic_model_team0=team0_heuristic,
        heuristic_model_team1=not team0_heuristic,
    )
    state = make_state(env, x=jnp.full(n, 10.0), y=jnp.full(n, 10.0), z=jnp.full(n, 7.0))[0]
    actions = jax.random.uniform(jax.random.key(23), (n, 3), minval=-1.0, maxval=1.0)
    actual = jax.jit(env._step_agent_models)(state, actions)
    learned = env._v_step_agents(state, actions, env._per_agent_thrust)
    heuristic = env._v_heuristic_step_agents(state, actions)
    use_heuristic = (teams == 0) if team0_heuristic else (teams == 1)
    for name in ("x", "z", "roll", "heading", "v", "thr_cmd"):
        np.testing.assert_allclose(
            actual[name],
            jnp.where(use_heuristic, heuristic[name], learned[name]),
            rtol=2e-5,
            atol=2e-6,
        )


def test_nose_cone_limit_handles_opposite_direction_and_preserves_unit_length():
    nose = jnp.array([[1.0, 0.0, 0.0]] * 3)
    direction = jnp.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-0.8, 0.6, 0.0]])
    limit = jnp.deg2rad(115.0)
    result = jax.jit(_limit_nose_angle)(direction, nose, limit)
    np.testing.assert_allclose(jnp.linalg.norm(result, axis=-1), 1.0, atol=1e-6)
    assert np.all(np.sum(np.asarray(result * nose), axis=-1) >= float(jnp.cos(limit)) - 1e-6)
    np.testing.assert_array_equal(result[0], direction[0])
