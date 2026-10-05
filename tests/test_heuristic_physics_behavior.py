"""Behavioral regressions for the scripted-opponent setpoint flight model."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from aerojax.base_env import _wrap_pi
from tests.helpers import make_env, make_state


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


def test_dead_heuristic_aircraft_freezes_full_state_and_display_controls() -> None:
    """A dead scripted aircraft must be an absorbing state under any setpoint."""
    env = make_env(n_agents=1, per_agent_team=jnp.array([0], dtype=jnp.int32))
    state = make_state(
        env,
        x=[6.0],
        y=[7.0],
        z=[5.0],
        heading=[0.4],
        speed=[280.0],
        alive=[0.0],
        health=[0.0],
        flight_path_angle=[0.08],
        angle_of_attack=[0.03],
    )[0]
    state = {
        **state,
        "roll": jnp.asarray([0.2], dtype=jnp.float32),
        "pitch": jnp.asarray([0.11], dtype=jnp.float32),
        "ail_cmd": jnp.asarray([0.15], dtype=jnp.float32),
        "ele_cmd": jnp.asarray([-0.2], dtype=jnp.float32),
        "thr_cmd": jnp.asarray([0.35], dtype=jnp.float32),
        "n": jnp.asarray([1.3], dtype=jnp.float32),
    }
    stepped = env._heuristic_step_agents(state, jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float32))

    frozen = (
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
    )
    for field in frozen:
        np.testing.assert_array_equal(np.asarray(stepped[field]), np.asarray(state[field]))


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

    for _ in range(25):
        state = env._heuristic_step_agents(state, action)
        values = np.asarray(
            [
                state["x"][0],
                state["y"][0],
                state["z"][0],
                state["v"][0],
                state["heading"][0],
                state["flight_path_angle"][0],
                state["n"][0],
            ]
        )
        assert np.isfinite(values).all()
        assert env.v_min <= float(state["v"][0]) <= env.v_max
        assert 0.1 <= float(state["n"][0]) <= 12.0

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


def test_heuristic_long_rollout_preserves_velocity_and_attitude_invariants() -> None:
    """Aggressive changing setpoints must remain finite and kinematically self-consistent."""
    env = make_env(n_agents=1, per_agent_team=jnp.array([0], dtype=jnp.int32))
    state = make_state(
        env,
        x=[25.0],
        y=[25.0],
        z=[7.0],
        heading=[0.2],
        speed=[300.0],
    )[0]

    for t in range(160):
        previous = state
        action = jnp.asarray(
            [
                jnp.sin(0.17 * t),
                0.75 * jnp.cos(0.11 * t),
                0.70 * jnp.sin(0.07 * t),
            ],
            dtype=jnp.float32,
        )
        state = env._heuristic_step_agents(state, action)
        velocity_norm = jnp.sqrt(state["vx"] ** 2 + state["vy"] ** 2 + state["vz"] ** 2)
        np.testing.assert_allclose(
            np.asarray(velocity_norm), np.asarray(state["v"]), rtol=2e-5, atol=2e-3
        )
        np.testing.assert_allclose(
            np.asarray(state["x"] - previous["x"]),
            np.asarray(state["vx"] * env.time_delta * 0.001),
            rtol=2e-5,
            atol=2e-6,
        )
        np.testing.assert_allclose(
            np.asarray(state["y"] - previous["y"]),
            np.asarray(state["vy"] * env.time_delta * 0.001),
            rtol=2e-5,
            atol=2e-6,
        )
        np.testing.assert_allclose(
            np.asarray(state["z"] - previous["z"]),
            np.asarray(state["vz"] * env.time_delta * 0.001),
            rtol=2e-5,
            atol=2e-6,
        )
        assert env.v_min <= float(state["v"][0]) <= env.v_max
        assert (
            env.flight_path_angle_min
            <= float(state["flight_path_angle"][0])
            <= env.flight_path_angle_max
        )
        assert env.pitch_angle_min <= float(state["pitch"][0]) <= env.pitch_angle_max
        assert (
            env.angle_of_attack_min <= float(state["angle_of_attack"][0]) <= env.angle_of_attack_max
        )
        assert 0.1 <= float(state["n"][0]) <= 12.0


def test_mixed_200_aircraft_physics_dispatch_jits_with_heuristic_opponent() -> None:
    """Paper-scale mixed learned/scripted physics must compile and execute at 100v100."""
    n = 200
    teams = jnp.concatenate([jnp.zeros((100,), dtype=jnp.int32), jnp.ones((100,), dtype=jnp.int32)])
    env = make_env(
        n_agents=n,
        per_agent_team=teams,
        heuristic_model_team0=False,
        heuristic_model_team1=True,
    )
    idx = jnp.arange(n, dtype=jnp.float32)
    state = make_state(
        env,
        x=20.0 + 0.15 * idx,
        y=20.0 + 0.05 * (idx % 20),
        z=5.0 + 0.02 * (idx % 10),
        speed=280.0 + 0.2 * (idx % 30),
    )[0]
    actions = jnp.zeros((n, 3), dtype=jnp.float32)
    stepped = jax.jit(env._step_agent_models)(state, actions)
    jax.block_until_ready(stepped)

    assert stepped["x"].shape == (n,)
    for leaf in jax.tree_util.tree_leaves(stepped):
        arr = np.asarray(leaf)
        if np.issubdtype(arr.dtype, np.floating):
            assert np.isfinite(arr).all()
