"""BVR missile point-mass physics and lofting-relevant energy tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.bvr_helpers import make_bvr_env, make_bvr_state


def _speed(state, idx: int) -> jnp.ndarray:
    """Compute scalar missile speed from velocity components."""
    return jnp.sqrt(
        state["missile_vx"][idx] ** 2
        + state["missile_vy"][idx] ** 2
        + state["missile_vz"][idx] ** 2
    )


@pytest.mark.parametrize("fuel", [0.0, 0.025, 1.0])
def test_motor_burn_accelerates_missile_and_depletes_fuel(fuel):
    env = make_bvr_env(
        missile_motor_accel=100.0,
        missile_guidance_gain=0.0,
        missile_drag_k=0.0,
        missile_max_speed=2000.0,
    )
    state = make_bvr_state(env, x=[10.0, 90.0], y=[10.0, 10.0], z=[10.0, 10.0])
    agent_state, _, bvr_state = state
    bvr_state = {
        **bvr_state,
        "missile_x": bvr_state["missile_x"].at[0].set(10.0),
        "missile_y": bvr_state["missile_y"].at[0].set(10.0),
        "missile_z": bvr_state["missile_z"].at[0].set(10.0),
        "missile_vx": bvr_state["missile_vx"].at[0].set(500.0),
        "missile_alive": bvr_state["missile_alive"].at[0].set(True),
        "missile_spent": bvr_state["missile_spent"].at[0].set(True),
        "missile_target": bvr_state["missile_target"].at[0].set(1),
        "missile_fuel": bvr_state["missile_fuel"].at[0].set(fuel),
    }

    stepped_state, _, _ = env._step_missiles(bvr_state, agent_state)

    np.testing.assert_allclose(
        stepped_state["missile_vx"][0], 500.0 + 100.0 * min(fuel, env.time_delta), atol=1e-5
    )
    np.testing.assert_allclose(stepped_state["missile_vz"][0], -env.g * env.time_delta, atol=1e-6)
    np.testing.assert_allclose(
        float(stepped_state["missile_fuel"][0]), max(fuel - env.time_delta, 0.0), atol=1e-6
    )


def test_missile_speed_cap_is_enforced():
    env = make_bvr_env(
        missile_motor_accel=500.0,
        missile_guidance_gain=0.0,
        missile_drag_k=0.0,
        missile_max_speed=600.0,
    )
    state = make_bvr_state(env, x=[10.0, 90.0], y=[10.0, 10.0], z=[10.0, 10.0])
    agent_state, _, bvr_state = state
    bvr_state = {
        **bvr_state,
        "missile_x": bvr_state["missile_x"].at[0].set(10.0),
        "missile_y": bvr_state["missile_y"].at[0].set(10.0),
        "missile_z": bvr_state["missile_z"].at[0].set(10.0),
        "missile_vx": bvr_state["missile_vx"].at[0].set(900.0),
        "missile_alive": bvr_state["missile_alive"].at[0].set(True),
        "missile_spent": bvr_state["missile_spent"].at[0].set(True),
        "missile_target": bvr_state["missile_target"].at[0].set(1),
        "missile_fuel": bvr_state["missile_fuel"].at[0].set(1.0),
    }

    stepped_state, _, _ = env._step_missiles(bvr_state, agent_state)

    assert _speed(stepped_state, 0) <= env.missile_max_speed + 1e-4


def test_guidance_turn_acceleration_is_capped():
    env = make_bvr_env(
        missile_motor_accel=0.0,
        missile_guidance_gain=100.0,
        missile_drag_k=0.0,
        missile_max_lateral_g=5.0,
        missile_max_speed=2000.0,
    )
    state = make_bvr_state(env, x=[10.0, 90.0], y=[10.0, 90.0], z=[10.0, 10.0])
    agent_state, _, bvr_state = state
    bvr_state = {
        **bvr_state,
        "missile_x": bvr_state["missile_x"].at[0].set(10.0),
        "missile_y": bvr_state["missile_y"].at[0].set(10.0),
        "missile_z": bvr_state["missile_z"].at[0].set(10.0),
        "missile_vx": bvr_state["missile_vx"].at[0].set(800.0),
        "missile_alive": bvr_state["missile_alive"].at[0].set(True),
        "missile_spent": bvr_state["missile_spent"].at[0].set(True),
        "missile_target": bvr_state["missile_target"].at[0].set(1),
    }

    stepped_state, _, _ = env._step_missiles(bvr_state, agent_state)
    delta_v = jnp.array(
        [
            stepped_state["missile_vx"][0] - bvr_state["missile_vx"][0],
            stepped_state["missile_vy"][0] - bvr_state["missile_vy"][0],
        ]
    )
    lateral_delta_v = jnp.linalg.norm(delta_v)

    assert lateral_delta_v <= env.missile_max_lateral_accel * env.time_delta + 1e-4
    assert stepped_state["missile_vy"][0] > 0.0
    # Steering is perpendicular to initial velocity; it must not add axial thrust.
    np.testing.assert_allclose(stepped_state["missile_vx"][0], 800.0, atol=1e-5)


@pytest.mark.parametrize("offset", [(0.0, 20.0, 0.0), (0.0, 0.0, 10.0), (-20.0, 5.0, 0.0)])
def test_seeker_coasts_when_blind_and_reacquires_only_before_timeout(offset):
    env = make_bvr_env(
        missile_motor_accel=0.0,
        missile_drag_k=0.0,
        missile_seeker_loss_time=0.25,
    )
    aircraft, _, missiles = make_bvr_state(env, x=[40.0, 60.0], y=[40.0, 45.0], z=[5.0, 5.0])
    missiles = {
        **missiles,
        "missile_x": missiles["missile_x"].at[0].set(40.0),
        "missile_y": missiles["missile_y"].at[0].set(40.0),
        "missile_z": missiles["missile_z"].at[0].set(5.0),
        "missile_vx": missiles["missile_vx"].at[0].set(600.0),
        "missile_alive": missiles["missile_alive"].at[0].set(True),
        "missile_target": missiles["missile_target"].at[0].set(1),
    }
    step = jax.jit(env._step_missiles)
    visible, _, _ = step(missiles, aircraft)
    assert visible["missile_vy"][0] > 0.0

    blind_aircraft = {
        **aircraft,
        "x": aircraft["x"].at[1].set(40.0 + offset[0]),
        "y": aircraft["y"].at[1].set(40.0 + offset[1]),
        "z": aircraft["z"].at[1].set(5.0 + offset[2]),
        "vy": aircraft["vy"].at[1].set(400.0),
    }
    blind, hits, misses = step(missiles, blind_aircraft)
    np.testing.assert_allclose(
        [blind["missile_vx"][0], blind["missile_vy"][0], blind["missile_vz"][0]],
        [600.0, 0.0, -env.g * env.time_delta],
        atol=1e-5,
    )
    assert blind["missile_alive"][0]
    assert not jnp.any(hits)
    assert not jnp.any(misses)
    recovered, _, _ = step(blind, aircraft)
    assert recovered["missile_vy"][0] > 0.0
    assert recovered["missile_seeker_lost_time"][0] == 0.0

    # Three 0.1 s blind steps exhaust a 0.25 s budget; visibility cannot restore guidance.
    expired, _, _ = step(blind, blind_aircraft)
    expired, _, _ = step(expired, blind_aircraft)
    assert expired["missile_seeker_lost_time"][0] == env.missile_seeker_loss_time
    lost, _, _ = step(expired, aircraft)
    assert lost["missile_alive"][0]
    np.testing.assert_allclose(lost["missile_vy"][0], 0.0, atol=1e-6)
    np.testing.assert_allclose(
        lost["missile_vz"][0], expired["missile_vz"][0] - env.g * env.time_delta, atol=1e-5
    )


def test_lofted_high_altitude_shot_flies_farther_in_controlled_coast():
    env = make_bvr_env(
        missile_motor_accel=0.0,
        missile_guidance_gain=0.0,
        missile_drag_k=1.0e-4,
        missile_max_speed=2000.0,
        missile_max_flight_time=100.0,
        limit_x=200.0,
        limit_y=100.0,
        limit_z=40.0,
    )
    state = make_bvr_state(
        env,
        x=[10.0, 180.0],
        y=[10.0, 10.0],
        z=[10.0, 10.0],
        speed=[300.0, 300.0],
    )
    agent_state, _, bvr_state = state
    bvr_state = {
        **bvr_state,
        "missile_x": jnp.array([10.0, 10.0, 0.0, 0.0], dtype=jnp.float32),
        "missile_y": jnp.array([10.0, 10.0, 0.0, 0.0], dtype=jnp.float32),
        "missile_z": jnp.array([2.0, 18.0, 0.0, 0.0], dtype=jnp.float32),
        "missile_vx": jnp.array([800.0, 800.0, 0.0, 0.0], dtype=jnp.float32),
        "missile_vy": jnp.zeros(4, dtype=jnp.float32),
        "missile_vz": jnp.array([0.0, 200.0, 0.0, 0.0], dtype=jnp.float32),
        "missile_alive": jnp.array([True, True, False, False]),
        "missile_spent": jnp.array([True, True, False, False]),
        "missile_target": jnp.array([1, 1, 0, 0], dtype=jnp.int32),
    }

    for _ in range(20):
        bvr_state, _, _ = env._step_missiles(bvr_state, agent_state)

    assert bvr_state["missile_x"][1] > bvr_state["missile_x"][0]
    assert _speed(bvr_state, 1) > _speed(bvr_state, 0)
