"""BVR missile point-mass physics and lofting-relevant energy tests."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from tests.bvr_helpers import make_bvr_env, make_bvr_state


def _speed(state, idx: int) -> jnp.ndarray:
    """Compute scalar missile speed from velocity components."""
    return jnp.sqrt(
        state["missile_vx"][idx] ** 2
        + state["missile_vy"][idx] ** 2
        + state["missile_vz"][idx] ** 2
    )


def test_motor_burn_accelerates_missile_and_depletes_fuel():
    """Verify motor burn accelerates the missile and consumes fuel."""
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
        "missile_fuel": bvr_state["missile_fuel"].at[0].set(1.0),
    }

    stepped_state, _, _ = env._step_missiles(bvr_state, agent_state)

    assert _speed(stepped_state, 0) > _speed(bvr_state, 0)
    np.testing.assert_allclose(
        float(stepped_state["missile_fuel"][0]), 1.0 - env.time_delta, atol=1e-6
    )


def test_coast_phase_has_no_motor_acceleration():
    """Verify coast phase removes motor thrust while gravity still acts."""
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
        "missile_fuel": bvr_state["missile_fuel"].at[0].set(0.0),
    }

    stepped_state, _, _ = env._step_missiles(bvr_state, agent_state)

    np.testing.assert_allclose(float(stepped_state["missile_vx"][0]), 500.0, atol=1e-5)
    assert stepped_state["missile_vz"][0] < 0.0  # Gravity still bends coast trajectory down.


def test_missile_speed_cap_is_enforced():
    """Verify missile velocity is clipped by the configured speed cap."""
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
    """Verify pursuit guidance respects the lateral acceleration cap."""
    env = make_bvr_env(
        missile_motor_accel=0.0,
        missile_guidance_gain=100.0,
        missile_drag_k=0.0,
        missile_max_lateral_g=5.0,
        missile_max_speed=2000.0,
    )
    state = make_bvr_state(env, x=[10.0, 10.0], y=[10.0, 90.0], z=[10.0, 10.0])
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


def test_lofted_high_altitude_shot_flies_farther_in_controlled_coast():
    """Verify lofted high-altitude shots retain more range in a controlled coast."""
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
