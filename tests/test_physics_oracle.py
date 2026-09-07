"""High-confidence tests for the learned AeroJAX flight model.

These tests are intentionally more mathematical than the basic smoke tests. They
check exact one-step equations under a simple state, long-rollout invariants, and
model-dispatch contracts for mixed learned/heuristic teams.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from aerojax.base_env import _normalize, _wrap_pi
from tests.helpers import make_env, make_state


def _learned_physics_oracle(env, state, action, max_thrust=1.0):
    """Independent one-step oracle for ``AeroJAXWVR._step_agents``.

    The oracle duplicates the public equations using only JAX primitives and
    environment constants. It deliberately does not call ``_step_agents``.
    """
    x, y, z = state["x"], state["y"], state["z"]
    v = state["v"]
    heading = state["heading"]
    roll = state["roll"]
    pitch = state["pitch"]
    alive = state["alive"]
    vx, vy, vz = state["vx"], state["vy"], state["vz"]

    action_clipped = jnp.clip(action, -1.0, 1.0)
    aileron_cmd = action_clipped[..., 0]
    elevator_cmd = action_clipped[..., 1]
    throttle_cmd = action_clipped[..., 2]

    roll_rate_cmd = aileron_cmd * env.roll_rate_max
    speed_fraction = jnp.clip((v - env.v_min) / (env.v_max - env.v_min), 0.0, 1.0)
    aoa_rate_gain = 0.85 + 0.15 * speed_fraction
    aoa_rate_cmd = elevator_cmd * env.angle_of_attack_rate_max * aoa_rate_gain
    thrust_fraction = 0.5 * (throttle_cmd + 1.0)

    roll_next = _wrap_pi(roll + roll_rate_cmd * env.time_delta)
    roll_next = jnp.clip(roll_next, -env.roll_cmd_max, env.roll_cmd_max)

    thrust_acceleration = thrust_fraction * env.accel_rate * max_thrust
    parasitic_drag_acceleration = env.parasitic_drag * jnp.maximum(v - env.v_min, 0.0)
    load_factor = jnp.clip(1.0 / jnp.maximum(jnp.cos(roll_next), 0.15), 0.1, 12.0)
    induced_drag_acceleration = env.induced_drag_factor * jnp.maximum(load_factor - 1.0, 0.0)

    velocity_vector = jnp.stack([vx, vy, vz], axis=-1)
    velocity_magnitude = jnp.linalg.norm(velocity_vector, axis=-1)
    velocity_dir_z = jnp.where(
        velocity_magnitude > 1e-6,
        velocity_vector[..., 2] / velocity_magnitude,
        jnp.sin(pitch),
    )
    gravity_acceleration = -(env.gravity_energy_scale * env.g) * velocity_dir_z
    v_next = jnp.clip(
        v
        + (
            thrust_acceleration
            - parasitic_drag_acceleration
            - induced_drag_acceleration
            + gravity_acceleration
        )
        * env.time_delta,
        env.v_min,
        env.v_max,
    )

    v_safe = jnp.maximum(v_next, 1.0)
    heading_rate = -env.turn_gain * env.g * jnp.tan(roll_next) / v_safe
    heading_rate = jnp.clip(heading_rate, -env.max_yaw_rate, env.max_yaw_rate)
    heading_next = _wrap_pi(heading + heading_rate * env.time_delta)

    cos_pitch_fallback = jnp.cos(pitch)
    sin_pitch_fallback = jnp.sin(pitch)
    cos_heading_next = jnp.cos(heading_next)
    sin_heading_next = jnp.sin(heading_next)
    forward_fallback = jnp.stack(
        [
            cos_pitch_fallback * cos_heading_next,
            cos_pitch_fallback * sin_heading_next,
            sin_pitch_fallback,
        ],
        axis=-1,
    )
    velocity_dir = jnp.where(
        velocity_magnitude[..., None] > 1e-3,
        velocity_vector / (velocity_magnitude[..., None] + 1e-8),
        forward_fallback,
    )
    gravity_magnitude = env.gravity_dir_scale * env.g * env.time_delta / v_safe
    velocity_dir = _normalize(
        velocity_dir + gravity_magnitude[..., None] * jnp.array([0.0, 0.0, -1.0])
    )

    velocity_horizontal_norm = jnp.linalg.norm(velocity_dir[..., :2], axis=-1)
    velocity_track = jnp.where(
        velocity_horizontal_norm > 1e-6,
        jnp.arctan2(velocity_dir[..., 1], velocity_dir[..., 0]),
        heading_next,
    )
    flight_path_angle_clamped = jnp.clip(
        jnp.arcsin(jnp.clip(velocity_dir[..., 2], -1.0, 1.0)),
        env.flight_path_angle_min,
        env.flight_path_angle_max,
    )
    velocity_dir = jnp.stack(
        [
            jnp.cos(flight_path_angle_clamped) * jnp.cos(velocity_track),
            jnp.cos(flight_path_angle_clamped) * jnp.sin(velocity_track),
            jnp.sin(flight_path_angle_clamped),
        ],
        axis=-1,
    )

    angle_of_attack_current = jnp.clip(
        _wrap_pi(pitch - flight_path_angle_clamped),
        env.angle_of_attack_min,
        env.angle_of_attack_max,
    )
    angle_of_attack_next = jnp.clip(
        angle_of_attack_current + aoa_rate_cmd * env.time_delta,
        env.angle_of_attack_min,
        env.angle_of_attack_max,
    )
    pitch_next = jnp.clip(
        flight_path_angle_clamped + angle_of_attack_next,
        env.pitch_angle_min,
        env.pitch_angle_max,
    )
    pitch_next = jnp.clip(pitch_next, -jnp.deg2rad(89.5), jnp.deg2rad(89.5))

    forward_vector = jnp.stack(
        [
            jnp.cos(pitch_next) * jnp.cos(heading_next),
            jnp.cos(pitch_next) * jnp.sin(heading_next),
            jnp.sin(pitch_next),
        ],
        axis=-1,
    )
    alignment_blend = 1.0 - jnp.exp(-env.align_rate * env.time_delta)
    velocity_dir = _normalize(velocity_dir + alignment_blend * (forward_vector - velocity_dir))

    dot_product = jnp.clip(jnp.sum(forward_vector * velocity_dir, axis=-1), -1.0, 1.0)
    misalignment_angle = jnp.arccos(dot_product)
    max_allowed_angle = env.max_nose_vel_angle
    needs_clamping = misalignment_angle > max_allowed_angle
    misalignment_safe = jnp.maximum(misalignment_angle, 1e-6)
    sin_misalignment = jnp.sin(misalignment_safe)
    fraction = max_allowed_angle / misalignment_safe
    weight_nose = jnp.sin((1.0 - fraction) * misalignment_safe) / (sin_misalignment + 1e-8)
    weight_velocity = jnp.sin(fraction * misalignment_safe) / (sin_misalignment + 1e-8)
    velocity_dir_clamped = _normalize(
        weight_nose[..., None] * forward_vector + weight_velocity[..., None] * velocity_dir
    )
    velocity_dir = jnp.where(needs_clamping[..., None], velocity_dir_clamped, velocity_dir)

    velocity_horizontal_norm2 = jnp.linalg.norm(velocity_dir[..., :2], axis=-1)
    velocity_track2 = jnp.where(
        velocity_horizontal_norm2 > 1e-6,
        jnp.arctan2(velocity_dir[..., 1], velocity_dir[..., 0]),
        heading_next,
    )
    flight_path_angle_clamped2 = jnp.clip(
        jnp.arcsin(jnp.clip(velocity_dir[..., 2], -1.0, 1.0)),
        env.flight_path_angle_min,
        env.flight_path_angle_max,
    )
    velocity_dir = jnp.stack(
        [
            jnp.cos(flight_path_angle_clamped2) * jnp.cos(velocity_track2),
            jnp.cos(flight_path_angle_clamped2) * jnp.sin(velocity_track2),
            jnp.sin(flight_path_angle_clamped2),
        ],
        axis=-1,
    )

    pitch_next = jnp.clip(
        flight_path_angle_clamped2 + angle_of_attack_next,
        env.pitch_angle_min,
        env.pitch_angle_max,
    )
    pitch_next = jnp.clip(pitch_next, -jnp.deg2rad(89.5), jnp.deg2rad(89.5))

    heading_track_blend = 1.0 - jnp.exp(-env.hdg_track_rate * env.time_delta)
    heading_next = jnp.where(
        velocity_horizontal_norm2 > 1e-6,
        _wrap_pi(heading_next + heading_track_blend * _wrap_pi(velocity_track2 - heading_next)),
        heading_next,
    )

    forward_vector_final = jnp.stack(
        [
            jnp.cos(pitch_next) * jnp.cos(heading_next),
            jnp.cos(pitch_next) * jnp.sin(heading_next),
            jnp.sin(pitch_next),
        ],
        axis=-1,
    )
    dot_product_final = jnp.clip(jnp.sum(forward_vector_final * velocity_dir, axis=-1), -1.0, 1.0)
    misalignment_angle_final = jnp.arccos(dot_product_final)
    needs_clamping_final = misalignment_angle_final > max_allowed_angle
    misalignment_safe_final = jnp.maximum(misalignment_angle_final, 1e-6)
    sin_misalignment_final = jnp.sin(misalignment_safe_final)
    fraction_final = max_allowed_angle / misalignment_safe_final
    weight_nose_final = jnp.sin((1.0 - fraction_final) * misalignment_safe_final) / (
        sin_misalignment_final + 1e-8
    )
    weight_velocity_final = jnp.sin(fraction_final * misalignment_safe_final) / (
        sin_misalignment_final + 1e-8
    )
    velocity_dir_clamped_final = _normalize(
        weight_nose_final[..., None] * forward_vector_final
        + weight_velocity_final[..., None] * velocity_dir
    )
    velocity_dir = jnp.where(
        needs_clamping_final[..., None], velocity_dir_clamped_final, velocity_dir
    )

    velocity_vector_next = v_next[..., None] * velocity_dir
    vx_next, vy_next, vz_next = (
        velocity_vector_next[..., 0],
        velocity_vector_next[..., 1],
        velocity_vector_next[..., 2],
    )
    x_next = x + vx_next * env.time_delta * 0.001
    y_next = y + vy_next * env.time_delta * 0.001
    z_next = z + vz_next * env.time_delta * 0.001
    flight_path_angle_next = jnp.arcsin(jnp.clip(vz_next / jnp.maximum(v_next, 1e-6), -1.0, 1.0))
    angle_of_attack_next = _wrap_pi(pitch_next - flight_path_angle_next)

    return {
        "x": alive * x_next + (1.0 - alive) * x,
        "y": alive * y_next + (1.0 - alive) * y,
        "z": alive * z_next + (1.0 - alive) * z,
        "v": alive * v_next + (1.0 - alive) * v,
        "vx": alive * vx_next + (1.0 - alive) * vx,
        "vy": alive * vy_next + (1.0 - alive) * vy,
        "vz": alive * vz_next + (1.0 - alive) * vz,
        "heading": alive * heading_next + (1.0 - alive) * heading,
        "roll": alive * roll_next + (1.0 - alive) * roll,
        "pitch": alive * pitch_next + (1.0 - alive) * pitch,
        "flight_path_angle": alive * flight_path_angle_next
        + (1.0 - alive) * state["flight_path_angle"],
        "angle_of_attack": alive * angle_of_attack_next + (1.0 - alive) * state["angle_of_attack"],
        "n": alive * load_factor + (1.0 - alive) * state["n"],
    }


def test_learned_physics_one_step_matches_independent_oracle():
    """Verify learned aircraft physics matches the independent one-step oracle."""
    env = make_env(n_agents=1, per_agent_team=jnp.array([0], dtype=jnp.int32))
    state = make_state(
        env,
        x=[6.0],
        y=[7.0],
        z=[5.5],
        heading=[0.35],
        speed=[310.0],
        flight_path_angle=[0.04],
        angle_of_attack=[0.03],
    )[0]
    state = {**state, "roll": jnp.array([0.12], dtype=jnp.float32)}
    action = jnp.array([0.25, -0.4, 0.8], dtype=jnp.float32)

    actual = env._step_agents(state, action, max_thrust=1.3)
    expected = _learned_physics_oracle(env, state, action, max_thrust=1.3)

    for key in expected:
        np.testing.assert_allclose(
            np.asarray(actual[key]), np.asarray(expected[key]), rtol=2e-5, atol=2e-5
        )


def test_learned_physics_long_rollout_preserves_core_invariants():
    """Verify long learned-physics rollouts preserve core invariants."""
    env = make_env(n_agents=1, per_agent_team=jnp.array([0], dtype=jnp.int32))
    state = make_state(env, x=[10.0], y=[10.0], z=[7.0], heading=[0.2], speed=[300.0])[0]
    actions = [
        jnp.array([0.7, 0.4, 0.8], dtype=jnp.float32),
        jnp.array([-0.6, -0.3, -0.2], dtype=jnp.float32),
        jnp.array([0.2, 0.9, 0.4], dtype=jnp.float32),
        jnp.array([0.0, -0.8, 1.0], dtype=jnp.float32),
    ]

    for i in range(200):
        state = env._step_agents(state, actions[i % len(actions)], max_thrust=1.0)
        velocity_norm = jnp.sqrt(state["vx"] ** 2 + state["vy"] ** 2 + state["vz"] ** 2)
        assert jnp.all(
            jnp.isfinite(
                jnp.array([state[k][0] for k in ["x", "y", "z", "v", "heading", "roll", "pitch"]])
            )
        )
        assert env.v_min <= state["v"][0] <= env.v_max
        assert -env.roll_cmd_max - 1e-5 <= state["roll"][0] <= env.roll_cmd_max + 1e-5
        assert env.pitch_angle_min - 1e-5 <= state["pitch"][0] <= env.pitch_angle_max + 1e-5
        assert (
            env.flight_path_angle_min - 1e-5
            <= state["flight_path_angle"][0]
            <= env.flight_path_angle_max + 1e-5
        )
        assert (
            env.angle_of_attack_min - 1e-5
            <= state["angle_of_attack"][0]
            <= env.angle_of_attack_max + 1e-5
        )
        np.testing.assert_allclose(
            np.asarray(velocity_norm), np.asarray(state["v"]), rtol=2e-5, atol=2e-3
        )


def test_mixed_team_physics_dispatch_uses_configured_model_per_team():
    """Verify per-team physics dispatch uses the configured model."""
    env = make_env(
        n_agents=2,
        per_agent_team=jnp.array([0, 1], dtype=jnp.int32),
        heuristic_model_team0=True,
        heuristic_model_team1=False,
    )
    state = make_state(env, x=[5.0, 7.0], y=[5.0, 7.0], z=[5.0, 5.0], speed=[250.0, 250.0])[0]
    actions = jnp.array([[0.5, 1.0, 1.0], [1.0, 0.0, 0.0]], dtype=jnp.float32)

    next_state = env._step_agent_models(state, actions)

    # Team 0 uses heuristic setpoint controls: action[0] is a positive heading setpoint.
    assert next_state["heading"][0] > state["heading"][0]
    assert next_state["z"][0] > state["z"][0]
    # Team 1 uses learned controls: action[0] is aileron and directly changes roll.
    assert next_state["roll"][1] > state["roll"][1]
