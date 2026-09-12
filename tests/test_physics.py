"""Physics-model tests with hand-checkable control-response expectations."""

from __future__ import annotations

import jax.numpy as jnp

from tests.helpers import make_env, make_state


def test_learned_physics_throttle_roll_and_elevator_have_expected_signs():
    """Verify flight controls produce the expected one-step physics signs."""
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


def test_heuristic_physics_tracks_heading_altitude_and_speed_setpoints():
    """Verify heuristic physics tracks heading, altitude, and speed setpoints."""
    env = make_env(n_agents=1, per_agent_team=jnp.array([0], dtype=jnp.int32))
    state = make_state(env, x=[5.0], y=[5.0], z=[5.0], heading=[0.0], speed=[250.0])[0]

    stepped = env._heuristic_step_agents(
        state,
        jnp.array([0.5, 1.0, 1.0], dtype=jnp.float32),
        _max_thrust_unused=1.0,
    )

    assert stepped["heading"] > state["heading"]
    assert stepped["flight_path_angle"] > state["flight_path_angle"]
    assert stepped["z"] > state["z"]
    assert stepped["v"] > state["v"]
    assert 0.0 <= stepped["thr_cmd"] <= 1.0


def test_dead_agent_full_dynamic_state_is_frozen():
    """Verify dead learned-control aircraft are fully absorbing under later actions."""
    env = make_env(n_agents=2, per_agent_team=jnp.array([0, 1], dtype=jnp.int32))
    state = make_state(
        env,
        x=[5.0, 10.0],
        y=[5.0, 10.0],
        z=[5.0, 5.0],
        alive=[0.0, 1.0],
        health=[0.0, 1.0],
    )
    per_agent = {
        **state[0],
        "ail_cmd": state[0]["ail_cmd"].at[0].set(-0.35),
        "ele_cmd": state[0]["ele_cmd"].at[0].set(0.25),
        "thr_cmd": state[0]["thr_cmd"].at[0].set(-0.15),
        "n": state[0]["n"].at[0].set(1.45),
    }
    state = (per_agent, state[1])
    actions = jnp.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], dtype=jnp.float32)

    _, next_state, reward, _, _ = env.step(state, actions, jnp.array([0, 123], dtype=jnp.uint32))
    old_agent_state = state[0]
    new_agent_state = next_state[0]

    frozen_fields = [
        "x",
        "y",
        "z",
        "v",
        "heading",
        "roll",
        "pitch",
        "flight_path_angle",
        "angle_of_attack",
        "vx",
        "vy",
        "vz",
        "ail_cmd",
        "ele_cmd",
        "thr_cmd",
        "n",
    ]
    for field in frozen_fields:
        assert new_agent_state[field][0] == old_agent_state[field][0]
    assert reward[0] == 0.0
