"""Core BVR environment API and scenario tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from aerojax import AeroJAXBVR, make_scenario
from tests.bvr_helpers import make_bvr_env, set_head_on_state


def test_bvr_uses_explicit_target_action_and_three_part_state(key):
    """Verify BVR exposes explicit target/fire controls and a three-part state."""
    env = make_bvr_env()
    obs, state = env.reset(key)

    assert env.action_space.shape == (5,)
    assert env.action_dim == 5
    assert obs.shape == (env.n_agents, env.obs_var_count)
    assert len(state) == 3
    assert state[2]["missile_alive"].shape == (env.n_agents * env.missiles_per_agent,)
    assert state[2]["radar_track_ids"].shape == (env.n_agents, env.max_radar_tracks)
    assert state[2]["radar_track"].shape == (env.n_agents, env.max_radar_tracks)
    assert state[2]["radar_fresh"].shape == (env.n_agents, env.max_radar_tracks)


def test_target_and_fire_launch_selected_tracked_missile(key):
    """Verify explicit target choice controls which tracked hostile receives the missile."""
    env = make_bvr_env(reward_missile_fire=0.0)
    _, state = env.reset(key)
    state = set_head_on_state(state)
    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    actions = actions.at[0, env.action_spec.slot("target")].set(0.0)
    actions = actions.at[0, env.action_spec.slot("fire")].set(1.0)

    _, next_state, _, _, _ = env.step(state, actions, jax.random.PRNGKey(1))
    bvr_state = next_state[2]

    assert bool(bvr_state["missile_spent"][0])
    assert bool(bvr_state["missile_alive"][0])
    assert int(bvr_state["missile_target"][0]) == 1
    assert not bool(bvr_state["missile_spent"][1])


def test_high_altitude_missile_loses_less_speed_to_drag(key):
    """Verify high-altitude missile flight loses less speed to density-scaled drag."""
    del key
    env = make_bvr_env(
        missile_motor_accel=0.0,
        missile_guidance_gain=0.0,
        missile_drag_k=1.0e-4,
        missile_max_flight_time=10.0,
        limit_z=25.0,
    )
    _, state = env.reset(jax.random.PRNGKey(0))
    agent_state, _, bvr_state = set_head_on_state(state)
    agent_state = {**agent_state, "x": jnp.array([80.0, 90.0]), "z": jnp.array([10.0, 10.0])}
    bvr_state = {
        **bvr_state,
        "missile_x": jnp.array([10.0, 10.0, 0.0, 0.0], dtype=jnp.float32),
        "missile_y": jnp.array([10.0, 10.0, 0.0, 0.0], dtype=jnp.float32),
        "missile_z": jnp.array([2.0, 15.0, 0.0, 0.0], dtype=jnp.float32),
        "missile_vx": jnp.array([800.0, 800.0, 0.0, 0.0], dtype=jnp.float32),
        "missile_vy": jnp.zeros(4, dtype=jnp.float32),
        "missile_vz": jnp.zeros(4, dtype=jnp.float32),
        "missile_alive": jnp.array([True, True, False, False]),
        "missile_spent": jnp.array([True, True, False, False]),
        "missile_target": jnp.array([1, 1, 0, 0], dtype=jnp.int32),
        "missile_age": jnp.zeros(4, dtype=jnp.float32),
        "missile_fuel": jnp.zeros(4, dtype=jnp.float32),
    }

    stepped, _, _ = env._step_missiles(bvr_state, agent_state)
    low_speed = jnp.linalg.norm(
        jnp.array([stepped["missile_vx"][0], stepped["missile_vy"][0], stepped["missile_vz"][0]])
    )
    high_speed = jnp.linalg.norm(
        jnp.array([stepped["missile_vx"][1], stepped["missile_vy"][1], stepped["missile_vz"][1]])
    )

    assert high_speed > low_speed


def test_bvr_scenarios_default_to_bvr_class():
    """Verify BVR scenario names construct BVR environments."""
    env = make_scenario("bvr_8_vs_8")

    assert isinstance(env, AeroJAXBVR)
    assert env.action_space.shape == (5,)
