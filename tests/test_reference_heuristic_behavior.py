"""Behavioral regression tests for AeroJAX's canonical observation-limited policies."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from aerojax import AeroJAXBVR, AeroJAXWVR
from aerojax.policies import BVRHeuristicPolicy, WVRHeuristicPolicy


def _teams() -> jax.Array:
    return jnp.array([0, 1], dtype=jnp.int32)


def _neutral_observation(env, *, target_range: float) -> jax.Array:
    """Build one-agent observation with one hostile straight ahead."""
    obs = jnp.zeros((1, env.observation_space.shape[0]), dtype=jnp.float32)
    row_width = 8 + env._num_agent_types

    # Ego row: 30 km x, centered y/z, eastbound, mid-speed, alive.
    obs = obs.at[0, 0].set(1.0)
    obs = obs.at[0, 1].set(1.0)
    obs = obs.at[0, 2].set(30.0 / env.limits[0])
    obs = obs.at[0, 3].set(0.5)
    obs = obs.at[0, 4].set(0.5)
    obs = obs.at[0, 5].set(0.0)
    obs = obs.at[0, 6].set((300.0 - env.v_min) / (env.v_max - env.v_min))
    obs = obs.at[0, 7].set(1.0)

    # One body-frame hostile straight ahead.
    start = row_width
    obs = obs.at[0, start].set(1.0)
    obs = obs.at[0, start + 1].set(0.0)
    obs = obs.at[0, start + 2].set(target_range / env.limits[0])
    obs = obs.at[0, start + 7].set(1.0)

    # Neutral flight-path angle, pitch, and roll in the trailing ego-attitude block.
    ego = env.max_agent_in_vec_obs * row_width
    obs = obs.at[0, ego + 1].set(
        (0.0 - env.flight_path_angle_min) / (env.flight_path_angle_max - env.flight_path_angle_min)
    )
    obs = obs.at[0, ego + 2].set(
        (0.0 - env.pitch_angle_min) / (env.pitch_angle_max - env.pitch_angle_min)
    )
    obs = obs.at[0, ego + 3].set((0.0 - env.roll_min) / (env.roll_max - env.roll_min))
    return obs


def _decode_flight(env, action: jax.Array):
    heading = np.asarray(action[:, 0] * jnp.pi)
    speed = np.asarray(env.v_min + 0.5 * (action[:, 1] + 1.0) * (env.v_max - env.v_min))
    return heading, speed


def test_wvr_reference_policy_brackets_visible_distant_target():
    env = AeroJAXWVR(
        n_agents=2,
        per_agent_team=_teams(),
        maps="empty",
        limit_x=100.0,
        limit_y=100.0,
        use_stochastic_obs=False,
        use_stochastic_comm=False,
    )
    policy = WVRHeuristicPolicy(env, team_id=0)
    obs = _neutral_observation(env, target_range=40.0)
    mask = jnp.ones((1, env.action_dim), dtype=jnp.bool_)

    action, _ = jax.jit(policy.act)(
        (),
        (),
        obs,
        mask,
        jnp.zeros((1,), dtype=jnp.bool_),
        jnp.int32(0),
        jax.random.PRNGKey(0),
    )
    heading, speed = _decode_flight(env, action)
    np.testing.assert_allclose(heading[0], np.deg2rad(25.0), atol=3e-3)
    np.testing.assert_allclose(speed[0], 290.0, atol=3e-3)


def test_bvr_reference_policy_commit_crank_and_fire_discipline():
    env = AeroJAXBVR(
        n_agents=2,
        per_agent_team=_teams(),
        maps="empty",
        limit_x=100.0,
        limit_y=100.0,
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        missile_launch_max_range=70.0,
    )
    policy = BVRHeuristicPolicy(env, team_id=0)
    mask = jnp.ones((1, env.action_dim), dtype=jnp.bool_)

    far = _neutral_observation(env, target_range=60.0)
    far_action, _ = policy.act(
        (),
        (),
        far,
        mask,
        jnp.zeros((1,), dtype=jnp.bool_),
        jnp.int32(0),
        jax.random.PRNGKey(1),
    )
    far_heading, far_speed = _decode_flight(env, far_action)
    np.testing.assert_allclose(far_heading[0], 0.0, atol=3e-3)
    np.testing.assert_allclose(far_speed[0], 335.0, atol=3e-3)
    assert far_action[0, 3] == 0.0

    launch = _neutral_observation(env, target_range=40.0)
    launch_action, _ = policy.act(
        (),
        (),
        launch,
        mask,
        jnp.zeros((1,), dtype=jnp.bool_),
        jnp.int32(0),
        jax.random.PRNGKey(2),
    )
    launch_heading, launch_speed = _decode_flight(env, launch_action)
    np.testing.assert_allclose(launch_heading[0], np.deg2rad(38.0), atol=3e-3)
    np.testing.assert_allclose(launch_speed[0], 360.0, atol=3e-3)
    assert launch_action[0, 3] == 1.0


def test_bvr_reference_policy_never_fires_through_closed_action_mask():
    env = AeroJAXBVR(
        n_agents=2,
        per_agent_team=_teams(),
        maps="empty",
        limit_x=100.0,
        limit_y=100.0,
        use_stochastic_obs=False,
        use_stochastic_comm=False,
    )
    policy = BVRHeuristicPolicy(env, team_id=0)
    obs = _neutral_observation(env, target_range=30.0)
    mask = jnp.ones((1, env.action_dim), dtype=jnp.bool_)
    mask = mask.at[:, env.action_spec.slot("fire")].set(False)

    action, _ = policy.act(
        (),
        (),
        obs,
        mask,
        jnp.zeros((1,), dtype=jnp.bool_),
        jnp.int32(0),
        jax.random.PRNGKey(3),
    )
    assert action[0, 3] == 0.0
