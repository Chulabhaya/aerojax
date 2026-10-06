"""Behavioral regression tests for AeroJAX's canonical observation-limited policies."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import AeroJAXBVR, AeroJAXBVRCaptureFlag, AeroJAXWVR, make_scenario
from aerojax.policies import BVRHeuristicPolicy, CTFHeuristicPolicy, WVRHeuristicPolicy
from tests.bvr_helpers import make_bvr_env, make_bvr_state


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
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1]),
        per_agent_damage_range=jnp.array([1, 20, 1, 1]),
        maps="empty",
        limit_x=100.0,
        limit_y=100.0,
        use_stochastic_obs=False,
        use_stochastic_comm=False,
    )
    policy = WVRHeuristicPolicy(env, team_id=0)
    obs = jnp.broadcast_to(_neutral_observation(env, target_range=40.0), (2, env.obs_var_count))
    mask = jnp.ones((2, env.action_dim), dtype=jnp.bool_)

    action, _ = jax.jit(policy.act)(
        (),
        policy.initial_state((), obs, jax.random.PRNGKey(0)),
        obs,
        mask,
        jnp.zeros((2,), dtype=jnp.bool_),
        jnp.int32(0),
        jax.random.PRNGKey(0),
    )
    heading, speed = _decode_flight(env, action)
    np.testing.assert_allclose(heading, [np.deg2rad(25.0), 0.0], atol=3e-3)
    np.testing.assert_allclose(speed, [440.0, 340.0], atol=3e-3)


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
    assert far_action[0, env.action_spec.slot("fire")] == 0.0

    launch = _neutral_observation(env, target_range=17.0)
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
    assert launch_action[0, env.action_spec.slot("fire")] == 1.0


def test_bvr_reference_policy_requires_open_mask_and_seeker_visibility():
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
    obs = _neutral_observation(env, target_range=15.0)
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
    assert action[0, env.action_spec.slot("fire")] == 0.0
    permitted, _ = policy.act(
        (),
        (),
        obs,
        jnp.ones_like(mask),
        jnp.zeros((1,), dtype=jnp.bool_),
        jnp.int32(0),
        jax.random.PRNGKey(3),
    )
    assert permitted[0, env.action_spec.slot("fire")] == 1.0
    behind = _neutral_observation(env, target_range=-5.0)
    action, _ = policy.act(
        (),
        (),
        behind,
        jnp.ones_like(mask),
        jnp.zeros((1,), dtype=jnp.bool_),
        jnp.int32(0),
        jax.random.PRNGKey(3),
    )
    assert action[0, env.action_spec.slot("fire")] == 0.0


def test_local_teammate_deconfliction_is_observation_bounded():
    """Deconfliction uses only bounded teammate slots and gives opposite separation cues."""
    env = AeroJAXWVR(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        maps="empty",
        limit_x=100.0,
        limit_y=100.0,
        use_stochastic_obs=False,
        use_stochastic_comm=False,
    )
    policy = WVRHeuristicPolicy(env, team_id=0)
    obs = jnp.zeros((2, env.observation_space.shape[0]), dtype=jnp.float32)
    row_width = 8 + env._num_agent_types

    # Two live team-0 egos, each seeing only the other teammate at equal altitude.
    obs = obs.at[:, 0].set(1.0)
    obs = obs.at[:, 1].set(1.0)
    obs = obs.at[:, 2].set(jnp.asarray([0.50, 0.505]))
    obs = obs.at[:, 3].set(0.50)
    obs = obs.at[:, 4].set(0.50)
    obs = obs.at[:, 6].set((300.0 - env.v_min) / (env.v_max - env.v_min))
    obs = obs.at[:, 7].set(1.0)

    contact = row_width
    obs = obs.at[:, contact].set(1.0)
    obs = obs.at[:, contact + 1].set(1.0)
    obs = obs.at[:, contact + 2].set(jnp.asarray([0.005, -0.005]))

    ego = env.max_agent_in_vec_obs * row_width
    obs = obs.at[:, ego + 1].set(
        (0.0 - env.flight_path_angle_min) / (env.flight_path_angle_max - env.flight_path_angle_min)
    )
    obs = obs.at[:, ego + 2].set(
        (0.0 - env.pitch_angle_min) / (env.pitch_angle_max - env.pitch_angle_min)
    )
    obs = obs.at[:, ego + 3].set((0.0 - env.roll_min) / (env.roll_max - env.roll_min))

    context = policy._decode_observation(obs)
    bias = policy._local_deconfliction_bias(context)
    np.testing.assert_allclose(np.asarray(bias[0]), -np.asarray(bias[1]), atol=1e-6)
    assert abs(float(bias[0])) > 0.0

    # Hiding the teammate removes the separation command entirely.
    hidden = obs.at[:, contact].set(0.0)
    hidden_bias = policy._local_deconfliction_bias(policy._decode_observation(hidden))
    np.testing.assert_array_equal(np.asarray(hidden_bias), np.zeros((2,), dtype=np.float32))


def test_bvr_128v128_reference_policy_jits_with_fixed_local_width():
    """Large-team heuristic action compilation stays bounded by local observation width."""
    env = make_scenario(
        "bvr_128_vs_128",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        max_episode_length=8,
    )
    policy = BVRHeuristicPolicy(env, team_id=1)
    n = env.n_agents_team1
    obs = jnp.zeros((n, env.observation_space.shape[0]), dtype=jnp.float32)
    row_width = 8 + env._num_agent_types
    obs = obs.at[:, 0].set(1.0)
    obs = obs.at[:, 1].set(1.0)
    obs = obs.at[:, 2].set(0.75)
    obs = obs.at[:, 3].set(0.50)
    obs = obs.at[:, 4].set(0.50)
    obs = obs.at[:, 6].set((300.0 - env.v_min) / (env.v_max - env.v_min))
    obs = obs.at[:, 7].set(1.0)
    ego = env.max_agent_in_vec_obs * row_width
    obs = obs.at[:, ego + 1].set(
        (0.0 - env.flight_path_angle_min) / (env.flight_path_angle_max - env.flight_path_angle_min)
    )
    obs = obs.at[:, ego + 2].set(
        (0.0 - env.pitch_angle_min) / (env.pitch_angle_max - env.pitch_angle_min)
    )
    obs = obs.at[:, ego + 3].set((0.0 - env.roll_min) / (env.roll_max - env.roll_min))
    mask = jnp.ones((n, env.action_dim), dtype=jnp.bool_)

    action, _ = jax.jit(policy.act)(
        (),
        (),
        obs,
        mask,
        jnp.zeros((n,), dtype=jnp.bool_),
        jnp.int32(0),
        jax.random.PRNGKey(17),
    )
    jax.block_until_ready(action)

    assert env.max_agent_in_vec_obs == 9
    assert action.shape == (128, env.action_dim)
    assert np.isfinite(np.asarray(action)).all()


def test_bvr_reference_policy_uses_local_inbound_missile_cue():
    """A close observed inbound missile overrides ordinary commit/crank steering."""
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
    obs = _neutral_observation(env, target_range=60.0)

    inbound_start = (
        env.max_agent_in_vec_obs * (8 + env._num_agent_types)
        + env.obs_var_ego_count
        + env.obs_var_bvr_ego_count
    )
    obs = obs.at[0, inbound_start].set(1.0)
    obs = obs.at[0, inbound_start + 1].set(10.0 / env.limits[0])
    mask = jnp.ones((1, env.action_dim), dtype=jnp.bool_)

    action, _ = policy.act(
        (),
        (),
        obs,
        mask,
        jnp.zeros((1,), dtype=jnp.bool_),
        jnp.int32(0),
        jax.random.PRNGKey(20),
    )
    heading, speed = _decode_flight(env, action)
    np.testing.assert_allclose(heading[0], -np.pi, atol=3e-3)
    np.testing.assert_allclose(speed[0], min(env.v_max * 0.94, 450.0), atol=3e-3)


@pytest.mark.parametrize(("distance", "survives"), [(3.0, False), (40.0, True)])
def test_bvr_reference_missile_escape_depends_on_launch_range(distance, survives):
    """Retreat defeats a long-range shot but remains vulnerable inside its lethal range."""
    env = make_bvr_env(
        limit_x=200.0,
        limit_y=200.0,
        missiles_per_agent=1,
        heuristic_model_team0=True,
        heuristic_model_team1=True,
    )
    policy = BVRHeuristicPolicy(env, team_id=1)
    aircraft, map_state, missiles = make_bvr_state(
        env, x=[40.0, 100.0], y=[100.0, 100.0], z=[7.5, 7.5], heading=[0.0, jnp.pi]
    )
    missiles = {
        **missiles,
        "missile_x": missiles["missile_x"].at[0].set(100.0 - distance),
        "missile_y": missiles["missile_y"].at[0].set(100.0),
        "missile_z": missiles["missile_z"].at[0].set(7.5),
        "missile_vx": missiles["missile_vx"].at[0].set(600.0),
        "missile_alive": missiles["missile_alive"].at[0].set(True),
        "missile_spent": jnp.ones_like(missiles["missile_spent"]),
        "missile_target": missiles["missile_target"].at[0].set(1),
        "missile_fuel": missiles["missile_fuel"].at[0].set(env.missile_burn_time),
    }

    def step(state):
        obs = env._build_observations(state)[1:2]
        action, _ = policy.act(
            (),
            (),
            obs,
            env.action_availability(state)[1:2],
            jnp.zeros(1, dtype=bool),
            state[1]["episode_length"],
            jax.random.key(0),
        )
        # The shooter stays level without firing; only the existing missile threatens the defender.
        actions = (
            jnp.zeros((2, env.action_dim))
            .at[0, 1]
            .set(2.0 * (300.0 - env.v_min) / (env.v_max - env.v_min) - 1.0)
            .at[1]
            .set(action[0])
        )
        return env.step(state, actions, jax.random.key(0))[1]

    def in_flight(state):
        return jnp.any(state[2]["missile_alive"]) & (state[1]["episode_length"] < 700)

    final = jax.jit(lambda state: jax.lax.while_loop(in_flight, step, state))(
        (aircraft, map_state, missiles)
    )
    assert bool(final[0]["alive"][1]) == survives
    assert not bool(jnp.any(final[2]["missile_alive"]))


def test_ctf_reference_policy_has_distinct_attacker_and_defender_roles():
    """Native CTF reference policies expose objective-specific behavior for both teams."""
    env = AeroJAXBVRCaptureFlag(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        max_episode_length=20,
    )
    obs, state = env.reset(jax.random.PRNGKey(21))
    mask = env.action_availability(state)

    attacker = CTFHeuristicPolicy(env, team_id=0)
    defender = CTFHeuristicPolicy(env, team_id=1)
    action0, _ = attacker.act(
        (),
        (),
        obs[:2],
        mask[:2],
        jnp.zeros((2,), dtype=jnp.bool_),
        jnp.int32(0),
        jax.random.PRNGKey(22),
    )
    action1, _ = defender.act(
        (),
        (),
        obs[2:],
        mask[2:],
        jnp.zeros((2,), dtype=jnp.bool_),
        jnp.int32(0),
        jax.random.PRNGKey(23),
    )

    _, speed0 = _decode_flight(env, action0)
    _, speed1 = _decode_flight(env, action1)
    # The attacker role commands high speed, while generic boundary avoidance may
    # slightly reduce it for aircraft spawned inside the edge-avoidance band.
    assert np.all((speed0 > 430.0) & (speed0 <= 440.0 + 3e-3))
    np.testing.assert_allclose(speed1, np.full((2,), 255.0), atol=3e-3)
    assert float(np.mean(speed0) - np.mean(speed1)) > 90.0


def test_wvr_reference_retains_observed_target_through_reordering_and_brief_sensor_loss():
    env = AeroJAXWVR(
        n_agents=3, per_agent_team=jnp.array([0, 1, 1]), maps="empty", limit_x=100.0, limit_y=100.0
    )
    policy = WVRHeuristicPolicy(env, team_id=0)
    obs = _neutral_observation(env, target_range=0.0)
    width = policy._row_width
    obs = obs.at[0, width + 3].set(0.2).at[0, width + 5].set(0.5)
    mask = jnp.ones((1, env.action_dim), dtype=bool)
    done = jnp.zeros(1, dtype=bool)
    key = jax.random.key(0)
    act = jax.jit(policy.act)
    state = policy.initial_state((), obs, key)
    _, state = act((), state, obs, mask, done, jnp.int32(0), key)

    # The tracked northbound contact moves to row 2; a new, closer contact is behind us.
    reordered = obs.at[0, 2 * width : 3 * width].set(obs[0, width : 2 * width])
    reordered = reordered.at[0, 2 * width + 3].set(0.2003)
    reordered = reordered.at[0, width + 2].set(-0.03).at[0, width + 3].set(0.0)
    action, state = act((), state, reordered, mask, done, jnp.int32(1), key)
    assert _decode_flight(env, action)[0][0] > np.pi / 2
    hidden = reordered.at[0, width : 3 * width].set(0.0)
    action, state = act((), state, hidden, mask, done, jnp.int32(2), key)
    assert _decode_flight(env, action)[0][0] > np.pi / 2

    for step in range(3, 43):
        action, state = act((), state, hidden, mask, done, jnp.int32(step), key)
    assert _decode_flight(env, action)[0][0] < np.pi / 2
    assert state.age[0] == policy.contact_memory_time


def test_ctf_defender_steers_and_fires_at_the_flag_incursion():
    env = AeroJAXBVRCaptureFlag(
        n_agents=3, per_agent_team=jnp.array([0, 0, 1]), maps="empty", limit_x=100.0, limit_y=100.0
    )
    policy = CTFHeuristicPolicy(env, team_id=1)
    obs = _neutral_observation(env, target_range=9.0)
    width = policy._row_width
    obs = obs.at[0, 2 * width : 3 * width].set(obs[0, width : 2 * width])
    obs = obs.at[0, 2 * width + 2].set(0.12).at[0, 2 * width + 3].set(0.10)
    # Flag center (45, 50), with the second contact inside its outer corner.
    obs = obs.at[0, policy._ctf_start + 2].set(0.15)
    action, _ = jax.jit(policy.act)(
        (),
        (),
        obs,
        jnp.ones((1, env.action_dim), dtype=bool),
        jnp.zeros(1, dtype=bool),
        jnp.int32(0),
        jax.random.key(0),
    )
    assert action[0, env.action_spec.slot("target")] == 1.0
    assert action[0, env.action_spec.slot("fire")] == 1.0
    assert _decode_flight(env, action)[0][0] > 0.2


def test_ctf_attacker_finishes_safe_capture_but_evades_an_immediate_threat():
    env = AeroJAXBVRCaptureFlag(
        n_agents=2, per_agent_team=_teams(), maps="empty", limit_x=100.0, limit_y=100.0
    )
    policy = CTFHeuristicPolicy(env, team_id=0)
    obs = _neutral_observation(env, target_range=50.0)
    obs = obs.at[0, policy._ctf_start + 6].set(1.0).at[0, policy._ctf_start + 9].set(0.5)
    inbound = policy._ctf_start - env.obs_var_inbound_missile_count
    obs = obs.at[0, inbound].set(1.0).at[0, inbound + 1].set(0.1)
    act = jax.jit(policy.act)
    args = (
        jnp.ones((1, env.action_dim), dtype=bool),
        jnp.zeros(1, dtype=bool),
        jnp.int32(0),
        jax.random.key(0),
    )
    safe, _ = act((), (), obs, *args)
    imminent, _ = act((), (), obs.at[0, inbound + 1].set(0.004), *args)
    np.testing.assert_allclose(_decode_flight(env, safe)[0], 0.0, atol=3e-3)
    np.testing.assert_allclose(np.abs(_decode_flight(env, imminent)[0]), np.pi, atol=3e-3)


@pytest.mark.parametrize("capacity", [0, 4])
def test_bvr_reference_policy_selects_only_launchable_contact_ranks(capacity):
    env = AeroJAXBVR(
        n_agents=8,
        per_agent_team=[0, 0, 0, 0, 1, 1, 1, 1],
        local_aircraft_capacity=capacity,
    )
    policy = BVRHeuristicPolicy(env, 0)
    obs = jnp.broadcast_to(_neutral_observation(env, target_range=30), (4, env.obs_var_count))
    if capacity == 0:
        obs = obs.at[:, env.obs_var_shared_count + env.obs_var_ego_count :].set(0)
    width = 8 + env._num_agent_types
    for row in range(1, env.max_agent_in_vec_obs):
        obs = obs.at[:, row * width].set(1)
        obs = obs.at[:, row * width + 1].set(0)
        obs = obs.at[:, row * width + 2].set((30 + row) / env.limits[0])
    mask = jnp.ones((4, env.action_dim), dtype=jnp.bool_)
    action, _ = jax.jit(policy.act)(
        (), (), obs, mask, jnp.zeros(4, dtype=bool), jnp.int32(0), jax.random.key(7)
    )
    choices = np.asarray(action[:, env.action_spec.slot("target")])
    assert np.isfinite(action).all()
    if capacity:
        assert np.all(choices < env.target_choice_capacity)
    else:
        assert np.all(action[:, env.action_spec.slot("fire")] == 0)
