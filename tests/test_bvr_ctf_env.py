"""BVR capture-the-flag environment tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from aerojax import AeroJAXBVRCaptureFlag, make_scenario
from tests.bvr_helpers import make_bvr_state, radar_score_matrix


def make_ctf_env(**kwargs) -> AeroJAXBVRCaptureFlag:
    """Create a deterministic small CTF environment with test-friendly defaults."""
    defaults = dict(
        n_agents=2,
        per_agent_team=jnp.array([0, 1], dtype=jnp.int32),
        maps="empty",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        reward_game_won=0.0,
        reward_defeat_one_opponent=0.0,
        reward_detection=0.0,
        reward_damage=0.0,
        reward_idle=0.0,
        reward_agent_disabled=0.0,
        reward_collision_agent=0.0,
        reward_collision_obstacle=0.0,
        reward_missile_fire=0.0,
        reward_missile_miss=0.0,
        divide_reward_by_team_size=False,
        collision_range=0.05,
        missiles_per_agent=2,
        radar_range=100.0,
        missile_launch_max_range=100.0,
        max_episode_length=20,
        capture_hold_time=0.0,
    )
    defaults.update(kwargs)
    return AeroJAXBVRCaptureFlag(**defaults)


def make_ctf_state(env: AeroJAXBVRCaptureFlag, **kwargs):
    """Build a hand-checkable CTF state from the existing BVR test helper."""
    agent_state, map_state, bvr_state = make_bvr_state(env, **kwargs)
    ctf_state = env._empty_ctf_state()
    return agent_state, map_state, bvr_state, ctf_state


def ctf_features(env: AeroJAXBVRCaptureFlag, obs):
    """Return the CTF-specific feature block from one CTF observation."""
    start = (
        env.obs_var_shared_count
        + env.obs_var_ego_count
        + env.obs_var_bvr_ego_count
        + env.obs_var_inbound_missile_count
    )
    return obs[start : start + env.obs_var_ctf_ego_count]


def test_reset_exposes_four_part_state_and_shared_role_observation_schema(key):
    """Verify reset returns BVR state plus flag state and identical role obs shape."""
    env = make_ctf_env()
    obs, state = env.reset(key)

    assert len(state) == 4
    assert obs.shape == (env.n_agents, env.obs_var_count)
    assert obs.shape[1] == env.observation_space.shape[0]
    assert state[3]["flag_zone"].shape == (4,)

    attacker_features = ctf_features(env, obs[0])
    defender_features = ctf_features(env, obs[1])
    assert attacker_features[0] == 1.0
    assert attacker_features[1] == 0.0
    assert defender_features[0] == 0.0
    assert defender_features[1] == 1.0


def test_team0_flag_capture_terminates_with_attacker_win_reward(key):
    """Verify an alive team-0 aircraft entering the flag zone wins immediately."""
    env = make_ctf_env(reward_ctf_win=3.0, reward_ctf_loss=4.0)
    flag = env.flag_zone_center
    state = make_ctf_state(
        env,
        x=jnp.array([flag[0], 10.0]),
        y=jnp.array([flag[1], 10.0]),
        z=jnp.array([flag[2], 5.0]),
    )

    _, next_state, reward, _, episode_done = env.step(
        state, jnp.zeros((2, env.action_dim), dtype=jnp.float32), key
    )

    assert bool(episode_done)
    assert reward[0] > 0.0
    assert reward[1] < 0.0
    assert next_state[1]["episode_length"] == 1


def test_team0_elimination_terminates_with_defender_win_reward(key):
    """Verify eliminating the last team-0 aircraft produces a defender CTF win."""
    env = make_ctf_env(reward_ctf_win=5.0, reward_ctf_loss=5.0, missile_kill_radius=0.5)
    overrides = {
        "missile_x": jnp.array([0.0, 0.0, 10.0, 0.0], dtype=jnp.float32),
        "missile_y": jnp.array([0.0, 0.0, 10.0, 0.0], dtype=jnp.float32),
        "missile_z": jnp.array([0.0, 0.0, 5.0, 0.0], dtype=jnp.float32),
        "missile_alive": jnp.array([False, False, True, False]),
        "missile_spent": jnp.array([False, False, True, False]),
        "missile_target": jnp.array([0, 0, 0, 0], dtype=jnp.int32),
    }
    state = make_ctf_state(
        env,
        x=jnp.array([10.0, 40.0]),
        y=jnp.array([10.0, 10.0]),
        z=jnp.array([5.0, 5.0]),
        bvr_overrides=overrides,
    )

    _, next_state, reward, dones, episode_done = env.step(
        state, jnp.zeros((2, env.action_dim), dtype=jnp.float32), key
    )

    assert bool(episode_done)
    assert bool(dones[0])
    assert next_state[0]["alive"][0] == 0.0
    assert reward[0] < 0.0
    assert reward[1] > 0.0


def test_timeout_without_capture_terminates_with_defender_win_reward(key):
    """Verify timeout is a defender win when team 0 has not captured the zone."""
    env = make_ctf_env(reward_ctf_win=2.0, reward_ctf_loss=2.0, max_episode_length=3)
    state = make_ctf_state(
        env,
        x=jnp.array([10.0, 40.0]),
        y=jnp.array([10.0, 10.0]),
        z=jnp.array([5.0, 5.0]),
        episode_length=2,
    )

    _, _, reward, _, episode_done = env.step(state, jnp.zeros((2, env.action_dim)), key)

    assert bool(episode_done)
    assert reward[0] < 0.0
    assert reward[1] > 0.0


def test_ctf_terminates_when_attacker_quorum_becomes_impossible(key):
    """Defenders win once too few attackers remain to satisfy capture quorum."""
    env = make_ctf_env(
        n_agents=8,
        per_agent_team=jnp.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=jnp.int32),
        capture_quorum_fraction=0.5,
        capture_hold_time=1.0,
        reward_ctf_win=3.0,
        reward_ctf_loss=3.0,
        max_episode_length=50,
    )
    assert env.capture_quorum == 2
    state = make_ctf_state(
        env,
        x=jnp.array([20.0, 22.0, 24.0, 26.0, 70.0, 72.0, 74.0, 76.0]),
        y=jnp.array([20.0, 22.0, 24.0, 26.0, 20.0, 22.0, 24.0, 26.0]),
        z=jnp.array([4.0, 6.0, 8.0, 10.0, 5.0, 7.0, 9.0, 11.0]),
        alive=jnp.array([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
        health=jnp.array([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
    )

    _, _, reward, _, episode_done = env.step(
        state, jnp.zeros((8, env.action_dim), dtype=jnp.float32), key
    )
    assert bool(episode_done)
    assert reward[0] < 0.0
    assert reward[4] > 0.0


def test_ctf_launch_cooldown_reopens_fire_mask(key):
    """CTF advances the inherited BVR cooldown on its custom step path."""
    env = make_ctf_env(
        missiles_per_agent=2,
        missile_launch_cooldown=0.2,
        max_episode_length=50,
    )
    state = make_ctf_state(
        env,
        x=jnp.array([10.0, 30.0]),
        y=jnp.array([10.0, 10.0]),
        z=jnp.array([5.0, 5.0]),
        heading=jnp.array([0.0, jnp.pi]),
        radar_track=jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float32),
    )
    fire_slot = env.action_spec.slot("fire")
    fire = jnp.zeros((2, env.action_dim), dtype=jnp.float32)
    fire = fire.at[0, fire_slot].set(1.0)
    hold = jnp.zeros_like(fire)

    _, state1, _, _, _ = env.step(state, fire, jax.random.PRNGKey(51))
    assert int(state1[2]["missile_launch_cooldown_steps"][0]) == 1
    assert not bool(env.action_availability(state1)[0, fire_slot])

    _, state2, _, _, _ = env.step(state1, hold, jax.random.PRNGKey(52))
    assert int(state2[2]["missile_launch_cooldown_steps"][0]) == 0
    assert bool(env.action_availability(state2)[0, fire_slot])


def test_team1_elimination_does_not_end_pure_capture_the_flag_game(key):
    """Verify team-1 elimination alone is not terminal in pure CTF."""
    env = make_ctf_env(max_episode_length=20)
    state = make_ctf_state(
        env,
        x=jnp.array([10.0, 40.0]),
        y=jnp.array([10.0, 10.0]),
        z=jnp.array([5.0, 5.0]),
        alive=jnp.array([1.0, 0.0], dtype=jnp.float32),
        health=jnp.array([1.0, 0.0], dtype=jnp.float32),
    )

    _, _, _, _, episode_done = env.step(state, jnp.zeros((2, env.action_dim)), key)

    assert not bool(episode_done)


def test_same_step_attacker_death_prevents_capture(key):
    """Only post-combat live attackers can satisfy the capture condition."""
    env = make_ctf_env(reward_ctf_win=4.0, reward_ctf_loss=4.0, missile_kill_radius=0.5)
    flag = env.flag_zone_center
    overrides = {
        "missile_x": jnp.array([0.0, 0.0, flag[0], 0.0], dtype=jnp.float32),
        "missile_y": jnp.array([0.0, 0.0, flag[1], 0.0], dtype=jnp.float32),
        "missile_z": jnp.array([0.0, 0.0, flag[2], 0.0], dtype=jnp.float32),
        "missile_alive": jnp.array([False, False, True, False]),
        "missile_spent": jnp.array([False, False, True, False]),
        "missile_target": jnp.array([0, 0, 0, 0], dtype=jnp.int32),
    }
    state = make_ctf_state(
        env,
        x=jnp.array([flag[0], 10.0]),
        y=jnp.array([flag[1], 10.0]),
        z=jnp.array([flag[2], 5.0]),
        bvr_overrides=overrides,
    )

    _, next_state, reward, dones, episode_done = env.step(
        state, jnp.zeros((2, env.action_dim)), key
    )

    assert bool(episode_done)
    assert bool(dones[0])
    assert next_state[0]["alive"][0] == 0.0
    assert reward[0] < 0.0
    assert reward[1] > 0.0


def test_flag_captured_reports_the_objective_rather_than_attrition(key):
    """Verify the public capture predicate tracks the zone, not who is still alive."""
    env = make_ctf_env()
    flag = env.flag_zone_center

    outside = make_ctf_state(
        env,
        x=jnp.array([10.0, 40.0]),
        y=jnp.array([10.0, 10.0]),
        z=jnp.array([5.0, 5.0]),
        alive=jnp.array([1.0, 0.0], dtype=jnp.float32),
        health=jnp.array([1.0, 0.0], dtype=jnp.float32),
    )
    inside = make_ctf_state(
        env,
        x=jnp.array([flag[0], 10.0]),
        y=jnp.array([flag[1], 10.0]),
        z=jnp.array([flag[2], 5.0]),
    )
    dead_inside = make_ctf_state(
        env,
        x=jnp.array([flag[0], 10.0]),
        y=jnp.array([flag[1], 10.0]),
        z=jnp.array([flag[2], 5.0]),
        alive=jnp.array([0.0, 1.0], dtype=jnp.float32),
        health=jnp.array([0.0, 1.0], dtype=jnp.float32),
    )
    defender_inside = make_ctf_state(
        env,
        x=jnp.array([10.0, flag[0]]),
        y=jnp.array([10.0, flag[1]]),
        z=jnp.array([5.0, flag[2]]),
    )

    # Wiping out the defenders is not a capture, and only live attackers count.
    assert not bool(env.flag_captured(outside))
    assert not bool(env.flag_captured(inside))
    assert not bool(env.flag_captured(dead_inside))
    assert not bool(env.flag_captured(defender_inside))
    # The predicate becomes true only after the environment latches a completed capture.
    _, next_state, _, _, episode_done = env.step(inside, jnp.zeros((2, env.action_dim)), key)
    assert bool(episode_done)
    assert bool(env.flag_captured(next_state))


def test_ctf_observation_schema_matches_for_attackers_and_defenders(key):
    """Verify attacker and defender observations share the same feature layout."""
    env = make_ctf_env(n_agents=4, per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32))
    obs, _ = env.reset(key)

    assert obs.shape == (4, env.obs_var_count)
    role_features = jnp.stack([ctf_features(env, obs[i])[:2] for i in range(4)])
    expected_roles = jnp.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=jnp.float32)
    assert jnp.array_equal(role_features, expected_roles)


def test_ctf_uses_continuous_bvr_radar_scoring():
    """Verify CTF inherits the same continuous BVR radar evidence model."""
    env = make_ctf_env(
        n_agents=3,
        per_agent_team=jnp.array([0, 1, 1], dtype=jnp.int32),
        radar_range=100.0,
    )
    state = make_ctf_state(
        env,
        x=jnp.array([10.0, 20.0, 20.0]),
        y=jnp.array([10.0, 10.0, 20.0]),
        z=jnp.array([5.0, 5.0, 5.0]),
        heading=jnp.array([0.0, 0.0, 0.0]),
    )

    score = radar_score_matrix(env, state[0])

    assert score[1, 0] > score[2, 0]
    assert score[2, 0] > 0.0


def test_ctf_step_is_jittable_with_fixed_four_part_state(key):
    """Verify the CTF step hot path is compatible with ``jax.jit``."""
    env = make_ctf_env()
    _, state = env.reset(key)
    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)

    obs, next_state, reward, dones, episode_done = jax.jit(env.step)(
        state, actions, jax.random.PRNGKey(1)
    )

    assert obs.shape == (env.n_agents, env.obs_var_count)
    assert len(next_state) == 4
    assert reward.shape == (env.n_agents,)
    assert dones.shape == (env.n_agents,)
    assert episode_done.shape == ()


def test_bvr_ctf_scenarios_construct_capture_flag_environment():
    """Verify built-in CTF scenarios use the BVR CTF environment class."""
    for name, expected_agents in {
        "bvr_ctf_4_vs_4": 8,
        "bvr_ctf_8_vs_8": 16,
        "bvr_ctf_16_vs_16": 32,
        "bvr_ctf_32_vs_32": 64,
        "bvr_ctf_64_vs_64": 128,
        "bvr_ctf_128_vs_128": 256,
    }.items():
        env = make_scenario(name)
        assert isinstance(env, AeroJAXBVRCaptureFlag)
        assert env.n_agents == expected_agents
        assert env.action_dim == 5


def test_ctf_capture_requires_scalable_quorum_and_hold_time():
    """A lone rusher cannot solve multi-agent CTF; quorum scales with team size."""
    env = make_ctf_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        capture_quorum_fraction=0.5,
        capture_hold_time=0.2,
        max_episode_length=50,
    )
    assert env.capture_quorum == 2  # Multi-aircraft CTF cannot collapse to a lone-rusher objective.

    # Use four attackers to exercise true scaling: ceil(0.5 * 4) = 2.
    env = make_ctf_env(
        n_agents=8,
        per_agent_team=jnp.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=jnp.int32),
        capture_quorum_fraction=0.5,
        capture_hold_time=0.2,
        max_episode_length=50,
    )
    assert env.capture_quorum == 2
    flag = env.flag_zone_center
    state = make_ctf_state(
        env,
        x=jnp.array([flag[0], 30.0, 35.0, 40.0, 70.0, 72.0, 74.0, 76.0]),
        y=jnp.array([flag[1], 20.0, 30.0, 40.0, 20.0, 30.0, 40.0, 50.0]),
        # Keep aircraft vertically separated so quorum logic is isolated from collision handling.
        z=jnp.array([4.0, 6.0, 8.0, 10.0, 5.0, 7.0, 9.0, 11.0]),
    )
    env.time_delta = 0.1
    actions = jnp.zeros((8, env.action_dim), dtype=jnp.float32)
    _, state1, _, _, done1 = env.step(state, actions, jax.random.PRNGKey(20))
    assert not bool(done1)
    assert state1[3]["capture_progress"] == 0.0

    # Put a second attacker in the zone; the quorum must hold for two transitions.
    agents = {
        **state1[0],
        "x": state1[0]["x"].at[1].set(flag[0]),
        "y": state1[0]["y"].at[1].set(flag[1]),
    }
    _, state2, _, _, done2 = env.step(
        (agents, state1[1], state1[2], state1[3]), actions, jax.random.PRNGKey(21)
    )
    assert not bool(done2)
    assert jnp.isclose(state2[3]["capture_progress"], 0.1)
    _, state3, _, _, done3 = env.step(state2, actions, jax.random.PRNGKey(22))
    assert bool(done3)
    assert bool(state3[3]["capture_occurred"])


def test_ctf_terminal_objective_is_common_payoff_and_inactive_agents_stay_zero():
    """Capture reward is shared by active teammates while already-dead agents remain inert."""
    env = make_ctf_env(
        n_agents=5,
        per_agent_team=jnp.array([0, 0, 1, 1, 1], dtype=jnp.int32),
        capture_quorum_fraction=1.0,
        capture_hold_time=0.0,
        reward_ctf_win=9.0,
        reward_ctf_loss=9.0,
        divide_reward_by_team_size=True,
        reward_defeat_one_opponent=0.0,
        max_episode_length=50,
    )
    env.time_delta = 0.0
    flag = env.flag_zone_center
    state = make_ctf_state(
        env,
        x=jnp.array([flag[0], flag[0], 70.0, 72.0, 74.0]),
        y=jnp.array([flag[1], flag[1], 20.0, 30.0, 40.0]),
        # Capture is an XY objective; use vertical separation so this fixture does not
        # accidentally test the aircraft-collision model.
        z=jnp.array([4.0, 6.0, 5.0, 7.0, 9.0]),
        alive=jnp.array([1.0, 1.0, 1.0, 1.0, 0.0]),
        health=jnp.array([1.0, 1.0, 1.0, 1.0, 0.0]),
    )
    _, _, reward, _, done = env.step(
        state, jnp.zeros((5, env.action_dim), dtype=jnp.float32), jax.random.PRNGKey(33)
    )
    assert bool(done)
    assert jnp.all(reward[:2] == 9.0)
    assert jnp.all(reward[2:4] == -9.0)
    assert reward[4] == 0.0
