"""BVR missile launch, slot accounting, hit, miss, and deactivation tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.bvr_helpers import make_bvr_env, make_bvr_state, set_head_on_state


@pytest.mark.parametrize(
    "fire_input, expected", [(-1.0, 0), (0.0, 0), (0.25, 0), (0.75, 1), (1.0, 1), (2.0, 1)]
)
def test_fire_uses_the_same_category_decoder_as_target(fire_input, expected):
    """Fractional/malformed inputs decode by category rounding, not positive threshold."""
    env = make_bvr_env(missiles_per_agent=1)
    state = make_bvr_state(env, x=[10.0, 30.0], y=[10.0, 10.0], z=[5.0, 5.0])
    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    actions = actions.at[0, env.action_spec.slot("fire")].set(fire_input)
    _, launches = jax.jit(env._launch_missiles)(
        state[0], state[2], actions, jnp.array([1, 0]), jnp.array([True, False])
    )
    assert launches[0] == expected
    assert launches[1] == 0


@pytest.mark.parametrize("threshold", [-0.1, 1.0])
def test_fire_rejects_thresholds_that_change_the_binary_category_meaning(threshold):
    with pytest.raises(ValueError, match="fire categories"):
        make_bvr_env(missile_fire_threshold=threshold)


def test_launch_requires_fire_alive_target_track_and_ammo(key):
    env = make_bvr_env(missiles_per_agent=1)
    _, state = env.reset(key)
    agent_state, _, bvr_state = set_head_on_state(state)
    target_for_agent = jnp.array([1, 0], dtype=jnp.int32)
    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    actions = actions.at[0, env.action_spec.slot("fire")].set(1.0)

    no_target_state, no_target_launches = env._launch_missiles(
        agent_state,
        bvr_state,
        actions,
        target_for_agent,
        jnp.array([False, True]),
    )
    assert not bool(no_target_state["missile_spent"][0])
    assert no_target_launches[0] == 0.0

    launched_state, launch_count = env._launch_missiles(
        agent_state,
        bvr_state,
        actions,
        target_for_agent,
        jnp.array([True, False]),
    )
    assert bool(launched_state["missile_spent"][0])
    assert bool(launched_state["missile_alive"][0])
    assert launch_count[0] == 1.0

    spent_state, no_ammo_launches = env._launch_missiles(
        agent_state,
        launched_state,
        actions,
        target_for_agent,
        jnp.array([True, False]),
    )
    assert jnp.sum(spent_state["missile_spent"][: env.missiles_per_agent]) == 1
    assert no_ammo_launches[0] == 0.0


def test_multiple_launches_use_each_owners_slots_in_order(key):
    env = make_bvr_env(missiles_per_agent=2, missile_launch_cooldown=0.0)
    _, state = env.reset(key)
    agent_state, _, bvr_state = set_head_on_state(state)
    target_for_agent = jnp.array([1, 0], dtype=jnp.int32)
    has_target = jnp.array([True, False])
    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    actions = actions.at[0, env.action_spec.slot("fire")].set(1.0)

    bvr_state, first_count = env._launch_missiles(
        agent_state, bvr_state, actions, target_for_agent, has_target
    )
    bvr_state = {**bvr_state, "missile_alive": bvr_state["missile_alive"].at[0].set(False)}
    bvr_state, second_count = env._launch_missiles(
        agent_state, bvr_state, actions, target_for_agent, has_target
    )

    assert first_count[0] == 1.0
    assert second_count[0] == 1.0
    assert bool(bvr_state["missile_spent"][0])
    assert bool(bvr_state["missile_spent"][1])
    assert bool(bvr_state["missile_alive"][1])


def test_launch_initializes_position_target_age_fuel_and_nose_boost(key):
    env = make_bvr_env(missiles_per_agent=1, missile_launch_boost=250.0)
    _, state = env.reset(key)
    agent_state, _, bvr_state = set_head_on_state(state)
    bvr_state = {
        **bvr_state,
        "missile_seeker_lost_time": jnp.full_like(
            bvr_state["missile_seeker_lost_time"], env.missile_seeker_loss_time
        ),
    }
    pitch = jnp.deg2rad(30.0)
    agent_state = {
        **agent_state,
        "pitch": agent_state["pitch"].at[0].set(pitch),
        "flight_path_angle": agent_state["flight_path_angle"].at[0].set(0.0),
        "vz": agent_state["vz"].at[0].set(0.0),
    }
    target_for_agent = jnp.array([1, 0], dtype=jnp.int32)
    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    actions = actions.at[0, env.action_spec.slot("fire")].set(1.0)

    launched_state, _ = env._launch_missiles(
        agent_state,
        bvr_state,
        actions,
        target_for_agent,
        jnp.array([True, False]),
    )

    np.testing.assert_allclose(float(launched_state["missile_x"][0]), 10.0, atol=1e-6)
    np.testing.assert_allclose(float(launched_state["missile_z"][0]), 5.0, atol=1e-6)
    assert int(launched_state["missile_target"][0]) == 1
    assert launched_state["missile_age"][0] == 0.0
    assert launched_state["missile_fuel"][0] == env.missile_burn_time
    assert launched_state["missile_seeker_lost_time"][0] == 0.0
    assert launched_state["missile_vz"][0] > 100.0  # Upward pitch creates lofting energy.


def test_inactive_missile_slots_are_not_moved_or_consumed():
    env = make_bvr_env()
    state = make_bvr_state(env, x=[10.0, 30.0], y=[10.0, 10.0], z=[5.0, 5.0])
    agent_state, _, bvr_state = state
    bvr_state = {
        **bvr_state,
        "missile_x": bvr_state["missile_x"].at[0].set(12.0),
        "missile_vx": bvr_state["missile_vx"].at[0].set(900.0),
    }

    stepped_state, hit_by_agent, miss_by_owner = env._step_missiles(bvr_state, agent_state)

    assert stepped_state["missile_x"][0] == 12.0
    assert stepped_state["missile_vx"][0] == 900.0
    assert not bool(stepped_state["missile_alive"][0])
    assert not bool(stepped_state["missile_spent"][0])
    assert not bool(jnp.any(hit_by_agent))
    assert jnp.all(miss_by_owner == 0.0)
    np.testing.assert_array_equal(
        stepped_state["missile_seeker_lost_time"], bvr_state["missile_seeker_lost_time"]
    )


@pytest.mark.parametrize("crossing", ["static", "missile", "target"])
def test_proximity_hit_deactivates_missile_and_reports_target_hit(crossing):
    env = make_bvr_env(
        missile_kill_radius=0.2,
        missile_max_speed=10000.0,
        missile_drag_k=0.0,
        missile_guidance_gain=0.0,
        missile_motor_accel=0.0,
    )
    env.time_delta = 0.0 if crossing == "static" else 0.1
    env.g = 0.0
    target_x = 19.6 if crossing == "target" else 20.0
    state = make_bvr_state(env, x=[10.0, target_x], y=[10.0, 10.0], z=[5.0, 5.0])
    agent_state, _, bvr_state = state
    bvr_state = {
        **bvr_state,
        "missile_x": bvr_state["missile_x"].at[0].set(19.6 if crossing == "missile" else 20.0),
        "missile_vx": bvr_state["missile_vx"].at[0].set(8000.0 if crossing == "missile" else 0.0),
        "missile_y": bvr_state["missile_y"].at[0].set(10.0),
        "missile_z": bvr_state["missile_z"].at[0].set(5.0),
        "missile_alive": bvr_state["missile_alive"].at[0].set(True),
        "missile_spent": bvr_state["missile_spent"].at[0].set(True),
        "missile_target": bvr_state["missile_target"].at[0].set(1),
    }

    previous_agents = {
        **agent_state,
        "x": agent_state["x"].at[1].set(20.4 if crossing == "target" else target_x),
    }
    stepped_state, hit_by_agent, miss_by_owner = env._step_missiles(
        bvr_state, agent_state, previous_agents
    )

    assert bool(hit_by_agent[1])
    assert not bool(stepped_state["missile_alive"][0])
    assert miss_by_owner[0] == 0.0


def test_timeout_counts_as_miss_but_dead_target_does_not():
    """A wasted shot (timeout/out-of-bounds) is a miss; a target killed by another
    cause deactivates the missile without charging the owner a miss."""
    env = make_bvr_env(missile_max_flight_time=1.0)
    state = make_bvr_state(env, x=[10.0, 30.0], y=[10.0, 10.0], z=[5.0, 5.0])
    agent_state, _, bvr_state = state
    bvr_state = {
        **bvr_state,
        "missile_x": bvr_state["missile_x"].at[0].set(12.0),
        "missile_y": bvr_state["missile_y"].at[0].set(10.0),
        "missile_z": bvr_state["missile_z"].at[0].set(5.0),
        "missile_vx": bvr_state["missile_vx"].at[0].set(300.0),
        "missile_alive": bvr_state["missile_alive"].at[0].set(True),
        "missile_spent": bvr_state["missile_spent"].at[0].set(True),
        "missile_target": bvr_state["missile_target"].at[0].set(1),
        "missile_age": bvr_state["missile_age"].at[0].set(1.0),
    }

    timed_out_state, _, timeout_miss = env._step_missiles(bvr_state, agent_state)
    dead_target_state, _, dead_target_miss = env._step_missiles(
        {**bvr_state, "missile_age": bvr_state["missile_age"].at[0].set(0.0)},
        {**agent_state, "alive": agent_state["alive"].at[1].set(0.0)},
    )

    # Timeout is a wasted shot: missile deactivates and the owner is charged a miss.
    assert not bool(timed_out_state["missile_alive"][0])
    assert timeout_miss[0] == 1.0
    # Target died to another cause: missile deactivates but the owner is not charged.
    assert not bool(dead_target_state["missile_alive"][0])
    assert dead_target_miss[0] == 0.0


def test_missiles_only_hit_their_assigned_target_not_nearby_friendly_aircraft():
    env = make_bvr_env(
        n_agents=3,
        per_agent_team=jnp.array([0, 0, 1], dtype=jnp.int32),
        missile_kill_radius=0.5,
    )
    env.time_delta = 0.0
    state = make_bvr_state(
        env,
        x=[10.0, 20.0, 40.0],
        y=[10.0, 10.0, 10.0],
        z=[5.0, 5.0, 5.0],
    )
    agent_state, _, bvr_state = state
    bvr_state = {
        **bvr_state,
        "missile_x": bvr_state["missile_x"].at[0].set(20.0),
        "missile_y": bvr_state["missile_y"].at[0].set(10.0),
        "missile_z": bvr_state["missile_z"].at[0].set(5.0),
        "missile_alive": bvr_state["missile_alive"].at[0].set(True),
        "missile_spent": bvr_state["missile_spent"].at[0].set(True),
        "missile_target": bvr_state["missile_target"].at[0].set(2),
    }

    stepped_state, hit_by_agent, miss_by_owner = env._step_missiles(bvr_state, agent_state)

    assert not bool(hit_by_agent[1])
    assert not bool(hit_by_agent[2])
    assert bool(stepped_state["missile_alive"][0])
    assert jnp.all(miss_by_owner == 0.0)


def test_out_of_bounds_missile_deactivates_and_charges_owner_miss():
    env = make_bvr_env(missile_max_flight_time=100.0)
    state = make_bvr_state(env, x=[10.0, 30.0], y=[10.0, 10.0], z=[5.0, 5.0])
    agent_state, _, bvr_state = state
    bvr_state = {
        **bvr_state,
        "missile_x": bvr_state["missile_x"].at[0].set(env.limits[0] - 0.01),
        "missile_y": bvr_state["missile_y"].at[0].set(10.0),
        "missile_z": bvr_state["missile_z"].at[0].set(5.0),
        "missile_vx": bvr_state["missile_vx"].at[0].set(900.0),
        "missile_alive": bvr_state["missile_alive"].at[0].set(True),
        "missile_spent": bvr_state["missile_spent"].at[0].set(True),
        "missile_target": bvr_state["missile_target"].at[0].set(1),
    }

    stepped_state, hit_by_agent, miss_by_owner = env._step_missiles(bvr_state, agent_state)

    assert not bool(stepped_state["missile_alive"][0])
    assert not bool(jnp.any(hit_by_agent))
    assert miss_by_owner[0] == 1.0


def test_action_availability_closes_the_fire_slot_exactly_when_a_launch_is_impossible(key):
    """The fire mask must agree with the launch gate, and never touch flight slots."""
    env = make_bvr_env(missiles_per_agent=1)
    _, reset_state = env.reset(key)
    agent_state, map_state, bvr_state = set_head_on_state(reset_state)
    fire_slot = env.action_spec.slot("fire")

    # Head-on with a full magazine: both shooters hold a track, so fire is live.
    available = env.action_availability((agent_state, map_state, bvr_state))
    assert available.shape == (env.n_agents, env.action_dim)
    assert bool(jnp.all(available[:, env.action_spec.slots("flight_controls")]))
    assert bool(jnp.all(available[:, fire_slot]))

    # A dead shooter, an empty magazine, and no radar track each close the slot.
    dead = {**agent_state, "alive": agent_state["alive"].at[0].set(0.0)}
    assert not bool(env.action_availability((dead, map_state, bvr_state))[0, fire_slot])

    spent = {**bvr_state, "missile_spent": bvr_state["missile_spent"].at[0].set(True)}
    assert not bool(env.action_availability((agent_state, map_state, spent))[0, fire_slot])

    cold = {
        **bvr_state,
        "radar_track": jnp.zeros_like(bvr_state["radar_track"]),
        "radar_fresh": jnp.zeros_like(bvr_state["radar_fresh"]),
        "fused_contact_valid": jnp.zeros_like(bvr_state["fused_contact_valid"]),
    }
    assert not bool(jnp.any(env.action_availability((agent_state, map_state, cold))[:, fire_slot]))


def test_launch_cooldown_blocks_spam_and_reopens_fire_mask(key):
    """A launch closes fire for the configured physical interval, then reopens it."""
    env = make_bvr_env(missiles_per_agent=2, missile_launch_cooldown=0.2)
    _, state = env.reset(key)
    state = set_head_on_state(state)
    fire_slot = env.action_spec.slot("fire")
    fire = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    fire = fire.at[0, fire_slot].set(1.0)
    hold = jnp.zeros_like(fire)

    _, state1, _, _, _ = env.step(state, fire, jax.random.PRNGKey(41))
    assert int(state1[2]["missile_launch_cooldown_steps"][0]) == 1
    assert not bool(env.action_availability(state1)[0, fire_slot])

    _, state2, _, _, _ = env.step(state1, hold, jax.random.PRNGKey(42))
    assert int(state2[2]["missile_launch_cooldown_steps"][0]) == 0
    assert bool(env.action_availability(state2)[0, fire_slot])


def test_masked_fire_slot_marks_requests_the_environment_would_discard(key):
    """A closed fire slot must coincide with a fire request that launches nothing."""
    env = make_bvr_env(missiles_per_agent=1)
    _, reset_state = env.reset(key)
    agent_state, map_state, bvr_state = set_head_on_state(reset_state)
    fire_slot = env.action_spec.slot("fire")
    fire_all = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    fire_all = fire_all.at[:, env.action_spec.slot("fire")].set(1.0)

    # Empty every magazine, so no request can be honoured however hard the policy fires.
    empty = {**bvr_state, "missile_spent": jnp.ones_like(bvr_state["missile_spent"])}
    available = env.action_availability((agent_state, map_state, empty))
    assert not bool(jnp.any(available[:, fire_slot]))

    _, states_next, *_ = env.step((agent_state, map_state, empty), fire_all, key)
    assert jnp.sum(states_next[2]["missile_alive"]) == 0

    # With ammo the slot is open and the same request does put missiles in the air.
    _, states_open, *_ = env.step((agent_state, map_state, bvr_state), fire_all, key)
    assert jnp.sum(states_open[2]["missile_alive"]) == env.n_agents


def test_invalid_missile_parameters_fail_before_simulation():
    for kwargs in (
        {"missiles_per_agent": 1.5},
        {"missile_density_scale_km": 0},
        {"missile_max_speed": 0},
        {"missile_launch_max_range": -1},
        {"missile_motor_accel": float("nan")},
        {"min_launch_track_quality": 1.5},
        {"missile_seeker_half_angle": 0.0},
        {"missile_seeker_half_angle": float("nan")},
        {"missile_seeker_half_angle": float("inf")},
        {"missile_seeker_loss_time": 0.0},
        {"missile_seeker_loss_time": float("nan")},
    ):
        with pytest.raises(ValueError):
            make_bvr_env(**kwargs)
