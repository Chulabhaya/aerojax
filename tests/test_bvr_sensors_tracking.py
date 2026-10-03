"""BVR radar, track-quality, target-selection, and datalink tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from aerojax.locality import tiled_nearest_agents
from tests.bvr_helpers import (
    dense_radar_track_from_file,
    make_bvr_env,
    make_bvr_state,
    radar_score_matrix,
)
from tests.helpers import agent_feature_rows


def test_radar_track_builds_only_for_live_hostiles_in_forward_range():
    """Verify radar tracks build only for live hostiles inside forward radar range."""
    env = make_bvr_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        radar_range=20.0,
        radar_track_gain=10.0,
        radar_track_decay=10.0,
    )
    state = make_bvr_state(
        env,
        x=[10.0, 12.0, 18.0, 5.0],
        y=[10.0, 10.0, 10.0, 10.0],
        z=[5.0, 5.0, 5.0, 5.0],
        heading=[0.0, 0.0, 0.0, 0.0],
    )
    agent_state, _, bvr_state = state

    updated = env._update_radar_track_file(agent_state, bvr_state)
    track = dense_radar_track_from_file(env, updated)

    assert track[2, 0] > 0.5  # Enemy 2 is in front with strong but range-scaled evidence.
    assert track[2, 0] < 1.0  # Continuous track gain does not saturate instantly.
    assert track[3, 0] == 0.0  # Enemy 3 is behind observer 0.
    assert track[1, 0] == 0.0  # Friendly aircraft are not radar targets.
    assert track[0, 0] == 0.0  # Self-track is always masked out.


def test_radar_score_is_continuous_in_range_and_azimuth():
    """Verify radar evidence weakens smoothly with range and off-boresight angle."""
    env = make_bvr_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 1, 1, 1], dtype=jnp.int32),
        radar_range=100.0,
    )
    state = make_bvr_state(
        env,
        x=[10.0, 20.0, 50.0, 20.0],
        y=[10.0, 10.0, 10.0, 20.0],
        z=[5.0, 5.0, 5.0, 5.0],
        heading=[0.0, 0.0, 0.0, 0.0],
    )

    score = radar_score_matrix(env, state[0])

    assert score[1, 0] > score[2, 0]  # Same boresight angle, farther target.
    assert score[1, 0] > score[3, 0]  # Same forward range, larger azimuth error.
    assert score[2, 0] > 0.0
    assert score[3, 0] > 0.0


def test_radar_score_respects_independent_vertical_scan_limit():
    """Verify the BVR radar has a real elevation gate, not just one broad cone."""
    env = make_bvr_env(
        n_agents=3,
        per_agent_team=jnp.array([0, 1, 1], dtype=jnp.int32),
        radar_range=100.0,
        radar_vertical_angle=jnp.deg2rad(20.0),
    )
    state = make_bvr_state(
        env,
        x=[10.0, 20.0, 20.0],
        y=[10.0, 10.0, 10.0],
        z=[5.0, 5.0, 10.0],
        heading=[0.0, 0.0, 0.0],
    )

    score = radar_score_matrix(env, state[0])

    assert score[1, 0] > 0.0  # Same-altitude target is inside the vertical gate.
    assert score[2, 0] == 0.0  # High target exceeds the ±10° elevation limit.


def test_track_quality_builds_slowly_at_scan_edge_and_decays_when_lost():
    """Verify weak edge evidence builds slowly while zero evidence decays tracks."""
    env = make_bvr_env(
        radar_range=100.0,
        radar_track_gain=2.0,
        radar_track_decay=5.0,
        radar_horizontal_angle=jnp.deg2rad(140.0),
    )
    edge_y = 10.0 + 10.0 * jnp.tan(jnp.deg2rad(65.0))
    edge_state = make_bvr_state(
        env,
        x=[10.0, 20.0],
        y=[10.0, edge_y],
        z=[5.0, 5.0],
        heading=[0.0, jnp.pi],
    )
    lost_state = make_bvr_state(
        env,
        x=[10.0, 5.0],
        y=[10.0, 10.0],
        z=[5.0, 5.0],
        heading=[0.0, jnp.pi],
        radar_track=jnp.array([[0.0, 0.0], [0.5, 0.0]], dtype=jnp.float32),
    )

    edge_track = dense_radar_track_from_file(
        env, env._update_radar_track_file(edge_state[0], edge_state[2])
    )
    decayed_track = dense_radar_track_from_file(
        env, env._update_radar_track_file(lost_state[0], lost_state[2])
    )

    assert 0.0 < edge_track[1, 0] < 0.05
    assert decayed_track[1, 0] < 0.5


def test_radar_track_decays_without_revealing_hidden_target_death():
    """Hidden target death supplies no fresh evidence; dead observers lose their files."""
    env = make_bvr_env(radar_track_gain=0.0, radar_track_decay=5.0)
    prev_track = jnp.array([[0.0, 0.8], [0.7, 0.0]], dtype=jnp.float32)
    state = make_bvr_state(
        env,
        x=[10.0, 30.0],
        y=[10.0, 10.0],
        z=[5.0, 5.0],
        heading=[0.0, jnp.pi],
        alive=[1.0, 0.0],
        radar_track=prev_track,
    )
    agent_state, _, _ = state

    track = dense_radar_track_from_file(env, env._update_radar_track_file(agent_state, state[2]))

    assert jnp.isclose(track[1, 0], 0.2)  # Decays normally without a hidden death cue.
    assert track[0, 1] == 0.0  # Dead observer cannot keep tracks either.


def test_auto_target_selection_chooses_nearest_valid_hostile_track():
    """Verify auto-targeting selects the nearest valid hostile radar track."""
    env = make_bvr_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        min_launch_track_quality=0.5,
        missile_launch_max_range=80.0,
    )
    radar_track = jnp.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.7, 0.0, 0.0, 0.0],
            [0.9, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    state = make_bvr_state(
        env,
        x=[10.0, 12.0, 20.0, 40.0],
        y=[10.0, 10.0, 10.0, 10.0],
        z=[5.0, 5.0, 5.0, 5.0],
        radar_track=radar_track,
    )
    agent_state, _, bvr_state = state

    target_for_agent, has_target, _ = env._select_auto_targets(agent_state, bvr_state)

    assert bool(has_target[0])
    assert int(target_for_agent[0]) == 2  # Target 2 is the nearer valid hostile track.
    assert not bool(has_target[1])  # Agent 1 has no qualifying tracks.


def test_auto_target_selection_rejects_low_quality_or_out_of_range_tracks():
    """Verify auto-targeting rejects weak tracks and out-of-range targets."""
    env = make_bvr_env(
        n_agents=3,
        per_agent_team=jnp.array([0, 1, 1], dtype=jnp.int32),
        min_launch_track_quality=0.5,
        missile_launch_max_range=20.0,
    )
    radar_track = jnp.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.9, 0.0, 0.0]], dtype=jnp.float32)
    state = make_bvr_state(
        env,
        x=[10.0, 15.0, 80.0],
        y=[10.0, 10.0, 10.0],
        z=[5.0, 5.0, 5.0],
        radar_track=radar_track,
    )
    agent_state, _, bvr_state = state

    _, has_target, _ = env._select_auto_targets(agent_state, bvr_state)

    assert not bool(has_target[0])


def test_datalink_shares_allied_tracks_without_enemy_track_leakage():
    """Verify datalink sharing does not leak enemy-owned track information."""
    env = make_bvr_env(
        n_agents=3,
        per_agent_team=jnp.array([0, 0, 1], dtype=jnp.int32),
        max_agent_in_vec_obs=3,
        datalink_range=10.0,
        min_launch_track_quality=0.5,
    )
    radar_track = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.9],  # Enemy observer tracks ally 1; should not leak to agent 0.
            [0.0, 0.9, 0.0],  # Ally 1 tracks enemy 2; should share with agent 0.
        ],
        dtype=jnp.float32,
    )
    state = make_bvr_state(
        env,
        x=[10.0, 12.0, 30.0],
        y=[10.0, 10.0, 10.0],
        z=[5.0, 5.0, 5.0],
        radar_track=radar_track,
    )

    obs0 = env.get_observation(
        state,
        radar_track,
        jnp.zeros(env.n_agents, dtype=jnp.float32),
        jax.random.PRNGKey(0),
        0,
    )
    rows = agent_feature_rows(env, obs0)

    fused_ids, _, fused_valid = env._fused_contact_file(state[0], state[2])
    agent0_fused = np.asarray(fused_ids[0])[np.asarray(fused_valid[0])].tolist()
    assert agent0_fused == [2]  # Allied observer contributes enemy 2 only.

    seen = np.asarray(rows[:, 0]) > 0.5
    same_team = np.asarray(rows[:, 1]) > 0.5
    assert np.sum(seen & ~same_team) == 1  # Exactly enemy 2 is shared as hostile.
    assert np.sum(seen & same_team) == 2  # Ego and the in-range ally are known.


def test_bvr_radar_tracks_are_global_yaw_rotation_invariant():
    """Verify BVR radar detection is invariant to a rigid yaw rotation."""
    env = make_bvr_env(
        radar_range=80.0,
        radar_track_gain=10.0,
        radar_track_decay=10.0,
    )
    base_heading = jnp.arctan2(5.0, 10.0)
    base_state = make_bvr_state(
        env,
        x=[20.0, 30.0],
        y=[20.0, 25.0],
        z=[5.0, 6.0],
        heading=[base_heading, 0.0],
    )

    # Rotate both aircraft positions and headings by +90 degrees around the origin.
    rotated_state = make_bvr_state(
        env,
        x=[-20.0, -25.0],
        y=[20.0, 30.0],
        z=[5.0, 6.0],
        heading=[base_heading + jnp.pi / 2.0, jnp.pi / 2.0],
    )

    base_track = dense_radar_track_from_file(
        env, env._update_radar_track_file(base_state[0], base_state[2])
    )
    rotated_track = dense_radar_track_from_file(
        env, env._update_radar_track_file(rotated_state[0], rotated_state[2])
    )

    np.testing.assert_allclose(base_track[1, 0], rotated_track[1, 0], atol=1e-6)
    np.testing.assert_allclose(base_track[0, 1], rotated_track[0, 1], atol=1e-6)


def test_datalink_range_blocks_out_of_range_allied_tracks():
    """Verify allies outside datalink range do not share their radar tracks."""
    env = make_bvr_env(
        n_agents=3,
        per_agent_team=jnp.array([0, 0, 1], dtype=jnp.int32),
        max_agent_in_vec_obs=3,
        datalink_range=5.0,
        min_launch_track_quality=0.5,
    )
    radar_track = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.9, 0.0],  # Ally 1 sees enemy 2, but is too far from agent 0.
        ],
        dtype=jnp.float32,
    )
    state = make_bvr_state(
        env,
        x=[10.0, 30.0, 35.0],
        y=[10.0, 10.0, 10.0],
        z=[5.0, 5.0, 5.0],
        radar_track=radar_track,
    )

    obs0 = env.get_observation(
        state,
        radar_track,
        jnp.zeros(env.n_agents, dtype=jnp.float32),
        jax.random.PRNGKey(0),
        0,
    )
    rows = agent_feature_rows(env, obs0)

    assert rows[2, 0] == 0.0


def test_auto_target_selection_distributes_large_team_over_local_threat_set():
    """Binary fire requests use deterministic local fire-control allocation at large N."""
    env = make_bvr_env(
        n_agents=8,
        per_agent_team=jnp.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=jnp.int32),
        min_launch_track_quality=0.1,
        missile_launch_max_range=100.0,
    )
    track = jnp.zeros((8, 8), dtype=jnp.float32)
    for shooter in range(4):
        track = track.at[4:8, shooter].set(1.0)
    agent_state, _, bvr_state = make_bvr_state(
        env,
        x=[10.0, 10.0, 10.0, 10.0, 20.0, 25.0, 30.0, 35.0],
        y=[10.0] * 8,
        z=[5.0] * 8,
        radar_track=track,
    )

    targets, has_target, _ = env._select_auto_targets(agent_state, bvr_state)
    assert jnp.all(has_target[:4])
    assert jnp.array_equal(targets[:4], jnp.array([4, 5, 6, 7], dtype=jnp.int32))


def test_datalink_scans_all_in_range_teammates_before_contact_capacity():
    """A teammate outside the eight displayed friend slots can still share a track."""
    n = 11
    teams = jnp.array([0] * 10 + [1], dtype=jnp.int32)
    env = make_bvr_env(
        n_agents=n,
        per_agent_team=teams,
        local_aircraft_capacity=8,
        max_radar_tracks=8,
        max_fused_contacts=8,
        datalink_range=20.0,
        min_launch_track_quality=0.5,
    )
    radar_track = jnp.zeros((n, n), dtype=jnp.float32).at[10, 9].set(0.9)
    x = [10.0] + [10.5 + 0.5 * i for i in range(1, 10)] + [25.0]
    agent_state, _, bvr_state = make_bvr_state(
        env,
        x=x,
        y=[10.0] * n,
        z=[5.0] * n,
        radar_track=radar_track,
    )

    nearest_friend_ids, _, nearest_friend_valid = tiled_nearest_agents(
        agent_state,
        env._per_agent_team,
        capacity=env.local_aircraft_capacity,
        block_size=env.interaction_tile_size,
        relation="friendly",
        max_range=env.datalink_range,
    )
    assert 9 not in set(
        np.asarray(nearest_friend_ids[0])[np.asarray(nearest_friend_valid[0])].tolist()
    )

    fused_ids, _, fused_valid = env._fused_contact_file(agent_state, bvr_state)
    valid_ids = np.asarray(fused_ids[0])[np.asarray(fused_valid[0])].tolist()
    assert 10 in valid_ids
