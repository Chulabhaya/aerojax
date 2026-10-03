"""Non-interference regressions for bounded BVR contact memory and fire control."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import AeroJAXBVR, AeroJAXBVRCaptureFlag, BVRHeuristicPolicy
from tests.bvr_helpers import make_bvr_env, make_bvr_state
from tests.helpers import agent_feature_rows


def contact_metadata(env, observation):
    start = (
        env.obs_var_shared_count
        + env.obs_var_ego_count
        + env.obs_var_bvr_ego_count
        + env.obs_var_inbound_missile_count
    )
    return observation[..., start : start + env.obs_var_bvr_contact_count].reshape(
        *observation.shape[:-1], env.max_agent_in_vec_obs - 1, 4
    )


@pytest.mark.parametrize("env_class", [AeroJAXBVR, AeroJAXBVRCaptureFlag])
def test_retained_direct_and_datalink_contacts_do_not_reveal_hidden_truth(env_class):
    env = env_class(
        n_agents=3,
        per_agent_team=jnp.array([0, 0, 1]),
        use_stochastic_obs=False,
        use_stochastic_comm=False,
    )
    track = jnp.zeros((3, 3)).at[2, 0].set(0.9)
    state = make_bvr_state(env, x=[10, 12, 30], y=[10, 10, 10], z=[5, 6, 5], radar_track=track)
    if isinstance(env, AeroJAXBVRCaptureFlag):
        state = (*state, env._empty_ctf_state())
    observation = env._build_observations(state)
    availability = env.action_availability(state)
    hidden = dict(state[0])
    for name, value in (
        ("x", 95),
        ("y", 90),
        ("z", 14),
        ("heading", 2),
        ("v", 480),
        ("vx", -400),
        ("health", 0),
        ("alive", 0),
    ):
        hidden[name] = hidden[name].at[2].set(value)
    changed = (hidden, *state[1:])
    np.testing.assert_array_equal(env._build_observations(changed)[:2], observation[:2])
    np.testing.assert_array_equal(env.action_availability(changed)[:2], availability[:2])
    # The datalink recipient has a report, but no own-file launch permission.
    assert agent_feature_rows(env, observation[1])[1, 0] == 1
    assert not bool(availability[1, 3])
    assert not bool(contact_metadata(env, observation[1])[:, 2].any())


def test_lost_track_predicts_last_measured_velocity_and_reacquisition_resets_age():
    env = make_bvr_env()
    track = jnp.array([[0, 0], [0.9, 0]], dtype=jnp.float32)
    state = make_bvr_state(env, x=[10, 30], y=[10, 10], z=[5, 5], radar_track=track)
    hidden = {**state[0], "x": state[0]["x"].at[1].set(1.0)}
    updated = jax.jit(env._update_radar_track_file)(hidden, state[2])
    slot = int(jnp.argmax(updated["radar_track_ids"][0] == 1))
    np.testing.assert_allclose(updated["radar_track_state"][0, slot, :3], [30.03, 10, 5], atol=2e-6)
    assert float(updated["radar_track_age"][0, slot]) == pytest.approx(0.1)
    assert float(updated["radar_track"][0, slot]) == pytest.approx(0.825)
    dead_hidden = {
        **hidden,
        "alive": hidden["alive"].at[1].set(0),
        "health": hidden["health"].at[1].set(0),
    }
    also_updated = env._update_radar_track_file(dead_hidden, state[2])
    for name in ("radar_track_ids", "radar_track", "radar_track_age", "radar_track_state"):
        np.testing.assert_array_equal(updated[name][0], also_updated[name][0])
    visible = {**hidden, "x": hidden["x"].at[1].set(35), "health": hidden["health"].at[1].set(0.4)}
    reacquired = env._update_radar_track_file(visible, updated)
    slot = int(jnp.argmax(reacquired["radar_track_ids"][0] == 1))
    assert reacquired["radar_track_age"][0, slot] == 0
    assert reacquired["radar_track_state"][0, slot, 0] == 35
    assert float(reacquired["radar_track_state"][0, slot, 8]) == pytest.approx(0.4)


def test_firing_target_survives_smaller_fused_and_observation_capacities():
    env = make_bvr_env(
        n_agents=4,
        per_agent_team=jnp.array([0, 0, 1, 1]),
        max_fused_contacts=1,
        max_agent_in_vec_obs=2,
    )
    track = jnp.zeros((4, 4)).at[2, 0].set(0.9).at[3, 1].set(0.9)
    state = make_bvr_state(env, x=[10, 12, 20, 60], y=[10] * 4, z=[5, 6, 5, 6], radar_track=track)
    fused_ids, _, _ = env._fused_contact_file(state[0], state[2])
    assert fused_ids[1, 0] == 2  # The nearer datalink report fills the capacity.
    target, valid, _ = env._select_auto_targets(state[0], state[2])
    assert target[1] == 3 and valid[1]
    observation = env._build_observations(state)
    rows = agent_feature_rows(env, observation[1])
    assert float(rows[1, 2] * env.limits[0]) == pytest.approx(48)
    assert contact_metadata(env, observation[1])[0, 3] == 1
    policy = BVRHeuristicPolicy(env, team_id=0)
    context = policy._decode_observation(observation[:2])
    tx, _, _, distance, has_target = policy._fire_control_target(observation[:2], context)
    assert tx[1] == 60 and distance[1] == 48 and has_target[1]
    actions = jnp.zeros((4, 4)).at[1, 3].set(1)
    launched, fired = env._launch_missiles(state[0], state[2], actions, target, valid)
    assert fired[1]
    assert launched["missile_target"][env.missiles_per_agent] == 3


def test_fusion_uses_freshest_stored_report_for_retained_duplicates():
    env = make_bvr_env(n_agents=3, per_agent_team=jnp.array([0, 0, 1]))
    track = jnp.zeros((3, 3)).at[2, 0].set(0.6).at[2, 1].set(0.9)
    state = make_bvr_state(env, x=[10, 12, 30], y=[10] * 3, z=[5, 6, 5], radar_track=track)
    radar = {
        **state[2],
        "radar_track_age": state[2]["radar_track_age"].at[0, 0].set(0.5),
        "radar_track_state": state[2]["radar_track_state"].at[1, 0, 0].set(40),
    }
    ids, records, age, quality, valid = env._fused_contact_records(state[0], radar)
    assert ids[0, 0] == 2 and valid[0, 0]
    assert records[0, 0, 0] == 40 and age[0, 0] == 0
    assert float(quality[0, 0]) == pytest.approx(0.9)


@pytest.mark.parametrize("env_class", [AeroJAXBVR, AeroJAXBVRCaptureFlag])
def test_zero_inbound_capacity_remains_finite_and_jittable(env_class):
    env = env_class(n_agents=2, per_agent_team=jnp.array([0, 1]), max_inbound_missiles_in_obs=0)
    observation, state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert np.isfinite(observation).all()
    result = jax.jit(env.step)(state, jnp.zeros((2, 4)), jax.random.PRNGKey(1))
    assert result[0].shape == observation.shape
    assert np.isfinite(result[0]).all()


def test_fused_record_selection_is_independent_of_teammate_tile_size():
    kwargs = dict(n_agents=6, per_agent_team=jnp.array([0, 0, 0, 1, 1, 1]), max_fused_contacts=2)
    env = make_bvr_env(**kwargs, interaction_tile_size=1)
    track = (
        jnp.zeros((6, 6)).at[3, 0].set(0.9).at[4, 1].set(0.8).at[3, 2].set(0.6).at[5, 2].set(0.9)
    )
    state = make_bvr_state(
        env, x=[10, 11, 12, 20, 50, 40], y=[10] * 6, z=[5] * 6, radar_track=track
    )
    radar = {
        **state[2],
        "radar_track_age": state[2]["radar_track_age"].at[0, 0].set(0.5).at[1, 0].set(0.1),
        "radar_track_state": state[2]["radar_track_state"].at[2, 0, 0].set(70),
    }
    expected = env._fused_contact_records(state[0], radar)
    np.testing.assert_array_equal(expected[0][0], [5, 3])
    np.testing.assert_array_equal(expected[1][0, :, 0], [40, 70])
    for tile in (2, 4, 32):
        other = make_bvr_env(**kwargs, interaction_tile_size=tile)
        result = other._fused_contact_records(state[0], radar)
        for left, right in zip(expected, result, strict=True):
            np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("env_class", [AeroJAXBVR, AeroJAXBVRCaptureFlag])
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(local_aircraft_capacity=0),
        dict(max_inbound_missiles_in_obs=-1),
        dict(missiles_per_agent=0),
        dict(max_radar_tracks=0),
    ],
)
def test_invalid_bvr_capacities_fail_at_construction(env_class, kwargs):
    with pytest.raises(ValueError):
        env_class(n_agents=2, per_agent_team=jnp.array([0, 1]), **kwargs)
