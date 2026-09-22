import jax.numpy as jnp
import pytest

from aerojax import make_scenario
from aerojax.wvr_env import AeroJAXWVR


@pytest.mark.parametrize("team_size", [4, 8, 16, 32, 64, 128])
def test_symmetric_attrition_scale_is_population_invariant(team_size: int) -> None:
    teams = jnp.array([0] * team_size + [1] * team_size, dtype=jnp.int32)
    env = AeroJAXWVR(n_agents=2 * team_size, per_agent_team=teams)

    one_kill_t0, one_kill_t1 = env._normalized_attrition_values(0.0, 1.0)
    assert float(one_kill_t0) == pytest.approx(1.0 / team_size)
    assert float(one_kill_t1) == pytest.approx(-1.0 / team_size)

    wipe_t0, wipe_t1 = env._normalized_attrition_values(0.0, float(team_size))
    assert float(wipe_t0) == pytest.approx(1.0)
    assert float(wipe_t1) == pytest.approx(-1.0)


def test_asymmetric_attrition_is_zero_sum_and_normalized_by_losing_roster() -> None:
    teams = jnp.array([0, 0] + [1] * 8, dtype=jnp.int32)
    env = AeroJAXWVR(n_agents=10, per_agent_team=teams)

    t0, t1 = env._normalized_attrition_values(0.0, 1.0)
    assert float(t0) == pytest.approx(1.0 / 8.0)
    assert float(t1) == pytest.approx(-1.0 / 8.0)

    t0, t1 = env._normalized_attrition_values(1.0, 0.0)
    assert float(t0) == pytest.approx(-1.0 / 2.0)
    assert float(t1) == pytest.approx(1.0 / 2.0)

    t0, t1 = env._normalized_attrition_values(2.0, 8.0)
    assert float(t0) == pytest.approx(0.0)
    assert float(t1) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "scenario",
    [
        "wvr_8_vs_8",
        "wvr_32_vs_32",
        "wvr_128_vs_128",
        "bvr_4_vs_4",
        "bvr_8_vs_8",
        "bvr_32_vs_32",
        "bvr_128_vs_128",
        "bvr_ctf_4_vs_4",
        "bvr_ctf_8_vs_8",
        "bvr_ctf_32_vs_32",
        "bvr_ctf_128_vs_128",
    ],
)
def test_combat_builtins_use_size_normalized_event_rewards(scenario: str) -> None:
    env = make_scenario(scenario)
    assert env.divide_reward_by_team_size is True
    full_enemy_loss, opponent_value = env._normalized_attrition_values(
        0.0, float(env.n_agents_team1)
    )
    assert float(full_enemy_loss) == pytest.approx(1.0)
    assert float(opponent_value) == pytest.approx(-1.0)


@pytest.mark.parametrize("scenario", ["bvr_ctf_16_vs_16", "bvr_ctf_64_vs_64", "bvr_ctf_128_vs_128"])
def test_ctf_large_team_objective_quorum_is_bounded(scenario: str) -> None:
    env = make_scenario(scenario)
    assert 1 <= env.capture_quorum <= env.capture_quorum_max == 8


@pytest.mark.parametrize(
    "scenario",
    ["waypoint_8_agent", "waypoint_32_agent", "waypoint_64_agent", "waypoint_128_agent"],
)
def test_waypoint_shared_objective_magnitude_does_not_scale_with_population(scenario: str) -> None:
    env = make_scenario(scenario)
    assert env.reward_hit_waypoint == pytest.approx(10.0)
    assert env.reward_team_failure == pytest.approx(5.0)
    assert env.reward_step == pytest.approx(0.0)
