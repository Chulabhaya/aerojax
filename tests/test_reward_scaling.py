import jax.numpy as jnp
import pytest

from aerojax import make_scenario
from aerojax.wvr_env import AeroJAXWVR


@pytest.mark.parametrize("team_size", [1, 2, 4, 12, 32, 100])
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
        "wvr_1_vs_1",
        "wvr_12_vs_12",
        "wvr_100_vs_100",
        "bvr_1_vs_1",
        "bvr_12_vs_12",
        "bvr_100_vs_100",
        "bvr_ctf_1_vs_1",
        "bvr_ctf_12_vs_12",
        "bvr_ctf_100_vs_100",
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


@pytest.mark.parametrize("scenario", ["bvr_ctf_12_vs_12", "bvr_ctf_32_vs_32", "bvr_ctf_100_vs_100"])
def test_ctf_large_team_objective_quorum_is_bounded(scenario: str) -> None:
    env = make_scenario(scenario)
    assert 1 <= env.capture_quorum <= env.capture_quorum_max == 8


@pytest.mark.parametrize(
    "scenario",
    ["waypoint_single_agent", "waypoint_large_team", "waypoint_64_agent", "waypoint_200_agent"],
)
def test_waypoint_shared_objective_magnitude_does_not_scale_with_population(scenario: str) -> None:
    env = make_scenario(scenario)
    assert env.reward_hit_waypoint == pytest.approx(10.0)
    assert env.reward_team_failure == pytest.approx(5.0)
    assert env.reward_step == pytest.approx(0.0)
