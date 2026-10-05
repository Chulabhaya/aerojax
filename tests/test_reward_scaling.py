import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aerojax import make_scenario
from aerojax.wvr_env import AeroJAXWVR


@pytest.mark.parametrize("team_size", [4, 128])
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


@pytest.mark.parametrize("scenario", ["wvr_8_vs_8", "bvr_8_vs_8", "bvr_ctf_8_vs_8"])
def test_idle_biases_are_team_shared_scaled_and_absorbing(scenario):
    env = make_scenario(
        scenario,
        use_stochastic_obs=False,
        use_stochastic_comm=False,
        reward_defeat_one_opponent=0,
        reward_game_won=0,
        reward_idle=2,
        per_agent_idle_reward=jnp.arange(1, 17, dtype=jnp.float32),
        debug_reward=True,
    )
    _, state = env.reset(jax.random.key(3))
    aircraft = {
        **state[0],
        "alive": state[0]["alive"].at[1].set(0),
        "health": state[0]["health"].at[1].set(0),
        "x": state[0]["x"].at[0].set(-1),
    }
    state = (aircraft, *state[1:])
    state = env.set_aux_reward_factor(state, 0.4)
    _, state, reward, dead, _ = jax.jit(env.step)(
        state, jnp.zeros((16, env.action_dim)), jax.random.key(4)
    )
    expected = np.array([1.6992] * 8 + [4.9992] * 8)
    expected[1] = 0
    assert bool(dead[0]) and bool(dead[1])
    np.testing.assert_allclose(reward, expected, atol=2e-6)
    np.testing.assert_allclose(state[0]["reward_idle"], expected, atol=2e-6)
    np.testing.assert_allclose(
        sum(value for name, value in state[0].items() if name.startswith("reward_")),
        reward,
        atol=2e-6,
    )
