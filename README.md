# AeroJAX

AeroJAX is a multi-agent aerial combat environment built in JAX. It combines
three-dimensional flight dynamics, partially observed team combat, stochastic
sensing and communication, and scripted opponents. Reset, simulation steps, and
policies support `jax.jit` and `jax.vmap` for parallel training and evaluation.

## Install

Python 3.14 is recommended. From a checkout of this repository:

```sh
python -m pip install -e .
```

JAX is the only runtime dependency. Install a suitable JAX accelerator wheel
separately for GPU or TPU execution. The environment and scripted opponents run
independently of any training framework.

## Run a dogfight

```python
import jax
import jax.numpy as jnp
from aerojax import make_dogfight, with_heuristic_opponent

env = with_heuristic_opponent(make_dogfight(team_size=8))
reset, step = jax.jit(env.reset), jax.jit(env.step)
observation, state = reset(jax.random.PRNGKey(0))
action = jnp.zeros((env.n_agents, 3), dtype=jnp.float32)
observation, state, reward, agent_done, episode_done = step(state, action)
```

Team 0 is controlled by the learner; team 1 uses the observation-based scripted
policy. `make_dogfight` builds equal teams on an empty map, with eight aircraft per
team by default. It accepts any positive integer team size and environment keyword
overrides, for example `make_dogfight(4, max_episode_length=1000)`.

The default dogfight horizon is 5,000 steps, with a 0.1-second simulation step.
Learned actions are `[aileron, elevator, throttle]` in `[-1, 1]`. Each aircraft
receives a vector observation. The returned `OpponentState` contains the full raw
state, the next random key, cached opponent actions, and all aircraft observations.
A complete runnable episode is in [`examples/rollout.py`](examples/rollout.py):

```sh
python examples/rollout.py --team-size 2 --seed 0
```

Configure environments before compiling them. To batch independent episodes, use
`jax.jit(jax.vmap(env.reset))` and `jax.jit(jax.vmap(env.step))` with batched keys,
states, and actions.

## Direct environment control

`make_dogfight` returns a raw `AeroJAX` environment. Its API accepts joint actions
for every aircraft and an explicit random key for each transition:

```python
raw_env = make_dogfight(4)
observation, raw_state = raw_env.reset(jax.random.PRNGKey(0))
observation, raw_state, reward, agent_done, episode_done = raw_env.step(
    raw_state, jnp.zeros((raw_env.n_agents, 3)), jax.random.PRNGKey(1)
)
```

`ScenarioBuilder` supports heterogeneous aircraft, unequal teams, and custom maps.
`AeroJAX` exposes the underlying dynamics, sensing, communication, reward, and
observation parameters. Its constructor's default horizon is 1,000 steps;
`make_dogfight` selects 5,000.

## Scripted policies

`HeuristicPolicy(raw_env)` provides two independently callable policies:
`observation_action` uses sensed contacts and `privileged_action` uses full enemy
state. Both accept `(key, observation, spawn_xyz, step, own_state, enemy_state)`
and return normalized `[heading, speed, altitude]` commands. A team state is a
`(per_aircraft_dictionary, map_dictionary)` pair, sliced to that team's aircraft;
`spawn_xyz` has shape `(team_size, 3)` in kilometres.

Enable the receiving team's heuristic flight model before passing these commands
to the raw environment:

```python
from aerojax import HeuristicPolicy

raw_env = make_dogfight(4)
raw_env.set_heuristic_model_team1(True)
observation, raw_state = raw_env.reset(jax.random.PRNGKey(0))
n = raw_env.n_agents_team0
own = jax.tree.map(lambda x: x[n:], raw_state[0])
enemy = jax.tree.map(lambda x: x[:n], raw_state[0])
spawn_xyz = jnp.stack([own[axis] for axis in ("x", "y", "z")], axis=-1)
controller = HeuristicPolicy(raw_env)
policy = jax.jit(controller.observation_action)
opponent_action = policy(
    jax.random.PRNGKey(1),
    observation[n:],
    spawn_xyz,
    0,
    (own, raw_state[1]),
    (enemy, raw_state[1]),
)
joint_action = jnp.concatenate([jnp.zeros((n, 3)), opponent_action])
observation, raw_state, reward, agent_done, episode_done = raw_env.step(
    raw_state, joint_action, jax.random.PRNGKey(2)
)
```

`with_heuristic_opponent` handles team slicing, initial positions, random keys,
and action caching automatically. Pass `privileged=True` to select the full-state
policy. This composition requires contiguous, nonempty teams 0 and 1.

## Episode and reward semantics

| Property | Behavior |
| --- | --- |
| Opponent timing | An action is computed at reset and after each step, then cached for the next transition |
| Rewards | Kill and win terms, divided by total aircraft count when normalization is enabled; aircraft dead before the transition receive zero |
| Per-aircraft done | Indicates aircraft death, separately from episode completion |
| Episode completion | Team elimination, mutual destruction, or horizon |
| Win | Team 0 has strictly more surviving aircraft than team 1 at episode completion |
| Draw | Equal survivor counts, including mutual destruction, are non-wins |
| Action availability | All three controls remain available, including for disabled aircraft |

Training adapters should use `1 - agent_done` for per-aircraft discounts, including
surviving aircraft at the horizon. For a central critic, the opponent composition
retains all aircraft observations in `state.observation`.

## Development

```sh
python -m pip install -e '.[dev]'
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

Tests cover environment defaults, deterministic complete episodes, rewards,
elimination and horizon rules, both scripted policies, JIT, batching, and runtime
dependency isolation. CI runs Ruff, formatting checks, and the complete test suite
on Python 3.14. MAPX maintains its own adapter and training integration tests.

Based on [Gigastep](https://github.com/mlech26l/gigastep). See [LICENSE](LICENSE)
and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for attribution.
