# AeroJAX

AeroJAX is a multi-agent aerial combat environment built in JAX. It combines
three-dimensional flight dynamics, partially observed team combat, stochastic
sensing and communication, and scripted opponents. Simulation and policies
support `jax.jit` and `jax.vmap` for parallel training and evaluation.

## Install

Python 3.14 is recommended. From a checkout of this repository:

```sh
python -m pip install -e .
```

JAX is the only runtime dependency. Install a suitable JAX accelerator wheel
separately for GPU or TPU execution. AeroJAX runs independently of any training
framework.

## Run a dogfight

```python
import jax
import jax.numpy as jnp
from aerojax import make_dogfight, with_heuristic_opponent

env = with_heuristic_opponent(make_dogfight(team_size=8))
reset, step = jax.jit(env.reset), jax.jit(env.step)
observation, state = reset(jax.random.PRNGKey(0))
action = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
observation, state, reward, agent_done, episode_done = step(state, action)
```

Team 0 is controlled by the learner; team 1 uses the observation-based scripted
policy. `make_dogfight` builds equal teams on an empty map, with eight aircraft per
team by default. It accepts any positive integer team size and constructor keyword
overrides, for example `make_dogfight(4, max_episode_length=1000)`.

The default dogfight horizon is 5,000 steps, with a 0.1-second simulation step.
Learner actions are `[aileron, elevator, throttle]` in `[-1, 1]`. Each aircraft
receives a vector observation. A complete episode example is available:

```sh
python examples/rollout.py --team-size 2 --seed 0
```

Configure each environment before compiling bound methods. Batch independent
episodes with `jax.jit(jax.vmap(env.reset))` and `jax.jit(jax.vmap(env.step))`,
using batched keys, states, and actions.

## Environment and policies

The API separates three responsibilities:

| Component | Responsibility |
| --- | --- |
| `AeroJAX` | Joint aircraft dynamics, sensing, combat, rewards, and observations |
| `TeamPolicy` | Team actions and recurrent policy state, given explicit parameters |
| `OpponentEnv` / `PolicyMatch` | Team routing, policy invocation, and match execution |

`AeroJAX` accepts joint actions for every aircraft and an explicit random key:

```python
raw_env = make_dogfight(4)
observation, raw_state = raw_env.reset(jax.random.PRNGKey(0))
observation, raw_state, reward, agent_done, episode_done = raw_env.step(
    raw_state, jnp.zeros((raw_env.n_agents, raw_env.action_dim)), jax.random.PRNGKey(1)
)
```

Raw state is an `(aircraft_dictionary, map_dictionary)` PyTree.
`ScenarioBuilder` supports heterogeneous aircraft, unequal teams, and map settings.
The raw constructor's default horizon is 1,000 steps; `make_dogfight` selects 5,000.

`action_spec` describes named action blocks; `action_spec.slots("flight")` selects
all three continuous controls. `action_space` provides bounds and seeded samples.
`team_indices(team_id)` gives roster indices, and `action_availability(raw_state)`
returns per-aircraft control availability. `team_won(raw_state, team_id)` compares
survivor counts; evaluate it at episode completion.

## Opponent environments

`with_heuristic_opponent` constructs an `OpponentEnv` with a built-in controller.
The composition is also explicit:

```python
from aerojax import OpponentEnv, make_heuristic_policy

raw_env = make_dogfight(4)
opponent = make_heuristic_policy(raw_env, team_id=1)
env = OpponentEnv(raw_env, opponent, learner_team=0)
observation, state = jax.jit(env.reset)(jax.random.PRNGKey(2))
observation, state, reward, agent_done, episode_done = jax.jit(env.step)(
    state, jnp.zeros((env.n_agents, env.action_dim))
)
```

Either team can be the learner, including unequal or interleaved rosters. The
opponent policy selects its team's flight model; the learner's configured model
is retained. `OpponentState` contains `env_state`, full `observation`,
`opponent_policy_state`, per-aircraft `dones`, `step`, and the continuation `key`.

Reset initializes policy state. Each step computes an opponent action from the
current observation and the supplied `opponent_params`, then advances both teams
together. Recurrent policy state advances once per transition. Learned opponents
receive parameter PyTrees through `reset(key, opponent_params)` and
`step(state, action, opponent_params=opponent_params)`; step parameters apply to
that transition. For self-play or league evaluation, a fixed opponent snapshot
throughout each episode keeps recurrent state consistent with its weights.

`step(state, action)` continues `state.key`; `step(state, action, key)` replaces
that stream with an explicit key. Each step splits its key for the opponent,
simulator, and continuation stream.

## Team policies and matches

A `TeamPolicy` provides static `team_id` and `control_mode` attributes and two
functional methods:

- `initial_state(params, observation, key)` returns the episode's policy state.
- `act(params, policy_state, observation, action_mask, done, step, key)` returns
  `(action, next_policy_state)`.

Parameters and recurrent state are JAX PyTrees. They stay explicit at runtime,
so parameter sharing and different opponent snapshots use the same compiled
policy code. The observation interface supplies no privileged simulator state.
`PrivilegedTeamPolicy` instead implements `act_with_state`, which receives the
same arguments followed by the full raw state.

A minimal learned-policy interface can be implemented without a training framework:

```python
from aerojax import AircraftControlMode, PolicyMatch


class LinearPolicy:
    control_mode = AircraftControlMode.RAW

    def __init__(self, team_id):
        self.team_id = team_id

    def initial_state(self, params, observation, key):
        return ()

    def act(self, params, policy_state, observation, action_mask, done, step, key):
        action = jnp.tanh(observation @ params["weights"] + params["bias"])
        return action, policy_state


raw_env = make_dogfight(2, max_episode_length=20)
match = PolicyMatch(raw_env, LinearPolicy(0), LinearPolicy(1))
params0 = {
    "weights": jnp.zeros((raw_env.observation_space.shape[0], raw_env.action_dim)),
    "bias": jnp.array([0.1, -0.1, 0.2]),
}
params1 = {**params0, "bias": -params0["bias"]}
state = jax.jit(match.reset)(jax.random.PRNGKey(3), params0, params1)
state, transition = jax.jit(match.step)(state, jax.random.PRNGKey(4), params0, params1)
final_state = jax.jit(match.run)(jax.random.PRNGKey(5), params0, params1)
```

`PolicyMatch` accepts two policies and explicit keys and parameters. `run` returns
the terminal state without allocating a trajectory. `rollout` returns the final
state and a fixed-horizon `MatchTransition` trajectory; it requires a finite
horizon. After termination, padding retains terminal observations and death flags
and emits zero actions and rewards without advancing policies or the simulator.
Both methods support JIT and batching.

## Scripted controllers

`make_heuristic_policy(env, team_id)` creates an observation-based pursuit/flanking
controller with boundary avoidance. Pass `privileged=True` for a controller that
uses full enemy state. Both command normalized `[heading, speed, altitude]`
setpoints and select the receiving team's setpoint flight model when composed.
`make_heuristic_match(env)` constructs a two-controller `PolicyMatch`.

For direct tactical calls, `HeuristicPolicy(env)` exposes `observation_action` and
`privileged_action`. Their arguments are
`(key, observation, spawn_xyz, step, own_state, enemy_state)`; team states contain
team-sliced aircraft dictionaries and the shared map dictionary. Enable that
team's heuristic flight model before applying these setpoint commands to the raw
environment. The built-in controllers are deterministic; `key` and `spawn_xyz`
are accepted but unused.

## Episode and reward semantics

| Property | Behavior |
| --- | --- |
| Rewards | Kill and win terms, divided by total aircraft count when normalization is enabled; aircraft dead before the transition receive zero |
| Per-aircraft done | Aircraft death, separately from episode completion |
| Episode completion | Team elimination, mutual destruction, or horizon |
| Win | Strictly more surviving aircraft than the opposing team at episode completion |
| Draw | Equal survivor counts, including mutual destruction, are non-wins |
| Action availability | All three controls remain available, including for disabled aircraft |

Training adapters should use `1 - agent_done` for per-aircraft discounts, including
surviving aircraft at the horizon. For a central critic, `OpponentEnv` retains all
aircraft observations in `state.observation`.

## Development

```sh
python -m pip install -e '.[dev]'
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

Tests cover deterministic episodes, rewards and termination, native policy
composition, recurrent state, runtime parameters, team routing, action metadata,
JIT, batching, and runtime dependency isolation. CI runs Ruff, formatting checks,
and the complete test suite on Python 3.14. MAPX maintains its own adapter and
training integration tests.

Based on [Gigastep](https://github.com/mlech26l/gigastep). See [LICENSE](LICENSE).
