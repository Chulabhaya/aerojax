# AeroJAX

AeroJAX is a JAX-based multi-agent aerial combat reinforcement-learning environment with simplified 3D flight dynamics, cone-based sensing, lock-on damage, optional obstacles, and heterogeneous agent capabilities.

The project is based on [Gigastep](https://github.com/mlech26l/gigastep) and is designed for fast vectorized simulation in MARL experiments.

## Install

```bash
pip install -e .
```

## Quick start

```python
import jax
import jax.numpy as jnp
from aerojax import make_scenario

# Built-in scenarios use the pattern:
# <base>_<fobs|pobs>_vec_<maps|void>_cont
env = make_scenario("identical_2_vs_2_pobs_vec_void_cont")

key = jax.random.PRNGKey(0)
obs, state = env.reset(key)

actions = jnp.zeros((env.n_agents, 3), dtype=jnp.float32)
obs, state, reward, dones, episode_done = env.step(state, actions, key)
```

Actions are continuous triples in `[-1, 1]` per agent:

- `aileron`: roll-rate command
- `elevator`: angle-of-attack-rate command
- `throttle`: thrust command mapped to `[0, 1]`

## Scenarios

Use `aerojax.list_scenarios()` to inspect available built-in scenario names, or build custom scenarios with `ScenarioBuilder`.

```python
from aerojax import ScenarioBuilder

builder = ScenarioBuilder()
builder.add_type(team=0, agent_type="default")
builder.add_type(team=1, agent_type="faster")
builder.set_map("empty")

env = builder.make(max_episode_length=500)
```

## Testing

AeroJAX includes a pytest suite covering core reset/step behavior, physics control responses, sensor visibility, communication filtering, damage, collision/out-of-bounds rewards, waypoint stepping, and scenario construction.

```bash
pip install -e .[dev]
pytest
```
