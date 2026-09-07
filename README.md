# AeroJAX

AeroJAX is a JAX-based multi-agent aerial environment with simplified 3D flight
dynamics and task-specific environments for within-visual-range combat,
beyond-visual-range missile combat, BVR capture-the-flag, and waypoint navigation.

The project is based on [Gigastep](https://github.com/mlech26l/gigastep) and is
designed for fast vectorized simulation in MARL experiments.

## Install

```bash
pip install -e .
```

The core package intentionally depends only on JAX. Test and lint tooling live in the
optional `dev` extra.

## Quick start

```python
import jax
import jax.numpy as jnp
from aerojax import make_scenario

# Built-in scenarios are task-explicit: wvr_*, bvr_*, or waypoint_*.
env = make_scenario("wvr_2_vs_2")

key = jax.random.PRNGKey(0)
obs, state = env.reset(key)

actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
obs, state, reward, dones, episode_done = env.step(state, actions, key)
```

## Environments

AeroJAX exposes four concrete environments:

- `AeroJAXWVR`: 3D aircraft controls with visual/cone sensing and direct lock-on damage.
- `AeroJAXBVR`: 4D action space `[aileron, elevator, throttle, fire]` with
  continuous body-frame radar tracks, fixed missile slots, and missile flyout physics.
- `AeroJAXBVRCaptureFlag`: BVR radar/missile combat with a team-0 flag-capture
  objective and shared attacker/defender observations.
- `AeroJAXWaypoint`: 3D aircraft controls with waypoint-specific state, observations, and
  waypoint-hit rewards.

All four reuse the shared aircraft dynamics, map sampling, collision geometry, rendering
metadata, and vectorized API setup from `AeroJAXBase`.

## Built-in scenarios

Use `aerojax.list_scenarios()` to inspect available built-in scenario names. The default
registry is intentionally small and task-explicit:

```text
wvr_1_vs_1
wvr_2_vs_2
wvr_4_vs_4
wvr_8_vs_8
wvr_12_vs_12
bvr_1_vs_1
bvr_2_vs_2
bvr_4_vs_4
bvr_8_vs_8
bvr_12_vs_12
bvr_ctf_1_vs_1
bvr_ctf_2_vs_2
bvr_ctf_4_vs_4
bvr_ctf_8_vs_8
bvr_ctf_12_vs_12
waypoint_single_agent
waypoint_formation
waypoint_multi_agent
```

Custom scenarios can be built with `ScenarioBuilder`:

```python
from aerojax import ScenarioBuilder

builder = ScenarioBuilder()
builder.set_environment("bvr")
builder.add_type(team=0, agent_type="default")
builder.add_type(team=1, agent_type="faster")
builder.set_map("empty", map_size=(100, 100))

env = builder.make(limit_z=25.0, max_episode_length=800)
```

## Testing

AeroJAX includes a pytest suite covering reset/step behavior, shared aircraft physics,
WVR combat geometry and rewards, BVR radar/missile logic, BVR CTF objectives,
waypoint observations and rewards, scenario construction, and JIT/vectorization invariants.

```bash
pip install -e .[dev]
pytest
```
