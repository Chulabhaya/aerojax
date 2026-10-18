# AeroJAX

AeroJAX is the original aerial combat benchmark used in the NeurIPS 2026 paper
[Rethinking Ratio-Based Trust Regions for Policy Optimization in Multi-Agent
Reinforcement Learning](https://openreview.net/forum?id=uZ0Ls2oCg3).
It provides partially observed team dogfights, continuous aircraft controls, and
JAX-compatible simulation and scripted opponents.

The maintained version restores the **v1.0.0 paper benchmark**. The subsequent
WVR/BVR/CTF/waypoint implementation is preserved, unchanged, on
[`experimental/v5`](https://github.com/Chulabhaya/aerojax/tree/experimental/v5).
Results from that experimental implementation are different benchmarks.

## Install

Use Python 3.12 or later:

```sh
python -m pip install -e .
```

Only JAX is required at runtime. Install a suitable JAX accelerator wheel separately
for GPU or TPU execution. MAPX, Mava, Flax, Chex, and rendering libraries are not
required to use the environment or its opponents.

## Run the paper environment

```python
import jax
import jax.numpy as jnp
from aerojax import make_paper_scenario, with_heuristic_opponent

env = with_heuristic_opponent(make_paper_scenario(team_size=8))
reset, step = jax.jit(env.reset), jax.jit(env.step)
observation, state = reset(jax.random.PRNGKey(0))
action = jnp.zeros((env.n_agents, 3), dtype=jnp.float32)
observation, state, reward, agent_done, episode_done = step(state, action)
```

The learner controls team 0. The original observation-based scripted opponent
controls team 1 with its original high-level flight model. Team sizes are 2v2,
4v4, and 8v8; the default is 8v8. The paper uses an empty map, stochastic sensing
and communication, and a 5,000-step horizon with a 0.1-second simulation step.

The raw `AeroJAX` API remains available for direct joint-action stepping:
`observation, raw_state = env.reset(key)` and
`observation, raw_state, reward, agent_done, episode_done = env.step(raw_state, action, key)`.
`make_paper_scenario` returns this raw environment. The `ScenarioBuilder` API is
also retained for custom experiments.

## Use the scripted controllers independently

`PaperHeuristic(raw_env)` exposes `observation_action` and `privileged_action`.
Both take `(key, observation, spawn_xyz, step, own_state, enemy_state)` and return
normalized `[heading, speed, altitude]` commands. Each team state is the original
`(per_aircraft_dictionary, map_dictionary)` pair. Enable that team's heuristic
flight model before stepping these commands:

```python
from aerojax import PaperHeuristic, make_paper_scenario

raw_env = make_paper_scenario(4)
raw_env.set_heuristic_model_team1(True)
controller = PaperHeuristic(raw_env)
opponent_action = controller.observation_action  # callable; no training framework needed
```

`with_heuristic_opponent` handles state slicing and action caching automatically.
Pass `privileged=True` to use the original full-state alternative. The
observation-based controller is the paper benchmark default. Compose and configure
environments before compiling them. Use `jax.vmap` over reset and step to batch
independent episodes. A standalone complete-episode example is available at
[`examples/paper_rollout.py`](examples/paper_rollout.py).

## Benchmark compatibility

The submitted calculations are retained, including legacy conventions:

| Contract | Paper behavior |
| --- | --- |
| Learned controls | Three continuous controls in `[-1, 1]` |
| Opponent timing | Action computed at reset and cached for the next transition |
| Randomness | Original three-way key splits at reset and each opponent step |
| Rewards | Original kill and win terms, normalization by total aircraft count, and dead-aircraft masking |
| Per-aircraft done | Aircraft death; separate from episode completion |
| Training discount | `1 - agent_done`, including surviving aircraft at the horizon |
| Episode completion | Original elimination, mutual destruction, and horizon rules |
| Win metric | At episode completion, team 0 has strictly more surviving aircraft than team 1 |
| Draws | Equal survivor counts, including mutual destruction, count as non-wins |
| Central critic input | Concatenated observations from every aircraft |

This restoration does not apply the v2–v5 physics, observation, reward, or opponent
changes to the paper benchmark. Cleanup consists of packaging, type hints,
formatting, documentation, and extracting the original opponent into this package.
The historical `v1.0.0` tag is unchanged; `1.0.1.dev0` identifies the maintained
development package rather than a new published release.

## Validation

```sh
python -m pip install -e '.[dev]'
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

The tests carry hash-checked, frozen submission sources and load them independently
as regression oracles. They compare raw transitions, both original controllers,
complete seeded episodes, timeouts, elimination, draws, reward scaling, JIT, vmap,
and the absence of training-framework runtime dependencies. Exact comparisons are
performed on the same backend and dependency versions; cross-platform floating-point
bit identity is not promised. MAPX integration and training smoke tests live in MAPX.

## Development and releases

`main` is intended to maintain the original benchmark after the restoration PR is
approved and merged. Continue later environment development on `experimental/v5`.
Existing tags and commit history remain intact. Release retirement is prepared in
[`docs/release-retirement.md`](docs/release-retirement.md) and requires owner approval.

Based on [Gigastep](https://github.com/mlech26l/gigastep). See [LICENSE](LICENSE)
and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for attribution.
