# AeroJAX

AeroJAX provides four JAX environments for multi-agent reinforcement learning in simplified 3D flight. It is derived from [Gigastep](https://github.com/mlech26l/gigastep). Simulation state has fixed shapes for `jit`, `vmap` and `lax.scan`.

| Task | Class | Default objective |
| --- | --- | --- |
| Within visual range (WVR) | `AeroJAXWVR` | Eliminate opponents using sustained lock-on damage. |
| Beyond visual range (BVR) | `AeroJAXBVR` | Eliminate opponents using radar tracks and missiles. |
| BVR capture-the-flag (CTF) | `AeroJAXBVRCaptureFlag` | Team 0 captures; team 1 prevents capture. |
| Waypoint | `AeroJAXWaypoint` | Every team-0 aircraft visits each checkpoint. |

## Install and run

Python 3.12+ and JAX 0.11.1+ are required. JAX is the only runtime dependency; stable `lax.top_k` selection requires this minimum version.

```bash
pip install -e ".[dev]"
pytest
ruff check .
ruff format --check .
```

Each environment accepts actions for **all aircraft** and returns observations, state, per-aircraft rewards, death flags and an episode-end flag:

```python
import jax
import jax.numpy as jnp
from aerojax import make_scenario

env = make_scenario("wvr_8_vs_8")
reset_key, step_key = jax.random.split(jax.random.key(0))
obs, state = jax.jit(env.reset)(reset_key)
actions = jnp.zeros((env.n_agents, env.action_dim))
obs, state, reward, dead, done = jax.jit(env.step)(state, actions, step_key)
```

Use `env.v_reset(keys)` and `env.v_step(states, actions, keys)` for batches of independent environments. `env.reset_done_episodes(obs, states, done, key)` replaces completed batch entries. Reset an episode after `done`; death flags alone do not describe team wins. Use `env.team_won(state, team_id)` for the task outcome.

## Flight and geometry

Positions and ranges are kilometres, velocities are metres/second, angles are radians, and each step advances **0.1 seconds**. World +z points up. Heading increases from +x toward +y; positive pitch raises the nose, and positive roll banks right. Body axes are forward, left and up.

Two separate arcade flight models share the same state:

| Action slot | Learned model (default) | Heuristic model |
| --- | --- | --- |
| 0 | Aileron: bank-rate command. | Heading setpoint: action × π. |
| 1 | Elevator: angle-of-attack-rate command. | Speed setpoint: −1 → 150 m/s, +1 → 480 m/s. |
| 2 | Throttle: −1 → zero thrust, +1 → maximum thrust. | Altitude setpoint: −1 → ground, +1 → ceiling. |

Flight actions are clipped to `[-1, 1]`. Angle of attack here means pitch minus flight-path angle (the velocity's elevation); sideslip is separate. Learned velocity follows the nose with a lag while gravity and drag change its direction and speed. Neutral controls do not automatically hold level flight. The heuristic autopilot directly steers toward setpoints; its inferred bank/load factor describes the trajectory rather than enforcing aerodynamic limits.

Select models with `env.set_heuristic_model_team0(True)` / `team1(True)` **before compiling external wrappers**. The setters refresh built-in compiled steps; an external `jax.jit(env.step)` must be rebuilt after model changes.

Aircraft collisions use endpoint XY separation and an altitude tolerance. Boundaries and obstacle columns can destroy aircraft; columns span the full altitude range. Sensors do not model obstacle occlusion.

## Sensors and objectives

**WVR:** a visual cone detects hostiles; very close aircraft are detectable outside the cone. Optional stochastic sensing makes detection less likely near the range limit. A narrower weapon cone accumulates lock time. Per-target damage per step is `damage_per_second × 0.1 × clip(lock_time − min_tracking_time, 0, max_tracking_time − min_tracking_time)`. Breaking lock resets its timer; health regenerates at `healing_per_second`. Only a bounded number of simultaneous locks is retained.

**BVR:** radar evidence grows track quality; lost evidence decays it. Only fresh tracks meeting `min_launch_track_quality` enter observations and the fused radar/datalink picture. BVR radar range is independent of WVR visual-range multipliers. Teammates in datalink range share their fresh tracks.

BVR/CTF append two categorical actions to the flight controls: **target** is rank 0–3 among cached nearest hostile contacts; **fire** is 0 or 1. Categories are encoded as floats in the action array and decoded by rounding/clipping. Reduced contact capacities can leave some ranks unavailable. `env.action_spec` describes these blocks; `env.action_space.sample(key)` samples continuous commands and integer categories.

`env.action_availability(state)` returns a per-slot mask. The target slot is available if any rank is launchable; fire also requires ammunition and an expired cooldown. The chosen rank is checked at launch. The environment does not assign targets across teammates.

Missiles inherit shooter velocity plus a nose-direction boost. Flight includes motor burn, altitude-dependent drag, gravity, capped proportional navigation and a swept proximity fuse. The seeker measures its assigned target inside a 60° cone half-angle around missile velocity. Outside it, the missile flies unguided and can reacquire the same target for 1 s; longer continuous loss permanently disables guidance. Configure these with `missile_seeker_half_angle` (radians) and `missile_seeker_loss_time` (seconds). This is a point-mass approximation without radar filtering or countermeasures. Each aircraft has four shots and a 2.5 s launch cooldown by default.

WVR/BVR award an elimination win only if the winner retains a survivor. Timeout, simultaneous elimination and BVR missile exhaustion with survivors on both teams are draws. BVR waits until no missile remains in flight before ending for exhaustion.

**CTF:** the flag's x position mirrors with the defenders' spawn x; built-in scenarios use left/right spawn layouts. Custom layouts can set the flag's position and rectangular XY bounds. By default, half the initial attackers (rounded up, at least two for multi-aircraft teams, capped at eight) must remain in the zone together for one second. Falling below quorum resets progress. Defenders win when too few attackers remain to capture, or when time expires. Capture on the final step wins for attackers.

**Waypoint:** all aircraft must be team 0. A checkpoint is a square wholly inside the map and outside obstacle columns. Each aircraft checks in once; visits may happen at different times. Completion rewards the team and samples a new square. Any aircraft loss ends the episode.

## Observations and locality

Observations are `(n_agents, obs_dim)` flat vectors. They begin with ego followed by bounded contacts. Each aircraft row contains:

| Fields | Encoding |
| --- | --- |
| Seen, same team | Boolean flags as floats. Missing contact rows are zero. |
| x, y, z | Ego: absolute world position. Contacts: displacement along body forward/left/up axes. Divide by the corresponding map limits. |
| Heading | Ego: world heading / π. Contacts: wrapped heading difference / π. |
| Speed | Ego: `(speed − v_min) / (v_max − v_min)`. Contacts: speed difference / the same range. |
| Health, type | Fraction of that aircraft's maximum health; one-hot type ID. |

Four ego-attitude values follow: angle of attack, flight-path angle, pitch and roll, each normalized to its configured range. Task tails are:

| Task | Additional features, in order |
| --- | --- |
| BVR/CTF | Six ego cues: ammunition fraction, launchable target, normalized direct-track count, observed inbound missile, nearest inbound range / radar range (1 if absent), speed/altitude energy proxy. |
| BVR/CTF | Up to four inbound rows: present, world-relative x/y/z, relative vx/vy, closing speed. Position uses map limits; velocity uses missile maximum speed. |
| CTF | Attacker/defender flags, body-relative flag x/y/z, normalized XY distance, inside flag, flag width / map width, time remaining, capture progress. |
| Waypoint | World-relative checkpoint bounds `[xmin, ymin, xmax, ymax]` divided by XY limits, enabled, own check-in flag. |
| Obstacle maps | Flattened world-coordinate box bounds divided by XY limits, appended last. |

Inbound missile warnings expose missiles assigned to that aircraft; they do not simulate a warning receiver. Observations are normalized, but relative values can exceed `[-1, 1]`. Inspect `env.observation_space.shape` for the exact width. BVR resets with empty radar files; tracks build during subsequent steps.

Defaults expose eight other aircraft plus ego, prefer four hostiles/four friends and backfill unused slots. `local_aircraft_capacity` controls visible contacts; `local_track_capacity` controls WVR lock memory. BVR separately uses `max_radar_tracks`, `max_fused_contacts` and `max_inbound_missiles_in_obs`. WVR shares contacts from retained nearby friends; BVR fusion scans every in-range teammate before truncating the result.

All physical targets are scanned in `interaction_tile_size=32` blocks. Tiling bounds temporary memory to roughly `O(N × tile_size × contact_capacity)` and retained state to `O(N × capacity)`; all-pairs discovery/collision work remains quadratic. Information capacities change what policies see. Tile size changes memory/performance, preserving simulation semantics apart from floating-point reduction roundoff.

## Rewards

Each team's full initial roster receives the same reward until the episode ends, including dead aircraft. Death disables physical participation; it does not end the team return. With `divide_reward_by_team_size=True`, attrition is the difference between fractions of each initial roster lost, including asymmetric teams.

Defaults are sparse: WVR/BVR use attrition coefficient 2 and terminal rewards ±5; CTF uses attrition coefficient 1 and objective rewards ±10; Waypoint uses +10 per team checkpoint and −5 for any aircraft loss. Dense shaping and optional safety/missile costs default to zero. These magnitudes do not grow with population size.

Combat idle biases and optional collision/disabled-aircraft/missile costs use the same team normalization. WVR alone provides detection/damage shaping. `set_aux_reward_factor` scales combat auxiliary rewards while leaving terminal rewards unchanged. `debug_reward=True` stores scaled `reward_*` contributions in aircraft state; their sum equals the returned reward.

## Reference policies and custom scenarios

Reference policies use their team's observations and action masks. WVR brackets and pursues, remembers observed target motion for 4 s through sensor loss, and matches speed nearby. BVR maintains radar tracks, saves ammunition for close shots within the missile seeker's cone, and retreats from close threats. CTF attackers approach in separate capture lanes; defenders prioritize flag incursions and retain a reserve. Policies include teammate separation and boundary avoidance.

Expose one learner team with the reference opponent controlled internally:

```python
from aerojax import with_heuristic_opponent

env = with_heuristic_opponent(make_scenario("bvr_8_vs_8"), learner_team=0)
obs, state = env.reset(reset_key)
learner_actions = jnp.zeros((env.n_agents, env.action_dim))
mask = env.action_availability(state)
obs, state, reward, dead, done = env.step(state, learner_actions, step_key)
```

`OpponentEnv` retains all-agent observations in `state.observation` for centralized critics. `PolicyMatch` accepts two `TeamPolicy` implementations; parameters and recurrent state are explicit runtime PyTrees. A standalone reference match uses:

```python
from aerojax import make_heuristic_match

match = make_heuristic_match(make_scenario("bvr_8_vs_8"))
final_state = jax.jit(match.run)(reset_key)
# For batches: jax.jit(jax.vmap(match.run))(keys).
# match.rollout(key) also returns the full time-by-aircraft trajectory.
```

Built-in names follow `wvr_N_vs_N`, `bvr_N_vs_N`, `bvr_ctf_N_vs_N` and `waypoint_N_agent`; use `list_scenarios()` for the registry.

| N per team (Waypoint: total) | WVR/Waypoint arena (km) | BVR/CTF arena (km) | Horizon (steps) |
| --- | --- | --- | --- |
| 4 | — | 100 | 10,000 |
| 8 | 30 | 100 | 10,000 |
| 16 | 40 | 120 | 12,000 |
| 32 | 50 | 165 | 15,000 |
| 64 | 70 | 230 | 18,000 |
| 128 | 100 | 330 | 20,000 |

All built-ins use a 15 km aircraft ceiling; missiles may reach 25 km. Constructor keywords override defaults:

```python
from aerojax import ScenarioBuilder

builder = ScenarioBuilder()
builder.set_environment("bvr")
builder.add_type(team=0, agent_type="default")
builder.add_type(team=1, agent_type="faster")
builder.set_map("empty", map_size=(100, 100))
env = builder.make(max_episode_length=800)
```

Map choices include `empty`, `all`, `two_rooms1`, `four_rooms`, `center_block` and named mirrored variants from `aerojax.builtin_maps.BUILTIN_MAP_NAMES`. `empty` samples both spawn orientations.

## Illustrative rollouts

These GIFs show scripted behavior, not benchmark scores. Waypoint uses a visualization-only controller.

| WVR | BVR |
| --- | --- |
| ![WVR](docs/gifs/wvr_demo.gif) | ![BVR](docs/gifs/bvr_demo.gif) |

| CTF | Waypoint |
| --- | --- |
| ![CTF](docs/gifs/bvr_ctf_demo.gif) | ![Waypoint](docs/gifs/waypoint_demo.gif) |

Regenerate with `pip install -e ".[docs]"` and `python generate_readme_gifs.py`.
