# AeroJAX

AeroJAX is a **JAX-based multi-agent aerial environment** for fast, vectorized reinforcement-learning experiments in simplified 3D flight and aerial tactics. It is derived from [Gigastep](https://github.com/mlech26l/gigastep) and is designed around static-shape, `jit`/`vmap`-friendly simulation.

The repository exposes four concrete task families:

- **WVR** (`AeroJAXWVR`) — within-visual-range dogfighting.
- **BVR** (`AeroJAXBVR`) — radar-and-missile combat.
- **BVR Capture-the-Flag** (`AeroJAXBVRCaptureFlag`) — asymmetric objective play with cooperative attackers.
- **Waypoint** (`AeroJAXWaypoint`) — single-team cooperative checkpoint navigation.

The task families intentionally remain separate classes because their observations, state schemas, rewards, terminal conditions, and tactical objectives differ.

## Environment overview

| Environment | Class | Core task | Action space | AeroJAX reference policy | Representative built-ins |
| --- | --- | --- | --- | --- | --- |
| WVR | `AeroJAXWVR` | Close-range dogfight with cone-based sensing and direct lock-on damage | 3 continuous flight controls | `WVRHeuristicPolicy`: bracket + pursuit | `wvr_8_vs_8` … `wvr_128_vs_128` |
| BVR | `AeroJAXBVR` | Radar-track combat with explicit missiles | `[aileron, elevator, throttle, fire]` | `BVRHeuristicPolicy`: commit/crank/drag + missile defense + disciplined fire | `bvr_8_vs_8` … `bvr_128_vs_128` |
| BVR CTF | `AeroJAXBVRCaptureFlag` | Cooperative attackers penetrate and hold the defended flag zone | `[aileron, elevator, throttle, fire]` | `CTFHeuristicPolicy`: objective attacker / screened defender | `bvr_ctf_8_vs_8` … `bvr_ctf_128_vs_128` |
| Waypoint | `AeroJAXWaypoint` | One team cooperatively completes checkpoints | 3 continuous flight controls | No adversarial reference policy | `waypoint_8_agent` … `waypoint_128_agent` |

> **Standalone benchmark ownership.** AeroJAX owns the complete benchmark definition: environment dynamics, observations, rewards, terminal semantics, high-level scripted aircraft controller, and canonical observation-limited reference policies. MAPX is an optional training integration, not a runtime or reproducibility dependency.

> **GIFs are illustrative rollouts, not benchmark scores.** They are included to make the task geometry and scripted behavior easy to understand at a glance.

---

## 1. WVR — Within-Visual-Range dogfighting

`AeroJAXWVR` models close-range aerial combat with 3D aircraft motion, cone-based sensing, sustained tracking, and direct lock-on damage.

### Task mechanics

- Agents receive partial observations built from visible aircraft plus ego attitude.
- Detection is controlled by visual range and horizontal/vertical view cones.
- Weapon effectiveness uses a narrower damage cone and sustained tracking time.
- Close-range contact, collisions, boundaries, and optional obstacle maps are handled directly in the environment.
- The canonical benchmark reward is a **sparse common-payoff team signal**: discrete attrition events and the terminal outcome dominate, while dense detection/damage/progress shaping is disabled by default.

### Reference heuristic

`WVRHeuristicPolicy` is bundled directly with AeroJAX. The heuristic team is deliberately more structured than a straight-line chaser:

- Visible hostiles are distributed across shooters instead of every aircraft collapsing on one target.
- Aircraft use alternating bracket angles at range and collapse toward direct pursuit inside the weapon envelope.
- Teammates use vertical deconfliction and boundary avoidance so the formation does not trivially self-destruct.

This produces a maneuvering opponent that forces the learned team to solve both individual flight control and team-level positioning.

### Representative rollout

![WVR demo](docs/gifs/wvr_demo.gif)

---

## 2. BVR — Beyond-Visual-Range missile combat

`AeroJAXBVR` extends the aerial-combat setting to long-range radar-and-missile engagements.

### Task mechanics

- Each aircraft maintains radar-track information rather than receiving omniscient enemy state.
- Radar tracks have memory and quality, so launch opportunities depend on the information state available to the shooter.
- Missiles are explicit fixed-slot simulation objects with guidance, seeker, fuse, lifetime/energy, and hit/miss logic.
- The fire action is a **request**; the environment gates invalid launches using track quality, range, target availability, and remaining ammunition.
- Missile launches have a physical per-aircraft cooldown (2.5 seconds by default), exposed through the fire action mask, so neither learned nor scripted policies can dump a magazine unrealistically.
- BVR uses the same victory definition as WVR: eliminating the opposing team while retaining at least one survivor. Timeout or complete missile exhaustion may terminate an episode for efficiency, but if both teams still have survivors the result is a draw; partial success is represented by the attrition reward.
- The default benchmark reward is sparse and shared within each team: attrition events plus the terminal outcome, with missile-fire/miss and other dense shaping terms disabled unless explicitly enabled.

### Reference heuristic

`BVRHeuristicPolicy` is bundled directly with AeroJAX. It uses commit/crank/drag engagement phases, local inbound-missile defense, and disciplined missile firing:

- launches inside a practical fraction of the environment's hard launch envelope,
- prefers good nose-on/aspect opportunities,
- permits shots in a closer no-escape region even with more marginal aspect,
- staggers firing windows across teammates so the formation does not dump its magazine in one synchronized volley.

### Representative rollout

![BVR demo](docs/gifs/bvr_demo.gif)

---

## 3. BVR Capture-the-Flag

`AeroJAXBVRCaptureFlag` reuses the BVR radar/missile subsystem but replaces pure elimination with an asymmetric objective.

- **Team 0:** attackers.
- **Team 1:** defenders.

### Cooperative capture objective

Capture is intentionally a **team objective**, not a one-aircraft flag rush.

- A configurable fraction of the **initial attacker roster** must simultaneously occupy the flag zone.
- Multi-aircraft teams require at least two attackers in the zone.
- For large teams, the required simultaneous quorum is capped by `capture_quorum_max` (8 by default) so objective difficulty does not grow without bound with roster size.
- The quorum must hold the zone continuously for `capture_hold_time`.
- Leaving the zone or dropping below quorum resets capture progress.
- The flag is anchored to the defenders' side of each mirrored map variant.
- Defenders win when capture becomes impossible because fewer live attackers remain than the required quorum, or when the time limit expires without capture.

The observation includes role information, flag-relative geometry, and normalized capture progress so both attacker and defender policies can use one shared observation schema.

The default reward is a sparse common-payoff objective: combat attrition is a relatively small team event, while capture/prevention supplies the dominant terminal signal.

### Reference heuristic

`CTFHeuristicPolicy` is bundled directly with AeroJAX and is role-aware: team 0 follows an objective-focused attacker policy while team 1 uses a dedicated defensive screen:

- defenders stay leashed to layered screen/reserve anchors around the flag,
- they prioritize locally observed attackers by objective threat,
- they intercept and fire when an attacker becomes actionable,
- attackers navigate toward the objective while retaining the same local missile-defense and fire-control behavior.

### Representative rollout

![BVR CTF demo](docs/gifs/bvr_ctf_demo.gif)

---

## 4. Waypoint — Cooperative checkpoint navigation

`AeroJAXWaypoint` is the non-combat environment family. It is a **single-team cooperative task**: all aircraft must belong to team 0.

### Task mechanics

Each sampled waypoint is a team checkpoint:

- every initial aircraft must safely enter the waypoint once,
- check-ins may happen at different times, avoiding an unrealistic requirement for the whole team to pile into the waypoint simultaneously,
- once every aircraft has checked in, the team receives the sparse checkpoint reward and a new waypoint is sampled,
- any aircraft loss is a shared failure event and terminates the default cooperative benchmark,
- each agent observes whether it has already checked into the current waypoint.

This makes Waypoint useful for cooperative navigation, scalable team coordination, curriculum experiments, and control research without an adversarial team.

### Standalone use

There is no heuristic enemy because the task contains no opponent team. The GIF below uses a small scripted waypoint-following controller purely to visualize the environment.

### Representative rollout

![Waypoint demo](docs/gifs/waypoint_demo.gif)

---

## Scaling and locality

Large-team scenarios separate **world simulation** from **per-agent information capacity**. An aircraft still exists in and interacts with the complete physical world, but observations and persistent tactical files retain only bounded local information.

The default scale controls are:

- `local_aircraft_capacity=8`: expose at most eight other aircraft per agent, plus ego.
- `local_track_capacity=8`: keep a fixed-capacity WVR lock/contact memory per aircraft.
- `interaction_tile_size=32`: scan physical targets in fixed-width blocks for exact interactions without materializing full `N x N` temporary geometry.
- BVR uses fixed-capacity radar/fused-contact and inbound-missile files rather than population-sized track tensors.

Tiling is an implementation-memory strategy, not a spatial approximation. Exact operations such as collision checks still scan every physical aircraft. Nearest-contact selection also scans the full world, but continuously retains only the best fixed number of contacts. Consequently, temporary interaction memory scales approximately as `O(N * tile_size)` rather than `O(N^2)`, while retained local information scales as `O(N * capacity)`.

The local capacities determine information available to an agent; `interaction_tile_size` does **not** change environment semantics. Custom callers can use `max_agent_in_vec_obs` when they need an explicit total aircraft-row count (including ego); otherwise `local_aircraft_capacity` is the preferred scale control.

---

## Reward scaling across team sizes

Canonical rewards are designed so numerical return scale does not grow with roster size.

- Combat attrition uses **fractions of the roster that actually suffered the loss**. With the default `divide_reward_by_team_size=True`, eliminating an entire opposing roster has the same total attrition value whether that roster contains 8, 32, or 128 aircraft.
- The normalization is zero-sum for both symmetric and asymmetric team sizes: each side's losses are normalized by that side's own initial roster before the two loss fractions are differenced.
- WVR/BVR use `reward_defeat_one_opponent=2.0` by default, so a complete one-sided opposing-roster loss contributes at most `+2` cumulative attrition reward before terminal reward. CTF intentionally uses a smaller default combat coefficient (`1.0`) so its `±10` capture/prevention objective remains dominant.
- WVR/BVR terminal outcome magnitude and CTF objective magnitude are independent of population size. Waypoint checkpoint and team-failure rewards are also shared fixed team scalars rather than sums over agents.
- Optional collision, disabled-aircraft, missile-fire, missile-miss, detection, and damage terms use the same team-size normalization when enabled.

This keeps value/advantage targets in a comparable numerical range as scenarios grow. It does **not** remove the large-team credit-assignment problem: in a common-payoff Dec-POMDP, many agents can receive the same team event even when only a local subset causally contributed. Large-scale learning may therefore benefit from curriculum/transfer, centralized training, or locality-aware/counterfactual credit assignment even though the environment reward itself is scale-stable.

---

## Cooperative reward semantics

The canonical multi-agent tasks use sparse **common-payoff** rewards.

- **WVR/BVR:** discrete team attrition events plus terminal outcome.
- **BVR CTF:** small combat events plus a dominant terminal objective reward.
- **Waypoint:** completed team checkpoints and discrete team failures.

Dense detection, damage, progress, heading, formation, missile-fire, missile-miss, and per-step shaping coefficients are zero by default.

Aircraft that were already inactive when a joint action was selected are absorbing and receive zero reward thereafter. An aircraft can still receive the reward for the transition on which it becomes inactive, preserving the consequence of its final action.

For the combat benchmarks, if team 1 is held fixed as a scripted opponent and team 0 is the learning side, the learner-facing problem is naturally interpreted as a cooperative decentralized partially observable control problem / Dec-POMDP over team 0.

## Built-in scenarios

Use `aerojax.list_scenarios()` to inspect the registry. The canonical research ladder is
geometric rather than toy-heavy: combat tasks use 8v8, 16v16, 32v32, 64v64, and 128v128,
while Waypoint uses the analogous 8/16/32/64/128-agent populations. Arena size and episode
horizon grow with the scale so increasing population does not implicitly turn into a density
stress test.

### WVR

```text
wvr_8_vs_8
wvr_16_vs_16
wvr_32_vs_32
wvr_64_vs_64
wvr_128_vs_128
```

### BVR

```text
bvr_8_vs_8
bvr_16_vs_16
bvr_32_vs_32
bvr_64_vs_64
bvr_128_vs_128
```

### BVR Capture-the-Flag

```text
bvr_ctf_8_vs_8
bvr_ctf_16_vs_16
bvr_ctf_32_vs_32
bvr_ctf_64_vs_64
bvr_ctf_128_vs_128
```

### Waypoint

```text
waypoint_8_agent
waypoint_16_agent
waypoint_32_agent
waypoint_64_agent
waypoint_128_agent
```

## Install

AeroJAX targets **Python 3.12+** and **JAX 0.11.1+**; the minimum JAX version is required for stable `lax.top_k` contact selection. The runtime package intentionally depends only on JAX.

```bash
pip install -e .
```

Test and lint tooling live in the optional `dev` extra:

```bash
pip install -e ".[dev]"
```

The README GIF generator additionally uses Matplotlib and Pillow:

```bash
pip install -e ".[docs]"
python generate_readme_gifs.py
```

## Quick start

The low-level environment remains policy-neutral and accepts actions for every aircraft:

```python
import jax
import jax.numpy as jnp
from aerojax import make_scenario

env = make_scenario("wvr_8_vs_8")
key = jax.random.PRNGKey(0)
obs, state = env.reset(key)

actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
obs, state, reward, dones, episode_done = env.step(state, actions, key)
```

For framework-independent learner-vs-reference-heuristic training, expose only one team:

```python
from aerojax import make_scenario, with_heuristic_opponent

env = with_heuristic_opponent(make_scenario("bvr_8_vs_8"), learner_team=0)
obs, state = env.reset(key)  # obs contains only team 0
mask = env.action_availability(state)
obs, state, reward, dones, done = env.step(state, learner_actions, key)
```

`OpponentEnv` itself is pure JAX and keeps the complete all-agent observation in
`state.observation` for external CTDE adapters while the decentralized actor receives
only its learner-team observation.

A complete heuristic-vs-heuristic match requires no training framework:

```python
from aerojax import make_heuristic_match, make_scenario

match = make_heuristic_match(make_scenario("bvr_8_vs_8"))

# Evaluation path: does not materialize a full time-by-agent trajectory.
final_state = jax.jit(match.run)(key)

# Batch independent matches with ordinary JAX transforms.
keys = jax.random.split(key, 64)
final_states = jax.jit(jax.vmap(match.run))(keys)

# Use match.rollout(key) only when the full observation/action/reward trajectory is needed.
```

### Policy interface and future self-play

`PolicyMatch` accepts any JAX-native team policy implementing the `TeamPolicy`
protocol. Trainable parameters and recurrent state are explicit PyTrees rather than
hidden mutable object state. Policy parameters are runtime arguments to
`PolicyMatch.reset`, `step`, `run`, and `rollout`, so a future league manager can select
historical/self-play parameter sets without changing AeroJAX. League orchestration,
checkpoint pools, opponent sampling, and ratings intentionally remain training-framework
concerns.

## Custom scenarios

```python
from aerojax import ScenarioBuilder

builder = ScenarioBuilder()
builder.set_environment("bvr")
builder.add_type(team=0, agent_type="default")
builder.add_type(team=1, agent_type="faster")
builder.set_map("empty", map_size=(100, 100))

env = builder.make(limit_z=25.0, max_episode_length=800)
```

## Core API

- `aerojax.AeroJAXWVR`
- `aerojax.AeroJAXBVR`
- `aerojax.AeroJAXBVRCaptureFlag`
- `aerojax.AeroJAXWaypoint`
- `aerojax.ScenarioBuilder`
- `aerojax.make_scenario(name, **kwargs)`
- `aerojax.list_scenarios()`
- `aerojax.PolicyMatch`
- `aerojax.OpponentEnv`
- `aerojax.make_heuristic_policy(env, team_id)`
- `aerojax.make_heuristic_match(env)`
- `aerojax.with_heuristic_opponent(env, learner_team=0)`

## Testing

The test suite covers reset/step behavior, aircraft physics, WVR combat geometry and rewards, BVR radar/tracking/missile logic, CTF objective behavior, Waypoint cooperation, scenario construction, JIT/vectorization invariants, native policy composition, heuristic-vs-heuristic rollout, reward scaling, and small-N dense test oracles against the tiled production paths.

```bash
pytest
```
