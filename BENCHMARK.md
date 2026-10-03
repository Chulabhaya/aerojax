# AeroJAX v5 benchmark protocol

AeroJAX supplies task dynamics, observations, immediate rewards, physical activity and return continuation. External training frameworks adapt this contract; they do not implement AeroJAX reward rules. Against a fixed observation-limited opponent, the learning team has a cooperative partially observable task. The complete Markov state includes aircraft, maps, contact memory, missiles, task progress, episode clock and the opponent's policy state. Actor observations deliberately omit parts of that state. This is a low-fidelity MARL benchmark, not a validated aircraft/weapons simulator.

## Experiment defaults

`aerojax.BENCHMARK_PROTOCOL` is framework-independent, immutable metadata:

| Setting | Reference value | Meaning |
| --- | --- | --- |
| Revision | `5.0` | Keep separate from v4 checkpoints/results |
| Gamma | `0.9999` | Discount per simulator step, for every scenario |
| GAE lambda | `0.95` | Reference estimator setting when a learner uses GAE |
| Time step | `0.1 s` | Ten simulator steps per second |
| Opponent | Native reference heuristic | Fixed policy, sees only its team's local observations and action masks |
| Learning controls | Raw | Three continuous control inputs; BVR/CTF adds binary fire |

The simulator emits **undiscounted immediate rewards**. Multiply the learner's gamma by the native `env.return_continuation(episode_done)` mask once. The mask is one for every initial team member until episode completion, then zero, including at the finite task horizon. The five-return native `step` API's per-aircraft `dones` marks **physical inactivity**, not return termination. Dead aircraft cannot move, control or launch, but continue receiving the same reward and return as their initial teammates. A common global critic can therefore estimate the same team value for every teammate without conditioning on aircraft identity.

Lambda is not part of environment dynamics. Algorithms without GAE need not use it. At the reference gamma the discount half-life is approximately 693 seconds; discount at a 1,000-second horizon is approximately 0.368. Lambda 0.95 gives a short explicit trace (approximately two seconds), with longer-horizon credit depending on the bootstrapped value estimate. It is a fixed protocol starting point, not proof that a particular rollout length or value architecture learns well.

The registered horizons and arenas remain unchanged by the correctness revision. Arena sides are kilometres; all aircraft ceilings are 15 km. BVR CTF uses the BVR arena/horizon ladder.

| Team size / navigation roster | WVR arena / steps | BVR and CTF arena / steps | Waypoint arena / steps |
| --- | --- | --- | --- |
| 4 | — | 70 / 10,000 | — |
| 8 | 30 / 10,000 | 100 / 10,000 | 30 / 10,000 |
| 16 | 40 / 12,000 | 120 / 12,000 | 40 / 12,000 |
| 32 | 50 / 15,000 | 165 / 15,000 | 50 / 15,000 |
| 64 | 70 / 18,000 | 230 / 18,000 | 70 / 18,000 |
| 128 | 100 / 20,000 | 330 / 20,000 | 100 / 20,000 |

Record the actual AeroJAX and framework commits, scenario, constructor overrides, opponent implementation/control model, gamma/lambda, seeds, environment steps, rollout length, training budget and action sampling mode with every experiment. Changing an arena, capacity, quorum, opponent or horizon creates a distinct benchmark configuration.

## Information and action contract

Aircraft rows retain the existing schema: seen, same-team, x/y/z, heading, speed, health and type one-hot. Ego coordinates/heading/speed are absolute; other aircraft positions are in the observer's body frame and heading/speed are relative. Coordinates and continuous features are normalized by the configured physical limits. Ego attitude follows the aircraft rows.

WVR visual contacts are current measurements satisfying range/cone predicates; guaranteed close detection and stochastic sensing/communication remain available. Simultaneous combat deaths clear visual contacts and locks before the next observation. Lock damage ramps linearly from zero at `min_tracking_time` to **peak** `damage_per_second` at `max_tracking_time`. Default peak `0.7 health/s` preserves the v4 default realized curve. Custom peak-rate semantics are corrected and may change custom configurations.

BVR has these ordered observation blocks:

1. Bounded aircraft rows, then four ego-attitude features.
2. Six BVR ego cues: ammo fraction, own-file launch target available, own-file track fraction, inbound warning, normalized nearest inbound range and own energy.
3. Up to `max_inbound_missiles_in_obs` seven-feature inbound rows, using world-relative geometry/velocity. Zero inbound capacity disables both the rows and the derived warning/range cues (warning zero, normalized range one).
4. Four features per **non-ego aircraft row**: report quality, measurement age multiplied by `radar_track_decay`, own-file membership, automatic firing-target marker. Friendly/empty rows have zero contact metadata.
5. CTF's eleven role/objective features, if applicable; optional obstacle-map features follow last.

Each radar slot stores ID, quality, an estimated nine-value state (position, velocity, heading, speed, health), and age in seconds. Positive sensor evidence refreshes the estimate and resets age. Without evidence, position predicts the last measured constant velocity; heading, speed and health remain last measured, quality decays, and age increases. Hidden motion, damage or death cannot silently update a retained report. A stale target can still receive a wasted shot until its estimate expires.

Datalink transfers stored records from live teammates within physical communication range. Bounded fusion prioritizes freshest reports, then estimated range, descending quality and target ID. Duplicate resolution uses the same ordering, so changing tile width does not change the tactical picture. It does not recover records discarded by the capacity limit. The marked automatic firing target is always reserved in the local picture and uses the **own-file estimate** used by launch gating, even when a teammate has a newer report. BVR therefore requires at least one non-ego contact row when there is more than one aircraft.

The four-dimensional BVR action stays three continuous controls plus a binary fire request. Target allocation remains deterministic across the four nearest own-file launch-valid tracks using the shooter's team rank. Availability depends on known track quality/estimated range, own activity, ammo and cooldown. The reference policy uses the marked target for firing, rather than reconstructing a different allocation from fused contacts.

CTF additionally exposes both flag dimensions. Capture remains an XY quorum/hold objective. The large-roster quorum cap of eight is unchanged. Waypoint checkpoints require every initial aircraft to check in safely, potentially at different times. Sampled waypoint squares avoid obstacle columns using 16 proposals and a prevalidated fallback. Impossible map/size combinations fail at construction. The fallback creates a small placement bias when all proposals fail.

## Physical abstractions and configuration

Raw control and reference setpoint control are different models. The reference uses a kinematic autopilot with faster turning/speed response; its inferred load factor is now reported without an artificial 12g display cap. Corrected climb conversion uses `vertical_speed = total_airspeed * sin(flight_path_angle)`. These changes do not make the models equivalent or impose realistic structural limits. Configure control modes before composition/stepping; modes freeze when a match is composed or the first step is traced. A different control-model comparison requires a fresh environment instance.

Missiles use assigned-target physical-state guidance, bounded turn acceleration, boost/motor/drag/gravity, swept proximity hits and a finite lifetime. Seeker acquisition, radar notching, electronic warfare and terrain line-of-sight occlusion are not simulated. Inbound warnings are perfect assigned-target warnings. Obstacle boxes are collision columns, not sensor occluders. Sensor measurements are idealized identified-platform measurements when acquired, including heading, speed and health.

## Scaling and validation

For fixed aircraft/radar/contact capacities K and interaction tile width B, retained simulation/contact information is O(NK). Temporary geometry is O(NB); datalink reports are O(NBK). Exact pair interactions still require O(N²) total work. No dense per-aircraft enemy history, variable queues, new target-action dimension or Python loop over aircraft is added. The extra nine-value state plus age costs 10 floats per radar slot: 80 KiB for 256 aircraft and eight slots in float32.

This does not solve a framework's separate repeated centralized-observation allocation. MAPX currently broadcasts the flattened all-world observations for each learner, giving a quadratic logical centralized-input size. Treat framework peak training memory and native simulation scalability as separate measurements.

Correctness regressions and finite rollouts establish contract/functionality, not learnability or coordination difficulty. Before freezing a paper benchmark, evaluate multiple network and episode seeds, report win/loss/**draw** rates, common team return, casualties and shots for combat, capture/prevention and quorum occupancy for CTF, and completed checkpoints plus safety failures for navigation. Run small real optimizer smoke tests, then learning curves at a fixed budget. Include native reference-vs-reference, untrained stochastic actor and simple independent/no-fire or navigation controllers; a weak baseline's failure is not an impossibility proof.

Calibrate difficulty separately after these checks. Existing v4 measurements showed a large 4v4 versus 8v8 untrained-win difference sensitive to arena size, and weak large-roster CTF coordination pressure. Those measurements cannot certify v5 after its sensor, firing and return changes. This revision intentionally does not choose new arenas/quorums from a few smoke episodes.

## MAPX integration

The associated adapter PR passes native rewards and return-continuation masks unchanged. Its AeroJAX-only protocol config supplies gamma/lambda through ordinary Hydra composition; general PPO/GAE/RNN/critic implementations are unchanged. User CLI overrides remain available for explicit protocol ablations. Merge/install AeroJAX v5 before using the updated adapter.

**Known out-of-scope tuning issue:** MAPX's bundled `optuna/tune_*.py` launchers currently hard-code gamma back to `0.99` inside `suggest_space`, after composing the configuration. A composed `0.9999` or CLI override alone does not fix those launchers. Use a tuning driver that preserves the configured protocol, or address those generic launchers in a separate change. The wrapper must not compensate by scaling rewards or baking gamma into continuation.
