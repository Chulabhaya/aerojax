# Correctness revision validation

Measured on 2026-10-03 using JAX/JAXLIB 0.11.2 on CPU. AeroJAX base: `406cd655cd2464a0d1be722f231a98418a7b4a12`; MAPX base: `06cffaa97c106d0dcab9d649a012879d5d4ce7e7`. Final native code commit: `72f90eefa983e86700f5ed8f2de9ebbdc056a8eb`. MAPX adapter commit: `3f07d17bb06cab1e359d212c51a83528ae62f95d`. MAPX algorithm sources are unchanged.

## Regression and optimizer checks

- 213 unique native tests passed across file shards and focused reruns, including the new information/return contracts.
- 101 MAPX AeroJAX adapter, configuration and integration tests passed. Seven adapter/native-continuation checks were repeated after the fusion optimization and passed.
- Native joint/scalar observation equivalence, JIT/vmap, tile invariance and 128-roster integrations passed.
- Ruff lint and format pass for AeroJAX and modified MAPX Python files. Whole-repository MAPX formatting has two pre-existing failures in `mapx/eval/tables.py` and `mapx/utils/logger.py`, reproduced on the untouched base.

- Full AeroJAX CI passed all 24 test-file shards, Ruff, compilation/collection and the aggregate test check. MAPX CI unit tests and system smoke passed; its Ruff formatting job reproduced the two existing failures above.
- Nine real optimizer/evaluation cases completed with finite evaluation scores: recurrent MAPPO on WVR8, BVR4, CTF4 and Waypoint8; recurrent MARS, MASPO, IPPO, IMARS and IMASPO on BVR4. Each used two updates, two environments, rollout 4, recurrent chunk 2, one PPO epoch/minibatch, hidden size 16, task horizon 16 and two evaluation episodes. The ordinary composed gamma/lambda were asserted, with logging/checkpointing disabled.
- A repeated final-code MAPPO/BVR4 run directly checked model parameters, optimizer state and loss metrics for finiteness, and confirmed both actor and critic parameters changed. These tiny runs verify optimization/interface compatibility, not learning the scenario objective.

## Native scaling measurement

Run `benchmark_scaling.py` in separate processes at each revision with the same CPU affinity (two CPUs), `--steps 100 --repeats 7`. Times exclude compilation and use the median after warmup. Each step consumes its observation/reward; neutral raw actions and initially populated radar files exercise the native simulator. No networks, MAPX allocation or training batch are included. Memory columns are compiler temporary-buffer estimates, not RSS or GPU training peaks. Small CPU timing differences are approximate.

| Scenario | v4 ms/step | v5 ms/step | v4 temp KiB | v5 temp KiB | v5 state KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| bvr_4_vs_4 | 0.199 | 0.236 | 71.5 | 31.8 | 5.6 |
| bvr_8_vs_8 | 0.387 | 0.463 | 139.1 | 88.0 | 11.3 |
| bvr_32_vs_32 | 1.950 | 3.183 | 524.4 | 551.6 | 45.0 |
| bvr_128_vs_128 | 21.541 | 38.916 | 2089.3 | 2170.5 | 180.0 |
| bvr_ctf_8_vs_8 | 0.414 | 0.481 | 139.6 | 88.0 | 11.3 |
| bvr_ctf_32_vs_32 | 2.078 | 3.321 | 524.9 | 552.1 | 45.0 |
| bvr_ctf_128_vs_128 | 22.584 | 40.513 | 2089.7 | 2171.0 | 180.0 |

At 64 versus 256 aircraft, BVR retained state and temporary buffers grow approximately fourfold, preserving bounded storage. Large-roster CPU step cost increases about 1.8x versus v4; the information-correctness fix is not a zero-cost change. Fusion uses K exact priority reductions and gathers only selected nine-field records, avoiding full report-state concatenation. GPU throughput and framework training peak memory were not measured.

## Scenario diagnostics

88 unique full-horizon native episodes completed: all 22 registered scenarios, seeds 0–3, finite observations/rewards and task termination in every episode. Combat uses observation-only native reference policies on both teams with setpoint controls. These are v5 implementation pilot diagnostics, including semantically equivalent fusion optimizations during validation; rerun on a pinned final release before using the numbers as paper baselines.

| Combat scenario | Team-0 wins / 4 | Team-1 wins / 4 | Draws / 4 | Mean common team-0 return | Episode steps (min–max) |
| --- | ---: | ---: | ---: | ---: | ---: |
| wvr_8_vs_8 | 2 | 2 | 0 | -0.312 | 391–474 |
| wvr_16_vs_16 | 2 | 2 | 0 | -0.125 | 581–721 |
| wvr_32_vs_32 | 1 | 3 | 0 | -3.047 | 671–780 |
| wvr_64_vs_64 | 3 | 1 | 0 | 2.664 | 1153–1299 |
| wvr_128_vs_128 | 1 | 3 | 0 | -2.590 | 1718–1870 |
| bvr_4_vs_4 | 0 | 2 | 2 | -3.000 | 434–906 |
| bvr_8_vs_8 | 0 | 0 | 4 | -0.188 | 851–1406 |
| bvr_16_vs_16 | 0 | 0 | 4 | 0.156 | 1421–1963 |
| bvr_32_vs_32 | 0 | 0 | 4 | 0.078 | 1675–2220 |
| bvr_64_vs_64 | 0 | 0 | 4 | -0.070 | 2672–3735 |
| bvr_128_vs_128 | 0 | 0 | 4 | -0.148 | 3719–6281 |
| bvr_ctf_4_vs_4 | 0 | 4 | 0 | -10.250 | 333–1025 |
| bvr_ctf_8_vs_8 | 1 | 3 | 0 | -5.156 | 826–2474 |
| bvr_ctf_16_vs_16 | 1 | 3 | 0 | -4.984 | 2597–2927 |
| bvr_ctf_32_vs_32 | 4 | 0 | 0 | 10.195 | 3177–3245 |
| bvr_ctf_64_vs_64 | 4 | 0 | 0 | 10.324 | 4234–4416 |
| bvr_ctf_128_vs_128 | 4 | 0 | 0 | 10.490 | 5803–5944 |

BVR reference matches mostly end in draws after ammunition exhaustion. CTF favors defenders at the smaller sizes and attackers at 32 and above in this four-seed pilot. This does not establish an impossible combat task or a balanced/challenging CTF ladder. Arena sizes, horizons and quorum remain unchanged. Training curves, more policy/episode seeds and independent/no-fire baselines are needed for difficulty calibration.

The simple setpoint navigation controller lost aircraft before completing a checkpoint in all 20 navigation episodes. An additional **raw-control** observation-only altitude-lane baseline produced:

| Navigation roster | Safe horizon completions / 4 | Checkpoint completions across four episodes |
| --- | ---: | --- |
| 8 | 4 | 10, 9, 9, 10 |
| 16 | 4 | 10, 7, 9, 9 |
| 32 | 4 | 9, 7, 9, 10 |
| 64 | 4 | 6, 5, 8, 6 |
| 128 | 2 | 0, 6, 4, 0 |

The raw baseline uses public static aircraft ranks for lane assignment and only ego/advertised-waypoint observations for control. It demonstrates navigation feasibility at every roster size; 128 aircraft succeed safely in two seeds and collide in two. Feasibility and finite optimizer runs do not certify learnability for a given neural policy, compute budget or hyperparameter setting.
