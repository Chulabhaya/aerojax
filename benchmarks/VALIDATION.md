# Correctness revision validation

Measured on 2026-10-03 using JAX/JAXLIB 0.11.2 on CPU. AeroJAX base: `406cd655cd2464a0d1be722f231a98418a7b4a12`; MAPX base: `06cffaa97c106d0dcab9d649a012879d5d4ce7e7`. MAPX algorithm sources are unchanged.

## Regression and optimizer checks

- 213 unique native tests passed across file shards and focused reruns, including the new information/return contracts.
- 101 MAPX AeroJAX adapter, configuration and integration tests passed. Seven adapter/native-continuation checks were repeated after the fusion optimization and passed.
- Native joint/scalar observation equivalence, JIT/vmap, tile invariance and 128-roster integrations passed.
- Ruff lint and format pass for AeroJAX and modified MAPX Python files. Whole-repository MAPX formatting has two pre-existing failures in `mapx/eval/tables.py` and `mapx/utils/logger.py`, reproduced on the untouched base.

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

Full-horizon reference and raw-navigation diagnostics are being completed for this revision. These are functionality/feasibility checks, not trained learning curves. Arena sizes, horizons and CTF quorum are unchanged; difficulty calibration remains necessary before freezing a paper benchmark.
