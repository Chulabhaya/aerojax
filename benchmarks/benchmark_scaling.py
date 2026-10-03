"""Measure native CPU/GPU step cost; no policy network or framework allocation.

Run identical arguments in separate processes for each source revision. Compiler
buffer estimates are not process RSS or training peak memory. Dense radar files
exercise bounded datalink even when reset initially has no radar contacts.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from aerojax import make_scenario


def measure(scenario: str, steps: int, repeats: int) -> dict:
    env = make_scenario(scenario)
    _, state = env.reset(jax.random.PRNGKey(0))
    if env.action_dim == 4:
        agents, maps, radar, *tail = state
        teams = env._per_agent_team
        enemies = jnp.argsort(teams[None, :] == teams[:, None], axis=1, stable=True)
        ids = enemies[:, jnp.arange(env.max_radar_tracks) % env.n_agents]
        valid = teams[ids] != teams[:, None]
        radar = {
            **radar,
            "radar_track_ids": jnp.where(valid, ids, -1),
            "radar_track": valid.astype(jnp.float32) * 0.9,
        }
        if "radar_track_state" in radar:
            measured = jnp.stack(
                [agents[k] for k in ("x", "y", "z", "vx", "vy", "vz", "heading", "v", "health")],
                axis=1,
            )
            radar["radar_track_state"] = measured[ids]
        state = (agents, maps, radar, *tail)
    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)

    def rollout(state, actions, key):
        def body(i, carry):
            state, checksum = carry
            obs, state, reward, _, _ = env.step(state, actions, jax.random.fold_in(key, i))
            # Consume every observation so compilation cannot remove intermediate
            # observation building, as would be possible with a final-state-only loop.
            return state, checksum + jnp.sum(obs) + jnp.sum(reward)

        return jax.lax.fori_loop(0, steps, body, (state, jnp.float32(0)))

    start = time.perf_counter()
    compiled = jax.jit(rollout).lower(state, actions, jax.random.PRNGKey(1)).compile()
    compile_s = time.perf_counter() - start
    jax.block_until_ready(compiled(state, actions, jax.random.PRNGKey(1)))
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = jax.block_until_ready(compiled(state, actions, jax.random.PRNGKey(1)))
        timings.append((time.perf_counter() - start) * 1000 / steps)
    memory = compiled.memory_analysis()
    return {
        "scenario": scenario,
        "backend": jax.default_backend(),
        "jax": jax.__version__,
        "aircraft": env.n_agents,
        "steps_per_repeat": steps,
        "repeats": repeats,
        "step_ms_median": statistics.median(timings),
        "compile_s": compile_s,
        "state_bytes": sum(x.size * x.dtype.itemsize for x in jax.tree.leaves(state)),
        "obs_bytes": env.n_agents * env.observation_space.shape[0] * 4,
        "compiler_temp_bytes": memory.temp_size_in_bytes,
        "compiler_argument_bytes": memory.argument_size_in_bytes,
        "compiler_output_bytes": memory.output_size_in_bytes,
        "finite": bool(jnp.isfinite(result[1])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1:
        parser.error("steps and repeats must be positive")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for scenario in args.scenarios:
        result = measure(scenario, args.steps, args.repeats)
        with Path(args.out).open("a") as stream:
            stream.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)
        if not result["finite"]:
            raise RuntimeError(f"Nonfinite rollout: {scenario}")
        jax.clear_caches()


if __name__ == "__main__":
    main()
