from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from aerojax import make_scenario
from generate_readme_gifs import (
    augment_actions_with_fire,
    ctf_defender_actions,
    finalize_flight,
    pursuit_flank_actions,
    split_state,
    waypoint_actions,
    wrap_to_pi,
)

OUT_DIR = Path("behavioral_validation_results")
OUT_DIR.mkdir(exist_ok=True)

FAMILIES = {
    "wvr": ("wvr_4_vs_4", "wvr_8_vs_8"),
    "bvr": ("bvr_4_vs_4", "bvr_8_vs_8"),
    "ctf": ("bvr_ctf_4_vs_4", "bvr_ctf_8_vs_8"),
    "waypoint": ("waypoint_formation", "waypoint_multi_agent"),
}

EPISODES = {
    "wvr_4_vs_4": 12,
    "wvr_8_vs_8": 6,
    "bvr_4_vs_4": 12,
    "bvr_8_vs_8": 6,
    "bvr_ctf_4_vs_4": 12,
    "bvr_ctf_8_vs_8": 6,
    "waypoint_formation": 12,
    "waypoint_multi_agent": 6,
}


def _tree_all_finite(tree: Any) -> jax.Array:
    checks = []
    for leaf in jax.tree_util.tree_leaves(tree):
        arr = jnp.asarray(leaf)
        checks.append(jnp.all(jnp.isfinite(arr)))
    return jnp.all(jnp.stack(checks)) if checks else jnp.asarray(True)


def _tree_allclose(a: Any, b: Any, *, atol: float = 1e-6, rtol: float = 1e-6) -> bool:
    la = jax.tree_util.tree_leaves(a)
    lb = jax.tree_util.tree_leaves(b)
    if len(la) != len(lb):
        return False
    return all(
        np.allclose(np.asarray(x), np.asarray(y), atol=atol, rtol=rtol, equal_nan=False)
        for x, y in zip(la, lb, strict=True)
    )


def _random_action(env, key: jax.Array, n_agents: int) -> jax.Array:
    key_flight, key_fire = jax.random.split(key)
    flight = jax.random.uniform(
        key_flight,
        shape=(n_agents, 3),
        minval=-1.0,
        maxval=1.0,
        dtype=jnp.float32,
    )
    if env.action_dim == 3:
        return flight
    fire = jax.random.bernoulli(key_fire, 0.5, shape=(n_agents, 1)).astype(jnp.float32)
    return jnp.concatenate([flight, fire], axis=1)


def _ctf_attacker_actions(env, t_step: jax.Array, own_state, enemy_state, full_state):
    """Simple objective-seeking attacker used only as a behavioral stress baseline.

    It drives each attacker into a different lateral lane of the flag zone, uses the
    same boundary/deconfliction controller as the README heuristics, and requests BVR
    fire through the normal environment gate.  This is deliberately not an RL proxy;
    it is a solvability/defender-pressure probe.
    """
    own = own_state[0]
    flag = full_state[-1]["flag_zone"]
    flag_cx = 0.5 * (flag[0] + flag[2])
    flag_cy = 0.5 * (flag[1] + flag[3])
    zone_h = jnp.maximum(flag[3] - flag[1], 1e-6)
    n = own["x"].shape[0]
    lane = jnp.linspace(-0.3, 0.3, n) * zone_h
    target_y = jnp.clip(flag_cy + lane, flag[1] + 0.1, flag[3] - 0.1)
    heading = wrap_to_pi(jnp.arctan2(target_y - own["y"], flag_cx - own["x"]))
    speed = jnp.full((n,), 235.0, dtype=jnp.float32)
    altitude = 0.5 * env.limits[2] + 1.0 * jnp.sin(
        0.025 * t_step + jnp.arange(n, dtype=jnp.float32)
    )
    flight = finalize_flight(
        env,
        heading,
        speed,
        altitude,
        own["x"],
        own["y"],
        own["z"],
        own["alive"],
    )
    return augment_actions_with_fire(env, flight, t_step, own_state, enemy_state)


def _joint_actions(env, family: str, mode: str, state, t_step, policy_key):
    if family == "waypoint":
        if mode == "heuristic":
            return waypoint_actions(env, t_step, state)
        return _random_action(env, policy_key, env.n_agents)

    team0, team1 = split_state(state, env.n_agents_team0)
    if mode == "heuristic":
        if family == "ctf":
            a0 = _ctf_attacker_actions(env, t_step, team0, team1, state)
            a1 = ctf_defender_actions(env, t_step, team1, team0, state)
        else:
            a0 = pursuit_flank_actions(env, t_step, team0, team1)
            a1 = pursuit_flank_actions(env, t_step, team1, team0)
    elif mode == "random_vs_heuristic":
        a0 = _random_action(env, policy_key, env.n_agents_team0)
        if family == "ctf":
            a1 = ctf_defender_actions(env, t_step, team1, team0, state)
        else:
            a1 = pursuit_flank_actions(env, t_step, team1, team0)
    else:
        raise ValueError(mode)
    return jnp.concatenate([a0, a1], axis=0)


def _configure_policy_physics(env, family: str, mode: str) -> None:
    if family == "waypoint":
        env.set_heuristic_model_team0(mode == "heuristic")
        return
    if mode == "heuristic":
        env.set_heuristic_model_team0(True)
        env.set_heuristic_model_team1(True)
    else:
        env.set_heuristic_model_team0(False)
        env.set_heuristic_model_team1(True)


def _make_episode_fn(env, family: str, mode: str):
    n0 = env.n_agents_team0
    n1 = env.n_agents_team1
    max_steps = int(env.max_episode_length)
    team_mask0 = env._per_agent_team == 0
    team_mask1 = env._per_agent_team == 1

    def single_episode(key):
        key, reset_key = jax.random.split(key)
        obs, state = env.reset(reset_key)
        metrics = {
            "steps": jnp.int32(0),
            "return0": jnp.float32(0.0),
            "return1": jnp.float32(0.0),
            "peak_abs_reward": jnp.float32(0.0),
            "deaths0": jnp.int32(0),
            "deaths1": jnp.int32(0),
            "oob_deaths": jnp.int32(0),
            "collision_deaths": jnp.int32(0),
            "combat_deaths": jnp.int32(0),
            "launches": jnp.int32(0),
            "max_missiles_in_flight": jnp.int32(0),
            "checkpoints": jnp.int32(0),
            "finite": _tree_all_finite((obs, state)),
        }

        def scan_step(carry, t_step):
            state, key, done, metrics = carry
            key, policy_key, step_key = jax.random.split(key, 3)
            actions = _joint_actions(env, family, mode, state, t_step, policy_key)
            active = ~done

            def do_step(args):
                current_state, current_actions, current_key = args
                return env.step(current_state, current_actions, current_key)

            def no_step(args):
                current_state, _current_actions, _current_key = args
                dummy_obs = jnp.zeros((env.n_agents, env.obs_var_count), dtype=jnp.float32)
                dummy_reward = jnp.zeros((env.n_agents,), dtype=jnp.float32)
                dummy_dones = (current_state[0]["alive"] <= 0).astype(jnp.bool_)
                return dummy_obs, current_state, dummy_reward, dummy_dones, jnp.asarray(True)

            obs_next, state_next, reward, _dones, ep_done = jax.lax.cond(
                active,
                do_step,
                no_step,
                operand=(state, actions, step_key),
            )

            alive_pre = state[0]["alive"]
            alive_next = state_next[0]["alive"]
            new_death = active & (alive_pre > 0) & (alive_next <= 0)

            x = state_next[0]["x"]
            y = state_next[0]["y"]
            z = state_next[0]["z"]
            oob = (
                (x < 0.0)
                | (x > env.limits[0])
                | (y < 0.0)
                | (y > env.limits[1])
                | (z < 0.0)
                | (z > env.limits[2])
            )
            dx = x[:, None] - x[None, :]
            dy = y[:, None] - y[None, :]
            dz = z[:, None] - z[None, :]
            close_pair = (
                (dx * dx + dy * dy < env.collision_range)
                & (jnp.abs(dz) < env.collision_altitude)
                & env._non_self_mask
            )
            collision_candidate = jnp.any(close_pair, axis=1)
            oob_death = new_death & oob
            collision_death = new_death & (~oob) & collision_candidate
            combat_death = new_death & (~oob) & (~collision_candidate)

            launches = jnp.int32(0)
            live_missiles = jnp.int32(0)
            if family in {"bvr", "ctf"}:
                spent_pre = jnp.sum(state[2]["missile_spent"].astype(jnp.int32))
                spent_next = jnp.sum(state_next[2]["missile_spent"].astype(jnp.int32))
                launches = jnp.where(active, spent_next - spent_pre, 0).astype(jnp.int32)
                live_missiles = jnp.sum(state_next[2]["missile_alive"].astype(jnp.int32))

            checkpoint = jnp.int32(0)
            if family == "waypoint":
                moved = jnp.any(
                    jnp.abs(state_next[2]["location"] - state[2]["location"]) > 1e-6
                )
                checkpoint = (active & moved).astype(jnp.int32)

            metrics = {
                "steps": metrics["steps"] + active.astype(jnp.int32),
                "return0": metrics["return0"]
                + jnp.where(active, jnp.sum(reward * team_mask0), 0.0),
                "return1": metrics["return1"]
                + jnp.where(active, jnp.sum(reward * team_mask1), 0.0),
                "peak_abs_reward": jnp.maximum(
                    metrics["peak_abs_reward"],
                    jnp.where(active, jnp.max(jnp.abs(reward)), 0.0),
                ),
                "deaths0": metrics["deaths0"]
                + jnp.sum((new_death & team_mask0).astype(jnp.int32)),
                "deaths1": metrics["deaths1"]
                + jnp.sum((new_death & team_mask1).astype(jnp.int32)),
                "oob_deaths": metrics["oob_deaths"]
                + jnp.sum(oob_death.astype(jnp.int32)),
                "collision_deaths": metrics["collision_deaths"]
                + jnp.sum(collision_death.astype(jnp.int32)),
                "combat_deaths": metrics["combat_deaths"]
                + jnp.sum(combat_death.astype(jnp.int32)),
                "launches": metrics["launches"] + launches,
                "max_missiles_in_flight": jnp.maximum(
                    metrics["max_missiles_in_flight"], live_missiles
                ),
                "checkpoints": metrics["checkpoints"] + checkpoint,
                "finite": metrics["finite"]
                & _tree_all_finite((actions, obs_next, state_next, reward)),
            }
            done_next = done | ep_done
            return (state_next, key, done_next, metrics), None

        (state, _key, done, metrics), _ = jax.lax.scan(
            scan_step,
            (state, key, jnp.asarray(False), metrics),
            jnp.arange(max_steps, dtype=jnp.int32),
        )
        alive = state[0]["alive"]
        final = dict(metrics)
        final["done"] = done
        final["alive0"] = jnp.sum((alive > 0) & team_mask0).astype(jnp.int32)
        final["alive1"] = jnp.sum((alive > 0) & team_mask1).astype(jnp.int32)
        final["episode_length"] = state[1]["episode_length"].astype(jnp.int32)
        final["capture"] = jnp.asarray(False)
        final["all_spent"] = jnp.asarray(False)
        final["missiles_in_flight"] = jnp.asarray(False)
        if family == "ctf":
            final["capture"] = state[-1]["capture_occurred"]
        if family in {"bvr", "ctf"}:
            final["all_spent"] = jnp.all(state[2]["missile_spent"])
            final["missiles_in_flight"] = jnp.any(state[2]["missile_alive"])
        return final

    return jax.jit(jax.vmap(single_episode))


def _derive_outcome(family: str, row: dict[str, Any], max_episode_length: int) -> str:
    if not bool(row["done"]):
        return "censored"
    if family == "waypoint":
        if int(row["alive0"]) < 1:
            return "team_failure"
        if int(row["episode_length"]) >= max_episode_length:
            return "timeout"
        return "terminated"
    if family == "ctf":
        if bool(row["capture"]):
            return "team0_capture"
        if int(row["alive0"]) == 0:
            return "team1_defense_elimination"
        if int(row["episode_length"]) >= max_episode_length:
            return "team1_defense_timeout"
        return "team1_defense"
    a0 = int(row["alive0"])
    a1 = int(row["alive1"])
    if a0 > 0 and a1 == 0:
        return "team0_win"
    if a1 > 0 and a0 == 0:
        return "team1_win"
    if family == "bvr" and bool(row["all_spent"]) and not bool(row["missiles_in_flight"]):
        return "missile_exhaustion_draw"
    if int(row["episode_length"]) >= max_episode_length:
        return "timeout_draw"
    return "simultaneous_draw"


def _batch_to_rows(batch: dict[str, Any], family: str, env) -> list[dict[str, Any]]:
    host = {k: np.asarray(jax.device_get(v)) for k, v in batch.items()}
    n = host["steps"].shape[0]
    rows = []
    for i in range(n):
        row = {}
        for k, v in host.items():
            value = v[i]
            if np.issubdtype(np.asarray(value).dtype, np.bool_):
                row[k] = bool(value)
            elif np.issubdtype(np.asarray(value).dtype, np.integer):
                row[k] = int(value)
            else:
                row[k] = float(value)
        row["outcome"] = _derive_outcome(family, row, int(env.max_episode_length))
        row["return0_per_agent"] = row["return0"] / max(env.n_agents_team0, 1)
        row["return1_per_agent"] = row["return1"] / max(env.n_agents_team1, 1)
        rows.append(row)
    return rows


def _mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else 0.0


def _rate(rows, predicate):
    return float(np.mean([1.0 if predicate(r) else 0.0 for r in rows])) if rows else 0.0


def summarize(rows: list[dict[str, Any]], family: str, mode: str, env) -> dict[str, Any]:
    outcomes = sorted({r["outcome"] for r in rows})
    outcome_counts = {o: sum(r["outcome"] == o for r in rows) for o in outcomes}
    safety_deaths = sum(r["oob_deaths"] + r["collision_deaths"] for r in rows)
    total_deaths = sum(r["deaths0"] + r["deaths1"] for r in rows)
    summary = {
        "family": family,
        "mode": mode,
        "scenario": getattr(env, "_validation_scenario_name", "unknown"),
        "episodes": len(rows),
        "outcomes": outcome_counts,
        "finite_rate": _rate(rows, lambda r: r["finite"]),
        "mean_steps": _mean(rows, "steps"),
        "mean_return0_per_agent": _mean(rows, "return0_per_agent"),
        "mean_return1_per_agent": _mean(rows, "return1_per_agent"),
        "mean_peak_abs_reward": _mean(rows, "peak_abs_reward"),
        "mean_deaths0": _mean(rows, "deaths0"),
        "mean_deaths1": _mean(rows, "deaths1"),
        "mean_oob_deaths": _mean(rows, "oob_deaths"),
        "mean_collision_deaths": _mean(rows, "collision_deaths"),
        "mean_combat_deaths": _mean(rows, "combat_deaths"),
        "safety_death_fraction": float(safety_deaths / total_deaths) if total_deaths else 0.0,
        "mean_launches": _mean(rows, "launches"),
        "mean_max_missiles_in_flight": _mean(rows, "max_missiles_in_flight"),
        "mean_checkpoints": _mean(rows, "checkpoints"),
    }
    if family in {"wvr", "bvr"}:
        summary["team0_win_rate"] = _rate(rows, lambda r: r["outcome"] == "team0_win")
        summary["team1_win_rate"] = _rate(rows, lambda r: r["outcome"] == "team1_win")
        summary["draw_rate"] = 1.0 - summary["team0_win_rate"] - summary["team1_win_rate"]
    elif family == "ctf":
        summary["capture_rate"] = _rate(rows, lambda r: r["outcome"] == "team0_capture")
        summary["defender_win_rate"] = 1.0 - summary["capture_rate"]
    return summary


def contract_probe(name: str, family: str) -> dict[str, Any]:
    env = make_scenario(name, max_episode_length=64)
    key = jax.random.PRNGKey(123)
    obs1, state1 = env.reset(key)
    obs2, state2 = env.reset(key)
    deterministic_reset = np.array_equal(np.asarray(obs1), np.asarray(obs2)) and _tree_allclose(
        state1, state2, atol=0.0, rtol=0.0
    )

    actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    if env.action_dim == 4:
        actions = actions.at[:, 3].set(0.0)
    step_key = jax.random.PRNGKey(456)
    eager = env.step(state1, actions, step_key)
    jitted = jax.jit(env.step)(state1, actions, step_key)
    jit_parity = _tree_allclose(eager, jitted, atol=2e-6, rtol=2e-6)

    keys = jax.random.split(jax.random.PRNGKey(789), 3)
    obs_b, state_b = env.v_reset(keys)
    act_b = jnp.zeros((3, env.n_agents, env.action_dim), dtype=jnp.float32)
    step_keys = jax.random.split(jax.random.PRNGKey(790), 3)
    vmapped = env.v_step(state_b, act_b, step_keys)
    vmap_finite = bool(jax.device_get(_tree_all_finite((obs_b, state_b, vmapped))))

    dones_reset = np.asarray(env.get_dones(state1))
    agent = dict(state1[0])
    agent["alive"] = agent["alive"].at[0].set(0.0)
    dead_state = (agent, *state1[1:])
    dones_dead = np.asarray(env.get_dones(dead_state))
    dones_semantics = bool((not np.any(dones_reset)) and dones_dead[0] and not np.any(dones_dead[1:]))

    return {
        "scenario": name,
        "deterministic_reset": bool(deterministic_reset),
        "jit_parity": bool(jit_parity),
        "vmap_finite": bool(vmap_finite),
        "get_dones_semantics": bool(dones_semantics),
        "obs_shape": list(obs1.shape),
        "action_dim": int(env.action_dim),
    }


def stress_probe(name: str, family: str) -> dict[str, Any]:
    results = {}
    patterns = {
        "zeros": 0.0,
        "positive_extreme": 1.0,
        "negative_extreme": -1.0,
    }
    for label, value in patterns.items():
        env = make_scenario(name, max_episode_length=128)
        if family == "waypoint":
            env.set_heuristic_model_team0(False)
        else:
            env.set_heuristic_model_team0(False)
            env.set_heuristic_model_team1(False)
        action = jnp.full((env.n_agents, env.action_dim), value, dtype=jnp.float32)
        if env.action_dim == 4 and value < 0:
            action = action.at[:, 3].set(0.0)

        def rollout(key):
            key, reset_key = jax.random.split(key)
            obs, state = env.reset(reset_key)
            finite = _tree_all_finite((obs, state))
            done = jnp.asarray(False)

            def step(carry, _):
                state, key, done, finite = carry
                key, step_key = jax.random.split(key)

                def do_step(args):
                    state, step_key = args
                    return env.step(state, action, step_key)

                def no_step(args):
                    state, _step_key = args
                    return (
                        jnp.zeros((env.n_agents, env.obs_var_count), dtype=jnp.float32),
                        state,
                        jnp.zeros((env.n_agents,), dtype=jnp.float32),
                        (state[0]["alive"] <= 0),
                        jnp.asarray(True),
                    )

                obs, state_next, reward, _dones, ep_done = jax.lax.cond(
                    ~done, do_step, no_step, operand=(state, step_key)
                )
                finite = finite & _tree_all_finite((obs, state_next, reward))
                return (state_next, key, done | ep_done, finite), None

            (state, _key, done, finite), _ = jax.lax.scan(
                step, (state, key, done, finite), None, length=128
            )
            return finite, done, jnp.all(jnp.isfinite(state[0]["x"]))

        finite, done, state_finite = jax.jit(rollout)(jax.random.PRNGKey(1000 + len(results)))
        results[label] = {
            "finite": bool(jax.device_get(finite & state_finite)),
            "terminated_or_horizon_reached": bool(jax.device_get(done)),
        }
    return {"scenario": name, "patterns": results}


def reward_scaling_probe(family: str, name4: str, name8: str) -> dict[str, Any]:
    rows = []
    for name in (name4, name8):
        env = make_scenario(
            name,
            use_stochastic_obs=False,
            use_stochastic_comm=False,
            reward_collision_agent=0.0,
            reward_collision_obstacle=0.0,
            reward_agent_disabled=0.0,
        )
        if family == "waypoint":
            continue
        env.set_heuristic_model_team0(True)
        env.set_heuristic_model_team1(True)
        _obs, state = env.reset(jax.random.PRNGKey(2026 + env.n_agents))
        agent = dict(state[0])
        victim = env.n_agents_team0
        agent["x"] = agent["x"].at[victim].set(env.limits[0] + 1.0)
        state = (agent, *state[1:])
        actions = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
        if env.action_dim == 4:
            actions = actions.at[:, 3].set(0.0)
        _obs, _state, reward, _dones, _ep_done = env.step(
            state, actions, jax.random.PRNGKey(3000 + env.n_agents)
        )
        reward = np.asarray(reward)
        expected0 = env.reward_defeat_one_opponent / max(env.n_agents_team0, 1)
        expected1 = -env.reward_defeat_one_opponent / max(env.n_agents_team1, 1)
        rows.append(
            {
                "scenario": name,
                "team0_mean_reward": float(reward[: env.n_agents_team0].mean()),
                "team1_mean_reward": float(reward[env.n_agents_team0 :].mean()),
                "team0_team_sum": float(reward[: env.n_agents_team0].sum()),
                "team1_team_sum": float(reward[env.n_agents_team0 :].sum()),
                "expected_team0_per_agent": float(expected0),
                "expected_team1_per_agent": float(expected1),
                "pass": bool(
                    np.allclose(reward[: env.n_agents_team0], expected0, atol=2e-5)
                    and np.allclose(reward[env.n_agents_team0 :], expected1, atol=2e-5)
                ),
            }
        )
    return {"family": family, "single_loss": rows}


def terminal_probe() -> dict[str, Any]:
    result = {}

    # CTF capture should immediately terminate with a common positive attacker reward
    # and common negative defender reward.
    env = make_scenario("bvr_ctf_4_vs_4", use_stochastic_obs=False, use_stochastic_comm=False)
    env.set_heuristic_model_team0(True)
    env.set_heuristic_model_team1(True)
    _obs, state = env.reset(jax.random.PRNGKey(4100))
    agent = dict(state[0])
    flag = state[-1]["flag_zone"]
    cx = 0.5 * (flag[0] + flag[2])
    cy = 0.5 * (flag[1] + flag[3])
    agent["x"] = agent["x"].at[0].set(cx)
    agent["y"] = agent["y"].at[0].set(cy)
    state = (agent, *state[1:])
    action = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    _obs, state_next, reward, _dones, ep_done = env.step(
        state, action, jax.random.PRNGKey(4101)
    )
    r = np.asarray(reward)
    result["ctf_capture"] = {
        "episode_done": bool(ep_done),
        "capture_latched": bool(state_next[-1]["capture_occurred"]),
        "team0_common": bool(np.allclose(r[: env.n_agents_team0], r[0], atol=1e-6)),
        "team1_common": bool(np.allclose(r[env.n_agents_team0 :], r[env.n_agents_team0], atol=1e-6)),
        "correct_sign": bool(r[0] > 0 and r[env.n_agents_team0] < 0),
        "team0_reward": float(r[0]),
        "team1_reward": float(r[env.n_agents_team0]),
    }

    # Waypoint checkpoint completion should be shared and positive.
    env = make_scenario("waypoint_formation", use_stochastic_obs=False, use_stochastic_comm=False)
    env.set_heuristic_model_team0(True)
    _obs, state = env.reset(jax.random.PRNGKey(4200))
    waypoint = dict(state[2])
    waypoint["reached"] = jnp.ones_like(waypoint["reached"], dtype=jnp.bool_)
    state = (state[0], state[1], waypoint)
    action = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    _obs, state_next, reward, _dones, ep_done = env.step(
        state, action, jax.random.PRNGKey(4201)
    )
    r = np.asarray(reward)
    result["waypoint_checkpoint"] = {
        "episode_done": bool(ep_done),
        "reward_common": bool(np.allclose(r, r[0], atol=1e-6)),
        "reward_positive": bool(r[0] > 0),
        "reward": float(r[0]),
        "reached_reset": bool(not np.any(np.asarray(state_next[2]["reached"]))),
    }

    # BVR no-ammo/no-flight state is a draw, not a combat win.
    env = make_scenario("bvr_4_vs_4", use_stochastic_obs=False, use_stochastic_comm=False)
    env.set_heuristic_model_team0(True)
    env.set_heuristic_model_team1(True)
    _obs, state = env.reset(jax.random.PRNGKey(4300))
    bvr = dict(state[2])
    bvr["missile_spent"] = jnp.ones_like(bvr["missile_spent"], dtype=jnp.bool_)
    bvr["missile_alive"] = jnp.zeros_like(bvr["missile_alive"], dtype=jnp.bool_)
    state = (state[0], state[1], bvr)
    action = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    _obs, _state, reward, _dones, ep_done = env.step(
        state, action, jax.random.PRNGKey(4301)
    )
    result["bvr_missile_exhaustion"] = {
        "episode_done": bool(ep_done),
        "zero_terminal_reward": bool(np.allclose(np.asarray(reward), 0.0, atol=1e-6)),
    }

    return result


def empirical_assessment(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn raw metrics into conservative benchmark-readiness flags.

    These are diagnostics, not universal scientific thresholds. Correctness failures are
    handled separately; these flags identify behavior worth human review before freezing.
    """
    out = []
    by_key = {(s["family"], s["scenario"], s["mode"]): s for s in summaries}
    for family, names in FAMILIES.items():
        for name in names:
            h = by_key[(family, name, "heuristic")]
            r = by_key[(family, name, "random_vs_heuristic")]
            flags = []
            if h["finite_rate"] < 1.0 or r["finite_rate"] < 1.0:
                flags.append("non_finite_rollout")
            if h["safety_death_fraction"] > 0.30:
                flags.append("heuristic_safety_deaths_high")
            if family in {"wvr", "bvr"}:
                random_win = r["team0_win_rate"]
                if random_win > 0.20:
                    flags.append("random_team0_wins_too_often")
                if h["draw_rate"] > 0.75:
                    flags.append("heuristic_matchups_mostly_draw")
                if family == "bvr" and h["mean_launches"] < 1.0:
                    flags.append("heuristics_rarely_fire")
            elif family == "ctf":
                if r["capture_rate"] > 0.20:
                    flags.append("random_attackers_capture_too_often")
                if h["capture_rate"] in (0.0, 1.0):
                    flags.append("scripted_ctf_matchup_is_one_sided")
                if h["mean_launches"] < 1.0:
                    flags.append("ctf_heuristics_rarely_fire")
            else:
                if h["mean_checkpoints"] <= 0.0:
                    flags.append("waypoint_script_never_completes_checkpoint")
                if r["mean_checkpoints"] >= h["mean_checkpoints"] and h["mean_checkpoints"] > 0:
                    flags.append("random_not_worse_than_waypoint_script")
            out.append(
                {
                    "family": family,
                    "scenario": name,
                    "status": "review" if flags else "pass",
                    "flags": flags,
                }
            )
    return out


def main() -> None:
    report: dict[str, Any] = {
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "contracts": [],
        "stress": [],
        "reward_scaling": [],
        "terminal_probes": {},
        "rollout_summaries": [],
        "episode_rows": {},
        "assessment": [],
    }

    # API/numerical contracts on the paper-scale variants, plus the largest registered
    # variants as a short stress check.
    for family, names in FAMILIES.items():
        for name in names:
            print(f"CONTRACT {name}", flush=True)
            report["contracts"].append(contract_probe(name, family))
            print(f"STRESS {name}", flush=True)
            report["stress"].append(stress_probe(name, family))

    for name, family in [
        ("wvr_12_vs_12", "wvr"),
        ("bvr_12_vs_12", "bvr"),
        ("bvr_ctf_12_vs_12", "ctf"),
        ("waypoint_large_team", "waypoint"),
    ]:
        print(f"LARGE STRESS {name}", flush=True)
        report["stress"].append(stress_probe(name, family))

    for family in ("wvr", "bvr", "ctf"):
        print(f"REWARD SCALE {family}", flush=True)
        report["reward_scaling"].append(
            reward_scaling_probe(family, FAMILIES[family][0], FAMILIES[family][1])
        )

    print("TERMINAL PROBES", flush=True)
    report["terminal_probes"] = terminal_probe()

    for family, names in FAMILIES.items():
        for name in names:
            for mode in ("heuristic", "random_vs_heuristic"):
                print(f"ROLLOUT {name} {mode}", flush=True)
                env = make_scenario(name)
                env._validation_scenario_name = name
                _configure_policy_physics(env, family, mode)
                episode_fn = _make_episode_fn(env, family, mode)
                n_ep = EPISODES[name]
                keys = jax.random.split(
                    jax.random.PRNGKey(abs(hash((name, mode))) % (2**31 - 1)), n_ep
                )
                batch = episode_fn(keys)
                jax.block_until_ready(batch["steps"])
                rows = _batch_to_rows(batch, family, env)
                summary = summarize(rows, family, mode, env)
                report["rollout_summaries"].append(summary)
                report["episode_rows"][f"{name}:{mode}"] = rows
                print(json.dumps(summary, sort_keys=True), flush=True)

    report["assessment"] = empirical_assessment(report["rollout_summaries"])

    contract_failures = []
    for c in report["contracts"]:
        for field in (
            "deterministic_reset",
            "jit_parity",
            "vmap_finite",
            "get_dones_semantics",
        ):
            if not c[field]:
                contract_failures.append(f"{c['scenario']}:{field}")
    for s in report["stress"]:
        for label, result in s["patterns"].items():
            if not result["finite"]:
                contract_failures.append(f"{s['scenario']}:{label}:nonfinite")
    for r in report["reward_scaling"]:
        for row in r["single_loss"]:
            if not row["pass"]:
                contract_failures.append(f"{row['scenario']}:reward_scaling")
    for name, probe in report["terminal_probes"].items():
        for field, value in probe.items():
            if isinstance(value, bool) and not value:
                contract_failures.append(f"terminal:{name}:{field}")

    report["contract_failures"] = contract_failures
    report["correctness_pass"] = not contract_failures

    path = OUT_DIR / "final_behavioral_validation.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True))

    # Human-readable compact summary for Actions logs/artifact viewing.
    lines = [
        "# AeroJAX final behavioral validation",
        "",
        f"Correctness pass: **{report['correctness_pass']}**",
        f"Contract failures: {contract_failures or 'none'}",
        "",
        "## Empirical assessment",
        "",
        "| Family | Scenario | Status | Flags |",
        "| --- | --- | --- | --- |",
    ]
    for item in report["assessment"]:
        lines.append(
            f"| {item['family']} | {item['scenario']} | {item['status']} | "
            f"{', '.join(item['flags']) or 'none'} |"
        )
    lines += ["", "## Rollout summaries", ""]
    for s in report["rollout_summaries"]:
        lines.append(f"### {s['scenario']} — {s['mode']}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(s, indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")
    (OUT_DIR / "final_behavioral_validation.md").write_text("\n".join(lines))

    print("\n".join(lines[: 12 + len(report["assessment"])]), flush=True)
    if contract_failures:
        raise SystemExit("Correctness validation failed: " + ", ".join(contract_failures))


if __name__ == "__main__":
    main()
