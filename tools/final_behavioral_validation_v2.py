from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np

import final_behavioral_validation as v
from aerojax import make_scenario


# The first validation run exposed two harness assumptions that predated the
# cooperative benchmark redesign: CTF now requires a quorum + hold time, and a
# completed waypoint checkpoint should continue the episode. Correct those probes
# without changing any AeroJAX environment code.
def _derive_outcome(family, row, max_episode_length):
    if not bool(row["done"]):
        return "censored"
    if family == "waypoint":
        if int(row["deaths0"]) > 0:
            return "team_failure"
        if int(row["episode_length"]) >= max_episode_length:
            return "timeout"
        return "terminated"
    return v._derive_outcome_original(family, row, max_episode_length)


def terminal_probe():
    result = {}

    # Default CTF requires capture_quorum attackers to remain in the zone for
    # capture_hold_time. Put exactly that quorum safely in the zone and set the
    # progress timer one simulation step short of completion; one legal transition
    # must latch capture and emit the objective terminal reward.
    env = make_scenario(
        "bvr_ctf_4_vs_4",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
    )
    env.set_heuristic_model_team0(True)
    env.set_heuristic_model_team1(True)
    _obs, state = env.reset(jax.random.PRNGKey(4100))
    agent = dict(state[0])
    ctf = dict(state[-1])
    flag = ctf["flag_zone"]
    cx = 0.5 * (flag[0] + flag[2])
    cy = 0.5 * (flag[1] + flag[3])

    for i in range(env.capture_quorum):
        offset = (i - 0.5 * (env.capture_quorum - 1)) * 1.0
        agent["x"] = agent["x"].at[i].set(cx)
        agent["y"] = agent["y"].at[i].set(cy + offset)
        agent["z"] = agent["z"].at[i].set(0.5 * env.limits[2] + 0.3 * i)

    # Keep defenders away from the capture group so this probes capture semantics,
    # not an accidental spawn collision at the defended flag.
    far_x = jnp.where(cx > 0.5 * env.limits[0], 0.15 * env.limits[0], 0.85 * env.limits[0])
    for j in range(env.n_agents_team1):
        idx = env.n_agents_team0 + j
        agent["x"] = agent["x"].at[idx].set(far_x)
        agent["y"] = agent["y"].at[idx].set(20.0 + 7.0 * j)
        agent["z"] = agent["z"].at[idx].set(5.0 + 0.4 * j)

    ctf["capture_progress"] = jnp.float32(
        max(env.capture_hold_time - env.time_delta, 0.0)
    )
    ctf["capture_occurred"] = jnp.bool_(False)
    state = (agent, state[1], state[2], ctf)
    action = jnp.zeros((env.n_agents, env.action_dim), dtype=jnp.float32)
    _obs, state_next, reward, _dones, ep_done = env.step(
        state, action, jax.random.PRNGKey(4101)
    )
    r = np.asarray(reward)
    result["ctf_capture"] = {
        "episode_done": bool(ep_done),
        "capture_latched": bool(state_next[-1]["capture_occurred"]),
        "team0_common": bool(np.allclose(r[: env.n_agents_team0], r[0], atol=1e-6)),
        "team1_common": bool(
            np.allclose(r[env.n_agents_team0 :], r[env.n_agents_team0], atol=1e-6)
        ),
        "correct_sign": bool(r[0] > 0 and r[env.n_agents_team0] < 0),
        "team0_reward": float(r[0]),
        "team1_reward": float(r[env.n_agents_team0]),
    }

    # Completing a waypoint is a checkpoint, not an episode terminal event.
    env = make_scenario(
        "waypoint_formation",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
    )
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
        "episode_continues": bool(not ep_done),
        "reward_common": bool(np.allclose(r, r[0], atol=1e-6)),
        "reward_positive": bool(r[0] > 0),
        "reward": float(r[0]),
        "reached_reset": bool(not np.any(np.asarray(state_next[2]["reached"]))),
    }

    # Exhausted BVR magazines with nothing in flight are a draw, not a win/loss.
    env = make_scenario(
        "bvr_4_vs_4",
        use_stochastic_obs=False,
        use_stochastic_comm=False,
    )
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


def summarize(rows, family, mode, env):
    s = v.summarize_original(rows, family, mode, env)
    if family == "waypoint":
        s["failure_rate"] = float(np.mean([r["outcome"] == "team_failure" for r in rows]))
        s["timeout_rate"] = float(np.mean([r["outcome"] == "timeout" for r in rows]))
    return s


def empirical_assessment(summaries):
    out = []
    by_key = {(s["family"], s["scenario"], s["mode"]): s for s in summaries}
    for family, names in v.FAMILIES.items():
        for name in names:
            h = by_key[(family, name, "heuristic")]
            r = by_key[(family, name, "random_vs_heuristic")]
            flags = []
            if h["finite_rate"] < 1.0 or r["finite_rate"] < 1.0:
                flags.append("non_finite_rollout")
            if family in {"wvr", "bvr"}:
                if r["team0_win_rate"] > 0.30:
                    flags.append("random_team0_wins_too_often")
                if h["draw_rate"] > 0.75:
                    flags.append("heuristic_matchups_mostly_draw")
                if family == "bvr" and h["mean_launches"] < 1.0:
                    flags.append("heuristics_rarely_fire")
                if h["safety_death_fraction"] > 0.30:
                    flags.append("heuristic_safety_deaths_high")
            elif family == "ctf":
                if r["capture_rate"] > 0.20:
                    flags.append("random_attackers_capture_too_often")
                if h["capture_rate"] in (0.0, 1.0):
                    flags.append("scripted_ctf_matchup_is_one_sided")
                if h["mean_launches"] < 1.0:
                    flags.append("ctf_heuristics_rarely_fire")
                if h["safety_death_fraction"] > 0.30:
                    flags.append("heuristic_safety_deaths_high")
            else:
                if h["mean_checkpoints"] <= 0.0:
                    flags.append("waypoint_script_never_completes_checkpoint")
                if h["failure_rate"] > 0.25:
                    flags.append("waypoint_naive_controller_failure_rate_high")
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


def coordinated_waypoint_actions(env, _t_step, state):
    """Sequential collision-avoiding checkpoint controller for solvability testing."""
    agent, _map, waypoint = state
    n = env.n_agents
    idx = jnp.arange(n)
    wp = waypoint["location"]
    cx = 0.5 * (wp[0] + wp[2])
    cy = 0.5 * (wp[1] + wp[3])
    reached = waypoint["reached"]
    unreached_rank = jnp.where(~reached, idx, n + idx)
    active_idx = jnp.argmin(unreached_rank)
    all_reached = jnp.all(reached)

    angles = 2.0 * jnp.pi * idx / jnp.maximum(n, 1)
    radius = 4.0
    hold_x = jnp.clip(cx + radius * jnp.cos(angles), 1.0, env.limits[0] - 1.0)
    hold_y = jnp.clip(cy + radius * jnp.sin(angles), 1.0, env.limits[1] - 1.0)
    is_active = (idx == active_idx) & (~all_reached)
    target_x = jnp.where(is_active, cx, hold_x)
    target_y = jnp.where(is_active, cy, hold_y)
    heading = v.wrap_to_pi(jnp.arctan2(target_y - agent["y"], target_x - agent["x"]))
    speed = jnp.where(is_active, 210.0, 180.0).astype(jnp.float32)

    # Persistent altitude lanes make path crossings benign while agents queue.
    centered = idx.astype(jnp.float32) - 0.5 * (n - 1)
    altitude = 0.5 * env.limits[2] + 0.45 * centered
    altitude = jnp.clip(altitude, 2.0, env.limits[2] - 2.0)
    return v.finalize_flight(
        env,
        heading,
        speed,
        altitude,
        agent["x"],
        agent["y"],
        agent["z"],
        agent["alive"],
    )


def run_coordinated_waypoint_probe():
    original = v.waypoint_actions
    v.waypoint_actions = coordinated_waypoint_actions
    results = []
    try:
        for name, n_ep in [("waypoint_formation", 12), ("waypoint_multi_agent", 12)]:
            env = make_scenario(name)
            env._validation_scenario_name = name
            v._configure_policy_physics(env, "waypoint", "heuristic")
            episode_fn = v._make_episode_fn(env, "waypoint", "heuristic")
            seed = 5100 if name == "waypoint_formation" else 5200
            keys = jax.random.split(jax.random.PRNGKey(seed), n_ep)
            batch = episode_fn(keys)
            jax.block_until_ready(batch["steps"])
            rows = v._batch_to_rows(batch, "waypoint", env)
            s = summarize(rows, "waypoint", "coordinated_heuristic", env)
            results.append(s)
            print("COORDINATED_WAYPOINT " + json.dumps(s, sort_keys=True), flush=True)
    finally:
        v.waypoint_actions = original
    return results


# Keep handles to the original functions before monkeypatching module globals.
v._derive_outcome_original = v._derive_outcome
v.summarize_original = v.summarize
v._derive_outcome = _derive_outcome
v.terminal_probe = terminal_probe
v.summarize = summarize
v.empirical_assessment = empirical_assessment

# Tighten the noisy BVR 4v4 random-vs-heuristic estimate from 12 to 32 episodes.
v.EPISODES["bvr_4_vs_4"] = 32

if __name__ == "__main__":
    v.main()
    run_coordinated_waypoint_probe()
