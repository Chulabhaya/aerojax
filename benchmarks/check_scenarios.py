"""Native scenario diagnostics using observation-only controllers, without MAPX.

Example: python benchmarks/check_scenarios.py --seeds 4 --out results.jsonl
Use --mode waypoint_raw_lanes for a raw-control navigation feasibility baseline.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from aerojax import BENCHMARK_PROTOCOL, list_scenarios, make_scenario
from aerojax.match import PolicyMatch
from aerojax.policies import AircraftControlMode, make_heuristic_policy


class Policy:
    def __init__(self, env, team_id, mode="reference"):
        self.env, self.team_id, self.mode = env, team_id, mode
        self.control_mode = (
            AircraftControlMode.RAW
            if mode in ("raw_tracking", "neutral", "random", "waypoint_raw_lanes")
            else AircraftControlMode.SETPOINT
        )
        self.reference = None if env.n_agents_team1 == 0 else make_heuristic_policy(env, team_id)
        self.row_width = 8 + env._num_agent_types
        self.ego_start = env.max_agent_in_vec_obs * self.row_width

    def initial_state(self, params, observation, key):
        return ()

    def act(self, params, policy_state, observation, action_mask, done, step, key):
        env = self.env
        if self.mode == "neutral":
            action = jnp.zeros((observation.shape[0], env.action_dim))
            if env.action_dim == 4:
                action = action.at[:, 3].set(action_mask[:, 3].astype(jnp.float32))
            return action, ()
        if self.mode == "random":
            action = jax.random.uniform(
                key, (observation.shape[0], env.action_dim), minval=-1.0, maxval=1.0
            )
            if env.action_dim == 4:
                action = action.at[:, 3].set((action[:, 3] > 0).astype(jnp.float32))
            return action, ()
        if self.reference is None:
            # Navigation oracle uses only ego and the advertised waypoint location.
            start = env.obs_var_shared_count + env.obs_var_ego_count
            tail = observation[:, start : start + 6]
            dx = 0.5 * (tail[:, 0] + tail[:, 2]) * env.limits[0]
            dy = 0.5 * (tail[:, 1] + tail[:, 3]) * env.limits[1]
            desired = jnp.arctan2(dy, dx)
            # Disperse aircraft over the interior of the checkpoint to avoid a pile-up.
            rows = jnp.arange(observation.shape[0])
            offset = (rows % 8 - 3.5) * 0.12
            desired = jnp.arctan2(dy + offset, dx)
            speed = jnp.full_like(desired, -0.4)
            alt = jnp.full_like(desired, 0.0)
            if self.mode in ("waypoint_lanes", "waypoint_raw_lanes"):
                # Public static row IDs assign altitude lanes; no hidden dynamic state.
                # 128 aircraft require almost the full ceiling at 0.115 km spacing.
                lane_z = 0.5 * env.limits[2] + (rows - (observation.shape[0] - 1) / 2) * 0.115
                alt = 2 * lane_z / env.limits[2] - 1
                speed = jnp.full_like(desired, -1.0)
            action = jnp.stack([desired / jnp.pi, speed, alt], axis=1)
        elif self.mode == "independent":
            # No team-local rank/role diversification: each agent runs the same one-row policy.
            action = jax.vmap(
                lambda obs, mask, d: self.reference.act(
                    (), (), obs[None], mask[None], d[None], step, key
                )[0][0]
            )(observation, action_mask, done)
        else:
            action, _ = self.reference.act((), (), observation, action_mask, done, step, key)
        if self.mode == "no_fire" and env.action_dim == 4:
            action = action.at[:, 3].set(0.0)
        if self.mode in ("raw_tracking", "waypoint_raw_lanes"):
            # Observation-only approximate tracker; a diagnostic baseline, not a trained policy.
            heading = observation[:, 5] * jnp.pi
            speed = env.v_min + observation[:, 6] * (env.v_max - env.v_min)
            altitude = observation[:, 4] * env.limits[2]
            att = observation[:, self.ego_start : self.ego_start + 4]
            aoa = env.angle_of_attack_min + att[:, 0] * (
                env.angle_of_attack_max - env.angle_of_attack_min
            )
            fpa = env.flight_path_angle_min + att[:, 1] * (
                env.flight_path_angle_max - env.flight_path_angle_min
            )
            roll = env.roll_min + att[:, 3] * (env.roll_max - env.roll_min)

            def wrap(a):
                return (a + jnp.pi) % (2 * jnp.pi) - jnp.pi

            err = wrap(action[:, 0] * jnp.pi - heading)
            bank = jnp.clip(
                jnp.arctan(-1.2 * err * speed / (env.turn_gain * env.g)),
                -env.roll_cmd_max,
                env.roll_cmd_max,
            )
            aileron = jnp.clip((bank - roll) / (env.roll_rate_max * env.time_delta), -1, 1)
            desired_z = 0.5 * (action[:, 2] + 1) * env.limits[2]
            desired_fpa = jnp.clip(
                (desired_z - altitude) * 1000 / (jnp.maximum(speed, 1) * 8), -0.4, 0.4
            )
            target_aoa = jnp.clip(
                (desired_fpa - fpa) / 1.6 + env.gravity_dir_scale * env.g / (speed * 1.6),
                env.angle_of_attack_min,
                env.angle_of_attack_max,
            )
            elevator = jnp.clip(
                (target_aoa - aoa) / (env.angle_of_attack_rate_max * env.time_delta), -1, 1
            )
            desired_speed = env.v_min + 0.5 * (action[:, 1] + 1) * (env.v_max - env.v_min)
            drag = env.parasitic_drag * jnp.maximum(
                speed - env.v_min, 0
            ) + env.induced_drag_factor * jnp.maximum(1 / jnp.cos(bank) - 1, 0)
            thrust = (
                drag
                + env.gravity_energy_scale * env.g * jnp.sin(fpa)
                + 0.5 * (desired_speed - speed)
            )
            throttle = jnp.clip(2 * thrust / env.accel_rate - 1, -1, 1)
            flight = jnp.stack([aileron, elevator, throttle], axis=1)
            action = jnp.concatenate([flight, action[:, 3:]], axis=1)
        return action.astype(jnp.float32), ()


def runner(env, mode):
    waypoint = env.n_agents_team1 == 0
    if waypoint:
        policy = Policy(env, 0, mode)
        env.set_heuristic_model_team0(policy.control_mode == AircraftControlMode.SETPOINT)
    else:
        match = PolicyMatch(env, Policy(env, 0, mode), Policy(env, 1, "reference"))

    def run(key):
        reset_key, loop_key = jax.random.split(key)
        if waypoint:
            obs, native = env.reset(reset_key)
            state = (obs, native)
        else:
            state = match.reset(reset_key)
        # Team return/discounted return, reward onset, launches, deaths, checkpoints, nonfinite.
        initial = jnp.array([0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)

        def condition(c):
            _, step, done, _ = c
            return (~done) & (step < env.max_episode_length)

        def body(c):
            state, step, _, metrics = c
            key = jax.random.fold_in(loop_key, step)
            if waypoint:
                obs, previous = state
                action, _ = policy.act(
                    (),
                    (),
                    obs,
                    env.action_availability(previous),
                    env.get_dones(previous),
                    step,
                    key,
                )
                next_obs, native, reward, dones, done = env.step(previous, action, key)
                next_state = (next_obs, native)
            else:
                previous = state.env_state
                next_state, tr = match.step(state, key)
                native, reward, done = next_state.env_state, tr.reward, tr.episode_done
                next_obs = next_state.observation
            r = jnp.mean(reward[env._team0_indices])
            nonzero = jnp.any(jnp.abs(reward[env._team0_indices]) > 1e-7)
            positive = jnp.any(reward[env._team0_indices] > 1e-7)
            launches = (
                0.0
                if waypoint or env.action_dim == 3
                else jnp.sum(native[2]["missile_spent"] & ~previous[2]["missile_spent"])
            )
            deaths = jnp.sum(previous[0]["alive"] - native[0]["alive"])
            checkpoints = (r > 0).astype(jnp.float32) if waypoint else 0.0
            finite = jnp.all(jnp.isfinite(next_obs)) & jnp.all(jnp.isfinite(reward))
            update = jnp.array(
                [
                    r,
                    BENCHMARK_PROTOCOL.gamma**step * r,
                    0.0,
                    0.0,
                    launches,
                    deaths,
                    checkpoints,
                    (~finite).astype(jnp.float32),
                ]
            )
            metrics = metrics + update
            metrics = metrics.at[2].set(jnp.where((metrics[2] < 0) & nonzero, step + 1, metrics[2]))
            metrics = metrics.at[3].set(
                jnp.where((metrics[3] < 0) & positive, step + 1, metrics[3])
            )
            return next_state, step + 1, done, metrics

        final, steps, done, metrics = jax.lax.while_loop(
            condition, body, (state, jnp.int32(0), jnp.bool_(False), initial)
        )
        native = final[1] if waypoint else final.env_state
        alive0 = jnp.sum(native[0]["alive"][env._team0_indices])
        alive1 = jnp.sum(native[0]["alive"][env._team1_indices])
        extra = jnp.zeros((4,), dtype=jnp.float32)
        if not waypoint and env.action_dim == 4:
            spent = native[2]["missile_spent"].reshape(env.n_agents, env.missiles_per_agent)
            targets = native[2]["missile_target"].reshape(env.n_agents, env.missiles_per_agent)
            values = []
            for idx in [env._team0_indices, env._team1_indices]:
                team_spent = spent[idx].reshape(-1)
                team_targets = targets[idx].reshape(-1)
                counts = (
                    jnp.zeros((env.n_agents,), dtype=jnp.int32)
                    .at[team_targets]
                    .add(team_spent.astype(jnp.int32))
                )
                values.extend([jnp.sum(team_spent), jnp.sum(counts > 0)])
            extra = jnp.array(values, dtype=jnp.float32)
        return metrics, jnp.concatenate(
            [
                jnp.array(
                    [steps, alive0, alive1, env.team_won(native, 0), env.team_won(native, 1), done],
                    dtype=jnp.float32,
                ),
                extra,
            ]
        )

    return jax.jit(run)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", nargs="*", default=list_scenarios())
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument(
        "--mode",
        default="reference",
        choices=(
            "reference",
            "independent",
            "no_fire",
            "raw_tracking",
            "neutral",
            "random",
            "waypoint_lanes",
            "waypoint_raw_lanes",
        ),
    )
    p.add_argument("--out", default="results.jsonl")
    args = p.parse_args()
    if args.seeds < 1:
        p.error("seeds must be positive")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if Path(args.out).exists():
        completed = {
            (d["scenario"], d["mode"], d["seed"])
            for d in (json.loads(line) for line in Path(args.out).read_text().splitlines())
        }
    for name in args.scenarios:
        started = time.monotonic()
        env = make_scenario(name)
        if args.mode.startswith("waypoint_") and env.n_agents_team1:
            p.error("waypoint lane controllers require navigation scenarios")
        run = runner(env, args.mode)
        for seed in range(args.seeds):
            if (name, args.mode, seed) in completed:
                continue
            m, summary = run(jax.random.PRNGKey(seed))
            jax.block_until_ready((m, summary))
            m, summary = np.asarray(m), np.asarray(summary)
            record = dict(
                scenario=name,
                mode=args.mode,
                seed=seed,
                revision=BENCHMARK_PROTOCOL.revision,
                gamma=BENCHMARK_PROTOCOL.gamma,
                dt=env.time_delta,
                steps=int(summary[0]),
                alive0=int(summary[1]),
                alive1=int(summary[2]),
                won0=bool(summary[3]),
                won1=bool(summary[4]),
                done=bool(summary[5]),
                mean_return=float(m[0]),
                discounted_return=float(m[1]),
                first_reward_step=int(m[2]),
                first_positive_step=int(m[3]),
                launches=int(m[4]),
                deaths=int(m[5]),
                checkpoints=int(m[6]),
                nonfinite_steps=int(m[7]),
                shots0=int(summary[6]),
                targets0=int(summary[7]),
                shots1=int(summary[8]),
                targets1=int(summary[9]),
                elapsed_s=time.monotonic() - started,
            )
            with open(args.out, "a") as f:
                f.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            if record["nonfinite_steps"] or not record["done"]:
                raise RuntimeError("Scenario produced nonfinite data or did not terminate.")
        del run, env
        jax.clear_caches()


if __name__ == "__main__":
    main()
