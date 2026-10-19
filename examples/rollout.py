"""Run a complete episode against a scripted opponent, using only JAX."""

import argparse

import jax
import jax.numpy as jnp

from aerojax import make_dogfight, with_heuristic_opponent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    env = with_heuristic_opponent(make_dogfight(args.team_size))
    key = jax.random.PRNGKey(args.seed)

    @jax.jit
    def rollout(key):
        _, state = env.reset(key)

        def condition(carry):
            _, done, _ = carry
            return ~done

        def body(carry):
            state, _, total_return = carry
            action = jax.random.uniform(
                jax.random.fold_in(key, state.step), (env.n_agents, env.action_dim), minval=-1.0
            )
            _, state, reward, _, done = env.step(state, action)
            return state, done, total_return + jnp.mean(reward)

        state, _, total_return = jax.lax.while_loop(
            condition, body, (state, jnp.asarray(False), jnp.float32(0))
        )
        return state.step, total_return, env.learner_won(state)

    length, total_return, won = rollout(key)
    print(f"length={int(length)} return={float(total_return):.6f} won={bool(won)}")


if __name__ == "__main__":
    main()
