"""Framework-independent composition matching the paper's scripted-opponent adapter."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .aerojax_env import AeroJAX
from .policies import PaperHeuristic


class OpponentState(NamedTuple):
    """Raw state, original RNG stream, cached opponent action, and full observations."""

    state: tuple[dict, dict]
    key: jax.Array
    step: jax.Array
    action_team1: jax.Array
    initial_position_team1: jax.Array
    observation: jax.Array


class ScriptedOpponent:
    """Expose team 0 against the original team 1 scripted controller.

    Actions for team 1 are computed at reset and cached for the next transition,
    exactly as in the submission. Reset and step own the original three-way RNG
    splits. Configure the environment before compiling reset or step with JAX.
    """

    paper_benchmark = True

    def __init__(self, env: AeroJAX, *, privileged: bool = False):
        teams = list(map(int, env.teams))
        expected = [0] * env.n_agents_team0 + [1] * env.n_agents_team1
        if not env.n_agents_team0 or not env.n_agents_team1 or teams != expected:
            raise ValueError("The paper adapter requires contiguous, nonempty teams 0 and 1.")
        env.set_heuristic_model_team1(True)
        self.unwrapped = env
        self.n_agents = env.n_agents_team0
        self.n_agents_all_teams = env.n_agents
        self.action_dim = 3
        self.max_episode_length = env.max_episode_length
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        controller = PaperHeuristic(env)
        self._policy = controller.privileged_action if privileged else controller.observation_action

    def _opponent_action(
        self,
        key: jax.Array,
        observation: jax.Array,
        state: tuple[dict, dict],
        home: jax.Array,
        step: jax.Array,
    ) -> jax.Array:
        n = self.n_agents
        own = jax.tree.map(lambda x: x[n:], state[0])
        enemy = jax.tree.map(lambda x: x[:n], state[0])
        return self._policy(key, observation[n:], home, step, (own, state[1]), (enemy, state[1]))

    def reset(self, key: jax.Array) -> tuple[jax.Array, OpponentState]:
        key, reset_key, opponent_key = jax.random.split(key, 3)
        observation, raw_state = self.unwrapped.reset(reset_key)
        home = jnp.vstack(
            [raw_state[0][axis][self.n_agents :] for axis in ("x", "y", "z")]
        ).transpose()
        step = jnp.int32(0)
        action = self._opponent_action(opponent_key, observation, raw_state, home, step)
        state = OpponentState(raw_state, key, step, action, home, observation)
        return observation[: self.n_agents], state

    def step(
        self, state: OpponentState, action: jax.Array
    ) -> tuple[jax.Array, OpponentState, jax.Array, jax.Array, jax.Array]:
        key, env_key, opponent_key = jax.random.split(state.key, 3)
        joint_action = jnp.concatenate(
            [action.astype(jnp.float32), state.action_team1.astype(jnp.float32)], axis=0
        )
        observation, raw_state, reward, dones, episode_done = self.unwrapped.step(
            state.state, joint_action, env_key
        )
        step = state.step + 1
        opponent_action = self._opponent_action(
            opponent_key, observation, raw_state, state.initial_position_team1, step
        )
        next_state = OpponentState(
            raw_state, key, step, opponent_action, state.initial_position_team1, observation
        )
        n = self.n_agents
        return observation[:n], next_state, reward[:n], dones[:n], episode_done

    def action_availability(self, state: OpponentState) -> jax.Array:
        """The paper exposes all three controls, including for disabled aircraft."""
        del state
        return jnp.ones((self.n_agents, self.action_dim), dtype=bool)

    def learner_won(self, state: OpponentState) -> jax.Array:
        """Strict survivor-count comparison; ties and mutual destruction are losses."""
        alive = state.state[0]["alive"]
        return jnp.sum(alive[: self.n_agents]) > jnp.sum(alive[self.n_agents :])


def with_heuristic_opponent(env: AeroJAX, *, privileged: bool = False) -> ScriptedOpponent:
    """Compose the paper's team 0 learner with its original team 1 opponent."""
    return ScriptedOpponent(env, privileged=privileged)
