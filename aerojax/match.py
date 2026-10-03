"""JAX-native policy composition for standalone AeroJAX matches.

The low-level environments remain policy-agnostic and accept actions for every aircraft.
This module optionally composes policies around them for standalone evaluation, scripted
opponents, self-play, or integration into arbitrary MARL frameworks.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from aerojax.policies import AircraftControlMode, TeamPolicy, make_heuristic_policy


class MatchState(NamedTuple):
    """Complete dynamic state for a two-policy AeroJAX match."""

    env_state: Any
    observation: jax.Array
    team0_policy_state: Any
    team1_policy_state: Any
    dones: jax.Array
    step: jax.Array


class MatchTransition(NamedTuple):
    """One transition emitted by :class:`PolicyMatch`."""

    observation: jax.Array
    action: jax.Array
    reward: jax.Array
    dones: jax.Array
    episode_done: jax.Array


class OpponentState(NamedTuple):
    """Dynamic state for an environment with one internally controlled opponent."""

    env_state: Any
    observation: jax.Array
    opponent_policy_state: Any
    dones: jax.Array
    step: jax.Array


def _team_indices(env: Any, team_id: int) -> jax.Array:
    if team_id == 0:
        return env._team0_indices
    if team_id == 1:
        return env._team1_indices
    raise ValueError("team_id must be 0 or 1")


def _team_size(env: Any, team_id: int) -> int:
    if team_id == 0:
        return env.n_agents_team0
    if team_id == 1:
        return env.n_agents_team1
    raise ValueError("team_id must be 0 or 1")


def _set_team_control_mode(env: Any, team_id: int, mode: AircraftControlMode) -> None:
    use_setpoint = mode == AircraftControlMode.SETPOINT
    if team_id == 0:
        env.set_heuristic_model_team0(use_setpoint)
    elif team_id == 1:
        env.set_heuristic_model_team1(use_setpoint)
    else:
        raise ValueError("team_id must be 0 or 1")


class PolicyMatch:
    """Compose two policies into a JAX-native AeroJAX match.

    Policy parameters and recurrent state are explicit runtime PyTrees.
    """

    def __init__(self, env: Any, team0_policy: TeamPolicy, team1_policy: TeamPolicy):
        if env.n_agents_team0 <= 0 or env.n_agents_team1 <= 0:
            raise ValueError("PolicyMatch requires non-empty team 0 and team 1.")
        if team0_policy.team_id != 0 or team1_policy.team_id != 1:
            raise ValueError("Policies must be constructed for team 0 and team 1.")
        self.env = env
        self.team0_policy = team0_policy
        self.team1_policy = team1_policy
        self.team0_indices = _team_indices(env, 0)
        self.team1_indices = _team_indices(env, 1)
        _set_team_control_mode(env, 0, team0_policy.control_mode)
        _set_team_control_mode(env, 1, team1_policy.control_mode)
        env.freeze_physics_modes()

    def reset(
        self,
        key: jax.Array,
        team0_params: Any = (),
        team1_params: Any = (),
    ) -> MatchState:
        """Reset the environment and both explicit policy states."""
        env_key, team0_key, team1_key = jax.random.split(key, 3)
        observation, env_state = self.env.reset(env_key)
        dones = jnp.zeros((self.env.n_agents,), dtype=jnp.bool_)
        state0 = self.team0_policy.initial_state(
            team0_params, observation[self.team0_indices], team0_key
        )
        state1 = self.team1_policy.initial_state(
            team1_params, observation[self.team1_indices], team1_key
        )
        return MatchState(
            env_state=env_state,
            observation=observation,
            team0_policy_state=state0,
            team1_policy_state=state1,
            dones=dones,
            step=jnp.int32(0),
        )

    def step(
        self,
        state: MatchState,
        key: jax.Array,
        team0_params: Any = (),
        team1_params: Any = (),
    ) -> tuple[MatchState, MatchTransition]:
        """Advance both policies and the environment by one transition."""
        team0_key, team1_key, env_key = jax.random.split(key, 3)
        availability = self.env.action_availability(state.env_state)
        action0, policy_state0 = self.team0_policy.act(
            team0_params,
            state.team0_policy_state,
            state.observation[self.team0_indices],
            availability[self.team0_indices],
            state.dones[self.team0_indices],
            state.step,
            team0_key,
        )
        action1, policy_state1 = self.team1_policy.act(
            team1_params,
            state.team1_policy_state,
            state.observation[self.team1_indices],
            availability[self.team1_indices],
            state.dones[self.team1_indices],
            state.step,
            team1_key,
        )

        action = jnp.zeros((self.env.n_agents, self.env.action_dim), dtype=jnp.float32)
        action = action.at[self.team0_indices].set(action0)
        action = action.at[self.team1_indices].set(action1)
        observation, env_state, reward, dones, episode_done = self.env.step(
            state.env_state, action, env_key
        )
        next_state = MatchState(
            env_state=env_state,
            observation=observation,
            team0_policy_state=policy_state0,
            team1_policy_state=policy_state1,
            dones=dones,
            step=state.step + jnp.int32(1),
        )
        return next_state, MatchTransition(
            observation=observation,
            action=action,
            reward=reward,
            dones=dones,
            episode_done=episode_done,
        )

    def run(
        self,
        key: jax.Array,
        team0_params: Any = (),
        team1_params: Any = (),
    ) -> MatchState:
        """Run one match without materializing a full trajectory.

        Use this for batched evaluation and heuristic-vs-heuristic simulation where
        only the terminal state/outcome is needed. A ``lax.while_loop`` exits as soon
        as the episode terminates and avoids allocating time-major trajectory buffers.
        """
        reset_key, loop_key = jax.random.split(key)
        initial_state = self.reset(reset_key, team0_params, team1_params)

        def condition(carry: tuple[MatchState, jax.Array, jax.Array]) -> jax.Array:
            _, step_index, finished = carry
            return (step_index < self.env.max_episode_length) & (~finished)

        def body(
            carry: tuple[MatchState, jax.Array, jax.Array],
        ) -> tuple[MatchState, jax.Array, jax.Array]:
            state, step_index, _ = carry
            step_key = jax.random.fold_in(loop_key, step_index)
            next_state, transition = self.step(state, step_key, team0_params, team1_params)
            return next_state, step_index + jnp.int32(1), transition.episode_done

        final_state, _, _ = jax.lax.while_loop(
            condition,
            body,
            (initial_state, jnp.int32(0), jnp.asarray(False)),
        )
        return final_state

    def rollout(
        self,
        key: jax.Array,
        team0_params: Any = (),
        team1_params: Any = (),
    ) -> tuple[MatchState, MatchTransition]:
        """Run one fixed-horizon match with a single ``jax.lax.scan``.

        After environment termination, the scan emits absorbing transitions to preserve
        static shapes without stepping the environment or policies again.
        """
        reset_key, scan_key = jax.random.split(key)
        initial_state = self.reset(reset_key, team0_params, team1_params)
        steps = jnp.arange(self.env.max_episode_length, dtype=jnp.uint32)

        def body(carry, step_index):
            state, finished = carry
            step_key = jax.random.fold_in(scan_key, step_index)

            def active(_: None):
                next_state, transition = self.step(state, step_key, team0_params, team1_params)
                return (next_state, transition.episode_done), transition

            def absorbing(_: None):
                transition = MatchTransition(
                    observation=state.observation,
                    action=jnp.zeros((self.env.n_agents, self.env.action_dim), dtype=jnp.float32),
                    reward=jnp.zeros((self.env.n_agents,), dtype=jnp.float32),
                    dones=jnp.ones((self.env.n_agents,), dtype=jnp.bool_),
                    episode_done=jnp.asarray(True),
                )
                return (state, jnp.asarray(True)), transition

            return jax.lax.cond(finished, absorbing, active, operand=None)

        (final_state, _), transitions = jax.lax.scan(
            body, (initial_state, jnp.asarray(False)), steps
        )
        return final_state, transitions


class OpponentEnv:
    """Expose one team to an external learner while AeroJAX owns the opponent.

    The five-return AeroJAX API is preserved, but observation/action/reward/done arrays
    contain only ``learner_team``. The complete all-agent observation is retained in
    :class:`OpponentState` so CTDE adapters may build centralized critic inputs without
    exposing privileged information to decentralized actors.
    """

    def __init__(
        self,
        env: Any,
        opponent_policy: TeamPolicy,
        learner_team: int = 0,
        opponent_params: Any = (),
    ):
        if learner_team not in (0, 1):
            raise ValueError("learner_team must be 0 or 1")
        opponent_team = 1 - learner_team
        if opponent_policy.team_id != opponent_team:
            raise ValueError("opponent_policy.team_id must be the non-learning team")
        if _team_size(env, opponent_team) <= 0:
            raise ValueError("The requested opponent team is empty.")

        self.env = env
        self.opponent_policy = opponent_policy
        self.opponent_params = opponent_params
        self.learner_team = learner_team
        self.opponent_team = opponent_team
        self.learner_indices = _team_indices(env, learner_team)
        self.opponent_indices = _team_indices(env, opponent_team)

        _set_team_control_mode(env, learner_team, AircraftControlMode.RAW)
        _set_team_control_mode(env, opponent_team, opponent_policy.control_mode)
        env.freeze_physics_modes()

        self.n_agents = _team_size(env, learner_team)
        self.n_agents_all_teams = env.n_agents
        self.action_dim = env.action_dim
        self.action_space = env.action_space
        self.action_spec = env.action_spec
        self.observation_space = env.observation_space
        self.max_episode_length = env.max_episode_length

    @property
    def unwrapped(self) -> Any:
        return self.env

    def reset(self, key: jax.Array) -> tuple[jax.Array, OpponentState]:
        env_key, opponent_key = jax.random.split(key)
        observation, env_state = self.env.reset(env_key)
        dones = jnp.zeros((self.env.n_agents,), dtype=jnp.bool_)
        policy_state = self.opponent_policy.initial_state(
            self.opponent_params,
            observation[self.opponent_indices],
            opponent_key,
        )
        state = OpponentState(
            env_state=env_state,
            observation=observation,
            opponent_policy_state=policy_state,
            dones=dones,
            step=jnp.int32(0),
        )
        return observation[self.learner_indices], state

    def action_availability(self, state: OpponentState) -> jax.Array:
        return self.env.action_availability(state.env_state)[self.learner_indices]

    def return_continuation(self, episode_done: jax.Array) -> jax.Array:
        """Expose the native cooperative continuation mask for learner aircraft."""
        return self.env.return_continuation(episode_done)[self.learner_indices]

    def step(
        self, state: OpponentState, learner_action: jax.Array, key: jax.Array
    ) -> tuple[jax.Array, OpponentState, jax.Array, jax.Array, jax.Array]:
        opponent_key, env_key = jax.random.split(key)
        availability = self.env.action_availability(state.env_state)
        opponent_action, policy_state = self.opponent_policy.act(
            self.opponent_params,
            state.opponent_policy_state,
            state.observation[self.opponent_indices],
            availability[self.opponent_indices],
            state.dones[self.opponent_indices],
            state.step,
            opponent_key,
        )

        action = jnp.zeros((self.env.n_agents, self.env.action_dim), dtype=jnp.float32)
        action = action.at[self.learner_indices].set(learner_action)
        action = action.at[self.opponent_indices].set(opponent_action)
        observation, env_state, reward, dones, episode_done = self.env.step(
            state.env_state, action, env_key
        )
        next_state = OpponentState(
            env_state=env_state,
            observation=observation,
            opponent_policy_state=policy_state,
            dones=dones,
            step=state.step + jnp.int32(1),
        )
        return (
            observation[self.learner_indices],
            next_state,
            reward[self.learner_indices],
            dones[self.learner_indices],
            episode_done,
        )

    def learner_won(self, state: OpponentState) -> jax.Array:
        return self.env.team_won(state.env_state, self.learner_team)


def make_heuristic_match(env: Any) -> PolicyMatch:
    """Return the canonical AeroJAX heuristic-vs-heuristic match."""
    return PolicyMatch(
        env,
        make_heuristic_policy(env, team_id=0),
        make_heuristic_policy(env, team_id=1),
    )


def with_heuristic_opponent(env: Any, learner_team: int = 0) -> OpponentEnv:
    """Expose one team while AeroJAX controls the other with its reference heuristic."""
    return OpponentEnv(
        env,
        make_heuristic_policy(env, team_id=1 - learner_team),
        learner_team=learner_team,
    )
