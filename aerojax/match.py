"""Functional team-policy composition for opponents, self-play, and match evaluation."""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from .aerojax_env import AeroJAX
from .policies import AircraftControlMode, PrivilegedTeamPolicy, TeamPolicy, make_heuristic_policy

Policy = TeamPolicy | PrivilegedTeamPolicy


class MatchState(NamedTuple):
    """Simulator state, observations, and each team's recurrent policy state."""

    env_state: tuple[dict, dict]
    observation: jax.Array
    team0_policy_state: Any
    team1_policy_state: Any
    dones: jax.Array
    step: jax.Array


class MatchTransition(NamedTuple):
    """Joint observations, actions, rewards, death flags, and episode completion."""

    observation: jax.Array
    action: jax.Array
    reward: jax.Array
    dones: jax.Array
    episode_done: jax.Array


class OpponentState(NamedTuple):
    """Simulator and policy state, full observations, RNG stream, and cached action."""

    env_state: tuple[dict, dict]
    observation: jax.Array
    opponent_policy_state: Any
    dones: jax.Array
    step: jax.Array
    key: jax.Array
    opponent_action: jax.Array


def _validate_teams(env: AeroJAX) -> None:
    if not env.n_agents_team0 or not env.n_agents_team1:
        raise ValueError("Policy composition requires nonempty teams 0 and 1.")
    if any(team not in (0, 1) for team in env.teams.tolist()):
        raise ValueError("Policy composition requires team IDs 0 and 1.")


def _set_team_control_mode(env: AeroJAX, team_id: int, mode: AircraftControlMode) -> None:
    enabled = AircraftControlMode(mode) == AircraftControlMode.SETPOINT
    setter = env.set_heuristic_model_team0 if team_id == 0 else env.set_heuristic_model_team1
    setter(enabled)


def _policy_action(
    policy: Policy,
    params: Any,
    policy_state: Any,
    observation: jax.Array,
    action_mask: jax.Array,
    dones: jax.Array,
    step: jax.Array,
    key: jax.Array,
    env_state: tuple[dict, dict],
) -> tuple[jax.Array, Any]:
    args = (params, policy_state, observation, action_mask, dones, step, key)
    privileged_act = getattr(policy, "act_with_state", None)
    if privileged_act is not None:
        action, next_state = privileged_act(*args, env_state)
    else:
        action, next_state = policy.act(*args)
    if action.shape != action_mask.shape:
        raise ValueError(f"Policy action shape {action.shape} must match {action_mask.shape}.")
    return action.astype(jnp.float32), next_state


class PolicyMatch:
    """Compose two policies with explicit keys, parameters, and recurrent state.

    Policy objects hold static configuration. Pass learned weights to reset and
    every step as runtime PyTrees; no policy parameters are copied into match state.
    Configure a separate simulator for each match before compiling bound methods.
    """

    def __init__(self, env: AeroJAX, team0_policy: Policy, team1_policy: Policy):
        _validate_teams(env)
        if team0_policy.team_id != 0 or team1_policy.team_id != 1:
            raise ValueError("Policies must be constructed for team 0 and team 1.")
        self.env = env
        self.team0_policy = team0_policy
        self.team1_policy = team1_policy
        self.team0_indices = env.team_indices(0)
        self.team1_indices = env.team_indices(1)
        _set_team_control_mode(env, 0, team0_policy.control_mode)
        _set_team_control_mode(env, 1, team1_policy.control_mode)

    def reset(self, key: jax.Array, team0_params: Any = (), team1_params: Any = ()) -> MatchState:
        """Reset the simulator and initialize each policy's episode state."""
        env_key, key0, key1 = jax.random.split(key, 3)
        observation, env_state = self.env.reset(env_key)
        policy_state0 = self.team0_policy.initial_state(
            team0_params, observation[self.team0_indices], key0
        )
        policy_state1 = self.team1_policy.initial_state(
            team1_params, observation[self.team1_indices], key1
        )
        return MatchState(
            env_state,
            observation,
            policy_state0,
            policy_state1,
            jnp.zeros(self.env.n_agents, dtype=bool),
            jnp.int32(0),
        )

    def step(
        self, state: MatchState, key: jax.Array, team0_params: Any = (), team1_params: Any = ()
    ) -> tuple[MatchState, MatchTransition]:
        """Evaluate both policies, then advance the simulator with their joint action."""
        key0, key1, env_key = jax.random.split(key, 3)
        mask = self.env.action_availability(state.env_state)
        actions = []
        policy_states = []
        for policy, params, policy_state, indices, policy_key in (
            (self.team0_policy, team0_params, state.team0_policy_state, self.team0_indices, key0),
            (self.team1_policy, team1_params, state.team1_policy_state, self.team1_indices, key1),
        ):
            action, policy_state = _policy_action(
                policy,
                params,
                policy_state,
                state.observation[indices],
                mask[indices],
                state.dones[indices],
                state.step,
                policy_key,
                state.env_state,
            )
            actions.append(action)
            policy_states.append(policy_state)
        joint = jnp.zeros((self.env.n_agents, self.env.action_dim), dtype=jnp.float32)
        joint = joint.at[self.team0_indices].set(actions[0])
        joint = joint.at[self.team1_indices].set(actions[1])
        observation, env_state, reward, dones, done = self.env.step(state.env_state, joint, env_key)
        next_state = MatchState(
            env_state, observation, *policy_states, dones, state.step + jnp.int32(1)
        )
        return next_state, MatchTransition(observation, joint, reward, dones, done)

    def run(self, key: jax.Array, team0_params: Any = (), team1_params: Any = ()) -> MatchState:
        """Run to episode completion without allocating a trajectory."""
        reset_key, loop_key = jax.random.split(key)
        initial = self.reset(reset_key, team0_params, team1_params)

        def body(carry):
            state, _ = carry
            step_key = jax.random.fold_in(loop_key, state.step)
            state, transition = self.step(state, step_key, team0_params, team1_params)
            return state, transition.episode_done

        state, _ = jax.lax.while_loop(lambda carry: ~carry[1], body, (initial, jnp.asarray(False)))
        return state

    def rollout(
        self, key: jax.Array, team0_params: Any = (), team1_params: Any = ()
    ) -> tuple[MatchState, MatchTransition]:
        """Return a fixed-horizon trajectory, requiring a finite episode limit.

        After completion, padding repeats terminal observations and death flags,
        with zero actions and rewards. Neither the simulator nor policies advance.
        """
        if self.env.max_episode_length is None:
            raise ValueError("rollout requires a finite max_episode_length.")
        reset_key, loop_key = jax.random.split(key)
        initial = self.reset(reset_key, team0_params, team1_params)

        def body(carry, step_index):
            state, finished = carry

            def active():
                step_key = jax.random.fold_in(loop_key, step_index)
                state_new, transition = self.step(state, step_key, team0_params, team1_params)
                return (state_new, transition.episode_done), transition

            def padding():
                transition = MatchTransition(
                    state.observation,
                    jnp.zeros((self.env.n_agents, self.env.action_dim), dtype=jnp.float32),
                    jnp.zeros(self.env.n_agents, dtype=jnp.float32),
                    state.dones,
                    jnp.asarray(True),
                )
                return (state, finished), transition

            return jax.lax.cond(finished, padding, active)

        (state, _), trajectory = jax.lax.scan(
            body,
            (initial, jnp.asarray(False)),
            jnp.arange(self.env.max_episode_length, dtype=jnp.int32),
        )
        return state, trajectory


class OpponentEnv:
    """Expose one team against any functional team policy.

    An opponent action is computed at reset and after every transition, then cached
    for the following step. Policy state therefore describes that cached action.
    Runtime opponent parameters must be supplied to reset and each step; parameter
    changes affect the next cached action. ``key=None`` continues the state's RNG
    stream; an explicit step key replaces that stream for the transition.

    The learner's configured control mode is retained. The opponent's policy
    selects its own mode. Both teams must be nonempty; roster order is arbitrary.
    """

    def __init__(self, env: AeroJAX, opponent_policy: Policy, learner_team: int = 0):
        _validate_teams(env)
        if learner_team not in (0, 1):
            raise ValueError("learner_team must be 0 or 1")
        if opponent_policy.team_id != 1 - learner_team:
            raise ValueError("opponent_policy.team_id must be the non-learning team")
        self.env = env
        self.opponent_policy = opponent_policy
        self.learner_team = learner_team
        self.opponent_team = 1 - learner_team
        self.learner_indices = env.team_indices(learner_team)
        self.opponent_indices = env.team_indices(self.opponent_team)
        _set_team_control_mode(env, self.opponent_team, opponent_policy.control_mode)
        self.n_agents = len(self.learner_indices)
        self.n_agents_all_teams = env.n_agents
        self.action_dim = env.action_dim
        self.action_space = env.action_space
        self.action_spec = env.action_spec
        self.observation_space = env.observation_space
        self.max_episode_length = env.max_episode_length

    @property
    def unwrapped(self) -> AeroJAX:
        return self.env

    def _opponent_action(self, params, policy_state, observation, env_state, dones, step, key):
        rows = self.opponent_indices
        return _policy_action(
            self.opponent_policy,
            params,
            policy_state,
            observation[rows],
            self.env.action_availability(env_state)[rows],
            dones[rows],
            step,
            key,
            env_state,
        )

    def reset(self, key: jax.Array, opponent_params: Any = ()) -> tuple[jax.Array, OpponentState]:
        key, reset_key, opponent_key = jax.random.split(key, 3)
        observation, env_state = self.env.reset(reset_key)
        init_key, action_key = jax.random.split(opponent_key)
        policy_state = self.opponent_policy.initial_state(
            opponent_params, observation[self.opponent_indices], init_key
        )
        dones = jnp.zeros(self.env.n_agents, dtype=bool)
        step = jnp.int32(0)
        action, policy_state = self._opponent_action(
            opponent_params, policy_state, observation, env_state, dones, step, action_key
        )
        state = OpponentState(env_state, observation, policy_state, dones, step, key, action)
        return observation[self.learner_indices], state

    def step(
        self,
        state: OpponentState,
        learner_action: jax.Array,
        key: jax.Array | None = None,
        opponent_params: Any = (),
    ) -> tuple[jax.Array, OpponentState, jax.Array, jax.Array, jax.Array]:
        if learner_action.shape != (self.n_agents, self.action_dim):
            raise ValueError(f"Learner action must have shape {(self.n_agents, self.action_dim)}.")
        key, env_key, opponent_key = jax.random.split(state.key if key is None else key, 3)
        joint = jnp.zeros((self.env.n_agents, self.action_dim), dtype=jnp.float32)
        joint = joint.at[self.learner_indices].set(learner_action.astype(jnp.float32))
        joint = joint.at[self.opponent_indices].set(state.opponent_action.astype(jnp.float32))
        observation, env_state, reward, dones, done = self.env.step(state.env_state, joint, env_key)
        step = state.step + 1
        action, policy_state = self._opponent_action(
            opponent_params,
            state.opponent_policy_state,
            observation,
            env_state,
            dones,
            step,
            opponent_key,
        )
        next_state = OpponentState(env_state, observation, policy_state, dones, step, key, action)
        rows = self.learner_indices
        return observation[rows], next_state, reward[rows], dones[rows], done

    def action_availability(self, state: OpponentState) -> jax.Array:
        return self.env.action_availability(state.env_state)[self.learner_indices]

    def learner_won(self, state: OpponentState) -> jax.Array:
        return self.env.team_won(state.env_state, self.learner_team)


class ScriptedOpponent(OpponentEnv):
    """Construct an opponent environment using a built-in tactical controller."""

    def __init__(self, env: AeroJAX, learner_team: int = 0, *, privileged: bool = False):
        super().__init__(
            env, make_heuristic_policy(env, 1 - learner_team, privileged=privileged), learner_team
        )


def with_heuristic_opponent(
    env: AeroJAX, learner_team: int = 0, *, privileged: bool = False
) -> ScriptedOpponent:
    """Expose one learner team against an observation-based or privileged opponent."""
    return ScriptedOpponent(env, learner_team, privileged=privileged)


def make_heuristic_match(env: AeroJAX, *, privileged: bool = False) -> PolicyMatch:
    """Construct a two-team match using the built-in tactical controllers."""
    return PolicyMatch(
        env,
        make_heuristic_policy(env, 0, privileged=privileged),
        make_heuristic_policy(env, 1, privileged=privileged),
    )
