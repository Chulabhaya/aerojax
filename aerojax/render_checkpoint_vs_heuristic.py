"""Render a saved checkpoint policy against scripted heuristic opponents."""

import hydra
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax import tree
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from mava.networks import RecurrentActor as Actor
from mava.networks import RecurrentValueNet as Critic
from mava.networks import ScannedRNN
from mava.systems.ppo.types import (
    HiddenStates,
    Params,
)
from mava.utils.checkpointing import Checkpointer
from mava.utils.network_utils import get_action_head
from mava.wrappers import AgentIDWrapper, AutoResetWrapper, HeuristicEnemyGigastepWrapper
from omegaconf import DictConfig, OmegaConf

from aerojax import ScenarioBuilder


def animate_topdown_and_altitude(
    render_seq, env_limits, fps=30, out_path="episode.mp4", show_labels=True, show_altitude=True
):
    """Build and save a top-down plus altitude animation from recorded frames."""
    # Convert traced/JAX frame arrays to NumPy once before matplotlib work.
    x = np.asarray(render_seq["x"])  # (T, N)
    y = np.asarray(render_seq["y"])  # (T, N)
    z = np.asarray(render_seq["z"])  # (T, N)
    alive = np.asarray(render_seq["alive"]) > 0  # (T, N) bool

    # Collapse time for constant arrays.
    team = np.asarray(render_seq["team"])  # (T, N) or (N,)
    agent_id = np.asarray(render_seq["agent_id"])  # (T, N) or (N,)

    if team.ndim > 1:
        team = team[0]  # -> (N,)
    if agent_id.ndim > 1:
        agent_id = agent_id[0]  # -> (N,)

    T, N = x.shape
    t_vals = np.arange(T)
    x_max, y_max = env_limits[0], env_limits[1]

    # Mask dead agents in altitude so lines break at death.
    z_plot = z.astype(float).copy()
    z_plot[~alive] = np.nan

    # Team masks are constant across time.
    blue_mask = team == 0
    red_mask = team == 1

    # Figure and axes.
    if show_altitude:
        fig = plt.figure(figsize=(10, 5), dpi=140)
        ax_top = fig.add_subplot(1, 2, 1)
        ax_alt = fig.add_subplot(1, 2, 2)
    else:
        fig = plt.figure(figsize=(6, 5), dpi=140)
        ax_top = fig.add_subplot(1, 1, 1)

    # Top-down plot setup.
    ax_top.set_title("Top-down (X–Y)")
    ax_top.set_xlim(0, x_max)
    ax_top.set_ylim(0, y_max)
    ax_top.set_aspect("equal", adjustable="box")
    ax_top.set_xlabel("X")
    ax_top.set_ylabel("Y")

    scat_blue = ax_top.scatter([], [], s=20, label="Blue", alpha=0.9)
    scat_red = ax_top.scatter([], [], s=20, label="Red", alpha=0.9, marker="s")
    ax_top.legend(loc="upper right", fontsize=8)

    # Agent labels for the top-down view.
    labels = [f"{'B' if int(team[j]) == 0 else 'R'}{int(agent_id[j])}" for j in range(N)]
    text_annotations = []
    if show_labels:
        for j in range(N):
            txt = ax_top.text(0, 0, labels[j], fontsize=7, ha="left", va="bottom")
            txt.set_visible(False)
            text_annotations.append(txt)

    # Altitude plot setup.
    if show_altitude:
        ax_alt.set_title("Altitudes")
        ax_alt.set_xlim(0, T - 1)
        z_min = np.nanmin(z_plot) if np.isfinite(z_plot).any() else 0.0
        z_max = np.nanmax(z_plot) if np.isfinite(z_plot).any() else 1.0
        pad = 0.05 * (z_max - z_min if z_max > z_min else 1.0)
        ax_alt.set_ylim(z_min - pad, z_max + pad)
        ax_alt.set_xlabel("timestep")
        ax_alt.set_ylabel("altitude")

        lines = []
        for j in range(N):
            (ln,) = ax_alt.plot(t_vals, z_plot[:, j], linewidth=1.2, label=labels[j])
            lines.append(ln)

        (cursor,) = ax_alt.plot(
            [0, 0], [ax_alt.get_ylim()[0], ax_alt.get_ylim()[1]], linestyle="--"
        )
        ax_alt.legend(ncol=2, fontsize=7, frameon=True)

    # Animation callbacks.
    def init():
        """Initialize the matplotlib artists used by the animation."""
        b0 = alive[0, blue_mask]
        r0 = alive[0, red_mask]
        scat_blue.set_offsets(
            np.column_stack([x[0, blue_mask][b0], y[0, blue_mask][b0]])
            if b0.any()
            else np.empty((0, 2))
        )
        scat_red.set_offsets(
            np.column_stack([x[0, red_mask][r0], y[0, red_mask][r0]])
            if r0.any()
            else np.empty((0, 2))
        )

        # Update text labels.
        if show_labels:
            for j in range(N):
                if alive[0, j]:
                    text_annotations[j].set_position((x[0, j] + 0.3, y[0, j] + 0.3))
                    text_annotations[j].set_visible(True)
                else:
                    text_annotations[j].set_visible(False)

        artists = [scat_blue, scat_red] + text_annotations
        if show_altitude:
            yl = ax_alt.get_ylim()
            cursor.set_data([0, 0], yl)
            artists.append(cursor)
        return artists

    def update(i):
        """Update matplotlib artists for a single animation frame."""
        bb = alive[i, blue_mask]
        rr = alive[i, red_mask]
        scat_blue.set_offsets(
            np.column_stack([x[i, blue_mask][bb], y[i, blue_mask][bb]])
            if bb.any()
            else np.empty((0, 2))
        )
        scat_red.set_offsets(
            np.column_stack([x[i, red_mask][rr], y[i, red_mask][rr]])
            if rr.any()
            else np.empty((0, 2))
        )

        # Update text labels.
        if show_labels:
            for j in range(N):
                if alive[i, j]:
                    text_annotations[j].set_position((x[i, j] + 0.3, y[i, j] + 0.3))
                    text_annotations[j].set_visible(True)
                else:
                    text_annotations[j].set_visible(False)

        artists = [scat_blue, scat_red] + text_annotations
        if show_altitude:
            yl = ax_alt.get_ylim()
            cursor.set_data([i, i], yl)
            artists.append(cursor)
        return artists

    ani = FuncAnimation(fig, update, frames=T, init_func=init, interval=1000 / fps, blit=False)
    if out_path.lower().endswith(".gif"):
        ani.save(out_path, writer=PillowWriter(fps=fps))
    else:
        ani.save(out_path, writer=FFMpegWriter(fps=fps))
    plt.close(fig)
    return out_path


def render(config: DictConfig):
    """Run a rollout, collect render frames, and save visualization outputs."""
    # Rendering is intentionally outside the JAX hot path.
    scenario = ScenarioBuilder.from_config(config.env.scenario.task_config)
    env = AutoResetWrapper(
        AgentIDWrapper(
            HeuristicEnemyGigastepWrapper(scenario.make(**config.env.kwargs), has_global_state=True)
        )
    )

    # Initialize actor and critic.
    # The critic is not used for inference, but checkpoint loading expects both networks.

    actor_pre_torso = hydra.utils.instantiate(config.network.actor_network.pre_torso)
    actor_post_torso = hydra.utils.instantiate(config.network.actor_network.post_torso)
    action_head, _ = get_action_head(env.action_spec)
    actor_action_head = hydra.utils.instantiate(action_head, action_dim=env.action_dim)
    critic_pre_torso = hydra.utils.instantiate(config.network.critic_network.pre_torso)
    critic_post_torso = hydra.utils.instantiate(config.network.critic_network.post_torso)
    actor_network = Actor(
        pre_torso=actor_pre_torso,
        post_torso=actor_post_torso,
        action_head=actor_action_head,
        hidden_state_dim=config.network.hidden_state_dim,
    )
    critic_network = Critic(
        pre_torso=critic_pre_torso,
        post_torso=critic_post_torso,
        hidden_state_dim=config.network.hidden_state_dim,
        centralised_critic=True,
    )

    # Initialize observation with obs of all agents.
    num_agents = env.num_agents
    init_obs = env.observation_spec.generate_value()
    init_obs = tree.map(
        lambda x: jnp.repeat(
            x[jnp.newaxis, ...], 1, axis=0
        ),  # Extra 1 is for batch dimension over # of envs
        init_obs,
    )
    init_obs = tree.map(lambda x: x[jnp.newaxis, ...], init_obs)
    init_done = jnp.zeros((1, 1, num_agents), dtype=bool)
    init_obs_done = (init_obs, init_done)

    # Initialize hidden state.
    init_policy_hstate = ScannedRNN.initialize_carry(
        (1, num_agents), config.network.hidden_state_dim
    )
    init_critic_hstate = ScannedRNN.initialize_carry(
        (1, num_agents), config.network.hidden_state_dim
    )
    key, actor_net_key, critic_net_key = jax.random.split(
        jax.random.PRNGKey(config.system.seed), num=3
    )
    actor_params = actor_network.init(actor_net_key, init_policy_hstate, init_obs_done)
    critic_params = critic_network.init(critic_net_key, init_critic_hstate, init_obs_done)
    params = Params(actor_params, critic_params)

    # Load pre-trained weights of actor.
    config.logger.system_name = "rec_mappo"
    # Provide the checkpoint UID to load.
    loaded_checkpoint = Checkpointer(
        model_name=config.logger.system_name,
        rel_dir="/is12/air/staff/cwa0423/phd/code/gigastep/gigastep_debug_checkpoints",
        checkpoint_uid="20260102000659",
    )
    # Restore the learner state from the checkpoint.
    restored_params, _ = loaded_checkpoint.restore_params(
        input_params=params, restore_hstates=False, THiddenState=HiddenStates
    )
    actor_params = restored_params.actor_params

    # Run an episode with loaded policy.
    key, env_key, learner_key = jax.random.split(key, 3)
    env_states, timesteps = jax.vmap(env.reset, in_axes=(0))(
        env_key[jnp.newaxis, :],
    )
    init_frame = jax.vmap(env.get_render_data, in_axes=(0))(env_states.state)
    init_done = jnp.zeros((1, num_agents), dtype=bool)
    learner_state = (
        actor_params,
        learner_key,
        env_states,
        timesteps,
        init_done,
        init_policy_hstate,
        init_frame,
    )

    def _env_step(learner_state, _):
        """Step the environment."""
        (actor_params, key, env_state, last_timestep, last_done, last_hstates, last_frame) = (
            learner_state
        )

        key, policy_key = jax.random.split(key)

        # Add a batch and time dimension to the observation.
        batched_observation = tree.map(lambda x: x[jnp.newaxis, :], last_timestep.observation)
        ac_in = (batched_observation, last_done[jnp.newaxis, :])

        # Run the network.
        policy_hidden_state, actor_policy = actor_network.apply(actor_params, last_hstates, ac_in)

        # Sample action from the policy and squeeze out the batch dimension.
        action = actor_policy.sample(seed=policy_key)

        action = action.squeeze(0)

        # Step the environment.
        env_state, timestep = jax.vmap(env.step, in_axes=(0, 0))(env_state, action)
        frame = jax.vmap(env.get_render_data, in_axes=(0))(env_state.state)

        done = timestep.last().repeat(env.num_agents).reshape(1, -1)
        hstates = policy_hidden_state
        learner_state = (actor_params, key, env_state, timestep, done, hstates, frame)
        metrics = (last_frame, last_done)
        return learner_state, metrics

    def _run_episode(learner_state):
        """Roll out one episode and collect render snapshots for visualization."""
        learner_state, metrics = jax.lax.scan(
            _env_step, learner_state, None, env.max_episode_length
        )
        return metrics

    run_episode_jit = jax.jit(_run_episode)
    frames, dones = run_episode_jit(learner_state)
    # Remove the fake batch dimension introduced for vmapped rollout collection.
    frames = jax.tree.map(lambda a: np.asarray(a).squeeze(1), frames)
    dones = np.asarray(dones.squeeze(1))[:, 0]

    # Find the first terminal step; if none exists, render the full rollout.
    done_idxs = np.flatnonzero(dones)
    ep_T = int(done_idxs[0]) if done_idxs.size > 0 else len(dones)

    # Slice every per-step array to the first episode only.
    frames = {k: v[:ep_T] for k, v in frames.items()}

    x_max, y_max = float(env.limits[0]), float(env.limits[1])
    _ = animate_topdown_and_altitude(
        frames, env_limits=(x_max, y_max, float(env.z_max)), fps=30, out_path="episode.gif"
    )


@hydra.main(
    config_path="/is12/air/staff/cwa0423/maniacs_home/mava/mava/configs/default",
    config_name="rec_mappo.yaml",
    version_base="1.2",
)
def hydra_entry_point(cfg: DictConfig) -> float:
    """Experiment entry point."""
    # Allow dynamic attributes.
    OmegaConf.set_struct(cfg, False)

    # Run renderer.
    render(cfg)


if __name__ == "__main__":
    hydra_entry_point()
