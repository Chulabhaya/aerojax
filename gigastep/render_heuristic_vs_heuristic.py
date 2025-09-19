import hydra
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from mava.wrappers import AgentIDWrapper, AutoResetWrapper, DebugHeuristicEnemyGigastepWrapper
from omegaconf import DictConfig, OmegaConf

from gigastep import ScenarioBuilder

# jax.config.update("jax_disable_jit", True)


def _to_uint8(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames)
    if frames.dtype == np.uint8:
        return frames
    if np.issubdtype(frames.dtype, np.floating):
        frames = np.clip(frames, 0.0, 1.0)
        return (frames * 255.0 + 0.5).astype(np.uint8)
    return np.clip(frames, 0, 255).astype(np.uint8)


def animate_topdown_and_altitude(render_seq, env_limits, fps=30, out_path="episode.mp4"):
    # --- Unpack time-varying arrays (T, N) ---
    x = np.asarray(render_seq["x"])  # (T, N)
    y = np.asarray(render_seq["y"])  # (T, N)
    z = np.asarray(render_seq["z"])  # (T, N)
    alive = np.asarray(render_seq["alive"]) > 0  # (T, N) bool

    # --- Collapse time for constant arrays ---
    team = np.asarray(render_seq["team"])  # (T, N) or (N,)
    agent_id = np.asarray(render_seq["agent_id"])  # (T, N) or (N,)

    if team.ndim > 1:
        team = team[0]  # -> (N,)
    if agent_id.ndim > 1:
        agent_id = agent_id[0]  # -> (N,)

    T, N = x.shape
    t_vals = np.arange(T)
    x_max, y_max = env_limits[0], env_limits[1]

    # Mask dead agents in altitude so lines break at death
    z_plot = z.astype(float).copy()
    z_plot[~alive] = np.nan

    # Team masks (constant across time)
    blue_mask = team == 0
    red_mask = team == 1

    # Figure & axes
    fig = plt.figure(figsize=(10, 5), dpi=140)
    ax_top = fig.add_subplot(1, 2, 1)
    ax_alt = fig.add_subplot(1, 2, 2)

    # --- Top-down setup ---
    ax_top.set_title("Top-down (X–Y)")
    ax_top.set_xlim(0, x_max)
    ax_top.set_ylim(0, y_max)
    ax_top.set_aspect("equal", adjustable="box")
    ax_top.set_xlabel("X")
    ax_top.set_ylabel("Y")

    scat_blue = ax_top.scatter([], [], s=20, label="Blue", alpha=0.9)
    scat_red = ax_top.scatter([], [], s=20, label="Red", alpha=0.9, marker="s")
    ax_top.legend(loc="upper right", fontsize=8)

    # --- Altitude setup ---
    ax_alt.set_title("Altitudes")
    ax_alt.set_xlim(0, T - 1)
    z_min = np.nanmin(z_plot) if np.isfinite(z_plot).any() else 0.0
    z_max = np.nanmax(z_plot) if np.isfinite(z_plot).any() else 1.0
    pad = 0.05 * (z_max - z_min if z_max > z_min else 1.0)
    ax_alt.set_ylim(z_min - pad, z_max + pad)
    ax_alt.set_xlabel("timestep")
    ax_alt.set_ylabel("altitude")

    # Labels need scalars — now safe after collapsing
    labels = [f"{'B' if int(team[j]) == 0 else 'R'}{int(agent_id[j])}" for j in range(N)]

    lines = []
    for j in range(N):
        (ln,) = ax_alt.plot(t_vals, z_plot[:, j], linewidth=1.2, label=labels[j])
        lines.append(ln)

    (cursor,) = ax_alt.plot([0, 0], [ax_alt.get_ylim()[0], ax_alt.get_ylim()[1]], linestyle="--")
    ax_alt.legend(ncol=2, fontsize=7, frameon=True)

    # --- Animation funcs ---
    def init():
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
        yl = ax_alt.get_ylim()
        cursor.set_data([0, 0], yl)
        return scat_blue, scat_red, cursor

    def update(i):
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
        yl = ax_alt.get_ylim()
        cursor.set_data([i, i], yl)
        return scat_blue, scat_red, cursor

    ani = FuncAnimation(fig, update, frames=T, init_func=init, interval=1000 / fps, blit=False)
    if out_path.lower().endswith(".gif"):
        ani.save(out_path, writer=PillowWriter(fps=fps))
    else:
        ani.save(out_path, writer=FFMpegWriter(fps=fps))
    plt.close(fig)
    return out_path


def render(config: DictConfig):
    # --- Initialize environment --- #
    scenario = ScenarioBuilder.from_config(config.env.scenario.task_config)
    env = AutoResetWrapper(
        AgentIDWrapper(
            DebugHeuristicEnemyGigastepWrapper(
                scenario.make(**config.env.kwargs), has_global_state=True
            )
        )
    )

    num_agents = env.num_agents

    # --- Run an episode with loaded policy --- #
    key, env_key, learner_key = jax.random.split(jax.random.PRNGKey(config.system.seed), num=3)
    env_states, timesteps = jax.vmap(env.reset, in_axes=(0))(
        env_key[jnp.newaxis, :],
    )
    init_frame = jax.vmap(env.get_render_data, in_axes=(0))(env_states.state)
    init_done = jnp.zeros((1, num_agents), dtype=bool)
    learner_state = (
        learner_key,
        env_states,
        timesteps,
        init_done,
        init_frame,
    )

    def _env_step(learner_state, _):
        """Step the environment."""
        (key, env_state, last_timestep, last_done, last_frame) = learner_state

        # Step the environment.
        env_state, timestep = jax.vmap(env.step, in_axes=(0, None))(env_state, jnp.array([0]))
        frame = jax.vmap(env.get_render_data, in_axes=(0))(env_state.state)

        done = timestep.last().repeat(env.num_agents).reshape(1, -1)
        learner_state = (key, env_state, timestep, done, frame)
        metrics = (last_frame, last_done)
        return learner_state, metrics

    def _run_episode(learner_state):
        learner_state, metrics = jax.lax.scan(_env_step, learner_state, None, 500)
        return metrics

    run_episode_jit = jax.jit(_run_episode)
    frames, dones = run_episode_jit(learner_state)
    frames = jax.tree.map(
        lambda a: np.asarray(a).squeeze(1), frames
    )  # Get rid of fake batch dimension
    dones = np.asarray(dones.squeeze(1))[
        :, 0
    ]  # Get done of just single agent since there's a shared environment done
    x_max, y_max = float(env.limits[0]), float(env.limits[1])
    _ = animate_topdown_and_altitude(
        frames, env_limits=(x_max, y_max, float(env.z_max)), fps=30, out_path="episode.gif"
    )


@hydra.main(
    config_path="/Mava/mava/configs/default",
    config_name="rec_mappo.yaml",
    version_base="1.2",
)
def hydra_entry_point(cfg: DictConfig) -> float:
    """Experiment entry point."""
    # Allow dynamic attributes.
    OmegaConf.set_struct(cfg, False)

    # Run renderer
    render(cfg)


if __name__ == "__main__":
    hydra_entry_point()
