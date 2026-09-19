"""Regenerate README GIFs from AeroJAX's canonical reference policies.

Combat demos intentionally use the same observation-limited policies exposed by the
public AeroJAX API. Waypoint has no adversarial reference policy, so its visualization
uses a small objective-following controller only for documentation.
"""

from __future__ import annotations

import io
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from aerojax import make_heuristic_match, make_scenario

OUT_DIR = Path(__file__).resolve().parent / "docs" / "gifs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCENARIO_CONFIG = {
    "wvr": {
        "scenario_name": "wvr_8_vs_8",
        "steps": 140,
        "filename": "wvr_demo.gif",
        "title": "WVR: AeroJAX reference heuristics",
        "sample_every": 4,
    },
    "bvr": {
        "scenario_name": "bvr_8_vs_8",
        "steps": 180,
        "filename": "bvr_demo.gif",
        "title": "BVR: AeroJAX reference heuristics",
        "sample_every": 4,
    },
    "ctf": {
        "scenario_name": "bvr_ctf_8_vs_8",
        "steps": 180,
        "filename": "bvr_ctf_demo.gif",
        "title": "BVR CTF: objective attacker vs defensive screen",
        "sample_every": 4,
    },
    "waypoint": {
        "scenario_name": "waypoint_8_agent",
        "steps": 120,
        "filename": "waypoint_demo.gif",
        "title": "Waypoint navigation: cooperative flight team",
        "sample_every": 4,
    },
}


def _waypoint_action(env, state: tuple[dict, ...]) -> jax.Array:
    """Return a compact visualization-only waypoint-following setpoint action."""
    aircraft, _, waypoint = state
    target = waypoint["location"]
    target_x = 0.5 * (target[0] + target[2])
    target_y = 0.5 * (target[1] + target[3])
    heading = jnp.arctan2(target_y - aircraft["y"], target_x - aircraft["x"])
    speed = jnp.full_like(heading, 205.0)
    altitude = jnp.full_like(heading, 0.5 * env.limits[2])

    heading_norm = heading / jnp.pi
    speed_norm = (
        2.0 * (speed - env.v_min) / jnp.maximum(env.v_max - env.v_min, 1e-6) - 1.0
    )
    altitude_norm = 2.0 * altitude / jnp.maximum(env.limits[2], 1e-6) - 1.0
    action = jnp.stack([heading_norm, speed_norm, altitude_norm], axis=1).astype(jnp.float32)
    return jnp.where(aircraft["alive"][:, None] > 0, action, 0.0)


def _combat_frames(env, steps: int, key: jax.Array) -> dict[str, jax.Array]:
    """Roll out the canonical heuristic-vs-heuristic composition and retain render data."""
    match = make_heuristic_match(env)
    reset_key, scan_key = jax.random.split(key)
    initial = match.reset(reset_key)

    def body(carry, step_index):
        state, finished = carry
        frame = env.get_render_data(state.env_state)
        step_key = jax.random.fold_in(scan_key, step_index)

        def active(_: None):
            next_state, transition = match.step(state, step_key)
            return next_state, transition.episode_done

        next_carry = jax.lax.cond(finished, lambda _: carry, active, operand=None)
        return next_carry, frame

    (_, _), frames = jax.lax.scan(
        body,
        (initial, jnp.asarray(False)),
        jnp.arange(steps, dtype=jnp.uint32),
    )
    return frames


def _waypoint_frames(env, steps: int, key: jax.Array) -> dict[str, jax.Array]:
    """Roll out the lightweight waypoint visualization controller."""
    env.set_heuristic_model_team0(True)
    reset_key, scan_key = jax.random.split(key)
    _, initial_state = env.reset(reset_key)

    def body(carry, step_index):
        state, finished = carry
        frame = env.get_render_data(state)
        step_key = jax.random.fold_in(scan_key, step_index)

        def active(_: None):
            action = _waypoint_action(env, state)
            _, next_state, _, _, episode_done = env.step(state, action, step_key)
            return next_state, episode_done

        next_carry = jax.lax.cond(finished, lambda _: carry, active, operand=None)
        return next_carry, frame

    (_, _), frames = jax.lax.scan(
        body,
        (initial_state, jnp.asarray(False)),
        jnp.arange(steps, dtype=jnp.uint32),
    )
    return frames


def make_rollout(kind: str, seed: int = 0):
    config = SCENARIO_CONFIG[kind]
    env = make_scenario(config["scenario_name"])
    key = jax.random.PRNGKey(seed)
    if kind == "waypoint":
        frames = jax.jit(lambda rng: _waypoint_frames(env, config["steps"], rng))(key)
    else:
        frames = jax.jit(lambda rng: _combat_frames(env, config["steps"], rng))(key)
    return env, jax.tree.map(np.asarray, frames)


def fig_to_image(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=105)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P")


def draw_agent_marker(ax, x, y, heading_rad, color, alive, agent_id, arrow_length, label=None):
    if alive:
        heading_x = np.cos(heading_rad)
        heading_y = np.sin(heading_rad)
        tail_scale = 0.37 * arrow_length
        nose_scale = 0.63 * arrow_length
        ax.annotate(
            "",
            xy=(x + nose_scale * heading_x, y + nose_scale * heading_y),
            xytext=(x - tail_scale * heading_x, y - tail_scale * heading_y),
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                lw=1.6,
                shrinkA=0.0,
                shrinkB=0.0,
                mutation_scale=16,
            ),
            annotation_clip=False,
        )
        ax.plot(
            [x - tail_scale * heading_x],
            [y - tail_scale * heading_y],
            linestyle="None",
            marker="o",
            markersize=2.8,
            color=color,
            label=label,
        )
        ax.text(x + 0.18, y + 0.18, str(int(agent_id)), color=color, fontsize=7)
    else:
        ax.plot(
            [x],
            [y],
            linestyle="None",
            marker="x",
            markersize=6,
            color=color,
            alpha=0.65,
            label=label,
        )


def render_gif(frames, env, path, title, sample_every=4, tail=6, duration=100):
    images = []
    total_steps = frames["x"].shape[0]
    indices = list(range(0, total_steps, sample_every))
    if indices[-1] != total_steps - 1:
        indices.append(total_steps - 1)
    lim_x, lim_y, _ = [float(v) for v in np.asarray(env.limits)]
    team_all = np.asarray(frames["team"])
    agent_id_all = np.asarray(frames["agent_id"])
    x_all = np.asarray(frames["x"])
    y_all = np.asarray(frames["y"])
    heading_all = np.asarray(frames["heading"])
    alive_all = np.asarray(frames["alive"]).astype(bool)

    for i in indices:
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        ax.set_xlim(0, lim_x)
        ax.set_ylim(0, lim_y)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (km)")
        ax.set_ylabel("Y (km)")
        ax.set_title(title)
        ax.grid(alpha=0.2)

        start = max(0, i - tail)
        for agent_idx in range(x_all.shape[1]):
            color = "tab:blue" if int(team_all[i, agent_idx]) == 0 else "tab:red"
            linestyle = "-" if int(team_all[i, agent_idx]) == 0 else "--"
            ax.plot(
                x_all[start : i + 1, agent_idx],
                y_all[start : i + 1, agent_idx],
                color=color,
                linestyle=linestyle,
                linewidth=1.0,
                alpha=0.45,
            )

        used_labels = set()
        for agent_idx in range(x_all.shape[1]):
            team_id = int(team_all[i, agent_idx])
            color = "tab:blue" if team_id == 0 else "tab:red"
            base_label = f"Team {team_id}"
            label = None if base_label in used_labels else base_label
            used_labels.add(base_label)
            draw_agent_marker(
                ax,
                x_all[i, agent_idx],
                y_all[i, agent_idx],
                heading_all[i, agent_idx],
                color,
                bool(alive_all[i, agent_idx]),
                agent_id_all[i, agent_idx],
                arrow_length=0.04 * min(lim_x, lim_y),
                label=label,
            )

        if "missile_x" in frames:
            mx = np.asarray(frames["missile_x"])[i]
            my = np.asarray(frames["missile_y"])[i]
            malive = np.asarray(frames["missile_alive"])[i].astype(bool)
            mteam = np.asarray(frames["missile_team"])[i]
            for team_id, color in [(0, "tab:blue"), (1, "tab:red")]:
                mask = malive & (mteam == team_id)
                if np.any(mask):
                    ax.scatter(mx[mask], my[mask], c=color, s=10, marker=".", alpha=0.75)

        if "flag_zone" in frames:
            flag = np.asarray(frames["flag_zone"])[i]
            ax.add_patch(
                Rectangle(
                    (flag[0], flag[1]),
                    flag[2] - flag[0],
                    flag[3] - flag[1],
                    fill=False,
                    linestyle=":",
                    linewidth=2,
                    edgecolor="tab:green",
                )
            )
        if "waypoint_location" in frames:
            waypoint = np.asarray(frames["waypoint_location"])[i]
            ax.add_patch(
                Rectangle(
                    (waypoint[0], waypoint[1]),
                    waypoint[2] - waypoint[0],
                    waypoint[3] - waypoint[1],
                    fill=False,
                    linestyle="-.",
                    linewidth=2,
                    edgecolor="tab:purple",
                )
            )

        alive0 = int(np.sum((team_all[i] == 0) & alive_all[i]))
        info = [f"step {i}", f"team 0 alive: {alive0}"]
        if np.any(team_all[i] == 1):
            info.append(f"team 1 alive: {int(np.sum((team_all[i] == 1) & alive_all[i]))}")
        if "missile_alive" in frames:
            info.append(f"live missiles: {int(np.sum(np.asarray(frames['missile_alive'])[i]))}")
        ax.text(
            0.99,
            0.01,
            "\n".join(info),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="0.8"),
        )

        handles = [
            Line2D([0, 1], [0, 0], color="tab:blue", linewidth=1.6, label="Team 0"),
        ]
        if np.any(team_all[i] == 1):
            handles.append(
                Line2D([0, 1], [0, 0], color="tab:red", linewidth=1.6, label="Team 1")
            )
        if "flag_zone" in frames:
            handles.append(
                Line2D([0], [0], color="tab:green", linestyle=":", linewidth=2, label="Flag zone")
            )
        if "waypoint_location" in frames:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color="tab:purple",
                    linestyle="-.",
                    linewidth=2,
                    label="Waypoint",
                )
            )
        ax.legend(handles=handles, loc="upper right", fontsize=8)
        images.append(fig_to_image(fig))

    images[0].save(
        path, save_all=True, append_images=images[1:], duration=duration, loop=0, optimize=True
    )
    print("wrote", path)


def main():
    for kind, config in SCENARIO_CONFIG.items():
        env, frames = make_rollout(kind)
        render_gif(
            frames,
            env,
            OUT_DIR / config["filename"],
            config["title"],
            sample_every=config["sample_every"],
        )


if __name__ == "__main__":
    main()
