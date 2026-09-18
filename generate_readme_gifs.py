"""Regenerate README demo GIFs with lightweight illustrative scripted controllers.

These visualization-only controllers are intentionally separate from the canonical
observation-limited reference policies shipped in :mod:`aerojax.policies`.
"""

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

from aerojax import make_scenario

OUT_DIR = Path(__file__).resolve().parent / "docs" / "gifs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FIRE_INTERVAL = 40
FIRE_RANGE_FRAC = 0.85
FIRE_NO_ESCAPE_FRAC = 0.5
FIRE_CONE_COS = 0.5
FIRE_STAGGER = 7
DECONFLICT_RADIUS_KM = 1.0
DECONFLICT_PUSH_KM = 0.6


SCENARIO_CONFIG = {
    "wvr": {
        "scenario_name": "wvr_8_vs_8",
        "steps": 140,
        "filename": "wvr_demo.gif",
        "title": "WVR dogfight: pursuit + flanking heuristic",
        "sample_every": 4,
    },
    "bvr": {
        "scenario_name": "bvr_8_vs_8",
        "steps": 180,
        "filename": "bvr_demo.gif",
        "title": "BVR missile combat: pursuit + flanking heuristic",
        "sample_every": 4,
    },
    "ctf": {
        "scenario_name": "bvr_ctf_8_vs_8",
        "steps": 180,
        "filename": "bvr_ctf_demo.gif",
        "title": "BVR CTF: attacking team vs defending heuristic",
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


def wrap_to_pi(angle):
    return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


def split_state(state, n0):
    agent_state, *shared = state
    team0_agent = {k: v[:n0] for k, v in agent_state.items()}
    team1_agent = {k: v[n0:] for k, v in agent_state.items()}
    return (team0_agent, *shared), (team1_agent, *shared)


def validate_team_layout(env):
    team_order = np.asarray(env._per_agent_team)
    if env.n_agents_team1 == 0:
        expected = np.zeros(env.n_agents, dtype=team_order.dtype)
    else:
        expected = np.concatenate(
            [
                np.zeros(env.n_agents_team0, dtype=team_order.dtype),
                np.ones(env.n_agents_team1, dtype=team_order.dtype),
            ]
        )
    if not np.array_equal(team_order, expected):
        raise ValueError(
            "GIF generator expects contiguous per-team agent ordering "
            f"(team0 first, then team1). Found order {team_order.tolist()}."
        )


def enemies_from_state(state_own_team, state_enemy_team):
    own = state_own_team[0]
    enemy = state_enemy_team[0]
    ego_x, ego_y, ego_z = own["x"], own["y"], own["z"]
    num_own = ego_x.shape[0]
    enemy_x = jnp.broadcast_to(enemy["x"][None, :], (num_own, enemy["x"].shape[0]))
    enemy_y = jnp.broadcast_to(enemy["y"][None, :], (num_own, enemy["y"].shape[0]))
    enemy_z = jnp.broadcast_to(enemy["z"][None, :], (num_own, enemy["z"].shape[0]))
    enemy_mask = jnp.broadcast_to(
        (enemy["alive"] > 0)[None, :], (num_own, enemy["alive"].shape[0])
    ).astype(jnp.float32)
    return ego_x, ego_y, ego_z, enemy_x, enemy_y, enemy_z, enemy_mask


def nearest_and_centroid(ego_x, ego_y, ego_z, enemy_x, enemy_y, enemy_z, enemy_mask):
    num_own = ego_x.shape[0]
    dx = enemy_x - ego_x[:, None]
    dy = enemy_y - ego_y[:, None]
    dz = enemy_z - ego_z[:, None]
    distances = jnp.sqrt(dx**2 + dy**2 + dz**2)
    distances = jnp.where(enemy_mask > 0.5, distances, 1e6)
    nearest_idx = jnp.argmin(distances, axis=1)
    rows = jnp.arange(num_own)
    near_x = enemy_x[rows, nearest_idx]
    near_y = enemy_y[rows, nearest_idx]
    near_z = enemy_z[rows, nearest_idx]
    has_enemy = jnp.min(distances, axis=1) < 1e5
    count = jnp.maximum(jnp.sum(enemy_mask, axis=1), 1.0)
    cen_x = jnp.sum(enemy_x * enemy_mask, axis=1) / count
    cen_y = jnp.sum(enemy_y * enemy_mask, axis=1) / count
    cen_z = jnp.sum(enemy_z * enemy_mask, axis=1) / count
    return near_x, near_y, near_z, cen_x, cen_y, cen_z, has_enemy


def finalize_flight(
    env, heading_rad, speed_values, altitude_values, agent_x, agent_y, agent_z, own_alive
):
    dtype = jnp.float32
    lim_x, lim_y, z_max = env.limits
    v_min, v_max = env.v_min, env.v_max

    radius = DECONFLICT_RADIUS_KM
    push = DECONFLICT_PUSH_KM
    d_xy = jnp.sqrt(
        (agent_x[:, None] - agent_x[None, :]) ** 2 + (agent_y[:, None] - agent_y[None, :]) ** 2
    )
    both_alive = (own_alive[:, None] > 0) & (own_alive[None, :] > 0)
    proximity = jnp.clip(1.0 - d_xy / jnp.maximum(radius, 1e-6), 0.0, 1.0)
    idx = jnp.arange(agent_z.shape[0])
    index_tiebreak = jnp.where(idx[:, None] < idx[None, :], 1.0, -1.0)
    higher = jnp.where(
        agent_z[:, None] > agent_z[None, :],
        1.0,
        jnp.where(agent_z[:, None] < agent_z[None, :], -1.0, index_tiebreak),
    )
    pair_mask = both_alive & ~jnp.eye(agent_z.shape[0], dtype=bool)
    vertical_bias = jnp.sum(jnp.where(pair_mask, higher * proximity, 0.0), axis=1)
    altitude_values = altitude_values + push * jnp.clip(vertical_bias, -1.5, 1.5)

    boundary_threshold = 0.15

    def calc_repulsion(dist_to_boundary):
        normalized = (boundary_threshold - dist_to_boundary) / boundary_threshold
        return jnp.maximum(0.0, normalized) ** 3

    rep_x = jnp.maximum(calc_repulsion(agent_x / lim_x), calc_repulsion((lim_x - agent_x) / lim_x))
    rep_y = jnp.maximum(calc_repulsion(agent_y / lim_y), calc_repulsion((lim_y - agent_y) / lim_y))
    rep_z = jnp.maximum(calc_repulsion(agent_z / z_max), calc_repulsion((z_max - agent_z) / z_max))
    max_horizontal_repulsion = jnp.maximum(rep_x, rep_y)
    center_x, center_y = lim_x * 0.5, lim_y * 0.5
    to_center_heading = wrap_to_pi(jnp.arctan2(center_y - agent_y, center_x - agent_x))
    blend_weight = 1.0 - jnp.exp(-6.0 * max_horizontal_repulsion)
    heading_rad = wrap_to_pi(
        heading_rad + blend_weight * wrap_to_pi(to_center_heading - heading_rad)
    )
    speed_values = speed_values * (1.0 - 0.7 * max_horizontal_repulsion)
    safe_altitude = z_max * 0.5
    altitude_blend = 1.0 - jnp.exp(-6.0 * rep_z)
    altitude_values = (1.0 - altitude_blend) * altitude_values + altitude_blend * safe_altitude

    heading_norm = (heading_rad / jnp.pi).astype(dtype)
    speed_norm = (
        2.0 * jnp.clip((speed_values - v_min) / jnp.maximum(v_max - v_min, 1e-6), 0.0, 1.0) - 1.0
    )
    altitude_values = jnp.clip(altitude_values, 0.0, z_max)
    altitude_norm = 2.0 * jnp.clip(altitude_values / jnp.maximum(z_max, 1e-6), 0.0, 1.0) - 1.0
    actions = jnp.stack([heading_norm, speed_norm, altitude_norm], axis=1).astype(dtype)
    return jnp.where(own_alive[:, None] > 0, actions, 0.0)


def augment_actions_with_fire(env, flight_actions, t_step, state_own_team, state_enemy_team):
    if env.action_dim < 4:
        return flight_actions
    dtype = jnp.float32
    own = state_own_team[0]
    own_alive = own["alive"]
    num_own = own_alive.shape[0]
    ego_x, ego_y, ego_z, enemy_x, enemy_y, enemy_z, enemy_mask = enemies_from_state(
        state_own_team, state_enemy_team
    )
    dx = enemy_x - ego_x[:, None]
    dy = enemy_y - ego_y[:, None]
    dz = enemy_z - ego_z[:, None]
    distances = jnp.sqrt(dx**2 + dy**2 + dz**2)
    distances = jnp.where(enemy_mask > 0.5, distances, jnp.inf)
    target = jnp.argmin(distances, axis=1)
    rows = jnp.arange(num_own)
    nearest_distance = distances[rows, target]
    has_target = jnp.isfinite(nearest_distance)
    tx = dx[rows, target]
    ty = dy[rows, target]
    tz = dz[rows, target]
    vx, vy, vz = own["vx"], own["vy"], own["vz"]
    speed = jnp.sqrt(vx**2 + vy**2 + vz**2)
    heading_x, heading_y = jnp.cos(own["heading"]), jnp.sin(own["heading"])
    fwd_x = jnp.where(speed > 1e-3, vx / jnp.maximum(speed, 1e-6), heading_x)
    fwd_y = jnp.where(speed > 1e-3, vy / jnp.maximum(speed, 1e-6), heading_y)
    fwd_z = jnp.where(speed > 1e-3, vz / jnp.maximum(speed, 1e-6), 0.0)
    los_norm = jnp.maximum(nearest_distance, 1e-6)
    cos_aspect = (tx * fwd_x + ty * fwd_y + tz * fwd_z) / los_norm
    launch_range = jnp.sqrt(env.missile_launch_max_range_sq)
    outer_range = FIRE_RANGE_FRAC * launch_range
    no_escape_range = FIRE_NO_ESCAPE_FRAC * launch_range
    in_cone = cos_aspect >= FIRE_CONE_COS
    in_no_escape = nearest_distance < no_escape_range
    in_envelope = (nearest_distance < outer_range) & (in_cone | in_no_escape)
    phase = (rows * FIRE_STAGGER) % FIRE_INTERVAL
    cadence_open = ((t_step - phase) % FIRE_INTERVAL) == 0
    want_fire = (own_alive > 0) & has_target & in_envelope & cadence_open
    fire_channel = jnp.where(want_fire, 1.0, -1.0).astype(dtype)
    return jnp.concatenate([flight_actions, fire_channel[:, None]], axis=1)


def pursuit_flank_actions(env, t_step, state_own_team, state_enemy_team):
    dtype = jnp.float32
    num_agents = state_own_team[0]["x"].shape[0]
    ego_x, ego_y, ego_z, ex, ey, ez, mask = enemies_from_state(state_own_team, state_enemy_team)
    near_x, near_y, near_z, cen_x, cen_y, cen_z, has_enemy = nearest_and_centroid(
        ego_x, ego_y, ego_z, ex, ey, ez, mask
    )
    lim_x, lim_y, z_max = env.limits
    near_x = jnp.where(has_enemy, near_x, lim_x * 0.5)
    near_y = jnp.where(has_enemy, near_y, lim_y * 0.5)
    near_z = jnp.where(has_enemy, near_z, z_max * 0.5)
    cen_x = jnp.where(has_enemy, cen_x, lim_x * 0.5)
    cen_y = jnp.where(has_enemy, cen_y, lim_y * 0.5)
    cen_z = jnp.where(has_enemy, cen_z, z_max * 0.5)
    is_pursuer = (jnp.arange(num_agents) % 2) == 0
    pursuit_heading = wrap_to_pi(jnp.arctan2(near_y - ego_y, near_x - ego_x))
    pursuit_altitude = near_z + 0.5
    to_centroid = jnp.arctan2(cen_y - ego_y, cen_x - ego_x)
    flank_offset = jnp.pi / 2.0 + jnp.pi / 4.0 * jnp.sin(t_step * 0.03)
    flank_heading = wrap_to_pi(to_centroid + flank_offset)
    flank_altitude = cen_z + 1.5 * jnp.cos(t_step * 0.03)
    heading = jnp.where(is_pursuer, pursuit_heading, flank_heading)
    speed = jnp.where(is_pursuer, jnp.asarray(220.0, dtype), jnp.asarray(190.0, dtype))
    altitude = jnp.where(is_pursuer, pursuit_altitude, flank_altitude)
    flight = finalize_flight(
        env, heading, speed, altitude, ego_x, ego_y, ego_z, state_own_team[0]["alive"]
    )
    return augment_actions_with_fire(env, flight, t_step, state_own_team, state_enemy_team)


def ctf_defender_actions(env, t_step, state_own_team, state_enemy_team, full_state):
    dtype = jnp.float32
    lim_x = env.limits[0]
    ego_x, ego_y, ego_z, ex, ey, ez, mask = enemies_from_state(state_own_team, state_enemy_team)
    ctf_state = full_state[-1]
    flag = ctf_state["flag_zone"]
    flag_cx = 0.5 * (flag[0] + flag[2])
    flag_cy = 0.5 * (flag[1] + flag[3])
    flag_cz = 0.5 * env.limits[2]
    dist_to_flag_by_enemy = jnp.sqrt((ex - flag_cx) ** 2 + (ey - flag_cy) ** 2)
    dist_to_flag_by_enemy = jnp.where(mask > 0.5, dist_to_flag_by_enemy, jnp.inf)
    priority_enemy = jnp.argmin(dist_to_flag_by_enemy, axis=1)
    rows = jnp.arange(ego_x.shape[0])
    near_x = ex[rows, priority_enemy]
    near_y = ey[rows, priority_enemy]
    near_z = ez[rows, priority_enemy]
    has_enemy = jnp.isfinite(jnp.min(dist_to_flag_by_enemy, axis=1))
    dist_to_flag = jnp.sqrt((ego_x - flag_cx) ** 2 + (ego_y - flag_cy) ** 2)
    leash_radius = 0.35 * lim_x
    too_far = dist_to_flag > leash_radius
    target_x, target_y, target_z = near_x, near_y, near_z + 0.5
    heading_to_flag = jnp.arctan2(flag_cy - ego_y, flag_cx - ego_x)
    orbit_heading = wrap_to_pi(heading_to_flag + jnp.pi / 2.0)
    intercept_heading = wrap_to_pi(jnp.arctan2(target_y - ego_y, target_x - ego_x))
    return_heading = wrap_to_pi(heading_to_flag)
    engage = has_enemy & (~too_far)
    heading = jnp.where(
        too_far, return_heading, jnp.where(engage, intercept_heading, orbit_heading)
    )
    speed = jnp.where(engage, jnp.asarray(220.0, dtype), jnp.asarray(180.0, dtype))
    altitude = jnp.where(engage, target_z, flag_cz)
    flight = finalize_flight(
        env, heading, speed, altitude, ego_x, ego_y, ego_z, state_own_team[0]["alive"]
    )
    return augment_actions_with_fire(env, flight, t_step, state_own_team, state_enemy_team)


def waypoint_actions(env, t_step, state):
    agent_state, _, waypoint_state = state
    ego_x, ego_y, ego_z = agent_state["x"], agent_state["y"], agent_state["z"]
    alive = agent_state["alive"]
    wp = waypoint_state["location"]
    target_x = 0.5 * (wp[0] + wp[2])
    target_y = 0.5 * (wp[1] + wp[3])
    heading = wrap_to_pi(jnp.arctan2(target_y - ego_y, target_x - ego_x))
    altitude = 0.5 * env.limits[2] + 0.4 * jnp.sin(0.12 * t_step + jnp.arange(ego_x.shape[0]))
    speed = jnp.full_like(ego_x, 205.0)
    return finalize_flight(env, heading, speed, altitude, ego_x, ego_y, ego_z, alive)


def build_env(kind):
    config = SCENARIO_CONFIG[kind]
    env = make_scenario(config["scenario_name"])
    if kind in {"wvr", "bvr", "ctf"}:
        validate_team_layout(env)
        env.set_heuristic_model_team0(True)
        env.set_heuristic_model_team1(True)
    elif kind == "waypoint":
        env.set_heuristic_model_team0(True)
    else:
        raise ValueError(kind)
    return env, config["steps"]


def make_rollout(kind, seed=0):
    env, steps = build_env(kind)

    def step_fn(carry, t):
        state, key, done = carry
        frame = env.get_render_data(state)

        def do_step(args):
            state, key, t = args
            if kind == "waypoint":
                actions = waypoint_actions(env, t, state)
            else:
                team0, team1 = split_state(state, env.n_agents_team0)
                if kind == "ctf":
                    actions = jnp.concatenate(
                        [
                            pursuit_flank_actions(env, t, team0, team1),
                            ctf_defender_actions(env, t, team1, team0, state),
                        ],
                        axis=0,
                    )
                else:
                    actions = jnp.concatenate(
                        [
                            pursuit_flank_actions(env, t, team0, team1),
                            pursuit_flank_actions(env, t, team1, team0),
                        ],
                        axis=0,
                    )
            key, step_key = jax.random.split(key)
            _obs, state_next, _reward, _dones, ep_done = env.step(state, actions, step_key)
            return state_next, key, ep_done

        def no_step(args):
            state, key, _t = args
            return state, key, done

        state_next, key_next, done_next = jax.lax.cond(
            done, no_step, do_step, operand=(state, key, t)
        )
        return (state_next, key_next, done_next), frame

    def rollout(key):
        key, reset_key = jax.random.split(key)
        _obs, state = env.reset(reset_key)
        init = (state, key, jnp.asarray(False))
        (_state, _key, _done), frames = jax.lax.scan(step_fn, init, jnp.arange(steps))
        return frames

    frames = jax.jit(rollout)(jax.random.PRNGKey(seed))
    frames = jax.tree.map(np.asarray, frames)
    return env, frames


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
        # Scale the arrow in world coordinates with the plot span. A fixed-km
        # arrow looks fine on 20 km WVR maps but collapses into its arrowhead on
        # 100 km BVR maps. The 37/63 split keeps the aircraft position near the
        # middle while preserving a clearly visible shaft and nose direction.
        tail_scale = 0.37 * arrow_length
        nose_scale = 0.63 * arrow_length
        tail_x = x - tail_scale * heading_x
        tail_y = y - tail_scale * heading_y
        nose_x = x + nose_scale * heading_x
        nose_y = y + nose_scale * heading_y
        ax.annotate(
            "",
            xy=(nose_x, nose_y),
            xytext=(tail_x, tail_y),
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
            [tail_x],
            [tail_y],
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
            ls = "-" if int(team_all[i, agent_idx]) == 0 else "--"
            ax.plot(
                x_all[start : i + 1, agent_idx],
                y_all[start : i + 1, agent_idx],
                color=color,
                linestyle=ls,
                linewidth=1.0,
                alpha=0.45,
            )

        used_labels = set()
        for agent_idx in range(x_all.shape[1]):
            team_id = int(team_all[i, agent_idx])
            color = "tab:blue" if team_id == 0 else "tab:red"
            label = None
            base_label = f"Team {team_id}"
            if base_label not in used_labels:
                label = base_label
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
                mm = malive & (mteam == team_id)
                if np.any(mm):
                    label = None
                    missile_label = f"Team {team_id} missiles"
                    if missile_label not in used_labels:
                        label = missile_label
                        used_labels.add(missile_label)
                    ax.scatter(mx[mm], my[mm], c=color, s=10, marker=".", alpha=0.75, label=label)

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
                    label="Flag zone",
                )
            )
        if "waypoint_location" in frames:
            wp = np.asarray(frames["waypoint_location"])[i]
            ax.add_patch(
                Rectangle(
                    (wp[0], wp[1]),
                    wp[2] - wp[0],
                    wp[3] - wp[1],
                    fill=False,
                    linestyle="-.",
                    linewidth=2,
                    edgecolor="tab:purple",
                    label="Waypoint",
                )
            )

        alive0 = int(np.sum((team_all[i] == 0) & alive_all[i]))
        info = [f"step {i}", f"team 0 alive: {alive0}"]
        if np.any(team_all[i] == 1):
            alive1 = int(np.sum((team_all[i] == 1) & alive_all[i]))
            info.append(f"team 1 alive: {alive1}")
        if "missile_alive" in frames:
            info.append(f"live missiles: {int(np.sum(np.asarray(frames['missile_alive'])[i]))}")
        info.append("arrows point along heading")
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
            Line2D(
                [0, 1],
                [0, 0],
                color="tab:blue",
                linewidth=1.6,
                marker=">",
                markevery=[1],
                markersize=7,
                label="Team 0",
            ),
        ]
        if np.any(team_all[i] == 1):
            handles.append(
                Line2D(
                    [0, 1],
                    [0, 0],
                    color="tab:red",
                    linewidth=1.6,
                    marker=">",
                    markevery=[1],
                    markersize=7,
                    label="Team 1",
                )
            )
        if "missile_x" in frames:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=".",
                    color="0.2",
                    linestyle="None",
                    markersize=6,
                    label="Missiles",
                )
            )
        if "flag_zone" in frames:
            handles.append(
                Line2D([0], [0], color="tab:green", linestyle=":", linewidth=2, label="Flag zone")
            )
        if "waypoint_location" in frames:
            handles.append(
                Line2D([0], [0], color="tab:purple", linestyle="-.", linewidth=2, label="Waypoint")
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
