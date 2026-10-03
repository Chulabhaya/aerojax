"""Fixed-capacity locality primitives for large-scale AeroJAX tasks.

The helpers in this module deliberately separate *information capacity* from world
simulation.  Aircraft may observe or remember only a bounded number of contacts, but
collision/sensor discovery still scans every physical aircraft.  Target scans are
performed in fixed-width blocks so temporary memory grows as O(N * block_size) rather
than O(N**2).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def stable_smallest_k_indices(values: jax.Array, k: int) -> jax.Array:
    """Return stable indices for the smallest ``k`` values on the last axis.

    AeroJAX targets JAX 0.11.1+, where ``lax.top_k(..., is_stable=True)`` avoids
    sorting every candidate while preserving deterministic equal-value ordering.
    """
    if k <= 0:
        return jnp.empty(values.shape[:-1] + (0,), dtype=jnp.int32)
    _, indices = jax.lax.top_k(-values, k, is_stable=True)
    return indices.astype(jnp.int32)


def block_target_ids(
    n_agents: int, block_index: jax.Array, block_size: int
) -> tuple[jax.Array, jax.Array]:
    """Return safe target indices and a validity mask for one fixed-width block."""
    raw = block_index * block_size + jnp.arange(block_size, dtype=jnp.int32)
    valid = raw < n_agents
    safe = jnp.minimum(raw, max(n_agents - 1, 0))
    return safe, valid


def observer_target_geometry(
    agent_states: dict,
    target_ids: jax.Array,
    target_valid: jax.Array | None = None,
    *,
    target_positions: jax.Array | None = None,
) -> dict[str, jax.Array]:
    """Return observer-major geometry for a bounded target set.

    ``target_ids`` may be ``(B,)`` (the same candidate block for every observer) or
    ``(N, K)`` (observer-specific selected contacts).  All returned arrays have the
    broadcasted ``(N, B/K)`` shape.  Invalid target slots are left numerically finite;
    callers should apply ``target_valid`` when reducing them.
    """
    n_agents = agent_states["x"].shape[0]
    ids = jnp.asarray(target_ids, dtype=jnp.int32)
    safe = jnp.clip(ids, 0, max(n_agents - 1, 0))
    if target_positions is not None:
        tx, ty, tz = (target_positions[..., i] for i in range(3))
    elif ids.ndim == 1:
        tx = agent_states["x"][safe][None, :]
        ty = agent_states["y"][safe][None, :]
        tz = agent_states["z"][safe][None, :]
    else:
        tx = agent_states["x"][safe]
        ty = agent_states["y"][safe]
        tz = agent_states["z"][safe]

    ox = agent_states["x"][:, None]
    oy = agent_states["y"][:, None]
    oz = agent_states["z"][:, None]
    dx = tx - ox
    dy = ty - oy
    dz = tz - oz
    dist_sq = dx * dx + dy * dy + dz * dz

    cos_pitch = jnp.cos(agent_states["pitch"])
    sin_pitch = jnp.sin(agent_states["pitch"])
    cos_heading = jnp.cos(agent_states["heading"])
    sin_heading = jnp.sin(agent_states["heading"])
    forward_x = cos_pitch * cos_heading
    forward_y = cos_pitch * sin_heading
    forward_z = sin_pitch

    right_norm = jnp.sqrt(forward_x * forward_x + forward_y * forward_y)
    right_x_raw = -forward_y / jnp.maximum(right_norm, 1e-6)
    right_y_raw = forward_x / jnp.maximum(right_norm, 1e-6)
    right_x = jnp.where(right_norm > 1e-6, right_x_raw, 1.0)
    right_y = jnp.where(right_norm > 1e-6, right_y_raw, 0.0)
    right_z = jnp.zeros_like(right_x)

    up_x = -forward_z * right_y
    up_y = forward_z * right_x
    up_z = forward_x * right_y - forward_y * right_x

    roll = agent_states["roll"]
    cos_roll = jnp.cos(roll)
    sin_roll = jnp.sin(roll)
    body_right_x = cos_roll * right_x - sin_roll * up_x
    body_right_y = cos_roll * right_y - sin_roll * up_y
    body_right_z = cos_roll * right_z - sin_roll * up_z
    body_up_x = sin_roll * right_x + cos_roll * up_x
    body_up_y = sin_roll * right_y + cos_roll * up_y
    body_up_z = sin_roll * right_z + cos_roll * up_z

    body_x = dx * forward_x[:, None] + dy * forward_y[:, None] + dz * forward_z[:, None]
    body_y = dx * body_right_x[:, None] + dy * body_right_y[:, None] + dz * body_right_z[:, None]
    body_z = dx * body_up_x[:, None] + dy * body_up_y[:, None] + dz * body_up_z[:, None]
    yaw_error = jnp.arctan2(body_y, body_x)
    pitch_error = jnp.arctan2(
        body_z,
        jnp.maximum(jnp.sqrt(jnp.maximum(body_x * body_x + body_y * body_y, 0.0)), 1e-6),
    )

    if target_valid is not None:
        valid = jnp.asarray(target_valid, dtype=bool)
        if valid.ndim == 1:
            valid = valid[None, :]
        dist_sq = jnp.where(valid, dist_sq, jnp.inf)

    return {
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "dist_sq": dist_sq,
        "body_x": body_x,
        "body_y": body_y,
        "body_z": body_z,
        "yaw_error": yaw_error,
        "pitch_error": pitch_error,
    }


def merge_nearest(
    ids: jax.Array,
    dist_sq: jax.Array,
    valid: jax.Array,
    new_ids: jax.Array,
    new_dist_sq: jax.Array,
    new_valid: jax.Array,
    capacity: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Merge candidate rows and retain the nearest ``capacity`` unique IDs.

    Duplicate IDs are removed by a stable ID sort rather than an observer-by-width-by-
    width equality tensor. This preserves the deterministic "first valid occurrence wins"
    rule while keeping temporary duplicate-selection memory linear in candidate width.
    """
    if capacity <= 0:
        return ids[:, :0], dist_sq[:, :0], valid[:, :0]

    all_ids = jnp.concatenate([ids, new_ids], axis=1)
    all_dist = jnp.concatenate([dist_sq, new_dist_sq], axis=1)
    all_valid = jnp.concatenate([valid, new_valid], axis=1)

    valid_ids = all_valid & (all_ids >= 0)
    dedupe_key = jnp.where(valid_ids, all_ids, jnp.iinfo(jnp.int32).max)
    by_id = jnp.argsort(dedupe_key, axis=1, stable=True)
    sorted_ids = jnp.take_along_axis(all_ids, by_id, axis=1)
    sorted_valid = jnp.take_along_axis(valid_ids, by_id, axis=1)
    first = jnp.concatenate(
        [
            jnp.ones((all_ids.shape[0], 1), dtype=bool),
            sorted_ids[:, 1:] != sorted_ids[:, :-1],
        ],
        axis=1,
    )
    keep_sorted = sorted_valid & first
    rows = jnp.arange(all_ids.shape[0], dtype=jnp.int32)[:, None]
    keep = jnp.zeros_like(valid_ids).at[rows, by_id].set(keep_sorted)
    rank = jnp.where(keep, all_dist, jnp.inf)
    order = stable_smallest_k_indices(rank, capacity)
    out_ids = jnp.take_along_axis(all_ids, order, axis=1)
    out_dist = jnp.take_along_axis(rank, order, axis=1)
    out_valid = jnp.take_along_axis(keep, order, axis=1)
    out_ids = jnp.where(out_valid, out_ids, -1)
    return out_ids.astype(jnp.int32), out_dist, out_valid


def merge_nearest_disjoint(
    ids: jax.Array,
    dist_sq: jax.Array,
    valid: jax.Array,
    new_ids: jax.Array,
    new_dist_sq: jax.Array,
    new_valid: jax.Array,
    capacity: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Merge disjoint physical target blocks and retain nearest contacts.

    Successive target tiles from a physical world scan contain disjoint IDs by
    construction, so the generic duplicate-removal pass is redundant on this hot path.
    """
    if capacity <= 0:
        return ids[:, :0], dist_sq[:, :0], valid[:, :0]
    all_ids = jnp.concatenate([ids, new_ids], axis=1)
    all_dist = jnp.concatenate([dist_sq, new_dist_sq], axis=1)
    all_valid = jnp.concatenate([valid, new_valid], axis=1) & (all_ids >= 0)
    rank = jnp.where(all_valid, all_dist, jnp.inf)
    order = stable_smallest_k_indices(rank, capacity)
    out_ids = jnp.take_along_axis(all_ids, order, axis=1)
    out_dist = jnp.take_along_axis(rank, order, axis=1)
    out_valid = jnp.take_along_axis(all_valid, order, axis=1)
    out_ids = jnp.where(out_valid, out_ids, -1)
    return out_ids.astype(jnp.int32), out_dist, out_valid


def select_nearest_from_ids(
    agent_states: dict,
    candidate_ids: jax.Array,
    candidate_valid: jax.Array,
    capacity: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Deduplicate an observer-specific candidate file and keep nearest contacts."""
    geometry = observer_target_geometry(agent_states, candidate_ids, candidate_valid)
    n = agent_states["x"].shape[0]
    empty_ids = jnp.full((n, capacity), -1, dtype=jnp.int32)
    empty_dist = jnp.full((n, capacity), jnp.inf, dtype=jnp.float32)
    empty_valid = jnp.zeros((n, capacity), dtype=bool)
    return merge_nearest(
        empty_ids,
        empty_dist,
        empty_valid,
        candidate_ids.astype(jnp.int32),
        geometry["dist_sq"],
        candidate_valid.astype(bool),
        capacity,
    )


def tiled_nearest_agents(
    agent_states: dict,
    teams: jax.Array,
    *,
    capacity: int,
    block_size: int,
    relation: str,
    max_range: float | jax.Array | None = None,
    rng_keys: jax.Array | None = None,
    stochastic_range: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Select nearest live agents while scanning every target in bounded blocks.

    ``relation`` is ``"friendly"``, ``"hostile"`` or ``"any"``.  Self is always
    excluded.  If ``stochastic_range`` is enabled, range-limited communication uses
    one deterministic pair-keyed Bernoulli draw per observer/target rather than
    allocating an ``N x N`` random tensor.
    """
    if relation not in {"friendly", "hostile", "any"}:
        raise ValueError(f"Unsupported relation: {relation}")
    n = agent_states["x"].shape[0]
    n_blocks = (n + block_size - 1) // block_size
    init = (
        jnp.full((n, capacity), -1, dtype=jnp.int32),
        jnp.full((n, capacity), jnp.inf, dtype=jnp.float32),
        jnp.zeros((n, capacity), dtype=bool),
    )
    observers = jnp.arange(n, dtype=jnp.int32)[:, None]
    alive = agent_states["alive"] > 0

    def body(i, carry):
        ids, valid_ids = block_target_ids(n, i, block_size)
        geometry = observer_target_geometry(agent_states, ids, valid_ids)
        target_team = teams[ids][None, :]
        observer_team = teams[:, None]
        if relation == "friendly":
            relation_ok = target_team == observer_team
        elif relation == "hostile":
            relation_ok = target_team != observer_team
        else:
            relation_ok = jnp.ones((n, block_size), dtype=bool)
        candidate = (
            valid_ids[None, :]
            & relation_ok
            & (alive[:, None])
            & alive[ids][None, :]
            & (ids[None, :] != observers)
        )
        if max_range is not None:
            range_limit = jnp.asarray(max_range, dtype=jnp.float32)
            in_range = geometry["dist_sq"] <= range_limit * range_limit
            candidate = candidate & in_range
            if stochastic_range:
                if rng_keys is None:
                    raise ValueError("rng_keys are required for stochastic range selection")
                distance = jnp.sqrt(jnp.maximum(geometry["dist_sq"], 0.0))
                p = jnp.clip(1.0 - distance / jnp.maximum(range_limit, 1e-6), 0.0, 1.0)
                pair_ids = observers * n + ids[None, :]
                random_values = jax.vmap(
                    lambda key, pair_row: jax.vmap(
                        lambda pair_id: jax.random.uniform(jax.random.fold_in(key, pair_id), ())
                    )(pair_row)
                )(rng_keys, pair_ids)
                candidate = candidate & (random_values <= p)
        new_ids = jnp.broadcast_to(ids[None, :], (n, block_size))
        new_dist = geometry["dist_sq"]
        return merge_nearest_disjoint(*carry, new_ids, new_dist, candidate, capacity)

    return jax.lax.fori_loop(0, n_blocks, body, init)


def tiled_collision_mask(
    agent_states: dict,
    alive: jax.Array,
    *,
    collision_range_sq: float | jax.Array,
    collision_altitude: float | jax.Array,
    block_size: int,
) -> jax.Array:
    """Return exact per-aircraft collision flags without an ``N x N`` allocation."""
    n = agent_states["x"].shape[0]
    n_blocks = (n + block_size - 1) // block_size
    observers = jnp.arange(n, dtype=jnp.int32)[:, None]
    alive_bool = alive > 0

    def body(i, collided):
        ids, valid_ids = block_target_ids(n, i, block_size)
        dx = agent_states["x"][ids][None, :] - agent_states["x"][:, None]
        dy = agent_states["y"][ids][None, :] - agent_states["y"][:, None]
        dz = agent_states["z"][ids][None, :] - agent_states["z"][:, None]
        pair_valid = (
            valid_ids[None, :]
            & alive_bool[:, None]
            & alive_bool[ids][None, :]
            & (ids[None, :] != observers)
        )
        hit = (
            (dx * dx + dy * dy < collision_range_sq)
            & (jnp.abs(dz) < collision_altitude)
            & pair_valid
        )
        return collided | jnp.any(hit, axis=1)

    return jax.lax.fori_loop(0, n_blocks, body, jnp.zeros((n,), dtype=bool))


def compose_local_slots(
    ego_ids: jax.Array,
    hostile_ids: jax.Array,
    hostile_valid: jax.Array,
    friendly_ids: jax.Array,
    friendly_valid: jax.Array,
    *,
    other_capacity: int,
    total_slots: int,
) -> tuple[jax.Array, jax.Array]:
    """Compose ego + a soft balanced hostile/friendly local observation file.

    For the canonical eight-other-agent capacity the preferred split is four hostile
    and four friendly contacts.  Missing contacts backfill from the other category.
    Smaller capacities use the same approximately-even rule.
    """
    n = ego_ids.shape[0]
    if other_capacity <= 0:
        return ego_ids[:, None], jnp.ones((n, 1), dtype=bool)
    hostile_quota = min(4, (other_capacity + 1) // 2)
    friendly_quota = other_capacity - hostile_quota

    primary_ids = jnp.concatenate(
        [hostile_ids[:, :hostile_quota], friendly_ids[:, :friendly_quota]], axis=1
    )
    primary_valid = jnp.concatenate(
        [hostile_valid[:, :hostile_quota], friendly_valid[:, :friendly_quota]], axis=1
    )
    extras_ids = jnp.concatenate(
        [hostile_ids[:, hostile_quota:], friendly_ids[:, friendly_quota:]], axis=1
    )
    extras_valid = jnp.concatenate(
        [hostile_valid[:, hostile_quota:], friendly_valid[:, friendly_quota:]], axis=1
    )
    all_ids = jnp.concatenate([primary_ids, extras_ids], axis=1)
    all_valid = jnp.concatenate([primary_valid, extras_valid], axis=1)
    order = jnp.argsort((~all_valid).astype(jnp.int32), axis=1, stable=True)[:, :other_capacity]
    selected_ids = jnp.take_along_axis(all_ids, order, axis=1)
    selected_valid = jnp.take_along_axis(all_valid, order, axis=1)
    selected_ids = jnp.where(selected_valid, selected_ids, -1)

    out_ids = jnp.concatenate([ego_ids[:, None], selected_ids], axis=1)[:, :total_slots]
    out_valid = jnp.concatenate([jnp.ones((n, 1), dtype=bool), selected_valid], axis=1)[
        :, :total_slots
    ]
    return out_ids.astype(jnp.int32), out_valid
