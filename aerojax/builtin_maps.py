"""Obstacle columns and mirrored team spawn regions, authored in map coordinates."""

import jax.numpy as jnp
from jax import Array

_REFERENCE_CEILING_KM = 15.0


def flip_start_pos(map: dict[str, Array]) -> dict[str, Array]:
    """Swap both teams' spawn boxes, altitude bands and headings."""
    map = map.copy()
    for field in ("start_pos", "start_heading", "start_height"):
        a, b = f"{field}_team_a", f"{field}_team_b"
        map[a], map[b] = map[b], map[a]
    return map


_builtin_maps = {}

# Empty map.
_builtin_maps["empty"] = {
    "boxes": jnp.zeros((0, 4), dtype=jnp.float32),
    "start_pos_team_a": jnp.array([1, 1, 4, 9], dtype=jnp.float32),
    "start_pos_team_b": jnp.array([6, 1, 9, 9], dtype=jnp.float32),
    "start_height_team_a": jnp.array([7.0, 8.0], dtype=jnp.float32),
    "start_height_team_b": jnp.array([7.0, 8.0], dtype=jnp.float32),
    "start_heading_team_a": jnp.array([0, 0], dtype=jnp.float32),
    "start_heading_team_b": jnp.array([jnp.pi, jnp.pi], dtype=jnp.float32),
}
_builtin_maps["empty_flipped"] = flip_start_pos(_builtin_maps["empty"])

# Two-room map.
_builtin_maps["two_rooms1"] = {
    "boxes": jnp.array(
        [
            [0, 4.8, 3, 5.2],
            [7, 4.8, 10, 5.2],
        ],
        dtype=jnp.float32,
    ),
    "start_pos_team_a": jnp.array([1, 1, 9, 3], dtype=jnp.float32),
    "start_pos_team_b": jnp.array([1, 7, 9, 9], dtype=jnp.float32),
    "start_height_team_a": jnp.array([7.0, 8.0], dtype=jnp.float32),
    "start_height_team_b": jnp.array([7.0, 8.0], dtype=jnp.float32),
    "start_heading_team_a": jnp.array([0, 0], dtype=jnp.float32),
    "start_heading_team_b": jnp.array([jnp.pi, jnp.pi], dtype=jnp.float32),
}
_builtin_maps["two_rooms2_flipped"] = flip_start_pos(_builtin_maps["two_rooms1"])

# Four-room map.
_builtin_maps["four_rooms"] = {
    "boxes": jnp.array(
        [
            [0, 4.8, 3, 5.2],
            [7, 4.8, 10, 5.2],
            [4.8, 0, 5.2, 3],
            [4.8, 7, 5.2, 10],
        ],
        dtype=jnp.float32,
    ),
    "start_pos_team_a": jnp.array([1, 1, 9, 3], dtype=jnp.float32),
    "start_pos_team_b": jnp.array([1, 7, 9, 9], dtype=jnp.float32),
    "start_height_team_a": jnp.array([7.0, 8.0], dtype=jnp.float32),
    "start_height_team_b": jnp.array([7.0, 8.0], dtype=jnp.float32),
    "start_heading_team_a": jnp.array([0, 0], dtype=jnp.float32),
    "start_heading_team_b": jnp.array([jnp.pi, jnp.pi], dtype=jnp.float32),
}
_builtin_maps["four_rooms_flipped"] = flip_start_pos(_builtin_maps["four_rooms"])

# Center-block map.
_builtin_maps["center_block"] = {
    "boxes": jnp.array(
        [
            [3.8, 3.8, 6.2, 6.2],
        ],
        dtype=jnp.float32,
    ),
    "start_pos_team_a": jnp.array([1, 1, 9, 3], dtype=jnp.float32),
    "start_pos_team_b": jnp.array([1, 7, 9, 9], dtype=jnp.float32),
    "start_height_team_a": jnp.array([7.0, 8.0], dtype=jnp.float32),
    "start_height_team_b": jnp.array([7.0, 8.0], dtype=jnp.float32),
    "start_heading_team_a": jnp.array([0, 0], dtype=jnp.float32),
    "start_heading_team_b": jnp.array([jnp.pi, jnp.pi], dtype=jnp.float32),
}
_builtin_maps["center_block_flipped"] = flip_start_pos(_builtin_maps["center_block"])


BUILTIN_MAP_NAMES = tuple(_builtin_maps)


def get_builtin_maps(maps: str, limits: tuple[float, float, float]) -> dict[str, Array]:
    """Stack padded map boxes and spawn bands, scaled to the given km limits.

    XY definitions use [0, 10]; altitude bands use a 15 km reference ceiling.
    ``empty`` samples both spawn orientations; ``all`` samples the full registry.
    Boxes are [xmin, ymin, xmax, ymax]; headings are radians and heights are km.
    """
    if maps == "all":
        selected = list(_builtin_maps.values())
    elif maps == "empty":
        selected = [_builtin_maps["empty"], _builtin_maps["empty_flipped"]]
    elif maps in _builtin_maps:
        selected = [_builtin_maps[maps]]
    else:
        raise ValueError(f"Unknown map name {maps}")

    max_boxes = max(map["boxes"].shape[0] for map in selected)
    result = {
        field: jnp.stack([map[field] for map in selected])
        for field in selected[0]
        if field != "boxes"
    }
    result["boxes"] = jnp.stack(
        [
            jnp.pad(map["boxes"], ((0, max_boxes - map["boxes"].shape[0]), (0, 0)))
            for map in selected
        ]
    )
    xy_limits = jnp.array([limits[0], limits[1], limits[0], limits[1]])
    for field in ("boxes", "start_pos_team_a", "start_pos_team_b"):
        result[field] = result[field] / 10 * xy_limits
    for team in ("a", "b"):
        result[f"start_height_team_{team}"] *= limits[2] / _REFERENCE_CEILING_KM
        result[f"start_heading_{team}"] = result.pop(f"start_heading_team_{team}")
    return result
