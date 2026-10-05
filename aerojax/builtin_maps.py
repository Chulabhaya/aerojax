"""Built-in map definitions and utilities for AeroJAX environment.

This module defines the obstacle layouts, spawn positions, and initial headings
for various tactical scenarios in the AeroJAX environment.
"""

import jax.numpy as jnp
from jax import Array

# The altitude bands below (start_height_team_*) are authored in km against this
# reference ceiling. get_builtin_maps rescales them to the actual limit_z so the
# spawn altitude stays at a consistent fraction of the vertical box on every map.
_REFERENCE_CEILING_KM = 15.0

# Helper functions.


def flip_start_pos(map: dict[str, Array]) -> dict[str, Array]:
    """Swap the starting positions and headings of both teams.

    Args:
        map: Dictionary containing map configuration including start positions
            and headings for both teams.

    Returns:
        New map dictionary with team positions and headings swapped.
    """
    map = map.copy()
    map["start_pos_team_a"], map["start_pos_team_b"] = (
        map["start_pos_team_b"],
        map["start_pos_team_a"],
    )
    map["start_heading_team_a"], map["start_heading_team_b"] = (
        map["start_heading_team_b"],
        map["start_heading_team_a"],
    )
    map["start_height_team_a"], map["start_height_team_b"] = (
        map["start_height_team_b"],
        map["start_height_team_a"],
    )
    return map


# Built-in map definitions.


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


# Map processing functions.


def get_builtin_maps(maps: str, limits: tuple[float, float, float]) -> dict[str, Array]:
    """Get built-in map configurations scaled to specified limits.

    All maps are defined in a normalized [0, 10] x [0, 10] coordinate system
    and are scaled to match the specified environment limits.

    Args:
        maps: Name of map or map set to load. Options:
            - "all": Load all available maps
            - "empty": Load only empty maps (no obstacles)
            - Specific map name (e.g., "two_rooms1", "four_rooms", "center_block")
        limits: Tuple of (limit_x, limit_y, limit_z) in km defining the
            environment boundaries.

    Returns:
        Dictionary containing:
            - "boxes": Array of obstacle boxes with shape (n_maps, max_boxes, 4)
              where each box is [x_min, y_min, x_max, y_max]
            - "start_pos_team_a": Starting spawn regions for team A (n_maps, 4)
            - "start_pos_team_b": Starting spawn regions for team B (n_maps, 4)
            - "start_height_team_a": Altitude range for team A (n_maps, 2)
            - "start_height_team_b": Altitude range for team B (n_maps, 2)
            - "start_heading_a": Heading range for team A (n_maps, 2)
            - "start_heading_b": Heading range for team B (n_maps, 2)

    Raises:
        ValueError: If unknown map name is specified.
    """
    # Select maps.
    if maps == "all":
        list_of_maps = _builtin_maps
    elif maps == "empty":
        list_of_maps = {
            "empty": _builtin_maps["empty"],
            "empty_flipped": _builtin_maps["empty_flipped"],
        }
    elif maps in _builtin_maps:
        list_of_maps = {maps: _builtin_maps[maps]}
    else:
        raise ValueError(f"Unknown map name {maps}")

    # Pad maps to the same size.
    # Padding keeps map tensors compatible with vmap.
    max_map_size = max([m["boxes"].shape[0] for m in list_of_maps.values()])
    maps_boxes = []
    maps_start_pos_a = []
    maps_start_pos_b = []
    maps_start_height_a = []
    maps_start_height_b = []
    maps_heading_a = []
    maps_heading_b = []

    for _k, v in list_of_maps.items():
        maps_boxes.append(jnp.pad(v["boxes"], ((0, max_map_size - v["boxes"].shape[0]), (0, 0))))
        maps_start_pos_a.append(v["start_pos_team_a"])
        maps_start_pos_b.append(v["start_pos_team_b"])
        maps_heading_a.append(v["start_heading_team_a"])
        maps_heading_b.append(v["start_heading_team_b"])
        maps_start_height_a.append(v["start_height_team_a"])
        maps_start_height_b.append(v["start_height_team_b"])

    # Stack map arrays.
    maps_boxes = jnp.stack(maps_boxes, axis=0)
    maps_start_pos_a = jnp.stack(maps_start_pos_a, axis=0)
    maps_start_pos_b = jnp.stack(maps_start_pos_b, axis=0)
    maps_heading_a = jnp.stack(maps_heading_a, axis=0)
    maps_heading_b = jnp.stack(maps_heading_b, axis=0)
    maps_start_height_a = jnp.stack(maps_start_height_a, axis=0)
    maps_start_height_b = jnp.stack(maps_start_height_b, axis=0)

    # Scale maps from [0, 10] to [0, limits].
    normalizer = jnp.array([[[10, 10, 10, 10]]])
    de_normalizer = jnp.array([[limits[0], limits[1], limits[0], limits[1]]])
    maps_boxes = maps_boxes / normalizer * de_normalizer

    # Start-position boxes have one less spatial dimension than obstacle boxes.
    maps_start_pos_a = maps_start_pos_a / normalizer[0] * de_normalizer[0]
    maps_start_pos_b = maps_start_pos_b / normalizer[0] * de_normalizer[0]

    # Spawn-altitude bands are authored in km against the base 15 km ceiling
    # (roughly 47-53% of ceiling). Scale them by the actual ceiling so aircraft
    # spawn at the same *fraction* of the vertical box on every map, keeping the
    # altitude relative rather than a fixed absolute band (e.g. on a 25 km BVR
    # ceiling the band becomes ~11.7-13.3 km instead of a low 7-8 km).
    height_scale = limits[2] / _REFERENCE_CEILING_KM
    maps_start_height_a = maps_start_height_a * height_scale
    maps_start_height_b = maps_start_height_b * height_scale

    return {
        "boxes": maps_boxes,
        "start_pos_team_a": maps_start_pos_a,
        "start_pos_team_b": maps_start_pos_b,
        "start_height_team_a": maps_start_height_a,
        "start_height_team_b": maps_start_height_b,
        "start_heading_a": maps_heading_a,
        "start_heading_b": maps_heading_b,
    }
