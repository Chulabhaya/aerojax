from pathlib import Path


def replace_once(path: str, old: str, new: str) -> None:
    p = Path(path)
    text = p.read_text()
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{path}: expected one match, found {count}: {old[:100]!r}")
    p.write_text(text.replace(old, new, 1))


# Real compatibility bug exposed by CTF scalar-observation regression: using
# self._build_observations here dynamically dispatched back into the CTF builder
# with a three-element BVR state. Pin the base implementation explicitly.
replace_once(
    "aerojax/bvr_env.py",
    "        return self._build_observations(states, keys)[agent_id]\n",
    "        return AeroJAXBVR._build_observations(self, states, keys)[agent_id]\n",
)

# The body-frame regression used the removed dense has_detected argument as a
# fixture. Populate the observer's finite contact file instead while preserving
# the original geometry/sort assertions.
replace_once(
    "tests/test_wvr_combat_geometry.py",
    '''    has_detected = jnp.zeros((4, 4), dtype=jnp.float32).at[:, 0].set(1.0)\n    obs0 = env.get_observation(state, has_detected, jnp.zeros(4), jax.random.PRNGKey(0), agent_id=0)\n    rows = agent_feature_rows(env, obs0)\n''',
    '''    agent_state, map_state = state\n    contact_ids = agent_state["contact_ids"].at[0, :3].set(jnp.array([1, 2, 3]))\n    contact_valid = agent_state["contact_valid"].at[0, :3].set(True)\n    state = (\n        {**agent_state, "contact_ids": contact_ids, "contact_valid": contact_valid},\n        map_state,\n    )\n    obs0 = env.get_observation(state, None, None, jax.random.PRNGKey(0), agent_id=0)\n    rows = agent_feature_rows(env, obs0)\n''',
)

# Local row order is now intentionally capacity/composition driven, not fixed by
# global agent ID. Verify the fused tactical picture directly, then identify the
# hostile/friendly rows by semantics rather than hard-coded row number.
replace_once(
    "tests/test_bvr_sensors_tracking.py",
    '''    assert rows[2, 0] == 1.0  # Enemy 2 is visible through allied datalink.\n    assert rows[2, 1] == 0.0  # The shared track is still identified as hostile.\n    assert rows[1, 0] == 1.0  # The in-range live ally itself is known on datalink.\n''',
    '''    fused_ids, _, fused_valid = env._fused_contact_file(state[0], state[2])\n    agent0_fused = np.asarray(fused_ids[0])[np.asarray(fused_valid[0])].tolist()\n    assert agent0_fused == [2]  # Allied observer contributes enemy 2 only.\n\n    seen = np.asarray(rows[:, 0]) > 0.5\n    same_team = np.asarray(rows[:, 1]) > 0.5\n    assert np.sum(seen & ~same_team) == 1  # Exactly enemy 2 is shared as hostile.\n    assert np.sum(seen & same_team) == 2  # Ego and the in-range ally are known.\n''',
)
