from pathlib import Path
import re


def replace_once(path: str, old: str, new: str) -> None:
    p = Path(path)
    text = p.read_text()
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{path}: expected one match, found {count}: {old[:80]!r}")
    p.write_text(text.replace(old, new, 1))


# ---------------------------------------------------------------------------
# Production: fuse BVR tracks from every in-range teammate, not merely the
# nearest local-observation teammates. The retained tactical picture remains
# fixed-capacity, while physical datalink contributors are scanned exactly in
# bounded blocks.
# ---------------------------------------------------------------------------
replace_once(
    "aerojax/bvr_env.py",
    "    compose_local_slots,\n    observer_target_geometry,\n",
    "    compose_local_slots,\n    merge_nearest,\n    observer_target_geometry,\n",
)

marker = "    def _inbound_missile_file(\n"
insert = '''    def _fused_contact_file(\n        self, agent_states: dict, bvr_state: dict\n    ) -> tuple[jax.Array, jax.Array, jax.Array]:\n        \"\"\"Fuse direct and all in-range teammate radar files into a bounded picture.\n\n        Every live same-team aircraft inside ``datalink_range`` may contribute its\n        finite radar file, even when that teammate is not one of the aircraft shown\n        in the observer's local aircraft rows. Candidate teammates are scanned in\n        fixed-width blocks, and only the nearest ``max_fused_contacts`` unique hostile\n        target IDs are retained. Thus datalink semantics remain exact with respect to\n        physical range while persistent/temporary memory stays bounded.\n        \"\"\"\n        track_ids = bvr_state[\"radar_track_ids\"]\n        track_quality = bvr_state[\"radar_track\"]\n        direct_valid = (track_ids >= 0) & (track_quality >= self.min_launch_track_quality)\n        fused = select_nearest_from_ids(\n            agent_states, track_ids, direct_valid, self.max_fused_contacts\n        )\n\n        n = self.n_agents\n        block = self.interaction_tile_size\n        n_blocks = (n + block - 1) // block\n        observers = self._agent_indices[:, None]\n        alive = agent_states[\"alive\"] > 0\n        datalink_range_sq = self.datalink_range * self.datalink_range\n\n        def body(i, carry):\n            friend_ids, valid_friend_ids = block_target_ids(n, i, block)\n            friend_geometry = observer_target_geometry(\n                agent_states, friend_ids, valid_friend_ids\n            )\n            friend_ok = (\n                valid_friend_ids[None, :]\n                & alive[:, None]\n                & alive[friend_ids][None, :]\n                & (self._per_agent_team[friend_ids][None, :] == self._per_agent_team[:, None])\n                & (friend_ids[None, :] != observers)\n                & (friend_geometry[\"dist_sq\"] <= datalink_range_sq)\n            )\n\n            contributed_ids = track_ids[friend_ids]\n            contributed_valid = (\n                (contributed_ids >= 0)\n                & (track_quality[friend_ids] >= self.min_launch_track_quality)\n            )\n            candidate_ids = jnp.broadcast_to(\n                contributed_ids[None, :, :],\n                (n, block, self.max_radar_tracks),\n            ).reshape(n, -1)\n            candidate_valid = (\n                friend_ok[:, :, None] & contributed_valid[None, :, :]\n            ).reshape(n, -1)\n            candidate_geometry = observer_target_geometry(\n                agent_states, candidate_ids, candidate_valid\n            )\n            return merge_nearest(\n                *carry,\n                candidate_ids,\n                candidate_geometry[\"dist_sq\"],\n                candidate_valid,\n                self.max_fused_contacts,\n            )\n\n        return jax.lax.fori_loop(0, n_blocks, body, fused)\n\n'''
p = Path("aerojax/bvr_env.py")
text = p.read_text()
if insert not in text:
    if marker not in text:
        raise RuntimeError("BVR inbound marker not found")
    p.write_text(text.replace(marker, insert + marker, 1))

old_obs = '''        k = max(self.local_aircraft_capacity, 1)\n        track_ids = bvr_state[\"radar_track_ids\"]\n        track_quality = bvr_state[\"radar_track\"]\n        direct_valid = (track_ids >= 0) & (track_quality >= self.min_launch_track_quality)\n\n        friend_ids, _, friend_valid = tiled_nearest_agents(\n            agent_states,\n            self._per_agent_team,\n            capacity=k,\n            block_size=self.interaction_tile_size,\n            relation=\"friendly\",\n            max_range=self.datalink_range,\n        )\n        safe_friends = jnp.clip(friend_ids, 0, self.n_agents - 1)\n        shared_ids = track_ids[safe_friends].reshape(self.n_agents, -1)\n        shared_valid = (direct_valid[safe_friends] & friend_valid[:, :, None]).reshape(\n            self.n_agents, -1\n        )\n        hostile_ids, _, hostile_valid = select_nearest_from_ids(\n            agent_states,\n            jnp.concatenate([track_ids, shared_ids], axis=1),\n            jnp.concatenate([direct_valid, shared_valid], axis=1),\n            self.max_fused_contacts,\n        )\n'''
new_obs = '''        k = max(self.local_aircraft_capacity, 1)\n        track_ids = bvr_state[\"radar_track_ids\"]\n        track_quality = bvr_state[\"radar_track\"]\n        direct_valid = (track_ids >= 0) & (track_quality >= self.min_launch_track_quality)\n\n        friend_ids, _, friend_valid = tiled_nearest_agents(\n            agent_states,\n            self._per_agent_team,\n            capacity=k,\n            block_size=self.interaction_tile_size,\n            relation=\"friendly\",\n            max_range=self.datalink_range,\n        )\n        hostile_ids, _, hostile_valid = self._fused_contact_file(agent_states, bvr_state)\n'''
replace_once("aerojax/bvr_env.py", old_obs, new_obs)

# ---------------------------------------------------------------------------
# Shared WVR test helper: query finite lock files semantically by observer/target.
# ---------------------------------------------------------------------------
p = Path("tests/helpers.py")
text = p.read_text()
helper_marker = "\ndef make_state(\n"
helper = '''\ndef wvr_track_quality(agent_state: dict, observer: int, target: int) -> jax.Array:\n    \"\"\"Return one observer-target lock quality from the finite WVR track file.\"\"\"\n    ids = agent_state[\"tracked_ids\"][observer]\n    quality = agent_state[\"tracked\"][observer]\n    return jnp.max(jnp.where(ids == target, quality, 0.0))\n\n'''
if helper not in text:
    if helper_marker not in text:
        raise RuntimeError("tests/helpers.py insertion marker missing")
    p.write_text(text.replace(helper_marker, helper + helper_marker, 1))

# WVR sensor/reward tests: keep behavioral assertions, replace dense-cell assumptions.
replace_once(
    "tests/test_wvr_sensors_rewards.py",
    "from tests.helpers import agent_feature_rows, make_env, make_state\n",
    "from tests.helpers import agent_feature_rows, make_env, make_state, wvr_track_quality\n",
)
replace_once(
    "tests/test_wvr_sensors_rewards.py",
    '''    assert next_state[0][\"tracked\"][0, 1] > 0.0\n    assert next_state[0][\"tracked\"][1, 0] > 0.0\n''',
    '''    assert wvr_track_quality(next_state[0], observer=0, target=1) > 0.0\n    assert wvr_track_quality(next_state[0], observer=1, target=0) > 0.0\n''',
)

replace_once(
    "tests/test_wvr_combat_geometry.py",
    "from tests.helpers import agent_feature_rows, make_env, make_state\n",
    "from tests.helpers import agent_feature_rows, make_env, make_state, wvr_track_quality\n",
)
replace_once(
    "tests/test_wvr_combat_geometry.py",
    '''    assert locked_next[0][\"tracked\"][1, 0] > 0.0\n    assert view_only_next[0][\"tracked\"][1, 0] == 0.0\n''',
    '''    assert wvr_track_quality(locked_next[0], observer=0, target=1) > 0.0\n    assert wvr_track_quality(view_only_next[0], observer=0, target=1) == 0.0\n''',
)
replace_once(
    "tests/test_wvr_combat_geometry.py",
    '''    assert broken_state[0][\"tracked\"][1, 0] == 0.0\n''',
    '''    assert wvr_track_quality(broken_state[0], observer=0, target=1) == 0.0\n''',
)

# WVR core state schema is intentionally finite rather than N x N.
replace_once(
    "tests/test_wvr_core_env.py",
    '''    assert agent_state[\"tracked\"].shape == (env.n_agents, env.n_agents)\n''',
    '''    assert agent_state[\"tracked_ids\"].shape == (env.n_agents, env.local_track_capacity)\n    assert agent_state[\"tracked\"].shape == (env.n_agents, env.local_track_capacity)\n    assert agent_state[\"contact_ids\"].shape == (\n        env.n_agents, max(env.local_aircraft_capacity, 1)\n    )\n    assert agent_state[\"contact_valid\"].shape == agent_state[\"contact_ids\"].shape\n''',
)

# BVR core schema assertion.
replace_once(
    "tests/test_bvr_env.py",
    '''    assert state[2][\"radar_track\"].shape == (env.n_agents, env.n_agents)\n''',
    '''    assert state[2][\"radar_track_ids\"].shape == (env.n_agents, env.max_radar_tracks)\n    assert state[2][\"radar_track\"].shape == (env.n_agents, env.max_radar_tracks)\n''',
)

# BVR sensor tests: exercise the finite track-file hot path and reconstruct dense
# matrices only at the assertion boundary for hand-checkable semantics.
p = Path("tests/test_bvr_sensors_tracking.py")
text = p.read_text()
text = text.replace(
    '''    track = env._compute_radar_track(agent_state, bvr_state[\"radar_track\"])\n''',
    '''    updated = env._update_radar_track_file(agent_state, bvr_state)\n    track = env._reconstruct_dense_radar_track(updated)\n''',
    1,
)
text = text.replace(
    '''    edge_track = env._compute_radar_track(edge_state[0], edge_state[2][\"radar_track\"])\n    decayed_track = env._compute_radar_track(lost_state[0], lost_state[2][\"radar_track\"])\n''',
    '''    edge_track = env._reconstruct_dense_radar_track(\n        env._update_radar_track_file(edge_state[0], edge_state[2])\n    )\n    decayed_track = env._reconstruct_dense_radar_track(\n        env._update_radar_track_file(lost_state[0], lost_state[2])\n    )\n''',
    1,
)
text = text.replace(
    '''    track = env._compute_radar_track(agent_state, prev_track)\n''',
    '''    track = env._reconstruct_dense_radar_track(\n        env._update_radar_track_file(agent_state, state[2])\n    )\n''',
    1,
)
text = text.replace(
    '''    target_for_agent, has_target, _ = env._select_auto_targets(\n        agent_state, bvr_state[\"radar_track\"]\n    )\n''',
    '''    target_for_agent, has_target, _ = env._select_auto_targets(agent_state, bvr_state)\n''',
    1,
)
text = text.replace(
    '''    _, has_target, _ = env._select_auto_targets(agent_state, bvr_state[\"radar_track\"])\n''',
    '''    _, has_target, _ = env._select_auto_targets(agent_state, bvr_state)\n''',
    1,
)
text = text.replace(
    '''    base_track = env._compute_radar_track(base_state[0], base_state[2][\"radar_track\"])\n    rotated_track = env._compute_radar_track(rotated_state[0], rotated_state[2][\"radar_track\"])\n''',
    '''    base_track = env._reconstruct_dense_radar_track(\n        env._update_radar_track_file(base_state[0], base_state[2])\n    )\n    rotated_track = env._reconstruct_dense_radar_track(\n        env._update_radar_track_file(rotated_state[0], rotated_state[2])\n    )\n''',
    1,
)
old_large = '''    agent_state = make_bvr_state(\n        env,\n        x=[10.0, 10.0, 10.0, 10.0, 20.0, 25.0, 30.0, 35.0],\n        y=[10.0] * 8,\n        z=[5.0] * 8,\n    )[0]\n    track = jnp.zeros((8, 8), dtype=jnp.float32)\n    for shooter in range(4):\n        track = track.at[4:8, shooter].set(1.0)\n\n    targets, has_target, _ = env._select_auto_targets(agent_state, track)\n'''
new_large = '''    track = jnp.zeros((8, 8), dtype=jnp.float32)\n    for shooter in range(4):\n        track = track.at[4:8, shooter].set(1.0)\n    agent_state, _, bvr_state = make_bvr_state(\n        env,\n        x=[10.0, 10.0, 10.0, 10.0, 20.0, 25.0, 30.0, 35.0],\n        y=[10.0] * 8,\n        z=[5.0] * 8,\n        radar_track=track,\n    )\n\n    targets, has_target, _ = env._select_auto_targets(agent_state, bvr_state)\n'''
if old_large not in text:
    raise RuntimeError("large-team BVR target block missing")
text = text.replace(old_large, new_large, 1)

# Add a regression proving a ninth (non-local-row) teammate can still contribute
# an in-range datalink track to the bounded fused contact file.
new_test = '''\n\ndef test_datalink_scans_all_in_range_teammates_before_contact_capacity():\n    \"\"\"A teammate outside the eight displayed friend slots can still share a track.\"\"\"\n    n = 11\n    teams = jnp.array([0] * 10 + [1], dtype=jnp.int32)\n    env = make_bvr_env(\n        n_agents=n,\n        per_agent_team=teams,\n        local_aircraft_capacity=8,\n        max_radar_tracks=8,\n        max_fused_contacts=8,\n        datalink_range=20.0,\n        min_launch_track_quality=0.5,\n    )\n    radar_track = jnp.zeros((n, n), dtype=jnp.float32).at[10, 9].set(0.9)\n    x = [10.0] + [10.5 + 0.5 * i for i in range(1, 10)] + [25.0]\n    agent_state, _, bvr_state = make_bvr_state(\n        env,\n        x=x,\n        y=[10.0] * n,\n        z=[5.0] * n,\n        radar_track=radar_track,\n    )\n\n    nearest_friend_ids, _, nearest_friend_valid = tiled_nearest_agents(\n        agent_state,\n        env._per_agent_team,\n        capacity=env.local_aircraft_capacity,\n        block_size=env.interaction_tile_size,\n        relation=\"friendly\",\n        max_range=env.datalink_range,\n    )\n    assert 9 not in set(\n        np.asarray(nearest_friend_ids[0])[np.asarray(nearest_friend_valid[0])].tolist()\n    )\n\n    fused_ids, _, fused_valid = env._fused_contact_file(agent_state, bvr_state)\n    valid_ids = np.asarray(fused_ids[0])[np.asarray(fused_valid[0])].tolist()\n    assert 10 in valid_ids\n'''
if "test_datalink_scans_all_in_range_teammates_before_contact_capacity" not in text:
    text += new_test
# New regression calls the shared locality primitive explicitly.
text = text.replace(
    "from tests.helpers import agent_feature_rows\n",
    "from aerojax.locality import tiled_nearest_agents\nfrom tests.helpers import agent_feature_rows\n",
    1,
)
p.write_text(text)

# Scenario registry now includes scale presets; locality capacity is intentionally
# constant rather than widening observations with N.
p = Path("tests/test_scenarios.py")
text = p.read_text()
text = text.replace(
    '''    \"waypoint_large_team\",\n]\n''',
    '''    \"waypoint_large_team\",\n    \"wvr_32_vs_32\",\n    \"wvr_100_vs_100\",\n    \"bvr_32_vs_32\",\n    \"bvr_100_vs_100\",\n    \"bvr_ctf_32_vs_32\",\n    \"bvr_ctf_100_vs_100\",\n    \"waypoint_64_agent\",\n    \"waypoint_200_agent\",\n]\n''',
    1,
)
pattern = re.compile(
    r"def test_large_builtin_scenarios_expose_every_aircraft_row\(\):.*?(?=\ndef test_builtin_reward_defaults_are_sparse_and_event_driven)",
    re.S,
)
replacement = '''def test_large_builtin_scenarios_use_one_bounded_local_aircraft_schema():\n    \"\"\"Large built-ins keep ego plus at most eight other aircraft rows.\"\"\"\n    cases = [\n        (\"wvr_8_vs_8\", 16),\n        (\"wvr_12_vs_12\", 24),\n        (\"wvr_32_vs_32\", 64),\n        (\"wvr_100_vs_100\", 200),\n        (\"bvr_8_vs_8\", 16),\n        (\"bvr_12_vs_12\", 24),\n        (\"bvr_32_vs_32\", 64),\n        (\"bvr_100_vs_100\", 200),\n        (\"bvr_ctf_8_vs_8\", 16),\n        (\"bvr_ctf_12_vs_12\", 24),\n        (\"bvr_ctf_32_vs_32\", 64),\n        (\"bvr_ctf_100_vs_100\", 200),\n        (\"waypoint_64_agent\", 64),\n        (\"waypoint_200_agent\", 200),\n    ]\n    for name, expected_agents in cases:\n        env = make_scenario(name)\n        assert env.n_agents == expected_agents\n        assert env.local_aircraft_capacity == 8\n        assert env.max_agent_in_vec_obs == min(expected_agents, 9)\n\n\n'''
text, count = pattern.subn(replacement, text, count=1)
if count != 1:
    raise RuntimeError(f"scenario large-N test replacement count={count}")
p.write_text(text)

# The former joint-vs-scalar test encoded the removed dense observation architecture.
# Replace it with compatibility, determinism, rollout, jit and vmap regressions for
# the finite builders themselves.
Path("tests/test_joint_observation_equivalence.py").write_text('''\"\"\"Regression checks for finite joint/local observation construction.\"\"\"\n\nfrom __future__ import annotations\n\nimport jax\nimport jax.numpy as jnp\nimport numpy as np\nimport pytest\n\nfrom aerojax import AeroJAXBVR, AeroJAXBVRCaptureFlag, AeroJAXWVR\n\n\ndef _teams(n: int) -> jax.Array:\n    half = n // 2\n    return jnp.concatenate(\n        [jnp.zeros(half, dtype=jnp.int32), jnp.ones(n - half, dtype=jnp.int32)]\n    )\n\n\ndef _assert_numerically_equivalent(left: jax.Array, right: jax.Array) -> None:\n    np.testing.assert_allclose(np.asarray(left), np.asarray(right), rtol=2e-5, atol=2e-7)\n\n\n@pytest.mark.parametrize(\"n\", [4, 8, 24])\ndef test_wvr_scalar_compatibility_matches_finite_joint_builder(n: int) -> None:\n    env = AeroJAXWVR(\n        n_agents=n,\n        per_agent_team=_teams(n),\n        maps=\"empty\",\n        use_stochastic_obs=False,\n        use_stochastic_comm=False,\n    )\n    _, state = env.reset(jax.random.key(100 + n))\n    root_key = jax.random.key(701 + n)\n    obs_keys = jax.random.split(root_key, n)\n    joint = env._build_local_observations(state, obs_keys)\n    scalar = jnp.stack(\n        [\n            env.get_observation(state, None, None, root_key, i)\n            for i in range(n)\n        ],\n        axis=0,\n    )\n    _assert_numerically_equivalent(joint, scalar)\n    assert joint.shape == (n, env.observation_space.shape[0])\n    assert env.max_agent_in_vec_obs == min(n, 9)\n\n\ndef test_wvr_stochastic_local_observations_are_key_deterministic() -> None:\n    env = AeroJAXWVR(\n        n_agents=24,\n        per_agent_team=_teams(24),\n        maps=\"empty\",\n        use_stochastic_obs=True,\n        use_stochastic_comm=True,\n    )\n    _, state = env.reset(jax.random.key(811))\n    keys = jax.random.split(jax.random.key(812), env.n_agents)\n    first = env._build_local_observations(state, keys)\n    second = env._build_local_observations(state, keys)\n    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))\n\n\n@pytest.mark.parametrize(\"env_cls\", [AeroJAXBVR, AeroJAXBVRCaptureFlag])\n@pytest.mark.parametrize(\"n\", [4, 8])\ndef test_bvr_scalar_compatibility_matches_finite_builder_during_rollout(env_cls, n: int) -> None:\n    env = env_cls(\n        n_agents=n,\n        per_agent_team=_teams(n),\n        maps=\"empty\",\n        use_stochastic_obs=False,\n        use_stochastic_comm=False,\n        max_episode_length=200,\n    )\n    obs, state = env.reset(jax.random.key(900 + n))\n    assert obs.shape == (n, env.observation_space.shape[0])\n\n    for step_index in range(6):\n        key = jax.random.key(1200 + 31 * n + step_index)\n        flight = jax.random.uniform(\n            jax.random.fold_in(key, 1), (n, 3), minval=-0.45, maxval=0.45\n        )\n        fire = jnp.where((jnp.arange(n) + step_index) % 3 == 0, 1.0, -1.0)[:, None]\n        actions = jnp.concatenate([flight, fire], axis=1)\n        obs, state, _, _, _ = env.step(state, actions, key)\n        expected = env._build_observations(state, jax.random.split(key, n))\n        _assert_numerically_equivalent(obs, expected)\n\n        scalar = jnp.stack(\n            [\n                env.get_observation(state, None, None, key, i)\n                for i in range(n)\n            ],\n            axis=0,\n        )\n        _assert_numerically_equivalent(expected, scalar)\n\n\ndef test_finite_paths_jit_and_outer_vmap() -> None:\n    env = AeroJAXBVR(\n        n_agents=8,\n        per_agent_team=_teams(8),\n        maps=\"empty\",\n        use_stochastic_obs=False,\n        use_stochastic_comm=False,\n    )\n    reset = jax.jit(env.reset)\n    step = jax.jit(env.step)\n    obs, state = reset(jax.random.key(17))\n    actions = jnp.zeros((8, 4), dtype=jnp.float32).at[:, 3].set(-1.0)\n    obs, state, reward, done, episode_done = step(state, actions, jax.random.key(18))\n    assert obs.shape == (8, env.observation_space.shape[0])\n    assert reward.shape == (8,)\n    assert done.shape == (8,)\n    assert episode_done.shape == ()\n\n    keys = jax.random.split(jax.random.key(19), 3)\n    batched_obs, _ = jax.vmap(env.reset)(keys)\n    assert batched_obs.shape == (3, 8, env.observation_space.shape[0])\n''')
