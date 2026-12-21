"""Key unit tests for Two-Room swept collisions, geometry, analysis, and runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest

from scripts.research import run as run_cli
from scripts.research.tworoom import analyze, geometry as G
from stable_worldmodel.envs.two_room import collision as CL


def test_collision_free_wall_door_and_vector_parity():
    g = CL.DEFAULT
    # Free interior step returns exact endpoint with FAST kind.
    x, y, kind = CL.resolve(g, 50.0, 50.0, 52.5, 52.5)
    assert (x, y, kind) == (52.5, 52.5, CL.FAST)

    # Attempting to cross solid wall at y=150 is blocked at x <= 100.
    x, y, kind = CL.resolve(g, 99.0, 150.0, 130.0, 150.0)
    assert CL.is_legal(g, x, y)
    assert x <= 100.0 + 1e-4
    assert kind != CL.FAST

    # Passing through the doorway corridor (y=49) succeeds.
    x, y, kind = CL.resolve(g, 98.0, 49.0, 126.0, 49.0)
    assert (x, y, kind) == (126.0, 49.0, CL.FAST)

    # Vectorized resolve_np matches scalar resolve bit-for-bit.
    p1 = np.array([[50.0, 50.0], [99.0, 150.0], [98.0, 49.0], [22.0, 22.0]], dtype=np.float32)
    pn = np.array([[52.5, 52.5], [130.0, 150.0], [126.0, 49.0], [5.0, 5.0]], dtype=np.float32)
    out, kinds = CL.resolve_np(g, p1, pn)
    for i in range(len(p1)):
        sx, sy, sk = CL.resolve(g, float(p1[i, 0]), float(p1[i, 1]), float(pn[i, 0]), float(pn[i, 1]))
        assert (float(out[i, 0]), float(out[i, 1]), int(kinds[i])) == (sx, sy, sk)


def test_tworoom_env_swept_collision_integration():
    env = gym.make('swm/TwoRoom-v1', render_mode='rgb_array')
    env.reset(seed=0)
    u = env.unwrapped
    u._set_state(np.array([99.0, 150.0], dtype=np.float32))
    env.step(np.array([1.0, 0.0], dtype=np.float32))
    pos = u.agent_position.cpu().numpy()
    assert CL.is_legal(u._collision_geom, float(pos[0]), float(pos[1]))
    assert pos[0] <= 100.0 + 1e-4
    env.close()


def test_geometry_projection_and_exact_steps():
    # Illegal wall center projects to a legal position.
    proj = G.project_free(np.array([[112.0, 150.0], [0.0, 300.0]]))
    assert np.all(G.is_free(proj))

    # Same-room direct path equals L_inf / speed.
    steps_same = G.exact_steps_to_goal(np.array([[40.0, 150.0]]), np.array([65.0, 160.0]), speed=2.5)
    assert np.isclose(steps_same[0], 25.0 / 2.5, atol=1e-6)

    # Zero distance at goal.
    steps_zero = G.exact_steps_to_goal(np.array([[40.0, 150.0]]), np.array([40.0, 150.0]), speed=2.5)
    assert np.isclose(steps_zero[0], 0.0, atol=1e-6)

    # Cross-room path at y=180 must detour through the doorway (y in [41, 57]).
    steps_cross = G.exact_steps_to_goal(np.array([[60.0, 180.0]]), np.array([160.0, 180.0]), speed=2.5)
    straight_linf_steps = 100.0 / 2.5
    assert steps_cross[0] > straight_linf_steps + 40.0


def test_analyze_shapley_additivity_and_ci(tmp_path: Path):
    rows = []
    for seed in range(4):
        base = {1: 10.0 + seed, 2: 12.0 + seed, 3: 98.0, 4: 100.0,
                5: 30.0 + seed, 6: 50.0 + seed, 7: 70.0 + seed, 8: 100.0}
        for r, val in base.items():
            rows.append({'seed': seed, 'row': r, 'k': 200, 'n': 250, 'solved': int(val),
                         'success_pct': val, 'model_free': r in (4, 8)})
    df = pd.DataFrame(rows)
    summary = analyze.summarize_table(df, ks=[200])

    gap = summary['gap_row8_minus_row1_pp']['200']['mean']
    c_cost = summary['contributions_pp']['cost']['200']['mean']
    c_search = summary['contributions_pp']['search']['200']['mean']
    c_model = summary['contributions_pp']['model']['200']['mean']
    assert np.isclose(c_cost + c_search + c_model, gap, atol=1e-9)

    # Edge cases: empty and single-element CI.
    assert analyze.student_ci([])['mean'] is None
    assert analyze.student_ci([42.0])['half'] is None

    # Markdown formatting contains no long dashes.
    md = analyze.format_markdown(summary)
    assert '\u2014' not in md and '\u2013' not in md


def test_unified_runner_manifest_and_exit_code(tmp_path: Path):
    rc_ok = run_cli.main([
        'smoke_ok', '--lab-dir', str(tmp_path), '--no-sync', '--',
        sys.executable, '-c', 'print("ok")',
    ])
    assert rc_ok == 0
    runs = list((tmp_path / 'runs').glob('*_smoke_ok'))
    assert len(runs) == 1
    manifest = json.loads((runs[0] / 'run_manifest.json').read_text())
    assert manifest['returncode'] == 0
    assert manifest['tag'] == 'smoke_ok'
    assert 'git_sha' in manifest

    rc_fail = run_cli.main([
        'smoke_fail', '--lab-dir', str(tmp_path), '--no-sync', '--',
        sys.executable, '-c', 'import sys; sys.exit(7)',
    ])
    assert rc_fail == 7
