"""Key unit tests for Two-Room swept collisions, geometry, analysis, and runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
import torch

from scripts.research import run as run_cli
from scripts.research.tworoom import analyze
from scripts.research.tworoom import eval as tw_eval
from scripts.research.tworoom import geometry as G
from scripts.train.lewm import load_episode_splits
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

    # Cross-room path at y=180 must be finite and detour through the doorway (y in [41, 57]).
    verts, _, _ = G._visibility_graph()
    assert np.all(G.is_free(verts))
    steps_cross = G.exact_steps_to_goal(np.array([[60.0, 180.0]]), np.array([160.0, 180.0]), speed=2.5)
    straight_linf_steps = 100.0 / 2.5
    assert np.isfinite(steps_cross[0])
    assert straight_linf_steps + 40.0 < steps_cross[0] < 160.0

    # Oracle grid planner solves a cross-room task by following shortest-path waypoints through the doorway.
    cur = np.array([95.0, 90.0], dtype=np.float32)
    goal = np.array([150.0, 90.0], dtype=np.float32)
    solved = False
    for _ in range(4):
        plan, _ = tw_eval._plan_sim_grid(cur, lambda pts: G.exact_steps_to_goal(pts, goal))
        for act in plan:
            cur = G.step_sim(cur[None], act[None])[0]
            if float(np.linalg.norm(cur - goal)) < G.SUCCESS_R:
                solved = True
                break
        if solved:
            break
    assert solved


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

    # _sync_lab must be a no-op when lab_dir points to REPO_ROOT itself.
    run_cli._sync_lab(run_cli.REPO_ROOT, run_cli.REPO_ROOT / 'runs' / 'x', 'x', push=False)


def test_load_episode_splits_list_of_tuples_and_shuffle(tmp_path: Path):
    (tmp_path / 'train_episodes.txt').write_text('0\n1\n')
    (tmp_path / 'val_episodes.txt').write_text('2\n3\n')

    class _DummyDataset:
        def __init__(self):
            # Matches stable_worldmodel Dataset.clip_indices: list of (ep_idx, start) tuples.
            self.clip_indices = [(ep, t) for ep in range(4) for t in range(10)]

        def __len__(self):
            return len(self.clip_indices)

    ds = _DummyDataset()
    gen = torch.Generator().manual_seed(0)
    train_sub, val_sub = load_episode_splits(str(tmp_path), ds, generator=gen)
    assert len(train_sub.indices) == 20
    assert len(val_sub.indices) == 20
    assert set(train_sub.indices).isdisjoint(set(val_sub.indices))
    assert val_sub.indices != sorted(val_sub.indices)

    # Overlapping splits must raise.
    (tmp_path / 'val_episodes.txt').write_text('1\n2\n')
    with pytest.raises(ValueError, match='overlap'):
        load_episode_splits(str(tmp_path), ds)


def test_analyze_collect_layouts_and_empty_error(tmp_path: Path):
    ep = pd.DataFrame({'k': [25, 25], 'solved': [True, False]})
    s0 = tmp_path / 'run_s0'
    for rel in ('row_1', 'runs/r2_sim_lat_cem', 'runs/R/row3'):
        p = s0 / rel
        p.mkdir(parents=True)
        ep.to_parquet(p / 'episodes.parquet', index=False)
    shared = tmp_path / 'shared_v1'
    (shared / 'runs' / 'SH' / 'row4').mkdir(parents=True)
    ep.to_parquet(shared / 'runs' / 'SH' / 'row4' / 'episodes.parquet', index=False)

    df = analyze.collect_per_seed([s0], shared, ks=[25])
    assert sorted(df['row'].tolist()) == [1, 2, 3, 4]
    assert np.allclose(df['success_pct'], 50.0)

    empty = tmp_path / 'empty_s1'
    empty.mkdir()
    with pytest.raises(ValueError, match='No episode logs found'):
        analyze.collect_per_seed([empty], None, ks=[25])


def test_eval_scaler_reference_1nn_and_streaming_grid(tmp_path: Path):
    scaler = tw_eval.ActionScaler(mean=np.array([0.2, -0.2]), scale=np.array([0.5, 0.5]))
    plans = np.zeros((2, 5, 2), dtype=np.float32)
    norm = scaler.env_to_norm(plans)
    assert norm.shape == (2, 10)
    assert np.allclose(norm[:, 0::2], -0.4)
    assert np.allclose(norm[:, 1::2], 0.4)

    class _MockModel:
        def action_encoder(self, a):
            # Collapse 10-d block into a 2-d mean displacement vector.
            return a.reshape(a.size(0), 1, 5, 2).mean(dim=2)

        def predict(self, z, act_emb):
            return z + act_emb

    class _MockLM:
        def __init__(self):
            self.device = torch.device('cpu')
            self.model = _MockModel()
            self.scaler = tw_eval.ActionScaler()

    lm = _MockLM()
    z0 = torch.tensor([0.0, 0.0])
    target = torch.tensor([2.0, -2.0])
    # Depth 2 has 17^2 = 289 leaves; chunk_size=50 forces multiple streaming chunks.
    plan, cost = tw_eval._plan_lewm_grid(
        lm,
        z0,
        lambda z: (z - target[None]).pow(2).sum(dim=-1).numpy(),
        cem_plan=np.zeros((10, 2), dtype=np.float32),
        cem_cost=1e9,
        chunk_size=50,
        n_blocks=2,
    )
    assert plan.shape == (10, 2)
    assert np.isclose(cost, 0.0, atol=1e-6)
    assert np.allclose(plan, np.tile([1.0, -1.0], (10, 1)))

    # Reference 1-NN reader: chunked lookup, tie-breaking (lowest index), save/load + ckpt check, empty batch.
    nodes = np.array([[20.0, 20.0], [40.0, 60.0], [160.0, 180.0]], dtype=np.float64)
    latents = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [10.0, 10.0, 10.0]], dtype=np.float32)
    ckpt_a = tmp_path / 's0' / 'weights.pt'
    ckpt_b = tmp_path / 's1' / 'weights.pt'
    ref = tw_eval.Reference(nodes, latents, device=torch.device('cpu'), chunk_size=2, shortlist=2, ckpt=str(ckpt_a))
    ref_path = tmp_path / 'ref.npz'
    ref.save(ref_path)
    loaded = tw_eval.Reference.load(ref_path, device=torch.device('cpu'), chunk_size=2, expect_ckpt=ckpt_a)
    with pytest.raises(ValueError, match='was built for'):
        tw_eval.Reference.load(ref_path, device=torch.device('cpu'), chunk_size=2, expect_ckpt=ckpt_b)

    queries = torch.tensor([[0.1, 0.0, 0.0], [1.0, 0.0, 0.0], [9.5, 10.2, 10.1]], dtype=torch.float32)
    # [1.0, 0, 0] is equidistant from node 0 and node 1 -> lowest index (0) wins.
    assert loaded.nearest_idx(queries).tolist() == [0, 0, 2]
    assert np.allclose(loaded.predict_xy(queries), [[20.0, 20.0], [20.0, 20.0], [160.0, 180.0]])
    assert loaded.predict_xy(torch.empty((0, 3))).shape == (0, 2)

    with pytest.raises(ValueError, match='empty'):
        tw_eval.Reference(np.empty((0, 2)), np.empty((0, 3)), device=torch.device('cpu'))
    with pytest.raises(ValueError, match='mismatch'):
        tw_eval.Reference(nodes[:2], latents, device=torch.device('cpu'))
