"""Key unit tests for Two-Room swept collisions, geometry, oracles, and runner."""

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
from scripts.research.tworoom import analyze, pilot_val_check
from scripts.research.tworoom import eval as tw_eval
from scripts.research.tworoom import geometry as G
from scripts.research.tworoom import oracles as O
from scripts.train.lewm import load_episode_splits
from stable_worldmodel.envs.two_room import collision as CL


def test_collision_free_wall_door_and_vector_parity():
    g = CL.DEFAULT
    x, y, kind = CL.resolve(g, 50.0, 50.0, 52.5, 52.5)
    assert (x, y, kind) == (52.5, 52.5, CL.FAST)

    x, y, kind = CL.resolve(g, 99.0, 150.0, 130.0, 150.0)
    assert CL.is_legal(g, x, y)
    assert x <= 100.0 + 1e-4
    assert kind != CL.FAST

    x, y, kind = CL.resolve(g, 98.0, 49.0, 126.0, 49.0)
    assert (x, y, kind) == (126.0, 49.0, CL.FAST)

    p1 = np.array(
        [[50.0, 50.0], [99.0, 150.0], [98.0, 49.0], [22.0, 22.0]],
        dtype=np.float32,
    )
    pn = np.array(
        [[52.5, 52.5], [130.0, 150.0], [126.0, 49.0], [5.0, 5.0]],
        dtype=np.float32,
    )
    out, kinds = CL.resolve_np(g, p1, pn)
    for i in range(len(p1)):
        sx, sy, sk = CL.resolve(
            g,
            float(p1[i, 0]),
            float(p1[i, 1]),
            float(pn[i, 0]),
            float(pn[i, 1]),
        )
        assert (float(out[i, 0]), float(out[i, 1]), int(kinds[i])) == (
            sx,
            sy,
            sk,
        )


def test_tworoom_env_swept_collision_and_gpu_renderer_parity():
    env = gym.make('swm/TwoRoom-v1', render_mode='rgb_array')
    env.reset(seed=0)
    u = env.unwrapped
    u._set_state(np.array([99.0, 150.0], dtype=np.float32))
    env.step(np.array([1.0, 0.0], dtype=np.float32))
    pos = u.agent_position.cpu().numpy()
    assert CL.is_legal(u._collision_geom, float(pos[0]), float(pos[1]))
    assert pos[0] <= 100.0 + 1e-4

    # GpuRenderer must match TwoRoomEnv._render_frame bit-for-bit across positions.
    renderer = O.GpuRenderer(device='cpu', chunk=4)
    pts = np.array(
        [[45.3, 60.7], [112.0, 49.0], [175.2, 180.4]], dtype=np.float32
    )
    gpu_chw = renderer.render_chw(pts).numpy()
    for i, pt in enumerate(pts):
        cpu_chw = u._render_frame(agent_pos=torch.as_tensor(pt)).numpy()
        assert np.array_equal(gpu_chw[i], cpu_chw)
    env.close()


def test_geometry_projection_and_exact_steps():
    proj = G.project_free(np.array([[112.0, 150.0], [0.0, 300.0]]))
    assert np.all(G.is_free(proj))

    steps_same = G.exact_steps_to_goal(
        np.array([[40.0, 150.0]]), np.array([65.0, 160.0]), speed=2.5
    )
    assert np.isclose(steps_same[0], 25.0 / 2.5, atol=1e-6)

    steps_zero = G.exact_steps_to_goal(
        np.array([[40.0, 150.0]]), np.array([40.0, 150.0]), speed=2.5
    )
    assert np.isclose(steps_zero[0], 0.0, atol=1e-6)

    verts, _, _ = G._visibility_graph()
    assert np.all(G.is_free(verts))
    steps_cross = G.exact_steps_to_goal(
        np.array([[60.0, 180.0]]), np.array([160.0, 180.0]), speed=2.5
    )
    assert np.isfinite(steps_cross[0])
    assert 100.0 / 2.5 + 40.0 < steps_cross[0] < 160.0

    nodes = G.lattice_2px(2.0)
    cur = np.array([95.0, 90.0], dtype=np.float32)
    goal = np.array([150.0, 90.0], dtype=np.float32)
    node_costs = G.exact_steps_to_goal(nodes, goal)
    tie_costs = G.geodesic_to_goal(nodes, goal, metric='l2')
    solved = False
    for _ in range(4):
        plan, _ = tw_eval._plan_sim_grid(
            cur, nodes, node_costs, tie_costs=tie_costs
        )
        for act in plan:
            cur = G.step_sim(cur[None], act[None])[0]
            if float(np.linalg.norm(cur - goal)) < G.SUCCESS_R:
                solved = True
                break
        if solved:
            break
    assert solved


def test_analyze_table_conditionals_and_ci():
    rows = []
    for seed in range(4):
        base = {
            1: 10.0 + seed,
            2: 12.0 + seed,
            3: 98.0,
            4: 100.0,
            5: 30.0 + seed,
            6: 50.0 + seed,
            7: 70.0 + seed,
            8: 100.0,
        }
        for r, val in base.items():
            rows.append(
                {
                    'seed': seed,
                    'row': r,
                    'k': 200,
                    'n': 250,
                    'solved': int(val),
                    'success_pct': val,
                    'model_free': r in (4, 8),
                }
            )
    summary = analyze.summarize_table(pd.DataFrame(rows), ks=[200])
    assert 'contributions_pp' not in summary

    table = summary['main_table_success_pct']
    assert len(table) == 8
    assert table['1']['200']['n'] == 4
    assert np.isclose(table['1']['200']['mean'], 11.5, atol=1e-9)
    assert table['1']['200']['half'] is not None
    assert table['4']['200']['half'] is None
    assert table['8']['200']['half'] is None

    gap = summary['gap_row8_minus_row1_pp']['200']['mean']
    assert np.isclose(gap, 88.5, atol=1e-9)

    r1 = table['1']['200']['mean']
    r3 = table['3']['200']['mean']
    r7 = table['7']['200']['mean']
    r8 = table['8']['200']['mean']
    assert np.isclose((r3 - r1) + (r7 - r3) + (r8 - r7), gap, atol=1e-9)

    cond = summary['conditional_effects_pp']
    assert np.isclose(
        cond['cost_given_cem_lewm']['200']['mean']
        + cond['search_given_exact_lewm']['200']['mean']
        + (r8 - r7),
        gap,
        atol=1e-9,
    )

    assert analyze.student_ci([])['mean'] is None
    assert analyze.student_ci([42.0])['half'] is None
    md = analyze.format_markdown(summary)
    assert '\u2014' not in md and '\u2013' not in md


def test_unified_runner_manifest_and_exit_code(tmp_path: Path):
    rc_ok = run_cli.main(
        [
            'smoke_ok',
            '--lab-dir',
            str(tmp_path),
            '--no-sync',
            '--',
            sys.executable,
            '-c',
            'print("ok")',
        ]
    )
    assert rc_ok == 0
    runs = list((tmp_path / 'runs').glob('*_smoke_ok'))
    assert len(runs) == 1
    manifest = json.loads((runs[0] / 'run_manifest.json').read_text())
    assert manifest['returncode'] == 0
    assert manifest['tag'] == 'smoke_ok'

    rc_fail = run_cli.main(
        [
            'smoke_fail',
            '--lab-dir',
            str(tmp_path),
            '--no-sync',
            '--',
            sys.executable,
            '-c',
            'import sys; sys.exit(7)',
        ]
    )
    assert rc_fail == 7
    run_cli._sync_lab(
        run_cli.REPO_ROOT, run_cli.REPO_ROOT / 'runs' / 'x', 'x', push=False
    )


def test_load_episode_splits_list_of_tuples_and_shuffle(tmp_path: Path):
    (tmp_path / 'train_episodes.txt').write_text('0\n1\n')
    (tmp_path / 'val_episodes.txt').write_text('2\n3\n')

    class _DummyDataset:
        def __init__(self):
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
    ep.to_parquet(
        shared / 'runs' / 'SH' / 'row4' / 'episodes.parquet', index=False
    )

    df = analyze.collect_per_seed([s0], shared, ks=[25])
    assert sorted(df['row'].tolist()) == [1, 2, 3, 4]
    assert np.allclose(df['success_pct'], 50.0)

    empty = tmp_path / 'empty_s1'
    empty.mkdir()
    with pytest.raises(ValueError, match='No episode logs found'):
        analyze.collect_per_seed([empty], None, ks=[25])


def test_analyze_search_auto_pgd_preflight_and_fallbacks(tmp_path: Path):
    ep_ok = pd.DataFrame({'k': [25, 25], 'solved': [True, True]})
    ep_half = pd.DataFrame({'k': [25, 25], 'solved': [True, False]})
    s0 = tmp_path / 's0'
    shared = tmp_path / 'shared_pgd'
    for r in (1, 2, 3, 5, 6, 7):
        d = s0 / f'row_{r}'
        d.mkdir(parents=True)
        (ep_ok if r in (3, 6) else ep_half).to_parquet(
            d / 'episodes.parquet', index=False
        )
        fb = 12 if r == 5 else (3 if r == 7 else 0)
        (d / 'summary.json').write_text(
            json.dumps(
                {
                    'row': r,
                    'search': 'pgd',
                    'cem_fallbacks': 0,
                    'pgd_fallbacks': fb,
                }
            )
        )
    for r in (4, 8):
        d = shared / f'row_{r}'
        d.mkdir(parents=True)
        ep_ok.to_parquet(d / 'episodes.parquet', index=False)
        (d / 'summary.json').write_text(
            json.dumps(
                {
                    'row': r,
                    'search': 'pgd',
                    'cem_fallbacks': 0,
                    'pgd_fallbacks': 0,
                }
            )
        )

    preflight_path = tmp_path / 'preflight_checks.json'
    preflight_path.write_text(json.dumps({'status': 'pass', 'checks': 5}))

    out_dir = tmp_path / 'report_pgd'
    rc = analyze.main(
        [
            '--roots',
            str(s0),
            '--shared-root',
            str(shared),
            '--ks',
            '25',
            '--preflight-json',
            str(preflight_path),
            '--out-dir',
            str(out_dir),
        ]
    )
    assert rc == 0
    nums = json.loads((out_dir / 'numbers.json').read_text())
    assert 'contributions_pp' not in nums
    assert nums['search'] == 'PGD'
    for r in ('1', '2', '3', '4'):
        assert nums['spec'][r]['search'] == 'PGD'
    for r in ('5', '6', '7', '8'):
        assert nums['spec'][r]['search'] == 'enumeration'
    assert 'cost_given_pgd_lewm' in nums['conditional_effects_pp']
    assert 'cost_given_pgd_sim' in nums['conditional_effects_pp']
    assert nums['preflight'] == {'status': 'pass', 'checks': 5}
    assert nums['fallbacks_by_seed']['0']['5'] == {
        'cem_fallbacks': 0,
        'pgd_fallbacks': 12,
    }
    assert nums['fallbacks_by_seed']['0']['7'] == {
        'cem_fallbacks': 0,
        'pgd_fallbacks': 3,
    }

    # Backwards compatibility: CSV-only defaults to CEM
    out_csv = tmp_path / 'report_csv_default'
    rc_csv = analyze.main(
        [
            '--per-seed-csv',
            str(out_dir / 'per_seed.csv'),
            '--ks',
            '25',
            '--out-dir',
            str(out_csv),
        ]
    )
    assert rc_csv == 0
    nums_csv = json.loads((out_csv / 'numbers.json').read_text())
    assert nums_csv['search'] == 'CEM'
    assert nums_csv['spec']['1']['search'] == 'CEM'
    assert 'cost_given_cem_lewm' in nums_csv['conditional_effects_pp']


def test_eval_scaler_reference_1nn_and_streaming_grid(tmp_path: Path):
    import h5py

    h5_path = tmp_path / 'dummy.h5'
    with h5py.File(h5_path, 'w') as f:
        f['action'] = np.array(
            [[1.0, -1.0], [-1.0, 1.0], [np.nan, np.nan]], dtype=np.float32
        )
    scaler_h5 = O.ActionScaler.from_sources(dataset_path=h5_path)
    assert np.allclose(scaler_h5.mean, [0.0, 0.0])
    assert np.allclose(scaler_h5.scale, [1.0, 1.0])

    scaler = O.ActionScaler(
        mean=np.array([0.2, -0.2]), scale=np.array([0.5, 0.5])
    )
    plans = np.zeros((2, 25, 2), dtype=np.float32)
    norm = scaler.env_to_norm(plans)
    assert norm.shape == (2, 5, 10)
    assert np.allclose(scaler.norm_to_env(norm), plans, atol=1e-6)

    dirs = tw_eval._direction_blocks()
    assert dirs.shape == (17, 5, 2)
    assert np.allclose(dirs[-1, 0], [0.0, 0.0])
    assert np.allclose(np.abs(dirs[:-1, 0]).max(axis=1), 1.0)

    class _MockModel:
        def action_encoder(self, a):
            return a.reshape(a.size(0), 1, 5, 2).mean(dim=2)

        def predict(self, z, act_emb):
            return z + act_emb

    class _MockLM:
        def __init__(self):
            self.device = torch.device('cpu')
            self.model = _MockModel()
            self.scaler = O.ActionScaler()

        def rollout_latents(self, z0, blocks_norm):
            b, h, _ = blocks_norm.shape
            ae = self.model.action_encoder(
                blocks_norm.reshape(b * h, 1, -1)
            ).reshape(b, h, -1)
            z = z0.view(1, 1, -1).expand(b, 1, -1)
            for t in range(h):
                z = self.model.predict(z, ae[:, t : t + 1])
            return z[:, 0]

    lm = _MockLM()
    z0 = torch.tensor([0.0, 0.0])
    target = torch.tensor([2.0, -2.0])
    plan, cost, used_fb = tw_eval._plan_lewm_grid(
        lm,
        z0,
        leaf_cost_fn=lambda zl: (zl - target[None]).pow(2).sum(-1).double(),
        exact_cost_fn=lambda pn: (
            (lm.rollout_latents(z0, pn) - target[None]).pow(2).sum(-1).double()
        ),
        cem_plan_env=np.zeros((10, 2), dtype=np.float32),
        cem_cost=1e9,
        chunk_size=50,
        n_blocks=2,
        top_m=8,
    )
    assert not used_fb
    assert plan.shape == (10, 2)
    assert np.isclose(cost, 0.0, atol=1e-6)
    assert np.allclose(plan, np.tile([1.0, -1.0], (10, 1)))

    nodes = np.array(
        [[20.0, 20.0], [40.0, 60.0], [160.0, 180.0]], dtype=np.float64
    )
    latents = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [10.0, 10.0, 10.0]],
        dtype=np.float32,
    )
    ckpt_a = tmp_path / 's0' / 'weights.pt'
    ckpt_b = tmp_path / 's1' / 'weights.pt'
    ref = O.Reference(
        nodes,
        latents,
        device=torch.device('cpu'),
        chunk_size=2,
        shortlist=2,
        ckpt=str(ckpt_a),
    )
    ref_path = tmp_path / 'ref.npz'
    ref.save(ref_path)
    loaded = O.Reference.load(
        ref_path, device=torch.device('cpu'), chunk_size=2, expect_ckpt=ckpt_a
    )
    with pytest.raises(ValueError, match='was built for'):
        O.Reference.load(
            ref_path,
            device=torch.device('cpu'),
            chunk_size=2,
            expect_ckpt=ckpt_b,
        )

    queries = torch.tensor(
        [[0.1, 0.0, 0.0], [1.0, 0.0, 0.0], [9.5, 10.2, 10.1]],
        dtype=torch.float32,
    )
    assert loaded.nearest_idx(queries).tolist() == [0, 0, 2]
    assert np.allclose(
        loaded.predict_xy(queries),
        [[20.0, 20.0], [20.0, 20.0], [160.0, 180.0]],
    )
    assert loaded.predict_xy(torch.empty((0, 3))).shape == (0, 2)


def test_action_scaler_bounds_zero_autograd_and_require_stats(tmp_path: Path):
    """ActionScaler bounds, zero_norm_block, norm_to_env_tensor, require_stats."""
    scaler = O.ActionScaler(
        mean=np.array([-0.00020, -0.02185]),
        scale=np.array([0.86784, 0.87045]),
    )
    low_t, high_t = scaler.bounds_tensors('cpu')
    assert low_t.shape == (10,)
    assert high_t.shape == (10,)
    assert np.allclose(low_t[:2].numpy(), [-1.15205, -1.12373], atol=1e-4)
    assert np.allclose(high_t[:2].numpy(), [1.15251, 1.17394], atol=1e-4)
    assert torch.equal(low_t, low_t[:2].repeat(5))
    assert torch.equal(high_t, high_t[:2].repeat(5))

    zblock = scaler.zero_norm_block('cpu')
    assert zblock.shape == (5, 10)
    expected_z = torch.as_tensor(
        scaler.env_to_norm(np.zeros((1, 25, 2), dtype=np.float32), n_blocks=5)[
            0
        ]
    )
    torch.testing.assert_close(zblock, expected_z)
    assert np.allclose(zblock[0, :2].numpy(), [0.00023, 0.02510], atol=1e-4)

    plans_norm = torch.randn(
        (2, 5, 10), dtype=torch.float32, requires_grad=True
    )
    plans_env = scaler.norm_to_env_tensor(plans_norm)
    assert plans_env.shape == (2, 25, 2)
    assert np.allclose(
        plans_env.detach().numpy(), scaler.norm_to_env(plans_norm), atol=1e-6
    )
    plans_env.sum().backward()
    assert plans_norm.grad is not None
    assert torch.isfinite(plans_norm.grad).all()
    expected_grad = torch.tensor(scaler.scale, dtype=torch.float32).repeat(5)
    torch.testing.assert_close(
        plans_norm.grad, expected_grad.view(1, 1, 10).expand_as(plans_norm)
    )

    with pytest.raises(ValueError, match='Action statistics required'):
        O.ActionScaler.from_sources(
            cache_path=tmp_path / 'missing_stats.json', require_stats=True
        )

    cache_file = tmp_path / 'action_stats.json'
    cache_file.write_text(
        json.dumps({'mean': [0.1, -0.1], 'scale': [0.5, 0.5]}) + '\n'
    )
    loaded_sc = O.ActionScaler.from_sources(
        cache_path=cache_file, require_stats=True
    )
    assert np.allclose(loaded_sc.mean, [0.1, -0.1])
    assert np.allclose(loaded_sc.scale, [0.5, 0.5])


def test_diff_step_and_rollout_pushout_gradients():
    """diff_step_pushout and diff_rollout_pushout have finite grads at d2 == 0."""
    # Free step matches G.step_sim.
    p_free = torch.tensor([[50.0, 50.0]], dtype=torch.float32)
    a_free = torch.tensor([[0.6, -0.4]], dtype=torch.float32)
    nxt_diff = O.diff_step_pushout(p_free, a_free).numpy()
    nxt_sim = G.step_sim(p_free.numpy(), a_free.numpy())
    assert np.allclose(nxt_diff, nxt_sim, atol=1e-5)

    # Points landing strictly inside the wall rect (d2 == 0) and on corners.
    p_bad = torch.tensor(
        [
            [112.0, 150.0],  # strictly inside wall rect
            [107.0, 63.0],  # exact wall corner
            [117.0, 210.0],  # exact opposite wall corner
            [5.0, 215.0],  # outside [21, 203] frame bounds
            [104.0, 150.0],  # within radius r of wall face
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    a_zero = torch.zeros_like(p_bad, requires_grad=True)
    out = O.diff_step_pushout(p_bad, a_zero)
    assert torch.isfinite(out).all()
    assert np.all(G.is_free(out.detach().numpy()))
    out.sum().backward()
    assert p_bad.grad is not None and torch.isfinite(p_bad.grad).all()
    assert a_zero.grad is not None and torch.isfinite(a_zero.grad).all()

    # Rollout across 25 steps including wall interior crossing.
    p0 = torch.tensor([[98.0, 150.0], [45.0, 45.0]], dtype=torch.float32)
    acts = torch.zeros((2, 25, 2), dtype=torch.float32)
    acts[0, :, 0] = 1.0  # drives straight into wall at x=107..117
    acts[1, :, 1] = 0.5
    acts.requires_grad_(True)

    traj = O.diff_rollout_pushout(p0, acts)
    assert traj.shape == (2, 26, 2)
    assert torch.isfinite(traj).all()
    traj[:, -1].pow(2).sum().backward()
    assert acts.grad is not None
    assert torch.isfinite(acts.grad).all()
    assert acts.grad.abs().sum() > 0


def test_gpu_renderer_ste_forward_and_backward():
    """STE renderer matches render_chw uint8 bit-for-bit and backprops xy."""
    renderer = O.GpuRenderer(device='cpu', chunk=2)
    xy = torch.tensor(
        [[45.3, 60.7], [112.0, 49.0], [175.2, 180.4]],
        dtype=torch.float32,
        requires_grad=True,
    )
    ste = renderer.render_chw_ste(xy)
    ref_u8 = renderer.render_chw(xy.detach())

    assert ste.dtype == torch.float32
    assert ste.shape == (3, 3, 224, 224)
    assert torch.equal(ste.detach().to(torch.uint8), ref_u8)
    assert torch.equal(ste.detach(), ref_u8.to(torch.float32))

    # Spatially varying weight ensures non-zero gradient w.r.t. (x, y).
    gx = torch.linspace(-1.0, 1.0, 224).view(1, 1, 1, 224)
    gy = torch.linspace(-1.0, 1.0, 224).view(1, 1, 224, 1)
    loss = (ste * (gx + 2.0 * gy)).sum()
    loss.backward()

    assert xy.grad is not None
    assert torch.isfinite(xy.grad).all()
    assert (xy.grad.abs().sum(dim=-1) > 0).all()


def test_soft_knn_cost_and_nn_dist2_fp32():
    """nn_dist2_fp32 clamps negative rounding errors and soft_knn_cost flows grad."""
    ref_lat = torch.tensor(
        [[1000.0, 1000.0, 1000.0], [1002.0, 1000.0, 1000.0]],
        dtype=torch.float32,
    )
    z_dup = ref_lat.clone().detach().requires_grad_(True)
    d2 = O.nn_dist2_fp32(z_dup, ref_lat)
    assert d2.shape == (2, 2)
    assert (d2 >= 0.0).all()
    assert torch.allclose(torch.diag(d2), torch.zeros(2), atol=1e-4)

    ref_vals = torch.tensor([1.0, 10.0], dtype=torch.float32)
    z_q = torch.tensor(
        [[1000.5, 1000.0, 1000.0], [1001.5, 1000.0, 1000.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    cost, min_d2 = O.soft_knn_cost(z_q, ref_lat, ref_vals, tau=8.0)
    assert cost.shape == (2,)
    assert min_d2.shape == (2,)
    assert (min_d2 >= 0.0).all()

    manual_d2 = ((z_q.detach()[:, None, :] - ref_lat[None]) ** 2).sum(-1)
    manual_w = torch.softmax(-manual_d2 / 8.0, dim=-1)
    manual_cost = (manual_w * ref_vals[None]).sum(-1)
    torch.testing.assert_close(
        cost.detach(), manual_cost, atol=1e-3, rtol=1e-4
    )

    cost.sum().backward()
    assert z_q.grad is not None
    assert torch.isfinite(z_q.grad).all()
    assert z_q.grad.abs().sum() > 0


def test_build_steps_grid_2px_and_bilinear_lookup():
    """92x92 grid is finite on wall corners and bilinear_2px_lookup is exact."""
    goal_eff = G.project_free(np.array([160.0, 160.0], dtype=np.float32))
    grid = O.build_steps_grid_2px(goal_eff, device='cpu')
    assert grid.shape == (92, 92)
    assert grid.dtype == torch.float32
    assert torch.isfinite(grid).all()

    corners = torch.tensor(
        [[21.0, 21.0], [23.0, 25.0], [203.0, 203.0]], dtype=torch.float32
    )
    vals_c = O.bilinear_2px_lookup(grid, corners)
    expected_c = torch.stack([grid[0, 0], grid[1, 2], grid[91, 91]])
    torch.testing.assert_close(vals_c, expected_c, atol=1e-5, rtol=1e-5)

    midpoint = torch.tensor([[22.0, 24.0]], dtype=torch.float32)
    val_m = O.bilinear_2px_lookup(grid, midpoint)
    expected_m = 0.25 * (grid[0, 1] + grid[1, 1] + grid[0, 2] + grid[1, 2])
    torch.testing.assert_close(val_m[0], expected_m, atol=1e-5, rtol=1e-5)

    xy = torch.tensor(
        [[60.5, 81.3], [150.2, 120.7]], dtype=torch.float32, requires_grad=True
    )
    val_grad = O.bilinear_2px_lookup(grid, xy)
    val_grad.sum().backward()
    assert xy.grad is not None
    assert torch.isfinite(xy.grad).all()
    assert (xy.grad.abs().sum(dim=-1) > 0).all()


class _FakeTwoRoomLeWM(torch.nn.Module):
    """Minimal differentiable LeWM stand-in for Two-Room eval.py tests."""

    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))

    def encode(self, info: dict) -> dict:
        pix = info['pixels']
        emb = (
            torch.zeros(
                (pix.shape[0], pix.shape[1], 2),
                dtype=torch.float32,
                device=pix.device,
            )
            + self.bias * 0.0
        )
        info['emb'] = emb
        return info

    def action_encoder(self, plans: torch.Tensor) -> torch.Tensor:
        return plans.reshape(plans.shape[0], plans.shape[1], 5, 2).mean(dim=2)

    def predict(self, z: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        return z + act_emb


def test_row7_hard_1nn_fallback_parity(tmp_path: Path, monkeypatch):
    """Row 7 triggers fallback iff pgd_hard_1nn_cost < grid_hard_1nn_cost."""
    monkeypatch.setattr(
        tw_eval, 'load_pretrained', lambda _: _FakeTwoRoomLeWM()
    )
    # Restrict 17 grid blocks to 3 horizontal blocks (3^5 = 243 leaves) so grid
    # reaches [m, 0] for integer m in [-5, 5] while PGD can move in y as well.
    monkeypatch.setattr(
        tw_eval,
        '_direction_blocks',
        lambda n_dirs=16: np.repeat(
            np.array([[[1.0, 0.0]], [[-1.0, 0.0]], [[0.0, 0.0]]], np.float32),
            5,
            axis=1,
        ),
    )

    ckpt_path = tmp_path / 'dummy.pt'
    ckpt_path.write_text('stub')
    tasks_path = tmp_path / 'tasks.parquet'
    pd.DataFrame(
        [
            {
                'task_id': 0,
                'start_id': 0,
                'k': 1,  # budget = 2 steps -> exactly 1 planning call
                'start_x': 80.0,
                'start_y': 40.0,
                'goal_x': 40.0,
                'goal_y': 40.0,
            }
        ]
    ).to_parquet(tasks_path, index=False)

    # Case A: PGD reaches [0.0, 3.0] (steps=0.0) while all grid leaves stay on
    # y=0 where steps=56.0 -> pgd_hard_1nn_cost (0.0) < grid_hard_1nn_cost (56.0).
    nodes_a = np.array([[40.0, 40.0], [180.0, 180.0]], dtype=np.float64)
    lat_a = np.array([[0.0, 3.0], [0.0, 0.0]], dtype=np.float32)
    ref_a = tmp_path / 'ref_a.npz'
    O.Reference(
        nodes_a, lat_a, device=torch.device('cpu'), ckpt=str(ckpt_path)
    ).save(ref_a)

    out_a = tmp_path / 'out_a'
    rc_a = tw_eval.main(
        [
            '--row',
            '7',
            '--search',
            'pgd',
            '--tasks',
            str(tasks_path),
            '--ckpt',
            str(ckpt_path),
            '--ref',
            str(ref_a),
            '--action-mean',
            '0.0',
            '0.0',
            '--action-scale',
            '1.0',
            '1.0',
            '--out-dir',
            str(out_a),
            '--device',
            'cpu',
        ]
    )
    assert rc_a == 0
    ep_a = pd.read_parquet(out_a / 'row_7' / 'episodes.parquet')
    pl_a = pd.read_parquet(out_a / 'row_7' / 'plannings.parquet')
    assert int(ep_a['pgd_fallbacks'].iloc[0]) == 1
    assert int(ep_a['cem_fallbacks'].iloc[0]) == 0
    assert bool(pl_a['fallback_used'].iloc[0]) is True
    assert np.isclose(pl_a['pred_x'].iloc[0], 40.0)
    assert np.isclose(pl_a['pred_y'].iloc[0], 40.0)

    # Case B: J_soft(PGD) < J_soft(grid), but pgd_hard_1nn_cost >= grid_hard_1nn_cost.
    # [2.0, 0.0] is grid-reachable and has hard 1-NN steps=0.0, surrounded by
    # 10 high-cost decoys at [2.01, 0.0] (steps=56.0) making its J_soft ~ 50.9.
    # [0.0, 4.0] has steps=10.0 and J_soft ~ 10.0 (< 50.9), so PGD picks [0.0, 4.0]
    # with pgd_hard_1nn_cost=10.0 >= grid_hard_1nn_cost=0.0 -> NO fallback.
    nodes_b = np.array(
        [
            [40.0, 40.0],
            *([[180.0, 180.0]] * 10),
            [65.0, 40.0],
        ],
        dtype=np.float64,
    )
    lat_b = np.array(
        [
            [2.0, 0.0],
            *([[2.01, 0.0]] * 10),
            [0.0, 4.0],
        ],
        dtype=np.float32,
    )
    ref_b = tmp_path / 'ref_b.npz'
    O.Reference(
        nodes_b, lat_b, device=torch.device('cpu'), ckpt=str(ckpt_path)
    ).save(ref_b)

    out_b = tmp_path / 'out_b'
    rc_b = tw_eval.main(
        [
            '--row',
            '7',
            '--search',
            'pgd',
            '--tasks',
            str(tasks_path),
            '--ckpt',
            str(ckpt_path),
            '--ref',
            str(ref_b),
            '--action-mean',
            '0.0',
            '0.0',
            '--action-scale',
            '1.0',
            '1.0',
            '--out-dir',
            str(out_b),
            '--device',
            'cpu',
        ]
    )
    assert rc_b == 0
    ep_b = pd.read_parquet(out_b / 'row_7' / 'episodes.parquet')
    pl_b = pd.read_parquet(out_b / 'row_7' / 'plannings.parquet')
    assert int(ep_b['pgd_fallbacks'].iloc[0]) == 0
    assert int(ep_b['cem_fallbacks'].iloc[0]) == 0
    assert bool(pl_b['fallback_used'].iloc[0]) is False
    assert np.isclose(pl_b['pred_x'].iloc[0], 40.0)
    assert np.isclose(pl_b['pred_y'].iloc[0], 40.0)


def test_full_trajectory_logging_and_solved_at_t0(tmp_path: Path, monkeypatch):
    """100% episode logging produces steps, plannings, episodes, and summary."""
    tasks_path = tmp_path / 'tasks.parquet'
    pd.DataFrame(
        [
            # Episode 0: solved_at_t0 (distance < 16.0).
            {
                'task_id': 10,
                'start_id': 0,
                'k': 25,
                'start_x': 40.0,
                'start_y': 40.0,
                'goal_x': 43.0,
                'goal_y': 44.0,
            },
            # Episode 1: multi-step episode.
            {
                'task_id': 11,
                'start_id': 1,
                'k': 25,
                'start_x': 40.0,
                'start_y': 40.0,
                'goal_x': 85.0,
                'goal_y': 40.0,
            },
        ]
    ).to_parquet(tasks_path, index=False)

    # Row 4 requires explicit action statistics when no dataset/cache exists.
    with pytest.raises(ValueError, match='Action statistics required'):
        tw_eval.main(
            [
                '--row',
                '4',
                '--search',
                'pgd',
                '--tasks',
                str(tasks_path),
                '--out-dir',
                str(tmp_path / 'missing_stats'),
                '--device',
                'cpu',
            ]
        )

    out_r4 = tmp_path / 'out_r4'
    rc_r4 = tw_eval.main(
        [
            '--row',
            '4',
            '--search',
            'pgd',
            '--tasks',
            str(tasks_path),
            '--action-mean',
            '0.0',
            '0.0',
            '--action-scale',
            '1.0',
            '1.0',
            '--out-dir',
            str(out_r4),
            '--device',
            'cpu',
        ]
    )
    assert rc_r4 == 0

    row4_dir = out_r4 / 'row_4'
    ep = pd.read_parquet(row4_dir / 'episodes.parquet')
    steps = pd.read_parquet(row4_dir / 'steps.parquet')
    plans = pd.read_parquet(row4_dir / 'plannings.parquet')
    summary = json.loads((row4_dir / 'summary.json').read_text())

    assert len(ep) == 2
    assert set(ep['task_id']) == {10, 11}
    assert (ep['cem_fallbacks'] == 0).all()
    assert (ep['pgd_fallbacks'] == 0).all()
    assert np.isnan(ep['mean_nn_dist2']).all()
    assert np.isnan(ep['max_nn_dist2']).all()

    ep0 = ep[ep['task_id'] == 10].iloc[0]
    assert bool(ep0['solved']) is True
    assert int(ep0['solved_step']) == 0
    assert int(ep0['n_plannings']) == 0

    expected_step_cols = [
        'task_id',
        'start_id',
        'k',
        'row',
        't',
        'planning_idx',
        'x',
        'y',
    ]
    assert list(steps.columns) == expected_step_cols
    assert set(steps['task_id']) == {10, 11}
    s0 = steps[steps['task_id'] == 10]
    assert len(s0) == 1
    assert int(s0['t'].iloc[0]) == 0
    assert int(s0['planning_idx'].iloc[0]) == -1
    assert np.isclose(s0['x'].iloc[0], 40.0)
    assert np.isclose(s0['y'].iloc[0], 40.0)

    s1 = steps[steps['task_id'] == 11].sort_values('t')
    assert int(s1['t'].iloc[0]) == 0
    assert int(s1['planning_idx'].iloc[0]) == -1
    assert (s1['t'].iloc[1:].to_numpy() == np.arange(1, len(s1))).all()
    assert (s1['planning_idx'].iloc[1:] >= 0).all()

    expected_plan_cols = [
        'task_id',
        'start_id',
        'k',
        'row',
        'planning_idx',
        'env_step_start',
        'agent_x',
        'agent_y',
        'plan',
        'planner_cost',
        'pred_x',
        'pred_y',
        'fallback_used',
        'nn_dist2',
    ]
    assert list(plans.columns) == expected_plan_cols
    assert len(plans) >= 1
    assert set(plans['task_id']) == {11}
    assert all(len(p) == 50 for p in plans['plan'])
    assert np.isfinite(plans['pred_x']).all()
    assert np.isfinite(plans['pred_y']).all()
    assert np.isnan(plans['nn_dist2']).all()

    assert summary['row'] == 4
    assert summary['search'] == 'pgd'
    assert summary['cem_fallbacks'] == 0
    assert summary['pgd_fallbacks'] == 0
    assert summary['search_seed'] == 0
    assert isinstance(summary['pgd_config'], dict)
    assert '25' in summary['by_k']

    # Edge case: all tasks solved_at_t0 -> typed empty plannings.parquet.
    t0_only = tmp_path / 't0_only.parquet'
    pd.DataFrame(
        [
            {
                'task_id': 99,
                'start_id': 0,
                'k': 25,
                'start_x': 40.0,
                'start_y': 40.0,
                'goal_x': 41.0,
                'goal_y': 41.0,
            }
        ]
    ).to_parquet(t0_only, index=False)
    out_empty_plans = tmp_path / 'out_empty_plans'
    assert (
        tw_eval.main(
            [
                '--row',
                '4',
                '--search',
                'pgd',
                '--tasks',
                str(t0_only),
                '--action-mean',
                '0.0',
                '0.0',
                '--action-scale',
                '1.0',
                '1.0',
                '--out-dir',
                str(out_empty_plans),
                '--device',
                'cpu',
            ]
        )
        == 0
    )
    empty_pl = pd.read_parquet(out_empty_plans / 'row_4' / 'plannings.parquet')
    assert list(empty_pl.columns) == expected_plan_cols
    assert len(empty_pl) == 0

    # Row 3 PGD logs finite nn_dist2 in plannings and mean/max in episodes.
    monkeypatch.setattr(
        tw_eval, 'load_pretrained', lambda _: _FakeTwoRoomLeWM()
    )
    ckpt_path = tmp_path / 'dummy_r3.pt'
    ckpt_path.write_text('stub')
    ref_path = tmp_path / 'ref_r3.npz'
    O.Reference(
        np.array([[40.0, 40.0], [85.0, 40.0]], dtype=np.float64),
        np.array([[0.0, 0.0], [3.0, 0.0]], dtype=np.float32),
        device=torch.device('cpu'),
        ckpt=str(ckpt_path),
    ).save(ref_path)
    out_r3 = tmp_path / 'out_r3'
    assert (
        tw_eval.main(
            [
                '--row',
                '3',
                '--search',
                'pgd',
                '--tasks',
                str(tasks_path),
                '--ckpt',
                str(ckpt_path),
                '--ref',
                str(ref_path),
                '--action-mean',
                '0.0',
                '0.0',
                '--action-scale',
                '1.0',
                '1.0',
                '--out-dir',
                str(out_r3),
                '--device',
                'cpu',
            ]
        )
        == 0
    )
    ep_r3 = pd.read_parquet(out_r3 / 'row_3' / 'episodes.parquet')
    pl_r3 = pd.read_parquet(out_r3 / 'row_3' / 'plannings.parquet')
    ep_r3_t0 = ep_r3[ep_r3['task_id'] == 10].iloc[0]
    ep_r3_ms = ep_r3[ep_r3['task_id'] == 11].iloc[0]
    assert np.isnan(ep_r3_t0['mean_nn_dist2'])
    assert np.isnan(ep_r3_t0['max_nn_dist2'])
    assert (
        np.isfinite(ep_r3_ms['mean_nn_dist2'])
        and ep_r3_ms['mean_nn_dist2'] >= 0.0
    )
    assert ep_r3_ms['max_nn_dist2'] >= ep_r3_ms['mean_nn_dist2']
    assert np.isfinite(pl_r3['nn_dist2']).all()
    assert (pl_r3['nn_dist2'] >= 0.0).all()

    # Row 8 default --search cem keeps pgd_fallbacks == 0 and logs trajectories.
    out_r8 = tmp_path / 'out_r8'
    assert (
        tw_eval.main(
            [
                '--row',
                '8',
                '--tasks',
                str(tasks_path),
                '--out-dir',
                str(out_r8),
                '--device',
                'cpu',
            ]
        )
        == 0
    )
    ep_r8 = pd.read_parquet(out_r8 / 'row_8' / 'episodes.parquet')
    summary_r8 = json.loads((out_r8 / 'row_8' / 'summary.json').read_text())
    assert summary_r8['search'] == 'cem'
    assert summary_r8['pgd_fallbacks'] == 0
    assert (ep_r8['pgd_fallbacks'] == 0).all()


class _CentroidLeWM(torch.nn.Module):
    """Differentiable stand-in mapping red agent frames to 2D (x, y) latents."""

    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
        y = torch.arange(224, dtype=torch.float32)
        x = torch.arange(224, dtype=torch.float32)
        gy, gx = torch.meshgrid(y, x, indexing='ij')
        self.register_buffer('gx', gx, persistent=False)
        self.register_buffer('gy', gy, persistent=False)
        self.register_buffer(
            'mean',
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(
                1, 1, 3, 1, 1
            ),
            persistent=False,
        )
        self.register_buffer(
            'std',
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(
                1, 1, 3, 1, 1
            ),
            persistent=False,
        )

    def encode(self, info: dict) -> dict:
        pix = info['pixels'].float()
        rgb = pix * self.std + self.mean
        # Agent dot is pure red (R > G); background, door, and walls have R == G.
        w = (rgb[:, :, 0] - rgb[:, :, 1]).clamp(min=0.0) + 1e-8
        denom = w.sum(dim=(-2, -1))
        cx = (w * self.gx).sum(dim=(-2, -1)) / denom
        cy = (w * self.gy).sum(dim=(-2, -1)) / denom
        info['emb'] = torch.stack([cx, cy], dim=-1) + self.bias * 0.0
        return info

    def action_encoder(self, plans: torch.Tensor) -> torch.Tensor:
        # Sum of 5 actions * G.SPEED (2.5 px/step) matches free-space block delta.
        return G.SPEED * plans.reshape(
            plans.shape[0], plans.shape[1], 5, 2
        ).sum(dim=2)

    def predict(self, z: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        return z + act_emb


class _AsymmetricQuasiLeWM(_CentroidLeWM):
    """Differentiable stand-in with an asymmetric directed quasimetric cost."""

    def __init__(self) -> None:
        super().__init__()
        self.raw_alpha = torch.nn.Parameter(
            torch.tensor(-1.0, dtype=torch.float32)
        )
        self.cost_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def latent_cost(
        self, z_source: torch.Tensor, z_target: torch.Tensor
    ) -> torch.Tensor:
        self.cost_calls.append((tuple(z_source.shape), tuple(z_target.shape)))
        zt = (
            z_target.unsqueeze(0)
            if (z_target.dim() == 1 and z_source.dim() > 1)
            else z_target
        )
        under = (zt.float() - z_source.float()).clamp(min=0.0).sum(dim=-1)
        over = (z_source.float() - zt.float()).clamp(min=0.0).sum(dim=-1)
        return under + 10.0 * over + self.raw_alpha.float() * 0.0


def test_eval_bit_exact_standard_model_without_latent_cost(
    tmp_path: Path, monkeypatch
):
    """Models without latent_cost preserve 100% bit-exact MSE/L2 behavior."""
    monkeypatch.setattr(tw_eval, 'load_pretrained', lambda _: _CentroidLeWM())
    ckpt_path = tmp_path / 'std_lewm.pt'
    ckpt_path.write_text('stub')

    scaler = O.ActionScaler()
    lm = tw_eval.LeWMEvaluator(ckpt_path, scaler=scaler, device='cpu')
    assert lm.has_latent_cost is False

    z_s = torch.tensor([[1.0, 2.0], [4.0, -1.0]], dtype=torch.float32)
    z_g = torch.tensor([2.0, 0.5], dtype=torch.float32)
    expected_l2 = (z_s - z_g[None]).pow(2).sum(dim=-1)
    assert torch.equal(lm.latent_cost(z_s, z_g), expected_l2)
    assert torch.equal(lm.latent_cost(z_s, z_g[None]), expected_l2)

    renderer = O.GpuRenderer(device='cpu', chunk=4)
    pos = np.array([50.0, 50.0], dtype=np.float32)
    goal_xy = np.array([75.0, 60.0], dtype=np.float32)
    z0 = lm.encode_one(renderer.render_chw(pos)[0])
    z_goal = lm.encode_one(renderer.render_chw(goal_xy)[0])

    gen = torch.Generator().manual_seed(7)
    cand_norm = torch.randn((8, 5, 10), generator=gen, dtype=torch.float32)

    # Row 1 CEM cost must match goal_mse_exact bit-for-bit.
    cost_r1 = tw_eval._make_cem_cost_fn(
        1, pos, goal_xy, z0, z_goal, lm, None, None, renderer
    )
    clipped = scaler.clip_norm(cand_norm)
    expected_r1 = lm.goal_mse_exact(z0, lm.rollout_all(z0, clipped), z_goal)
    assert torch.equal(cost_r1(cand_norm), expected_r1)

    # Row 2 CEM cost must match (z_end - z_goal[None]).pow(2).sum(-1) bit-for-bit.
    cost_r2 = tw_eval._make_cem_cost_fn(
        2, pos, goal_xy, z0, z_goal, lm, None, None, renderer
    )
    plans_env = scaler.norm_to_env(cand_norm)
    end_xy = G.rollout_sim(
        np.broadcast_to(pos.reshape(1, 2), (len(plans_env), 2)), plans_env
    )[:, -1]
    z_end_sim = lm.encode_chw(renderer.render_chw(end_xy), batch=len(end_xy))
    expected_r2 = (z_end_sim - z_goal[None]).pow(2).sum(dim=-1)
    assert torch.equal(cost_r2(cand_norm), expected_r2)

    # Row 5 leaf and exact rerank functions match standard L2 / cost_fn.double().
    leaf_fn, exact_fn = tw_eval._make_grid_cost_fns(
        False, z0, z_goal, lm, None, None, cost_r1
    )
    expected_leaf = (z_s - z_goal[None]).pow(2).sum(-1)
    assert torch.equal(leaf_fn(z_s), expected_leaf)
    assert torch.equal(exact_fn(cand_norm), expected_r1.double())

    # PGD Row 1 and Row 2 costs match standard GoalMSE / squared L2 bit-for-bit.
    cand_pgd = cand_norm[None].clone().requires_grad_(True)
    r1_pgd = tw_eval._Row1PGDCost(lm, z0, z_goal).get_cost({}, cand_pgd)
    preds_diff = lm.rollout_all_diff(z0, cand_pgd[0])
    pe = torch.cat(
        [z0.reshape(1, -1).expand(len(cand_norm), -1)[:, None], preds_diff],
        dim=1,
    )[None]
    expected_r1_pgd = lm._goal_mse(
        {'predicted_emb': pe, 'goal_emb': z_goal.reshape(1, 1, -1)}
    )
    assert torch.equal(r1_pgd.detach(), expected_r1_pgd.detach())


def test_eval_asymmetric_latent_cost_rows_1_2_5_6_and_fallback_scale(
    tmp_path: Path, monkeypatch
):
    """Rows 1, 2, 5, 6 evaluate directed latent_cost(candidate, goal)."""
    holder: dict[str, _AsymmetricQuasiLeWM] = {}

    def _make_model(_path: str) -> _AsymmetricQuasiLeWM:
        m = _AsymmetricQuasiLeWM()
        holder['model'] = m
        return m

    monkeypatch.setattr(tw_eval, 'load_pretrained', _make_model)

    ckpt_path = tmp_path / 'vg_dummy.pt'
    ckpt_path.write_text('stub')
    renderer = O.GpuRenderer(device='cpu', chunk=4)
    scaler = O.ActionScaler()
    lm = tw_eval.LeWMEvaluator(ckpt_path, scaler=scaler, device='cpu')
    assert lm.has_latent_cost is True

    # Start (60, 40) -> Goal (60, 80), dist = 40 px > 16 px.
    start_xy = np.array([60.0, 40.0], dtype=np.float32)
    goal_xy = np.array([60.0, 80.0], dtype=np.float32)
    z0 = lm.encode_one(renderer.render_chw(start_xy)[0])
    z_goal = lm.encode_one(renderer.render_chw(goal_xy)[0])

    # Node A undershoots z_goal by 10 (d(A, g)=10, d(g, A)=100, L2^2=100).
    # Node B overshoots z_goal by 4  (d(B, g)=40, d(g, B)=4,   L2^2=16).
    # Only directed latent_cost(candidate, goal) selects Node A!
    nodes = np.array([[60.0, 60.0], [60.0, 85.0]], dtype=np.float64)
    latents = torch.stack(
        [
            z_goal + torch.tensor([0.0, -10.0]),
            z_goal + torch.tensor([0.0, 4.0]),
        ],
        dim=0,
    ).numpy()
    ref_path = tmp_path / 'ref_asym.npz'
    O.Reference(
        nodes, latents, device=torch.device('cpu'), ckpt=str(ckpt_path)
    ).save(ref_path)

    tasks_path = tmp_path / 'tasks_asym.parquet'
    pd.DataFrame(
        [
            {
                'task_id': 0,
                'start_id': 0,
                'k': 1,  # budget = 2 steps -> single planning call
                'start_x': 60.0,
                'start_y': 40.0,
                'goal_x': 60.0,
                'goal_y': 80.0,
            }
        ]
    ).to_parquet(tasks_path, index=False)

    # 1) Row 6: verify candidate -> goal order (ref.latents first, z_goal second).
    out_r6 = tmp_path / 'out_r6'
    assert (
        tw_eval.main(
            [
                '--row',
                '6',
                '--tasks',
                str(tasks_path),
                '--ckpt',
                str(ckpt_path),
                '--ref',
                str(ref_path),
                '--action-mean',
                '0.0',
                '0.0',
                '--action-scale',
                '1.0',
                '1.0',
                '--out-dir',
                str(out_r6),
                '--device',
                'cpu',
            ]
        )
        == 0
    )
    pl_r6 = pd.read_parquet(out_r6 / 'row_6' / 'plannings.parquet')
    assert holder['model'].cost_calls == [((2, 2), (2,))]
    assert np.isclose(pl_r6['pred_x'].iloc[0], 60.0, atol=1e-4)
    assert np.isclose(pl_r6['pred_y'].iloc[0], 60.0, atol=1e-4)
    assert np.isclose(pl_r6['planner_cost'].iloc[0], 10.0, atol=1e-4)

    # 2) Row 1 & Row 2 CEM + PGD cost functions: verify directed cost & grads.
    # Plan A moves +25 px in y -> lands at y=65 (undershoots 80 by ~15 -> d ~ 15).
    # Plan B moves +44 px in y -> lands at y=84 (overshoots 80 by ~4  -> d ~ 40,
    # whereas L2^2 is ~16 < ~225 and reversed d(g, B) is ~4 < ~150!).
    plan_a_env = np.tile(
        np.array([[0.0, 0.4]], dtype=np.float32), (25, 1)
    )  # +25 px
    plan_b_env = np.tile(
        np.array([[0.0, 0.704]], dtype=np.float32), (25, 1)
    )  # +44 px
    cands_ab = torch.as_tensor(
        scaler.env_to_norm(np.stack([plan_a_env, plan_b_env], axis=0)),
        dtype=torch.float32,
    )

    cost_r1 = tw_eval._make_cem_cost_fn(
        1, start_xy, goal_xy, z0, z_goal, lm, None, None, renderer
    )
    vals_r1 = cost_r1(cands_ab)
    assert vals_r1[0] < vals_r1[1]
    z_end_r1 = lm.rollout_latents(z0, scaler.clip_norm(cands_ab))
    torch.testing.assert_close(vals_r1, lm.latent_cost(z_end_r1, z_goal))

    cost_r2 = tw_eval._make_cem_cost_fn(
        2, start_xy, goal_xy, z0, z_goal, lm, None, None, renderer
    )
    vals_r2 = cost_r2(cands_ab)
    assert vals_r2[0] < vals_r2[1]

    cands_diff = cands_ab[None].clone().requires_grad_(True)
    pgd_r1 = tw_eval._Row1PGDCost(lm, z0, z_goal).get_cost({}, cands_diff)
    assert pgd_r1.shape == (1, 2)
    torch.testing.assert_close(pgd_r1[0].detach(), vals_r1)
    pgd_r1.sum().backward()
    assert (
        cands_diff.grad is not None and torch.isfinite(cands_diff.grad).all()
    )
    assert cands_diff.grad.abs().sum() > 0

    cands_diff2 = cands_ab[None].clone().requires_grad_(True)
    pgd_r2 = tw_eval._Row2PGDCost(lm, renderer, start_xy, z_goal).get_cost(
        {}, cands_diff2
    )
    assert pgd_r2.shape == (1, 2)
    torch.testing.assert_close(
        pgd_r2[0].detach(), vals_r2, atol=1e-3, rtol=1e-3
    )
    pgd_r2.sum().backward()
    assert (
        cands_diff2.grad is not None and torch.isfinite(cands_diff2.grad).all()
    )

    # End-to-end CLI smoke on Row 1 and Row 2.
    for r in (1, 2):
        out_r = tmp_path / f'out_r{r}'
        assert (
            tw_eval.main(
                [
                    '--row',
                    str(r),
                    '--tasks',
                    str(tasks_path),
                    '--ckpt',
                    str(ckpt_path),
                    '--action-mean',
                    '0.0',
                    '0.0',
                    '--action-scale',
                    '1.0',
                    '1.0',
                    '--out-dir',
                    str(out_r),
                    '--device',
                    'cpu',
                ]
            )
            == 0
        )
        pl_r = pd.read_parquet(out_r / f'row_{r}' / 'plannings.parquet')
        assert len(pl_r) == 1 and np.isfinite(pl_r['planner_cost'].iloc[0])

    # 3) Row 5: grid leaves, TOP_M rerank, and CEM fallback share exact cost scale.
    # First test directional grid selection without fallback on goal (60, 80):
    # vertical grid blocks ([0, 1] and [0, 0]) reach y in {40, 52.5, 65, 77.5, 90, 102.5},
    # so Row 5 picks 3 up blocks (y=77.5, undershoot cost ~2.5) rather than 4 up
    # blocks (y=90.0, 10x overshoot cost ~100.0).
    leaf_fn, exact_fn = tw_eval._make_grid_cost_fns(
        False, z0, z_goal, lm, None, None, cost_r1
    )
    torch.testing.assert_close(
        leaf_fn(z_end_r1).double(), exact_fn(cands_ab), atol=1e-6, rtol=1e-6
    )
    monkeypatch.setattr(
        tw_eval,
        '_direction_blocks',
        lambda n_dirs=16: np.repeat(
            np.array([[[0.0, 1.0]], [[0.0, 0.0]]], dtype=np.float32),
            5,
            axis=1,
        ),
    )
    plan_grid, grid_cost, used_fb = tw_eval._plan_lewm_grid(
        lm,
        z0,
        leaf_fn,
        exact_fn,
        cem_plan_env=np.zeros((25, 2), dtype=np.float32),
        cem_cost=float(cost_r1(torch.zeros((1, 5, 10)))[0].item()),
        use_exact_cost=False,
    )
    assert used_fb is False
    assert np.isclose(grid_cost, 2.5, atol=0.2)
    assert np.isclose(plan_grid[:, 1].sum() * G.SPEED, 37.5, atol=1e-5)

    # Next test CEM fallback on diagonal goal (100, 95) from (40, 40) when grid
    # is restricted to horizontal blocks ([1, 0] and [0, 0]): every grid leaf
    # keeps y=40 (best grid leaf x=90 gives grid_cost ~ 65.0), while continuous
    # CEM moves diagonally (cem_cost ~ 52.2 < 65.0) and triggers CEM fallback.
    diag_tasks = tmp_path / 'tasks_diag.parquet'
    pd.DataFrame(
        [
            {
                'task_id': 1,
                'start_id': 0,
                'k': 1,
                'start_x': 40.0,
                'start_y': 40.0,
                'goal_x': 100.0,
                'goal_y': 95.0,
            }
        ]
    ).to_parquet(diag_tasks, index=False)
    monkeypatch.setattr(
        tw_eval,
        '_direction_blocks',
        lambda n_dirs=16: np.repeat(
            np.array([[[1.0, 0.0]], [[0.0, 0.0]]], dtype=np.float32),
            5,
            axis=1,
        ),
    )
    out_r5 = tmp_path / 'out_r5'
    assert (
        tw_eval.main(
            [
                '--row',
                '5',
                '--tasks',
                str(diag_tasks),
                '--ckpt',
                str(ckpt_path),
                '--action-mean',
                '0.0',
                '0.0',
                '--action-scale',
                '1.0',
                '1.0',
                '--out-dir',
                str(out_r5),
                '--device',
                'cpu',
            ]
        )
        == 0
    )
    ep_r5 = pd.read_parquet(out_r5 / 'row_5' / 'episodes.parquet')
    pl_r5 = pd.read_parquet(out_r5 / 'row_5' / 'plannings.parquet')
    assert int(ep_r5['cem_fallbacks'].iloc[0]) == 1
    assert bool(pl_r5['fallback_used'].iloc[0]) is True
    assert float(pl_r5['planner_cost'].iloc[0]) < 65.0


def test_eval_rows_3_and_7_schemas_with_asymmetric_cost_model(
    tmp_path: Path, monkeypatch
):
    """Rows 3 and 7 keep 2px 1-NN exact-step schemas without calling latent_cost."""
    holder: dict[str, _AsymmetricQuasiLeWM] = {}

    def _make_model(_path: str) -> _AsymmetricQuasiLeWM:
        m = _AsymmetricQuasiLeWM()
        holder['model'] = m
        return m

    monkeypatch.setattr(tw_eval, 'load_pretrained', _make_model)
    monkeypatch.setattr(
        tw_eval,
        '_direction_blocks',
        lambda n_dirs=16: np.repeat(
            np.array([[[1.0, 0.0]], [[-1.0, 0.0]], [[0.0, 0.0]]], np.float32),
            5,
            axis=1,
        ),
    )

    ckpt_path = tmp_path / 'vg_r37.pt'
    ckpt_path.write_text('stub')
    ref_path = tmp_path / 'ref_r37.npz'
    O.Reference(
        np.array([[40.0, 40.0], [65.0, 40.0], [90.0, 40.0]], dtype=np.float64),
        np.array([[40.0, 40.0], [65.0, 40.0], [90.0, 40.0]], dtype=np.float32),
        device=torch.device('cpu'),
        ckpt=str(ckpt_path),
    ).save(ref_path)

    tasks_path = tmp_path / 'tasks_r37.parquet'
    pd.DataFrame(
        [
            {
                'task_id': 0,
                'start_id': 0,
                'k': 1,
                'start_x': 40.0,
                'start_y': 40.0,
                'goal_x': 90.0,
                'goal_y': 40.0,
            }
        ]
    ).to_parquet(tasks_path, index=False)

    out_dir = tmp_path / 'out_r37'
    for row in (3, 7):
        assert (
            tw_eval.main(
                [
                    '--row',
                    str(row),
                    '--search',
                    'cem',
                    '--tasks',
                    str(tasks_path),
                    '--ckpt',
                    str(ckpt_path),
                    '--ref',
                    str(ref_path),
                    '--action-mean',
                    '0.0',
                    '0.0',
                    '--action-scale',
                    '1.0',
                    '1.0',
                    '--out-dir',
                    str(out_dir),
                    '--device',
                    'cpu',
                ]
            )
            == 0
        )
        assert holder['model'].cost_calls == []
        rdir = out_dir / f'row_{row}'
        ep = pd.read_parquet(rdir / 'episodes.parquet')
        st = pd.read_parquet(rdir / 'steps.parquet')
        pl = pd.read_parquet(rdir / 'plannings.parquet')
        sm = json.loads((rdir / 'summary.json').read_text())

        assert list(ep.columns) == list(tw_eval.EPISODES_SCHEMA.names)
        assert list(st.columns) == list(tw_eval.STEPS_SCHEMA.names)
        assert list(pl.columns) == list(tw_eval.PLANNINGS_SCHEMA.names)
        assert np.isfinite(pl['pred_x']).all()
        assert np.isfinite(pl['pred_y']).all()
        assert (
            np.isfinite(pl['nn_dist2']).all() and (pl['nn_dist2'] >= 0.0).all()
        )
        assert np.isfinite(ep['mean_nn_dist2']).all()
        assert np.isfinite(ep['max_nn_dist2']).all()
        assert sm['row'] == row and sm['n_tasks'] == 1


def test_pilot_val_check_synthetic_dataset_and_leak_guard(
    tmp_path: Path, monkeypatch
):
    """pilot_val_check evaluates strictly val_episodes.txt and rejects split leaks."""
    import h5py

    renderer = O.GpuRenderer(device='cpu', chunk=32)

    # Compact 2px lattice patch over the synthetic trajectory patch [38..90]^2
    # so Reference.build runs in < 50 ms on CPU while preserving <= 2 px accuracy.
    xs = np.arange(38.0, 92.0, 2.0, dtype=np.float64)
    xx, yy = np.meshgrid(xs, xs, indexing='ij')
    patch_nodes = np.c_[xx.ravel(), yy.ravel()]
    patch_nodes = patch_nodes[G.is_free(patch_nodes)]
    monkeypatch.setattr(G, 'lattice_2px', lambda step=2.0: patch_nodes)

    ckpt_vg = tmp_path / 'vg_ckpt.pt'
    ckpt_base = tmp_path / 'base_ckpt.pt'
    ckpt_vg.write_text('vg')
    ckpt_base.write_text('base')

    def _loader(path_str: str) -> torch.nn.Module:
        if Path(path_str).name == 'vg_ckpt.pt':
            return _AsymmetricQuasiLeWM()
        return _CentroidLeWM()

    monkeypatch.setattr(tw_eval, 'load_pretrained', _loader)

    # Build 6 episodes of length 30:
    # - train: [0, 1] with poison proprio [9999, 9999]
    # - val:   [2, 3, 4] with real rendered Two-Room trajectories
    # - test:  [5] with poison proprio [-9999, -9999]
    ep_len = np.array([30, 30, 30, 30, 20, 30], dtype=np.int64)
    ep_offset = np.concatenate([[0], np.cumsum(ep_len[:-1])])
    total_rows = int(ep_len.sum())

    pixels = np.zeros((total_rows, 224, 224, 3), dtype=np.uint8)
    actions = np.zeros((total_rows, 2), dtype=np.float32)
    proprio = np.zeros((total_rows, 2), dtype=np.float32)

    val_starts = {
        2: np.array([42.0, 42.0], dtype=np.float32),
        3: np.array([46.0, 44.0], dtype=np.float32),
        4: np.array(
            [50.0, 50.0], dtype=np.float32
        ),  # short ep (< k+1 for k=25)
    }
    act_step = np.array([0.4, 0.3], dtype=np.float32)

    for ep in range(len(ep_len)):
        g0 = int(ep_offset[ep])
        ln = int(ep_len[ep])
        if ep in val_starts:
            cur = val_starts[ep].copy()
            pts = [cur.copy()]
            for _ in range(ln - 1):
                cur = G.step_sim(cur[None], act_step[None], speed=G.SPEED)[0]
                pts.append(cur.copy())
            pts_arr = np.stack(pts, axis=0)
            proprio[g0 : g0 + ln] = pts_arr
            actions[g0 : g0 + ln - 1] = act_step
            actions[g0 + ln - 1] = np.nan
            chw = renderer.render_chw(pts_arr).numpy()
            pixels[g0 : g0 + ln] = np.transpose(chw, (0, 2, 3, 1))
        else:
            poison = 9999.0 if ep < 2 else -9999.0
            proprio[g0 : g0 + ln] = poison
            actions[g0 : g0 + ln - 1] = act_step
            actions[g0 + ln - 1] = np.nan

    h5_path = tmp_path / 'synth_tworoom.h5'
    with h5py.File(h5_path, 'w') as f:
        f['ep_len'] = ep_len
        f['ep_offset'] = ep_offset
        f['pixels'] = pixels
        f['action'] = actions
        f['proprio'] = proprio

    splits_dir = tmp_path / 'splits'
    splits_dir.mkdir()
    (splits_dir / 'train_episodes.txt').write_text('0\n1\n')
    (splits_dir / 'val_episodes.txt').write_text('2\n3\n4\n')
    (splits_dir / 'test_episodes.txt').write_text('5\n')

    out_json = tmp_path / 'pilot_val.json'
    ref_vg = tmp_path / 'ref_vg.npz'
    ref_base = tmp_path / 'ref_base.npz'

    rc = pilot_val_check.main(
        [
            '--ckpt',
            str(ckpt_vg),
            '--base-ckpt',
            str(ckpt_base),
            '--dataset',
            str(h5_path),
            '--splits-dir',
            str(splits_dir),
            '--ref',
            str(ref_vg),
            '--base-ref',
            str(ref_base),
            '--out-json',
            str(out_json),
            '--n-val-tasks',
            '2',
            '--k',
            '25',
            '--action-mean',
            '0.0',
            '0.0',
            '--action-scale',
            '1.0',
            '1.0',
            '--device',
            'cpu',
            '--enforce-gates',
        ]
    )
    assert rc == 0
    assert ref_vg.is_file() and ref_base.is_file()

    raw_text = out_json.read_text(encoding='utf-8')
    u_pref = '/' + 'Users/'
    h_pref = '/' + 'home/'
    assert u_pref not in raw_text and h_pref not in raw_text
    assert '\u2014' not in raw_text and '\u2013' not in raw_text

    report = json.loads(raw_text)
    assert report['split'] == 'val'
    assert report['leak_free_verified'] is True
    assert report['has_latent_cost'] is True
    assert report['n_val_episodes'] == 3
    assert report['n_eligible_episodes'] == 2
    assert report['n_val_tasks'] == 2
    assert report['val_task_episodes'] == [2, 3]

    knn = report['knn_2px_val']
    assert knn['o1_lattice_self_max_px'] == 0.0
    for key in ('pred_1_step', 'pred_5_steps'):
        for field in ('median_px', 'p90_px', 'mean_px', 'pass_le_4px'):
            assert field in knn[key]
        assert knn[key]['pass_le_4px'] is True
        assert (
            knn[key]['max_px'] < 4.0
        )  # proves poison train/test rows untouched
    assert knn['pass_le_4px'] is True

    assert report['latent_cost_atlas_val']['finite_all'] is True
    assert report['latent_cost_atlas_val']['collapsed'] is False
    assert report['val_planning']['row_6']['n_tasks'] == 2
    assert report['val_planning']['row_1']['n_tasks'] == 2
    assert report['val_planning']['row_6']['success_pct'] == 100.0
    assert report['val_planning']['row_1']['success_pct'] == 100.0

    bc = report['base_comparison']
    assert bc['base_has_latent_cost'] is False
    assert 'delta_row_6_pp' in bc and 'delta_row_1_pp' in bc
    assert bc['delta_spearman_vs_exact_steps'] is not None

    # Leak guards must reject train/val or test/val overlaps.
    bad_test_splits = tmp_path / 'splits_leak_test'
    bad_test_splits.mkdir()
    (bad_test_splits / 'train_episodes.txt').write_text('0\n1\n')
    (bad_test_splits / 'val_episodes.txt').write_text('2\n5\n')
    (bad_test_splits / 'test_episodes.txt').write_text('5\n')
    with pytest.raises(ValueError, match='overlaps test_episodes.txt'):
        pilot_val_check.main(
            [
                '--ckpt',
                str(ckpt_vg),
                '--dataset',
                str(h5_path),
                '--splits-dir',
                str(bad_test_splits),
                '--out-json',
                str(tmp_path / 'bad1.json'),
                '--k',
                '25',
                '--device',
                'cpu',
            ]
        )

    bad_train_splits = tmp_path / 'splits_leak_train'
    bad_train_splits.mkdir()
    (bad_train_splits / 'train_episodes.txt').write_text('0\n2\n')
    (bad_train_splits / 'val_episodes.txt').write_text('2\n3\n')
    (bad_train_splits / 'test_episodes.txt').write_text('5\n')
    with pytest.raises(ValueError, match='overlaps train_episodes.txt'):
        pilot_val_check.main(
            [
                '--ckpt',
                str(ckpt_vg),
                '--dataset',
                str(h5_path),
                '--splits-dir',
                str(bad_train_splits),
                '--out-json',
                str(tmp_path / 'bad2.json'),
                '--k',
                '25',
                '--device',
                'cpu',
            ]
        )
