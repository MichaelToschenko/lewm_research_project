#!/usr/bin/env python3
"""Leak-free validation diagnostic for Two-Room pilot checkpoints.

Operates strictly on validation episodes from `val_episodes.txt` (verifies zero
overlap with `test_episodes.txt` and `train_episodes.txt`, and never reads
`tasks.parquet`). Computes:
1. 2px `Reference` 1-NN localization error on 1-step (t+5) and 5-step (t+25)
   predicted latents across validation windows (`pass_le_4px: median <= 4.0`).
2. Latent cost non-collapse and geodesic Spearman correlation on the 2px room
   atlas plus Row 6 (sim + learned cost + 2px endpoint enumeration) and Row 1
   (model + learned cost + CEM) success rates on up to `--n-val-tasks`
   full-length validation episodes (`len >= k + 1`, start `t=0`, goal `t=k`),
   with optional paired comparison against `--base-ckpt`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.tworoom import eval as tw_eval
from scripts.research.tworoom import geometry as G
from scripts.research.tworoom import oracles as O
from scripts.research.tworoom.eval import (
    FRAMESKIP,
    N_BLOCKS,
    LeWMEvaluator,
    _run_episode,
)
from scripts.research.tworoom.oracles import (
    ActionScaler,
    GpuRenderer,
    Reference,
    TwoRoomFrames,
)


@dataclass(frozen=True)
class _ValTask:
    task_id: int
    start_id: int
    episode: int
    k: int
    start_row: int
    goal_row: int
    start_x: float
    start_y: float
    goal_x: float
    goal_y: float


def _safe_path_label(path: Path) -> str:
    """Format a path identifier without exposing host home directories."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(_REPO_ROOT))
    except ValueError:
        parent = resolved.parent.name
        return f'{parent}/{resolved.name}' if parent else resolved.name


def _load_validated_val_episodes(splits_dir: Path) -> list[int]:
    """Load `val_episodes.txt` and assert zero overlap with test and train."""
    val_file = splits_dir / 'val_episodes.txt'
    test_file = splits_dir / 'test_episodes.txt'
    train_file = splits_dir / 'train_episodes.txt'
    if not val_file.is_file():
        raise FileNotFoundError(f'Missing validation split file: {val_file}')
    if not test_file.is_file():
        raise FileNotFoundError(f'Missing test split file: {test_file}')

    val_eps = sorted(
        set(np.loadtxt(val_file, dtype=np.int64, ndmin=1).tolist())
    )
    test_eps = set(np.loadtxt(test_file, dtype=np.int64, ndmin=1).tolist())
    if not val_eps:
        raise ValueError('val_episodes.txt is empty.')

    overlap_test = set(val_eps) & test_eps
    if overlap_test:
        raise ValueError(
            f'Split leak detected: val_episodes.txt overlaps test_episodes.txt '
            f'on {len(overlap_test)} episodes.'
        )

    if train_file.is_file():
        train_eps = set(
            np.loadtxt(train_file, dtype=np.int64, ndmin=1).tolist()
        )
        overlap_train = set(val_eps) & train_eps
        if overlap_train:
            raise ValueError(
                f'Split leak detected: val_episodes.txt overlaps '
                f'train_episodes.txt on {len(overlap_train)} episodes.'
            )
    return [int(e) for e in val_eps]


def _err_stats(errs: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(errs, dtype=np.float64)
    if len(arr) == 0:
        raise ValueError(
            'Cannot compute 1-NN error statistics on empty array.'
        )
    med = float(np.median(arr))
    return {
        'n': len(arr),
        'median_px': med,
        'p90_px': float(np.percentile(arr, 90.0)),
        'p95_px': float(np.percentile(arr, 95.0)),
        'mean_px': float(np.mean(arr)),
        'max_px': float(np.max(arr)),
        'frac_le_4px': float((arr <= 4.0).mean()),
        'pass_le_4px': bool(med <= 4.0),
    }


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = (
        pd.Series(np.asarray(a, dtype=np.float64))
        .rank(method='average')
        .to_numpy()
    )
    rb = (
        pd.Series(np.asarray(b, dtype=np.float64))
        .rank(method='average')
        .to_numpy()
    )
    if float(ra.std()) <= 1e-12 or float(rb.std()) <= 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _read_val_episode_table(
    dataset_path: Path, val_eps: list[int]
) -> tuple[
    list[tuple[int, int, int]], dict[int, np.ndarray], dict[int, np.ndarray]
]:
    """Read episode bounds, positions, and actions strictly for `val_eps`."""
    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass
    import h5py

    with h5py.File(dataset_path, 'r') as f:
        if 'ep_len' in f and 'ep_offset' in f:
            lengths = np.asarray(f['ep_len'][:], dtype=np.int64)
            offsets = np.asarray(f['ep_offset'][:], dtype=np.int64)
        elif 'episode_length' in f:
            lengths = np.asarray(f['episode_length'][:], dtype=np.int64)
            offsets = np.concatenate([[0], np.cumsum(lengths[:-1])])
        else:
            raise KeyError(
                'HDF5 dataset must contain (ep_len, ep_offset) or episode_length.'
            )

        pos_key = None
        for key in ('proprio', 'pos_agent', 'state'):
            if key in f:
                pos_key = key
                break
        if pos_key is None:
            raise KeyError(
                'HDF5 dataset missing position key (expected proprio/pos_agent/state).'
            )

        ep_slices: list[tuple[int, int, int]] = []
        xy_by_ep: dict[int, np.ndarray] = {}
        act_by_ep: dict[int, np.ndarray] = {}
        for ep in val_eps:
            if ep < 0 or ep >= len(lengths):
                raise IndexError(
                    f'Validation episode {ep} out of range [0, {len(lengths)}).'
                )
            g0 = int(offsets[ep])
            length = int(lengths[ep])
            if length <= 0:
                continue
            g1 = g0 + length
            ep_slices.append((ep, g0, length))
            xy_by_ep[ep] = np.asarray(f[pos_key][g0:g1], dtype=np.float64)[
                :, :2
            ]
            act_by_ep[ep] = np.asarray(f['action'][g0:g1], dtype=np.float32)

    if not ep_slices:
        raise ValueError('No non-empty validation episodes found in dataset.')
    return ep_slices, xy_by_ep, act_by_ep


def _encode_val_episodes_streaming(
    dataset_path: Path,
    ep_slices: list[tuple[int, int, int]],
    lm: LeWMEvaluator,
    stream_frames: int = 2048,
) -> dict[int, torch.Tensor]:
    """Stream validation frames in bounded chunks into CPU fp32 latents."""
    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass
    import h5py

    z_by_ep: dict[int, torch.Tensor] = {}
    buf_eps: list[tuple[int, int]] = []
    buf_px: list[np.ndarray] = []
    buffered = 0

    def _flush() -> None:
        nonlocal buffered
        if not buf_px:
            return
        cat = np.concatenate(buf_px, axis=0)
        if cat.ndim == 4 and cat.shape[-1] in (1, 3):
            chw = np.ascontiguousarray(cat.transpose(0, 3, 1, 2))
        else:
            chw = np.ascontiguousarray(cat)
        z_cat = lm.encode_chw(torch.from_numpy(chw)).detach().cpu()
        cursor = 0
        for ep_id, count in buf_eps:
            z_by_ep[ep_id] = z_cat[cursor : cursor + count]
            cursor += count
        buf_eps.clear()
        buf_px.clear()
        buffered = 0

    with h5py.File(dataset_path, 'r') as f:
        pixels_ds = f['pixels']
        for ep, g0, length in ep_slices:
            raw = np.asarray(pixels_ds[g0 : g0 + length], dtype=np.uint8)
            buf_eps.append((ep, length))
            buf_px.append(raw)
            buffered += length
            if buffered >= stream_frames:
                _flush()
        _flush()
    return z_by_ep


def _sample_val_tasks(
    ep_slices: list[tuple[int, int, int]],
    xy_by_ep: dict[int, np.ndarray],
    k: int,
    n_val_tasks: int,
    sample_seed: int,
) -> tuple[list[_ValTask], int]:
    """Deterministically sample up to `n_val_tasks` episodes with len >= k + 1."""
    if k <= 0:
        raise ValueError(f'--k must be positive, got {k}')
    if n_val_tasks < 0:
        raise ValueError(f'--n-val-tasks must be >= 0, got {n_val_tasks}')

    eligible: list[tuple[int, int, int]] = []
    for ep, g0, length in ep_slices:
        if length < k + 1:
            continue
        xy = xy_by_ep[ep]
        if np.isnan(xy[0]).any() or np.isnan(xy[k]).any():
            continue
        eligible.append((ep, g0, length))

    if n_val_tasks > 0 and not eligible:
        raise ValueError(
            f'No validation episodes have length >= {k + 1} for --k={k}.'
        )

    if n_val_tasks == 0:
        return [], len(eligible)

    if len(eligible) <= n_val_tasks:
        chosen = eligible
    else:
        rng = np.random.default_rng(sample_seed)
        pick = np.sort(
            rng.choice(len(eligible), size=n_val_tasks, replace=False)
        )
        chosen = [eligible[int(i)] for i in pick]

    tasks: list[_ValTask] = []
    for idx, (ep, g0, _) in enumerate(chosen):
        xy = xy_by_ep[ep]
        tasks.append(
            _ValTask(
                task_id=idx,
                start_id=idx,
                episode=int(ep),
                k=int(k),
                start_row=int(g0),
                goal_row=int(g0 + k),
                start_x=float(xy[0, 0]),
                start_y=float(xy[0, 1]),
                goal_x=float(xy[k, 0]),
                goal_y=float(xy[k, 1]),
            )
        )
    return tasks, len(eligible)


def _compute_val_knn_errors(
    lm: LeWMEvaluator,
    ref: Reference,
    ep_slices: list[tuple[int, int, int]],
    z_by_ep: dict[int, torch.Tensor],
    xy_by_ep: dict[int, np.ndarray],
    act_by_ep: dict[int, np.ndarray],
    max_val_windows: int | None = None,
    sample_seed: int = 3072,
    rollout_batch: int = 2048,
) -> dict[str, Any]:
    """Compute O1 self-retrieval and 1-step / 5-step predicted 1-NN errors."""
    pred_self = ref.predict_xy(ref.latents)
    o1_max_err = float(np.linalg.norm(pred_self - ref.nodes, axis=1).max())

    z_frames = torch.cat([z_by_ep[ep] for ep, _, _ in ep_slices], dim=0)
    xy_frames = np.concatenate(
        [xy_by_ep[ep] for ep, _, _ in ep_slices], axis=0
    )
    enc_errs = np.linalg.norm(ref.predict_xy(z_frames) - xy_frames, axis=1)

    span = N_BLOCKS * FRAMESKIP
    z0_parts: list[torch.Tensor] = []
    act_parts: list[np.ndarray] = []
    gt1_parts: list[np.ndarray] = []
    gt5_parts: list[np.ndarray] = []

    for ep, _, length in ep_slices:
        if length <= span:
            continue
        act_ep = act_by_ep[ep]
        bad = np.isnan(act_ep).any(axis=1)
        ts = np.array(
            [t for t in range(length - span) if not bad[t : t + span].any()],
            dtype=np.int64,
        )
        if len(ts) == 0:
            continue
        z0_parts.append(z_by_ep[ep][ts])
        act_parts.append(np.stack([act_ep[t : t + span] for t in ts], axis=0))
        gt1_parts.append(xy_by_ep[ep][ts + FRAMESKIP])
        gt5_parts.append(xy_by_ep[ep][ts + span])

    if not z0_parts:
        raise ValueError(
            f'No valid {span}-step validation windows found in val_episodes.txt.'
        )

    z0_all = torch.cat(z0_parts, dim=0)
    win_env_all = np.concatenate(act_parts, axis=0)
    gt1_all = np.concatenate(gt1_parts, axis=0)
    gt5_all = np.concatenate(gt5_parts, axis=0)

    if max_val_windows is not None and len(z0_all) > max_val_windows:
        rng = np.random.default_rng(sample_seed)
        pick = np.sort(
            rng.choice(len(z0_all), size=int(max_val_windows), replace=False)
        )
        z0_all = z0_all[torch.as_tensor(pick, dtype=torch.long)]
        win_env_all = win_env_all[pick]
        gt1_all = gt1_all[pick]
        gt5_all = gt5_all[pick]

    pred1_chunks: list[torch.Tensor] = []
    pred5_chunks: list[torch.Tensor] = []
    step = max(1, int(rollout_batch))
    with (
        torch.no_grad(),
        O.exact_conv(True),
        O.fast_attention_t1(True),
        O.tf32_matmul(False),
    ):
        for i0 in range(0, len(z0_all), step):
            z0_b = z0_all[i0 : i0 + step].to(
                device=lm.device, dtype=torch.float32
            )
            blocks_b = torch.as_tensor(
                lm.scaler.env_to_norm(
                    win_env_all[i0 : i0 + step], n_blocks=N_BLOCKS
                ),
                dtype=torch.float32,
                device=lm.device,
            )
            clipped_b = lm.scaler.clip_norm(blocks_b)
            z_steps = lm.rollout_all(z0_b, clipped_b)
            pred1_chunks.append(z_steps[:, 0].detach().cpu())
            pred5_chunks.append(z_steps[:, -1].detach().cpu())

    z_pred1 = torch.cat(pred1_chunks, dim=0)
    z_pred5 = torch.cat(pred5_chunks, dim=0)
    err_pred1 = np.linalg.norm(ref.predict_xy(z_pred1) - gt1_all, axis=1)
    err_pred5 = np.linalg.norm(ref.predict_xy(z_pred5) - gt5_all, axis=1)

    s1 = _err_stats(err_pred1)
    s5 = _err_stats(err_pred5)
    return {
        'o1_lattice_self_max_px': o1_max_err,
        'encoded_frames': _err_stats(enc_errs),
        'pred_1_step': s1,
        'pred_5_steps': s5,
        'pass_le_4px': bool(s1['pass_le_4px'] and s5['pass_le_4px']),
    }


def _evaluate_val_cost_and_planning(
    lm: LeWMEvaluator,
    ref: Reference,
    renderer: GpuRenderer,
    frames_db: TwoRoomFrames,
    val_tasks: list[_ValTask],
    cem_seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate 2px atlas cost health and Row 6 + Row 1 on `val_tasks`."""
    lat_finite = bool(torch.isfinite(ref.latents).all().item())
    stds: list[float] = []
    corrs: list[float] = []
    all_costs_finite = lat_finite

    for t in val_tasks:
        g_chw = frames_db.frame_chw(t.goal_row)
        z_goal = lm.encode_one(g_chw)
        with torch.no_grad():
            node_costs = (
                lm.latent_cost(ref.latents, z_goal).double().cpu().numpy()
            )
        if not np.isfinite(node_costs).all():
            all_costs_finite = False
            continue
        stds.append(float(np.std(node_costs)))
        goal_eff = G.project_free(
            np.array([t.goal_x, t.goal_y], dtype=np.float32)
        )
        exact_steps = G.exact_steps_to_goal(ref.nodes, goal_eff, speed=G.SPEED)
        # Note: lower learned cost corresponds to fewer exact steps -> positive corr.
        corrs.append(_spearman_corr(node_costs, exact_steps))

    std_min = float(np.min(stds)) if stds else 0.0
    std_mean = float(np.mean(stds)) if stds else 0.0
    collapsed = bool(
        not all_costs_finite or (len(val_tasks) > 0 and std_mean <= 1e-6)
    )
    atlas_diag = {
        'finite_all': all_costs_finite,
        'node_cost_std_mean': std_mean,
        'node_cost_std_min': std_min,
        'collapsed': collapsed,
        'spearman_vs_exact_steps_mean': (
            float(np.mean(corrs)) if corrs else None
        ),
    }

    planning: dict[str, Any] = {}
    for row in (6, 1):
        solved = 0
        for t in val_tasks:
            ep, _, _ = _run_episode(
                row,
                t,
                lm,
                ref,
                renderer,
                frames_db,
                cem_seed,
                device,
                search='cem',
            )
            solved += int(bool(ep['solved']))
        n_t = len(val_tasks)
        planning[f'row_{row}'] = {
            'row': row,
            'n_tasks': n_t,
            'solved': solved,
            'success_pct': float(100.0 * solved / n_t) if n_t > 0 else 0.0,
        }
    return atlas_diag, planning


def _load_or_build_ref(
    ref_path: Path | None,
    ckpt_path: Path,
    lm: LeWMEvaluator,
    renderer: GpuRenderer,
    device: torch.device,
    render_chunk: int = 2048,
) -> Reference:
    if ref_path is not None and ref_path.is_file():
        return Reference.load(ref_path, device=device, expect_ckpt=ckpt_path)
    ref = Reference.build(lm, renderer, render_chunk=render_chunk)
    if ref_path is not None:
        ref.save(ref_path)
    return ref


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            'Leak-free Two-Room validation check on val_episodes.txt '
            '(1-NN errors + Row 6 & Row 1 validation planning).'
        )
    )
    parser.add_argument(
        '--ckpt', type=Path, required=True, help='Target checkpoint path.'
    )
    parser.add_argument(
        '--dataset',
        type=Path,
        required=True,
        help='Two-Room HDF5 dataset path.',
    )
    parser.add_argument(
        '--splits-dir',
        type=Path,
        default=Path('benchmark/tworoom/splits'),
        help='Directory containing val_episodes.txt and test_episodes.txt.',
    )
    parser.add_argument(
        '--out-json',
        type=Path,
        required=True,
        help='Output JSON diagnostic report path.',
    )
    parser.add_argument(
        '--ref',
        type=Path,
        default=None,
        help='Optional cached 2px Reference .npz for --ckpt.',
    )
    parser.add_argument(
        '--base-ckpt',
        type=Path,
        default=None,
        help='Optional baseline checkpoint for paired validation comparison.',
    )
    parser.add_argument(
        '--base-ref',
        type=Path,
        default=None,
        help='Optional cached 2px Reference .npz for --base-ckpt.',
    )
    parser.add_argument('--n-val-tasks', type=int, default=100)
    parser.add_argument('--k', type=int, default=200)
    parser.add_argument('--max-val-windows', type=int, default=None)
    parser.add_argument('--cem-seed', type=int, default=0)
    parser.add_argument('--sample-seed', type=int, default=3072)
    parser.add_argument('--action-mean', type=float, nargs=2, default=None)
    parser.add_argument('--action-scale', type=float, nargs=2, default=None)
    parser.add_argument('--render-chunk', type=int, default=2048)
    parser.add_argument('--rollout-batch', type=int, default=2048)
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--enforce-gates',
        action='store_true',
        help='Return non-zero exit code if 4px 1-NN or collapse checks fail.',
    )
    args = parser.parse_args(argv)

    if not args.dataset.is_file():
        raise FileNotFoundError(f'Dataset not found: {args.dataset}')
    if not args.ckpt.exists():
        raise FileNotFoundError(f'Checkpoint not found: {args.ckpt}')
    if args.base_ckpt is not None and not args.base_ckpt.exists():
        raise FileNotFoundError(
            f'Baseline checkpoint not found: {args.base_ckpt}'
        )

    val_eps = _load_validated_val_episodes(args.splits_dir)
    ep_slices, xy_by_ep, act_by_ep = _read_val_episode_table(
        args.dataset, val_eps
    )
    val_tasks, n_eligible = _sample_val_tasks(
        ep_slices,
        xy_by_ep,
        k=args.k,
        n_val_tasks=args.n_val_tasks,
        sample_seed=args.sample_seed,
    )

    resolved_dev = (
        'cpu'
        if (args.device.startswith('cuda') and not torch.cuda.is_available())
        else args.device
    )
    device = torch.device(resolved_dev)
    stats_cache = (
        args.ref.with_suffix('.action_stats.json')
        if args.ref is not None
        else args.out_json.with_suffix('.action_stats.json')
    )
    scaler = ActionScaler.from_sources(
        dataset_path=args.dataset,
        ckpt_path=args.ckpt,
        mean=args.action_mean,
        scale=args.action_scale,
        cache_path=stats_cache,
    )
    renderer = GpuRenderer(device=device)
    lm = LeWMEvaluator(args.ckpt, scaler=scaler, device=resolved_dev)
    ref = _load_or_build_ref(
        args.ref,
        args.ckpt,
        lm,
        renderer,
        device,
        render_chunk=args.render_chunk,
    )

    z_by_ep = _encode_val_episodes_streaming(args.dataset, ep_slices, lm)
    knn_val = _compute_val_knn_errors(
        lm,
        ref,
        ep_slices,
        z_by_ep,
        xy_by_ep,
        act_by_ep,
        max_val_windows=args.max_val_windows,
        sample_seed=args.sample_seed,
        rollout_batch=args.rollout_batch,
    )

    frames_db = TwoRoomFrames(args.dataset)
    try:
        atlas_diag, val_planning = _evaluate_val_cost_and_planning(
            lm,
            ref,
            renderer,
            frames_db,
            val_tasks,
            cem_seed=args.cem_seed,
            device=device,
        )

        base_comparison = None
        if args.base_ckpt is not None:
            base_lm = LeWMEvaluator(
                args.base_ckpt, scaler=scaler, device=resolved_dev
            )
            base_ref = _load_or_build_ref(
                args.base_ref,
                args.base_ckpt,
                base_lm,
                renderer,
                device,
                render_chunk=args.render_chunk,
            )
            base_z_by_ep = _encode_val_episodes_streaming(
                args.dataset, ep_slices, base_lm
            )
            base_knn = _compute_val_knn_errors(
                base_lm,
                base_ref,
                ep_slices,
                base_z_by_ep,
                xy_by_ep,
                act_by_ep,
                max_val_windows=args.max_val_windows,
                sample_seed=args.sample_seed,
                rollout_batch=args.rollout_batch,
            )
            base_atlas, base_planning = _evaluate_val_cost_and_planning(
                base_lm,
                base_ref,
                renderer,
                frames_db,
                val_tasks,
                cem_seed=args.cem_seed,
                device=device,
            )
            sp_tgt = atlas_diag['spearman_vs_exact_steps_mean']
            sp_base = base_atlas['spearman_vs_exact_steps_mean']
            base_comparison = {
                'base_ckpt': _safe_path_label(args.base_ckpt),
                'base_has_latent_cost': bool(base_lm.has_latent_cost),
                'base_knn_2px_val': base_knn,
                'base_latent_cost_atlas_val': base_atlas,
                'base_val_planning': base_planning,
                'delta_row_6_pp': float(
                    val_planning['row_6']['success_pct']
                    - base_planning['row_6']['success_pct']
                ),
                'delta_row_1_pp': float(
                    val_planning['row_1']['success_pct']
                    - base_planning['row_1']['success_pct']
                ),
                'delta_spearman_vs_exact_steps': (
                    float(sp_tgt - sp_base)
                    if (sp_tgt is not None and sp_base is not None)
                    else None
                ),
            }
    finally:
        frames_db.close()

    pilot_checks = {
        'finite_and_non_collapsed': bool(
            atlas_diag['finite_all'] and not atlas_diag['collapsed']
        ),
        'o1_lattice_self_exact': bool(
            knn_val['o1_lattice_self_max_px'] == 0.0
        ),
        'knn_pred_1_step_pass_le_4px': bool(
            knn_val['pred_1_step']['pass_le_4px']
        ),
        'knn_pred_5_steps_pass_le_4px': bool(
            knn_val['pred_5_steps']['pass_le_4px']
        ),
    }

    report: dict[str, Any] = {
        'split': 'val',
        'leak_free_verified': True,
        'splits_dir': _safe_path_label(args.splits_dir),
        'dataset': _safe_path_label(args.dataset),
        'ckpt': _safe_path_label(args.ckpt),
        'has_latent_cost': bool(lm.has_latent_cost),
        'n_val_episodes': len(ep_slices),
        'n_eligible_episodes': int(n_eligible),
        'n_val_tasks': len(val_tasks),
        'val_task_episodes': [t.episode for t in val_tasks],
        'k': int(args.k),
        'cem_seed': int(args.cem_seed),
        'sample_seed': int(args.sample_seed),
        'cem_config': {
            'samples': tw_eval.CEM_SAMPLES,
            'elites': tw_eval.CEM_ELITES,
            'iters': tw_eval.CEM_ITERS,
        },
        'knn_2px_val': knn_val,
        'latent_cost_atlas_val': atlas_diag,
        'val_planning': val_planning,
        'pilot_checks': pilot_checks,
    }
    if base_comparison is not None:
        report['base_comparison'] = base_comparison

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + '.tmp')
    tmp_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp_path, out_path)
    print(json.dumps(report))

    if args.enforce_gates and not all(pilot_checks.values()):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
