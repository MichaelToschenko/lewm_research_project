#!/usr/bin/env python3
"""Evaluate any row (1..8) of the Two-Room 2^3 diagnostic benchmark."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_pretraining import data as dt
from torchvision.transforms import v2

from stable_worldmodel.wm.utils import load_pretrained

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.research.tworoom import geometry as G

N_BLOCKS = 5
FRAMESKIP = 5
PLAN_STEPS = N_BLOCKS * FRAMESKIP
CEM_SAMPLES = 300
CEM_ELITES = 30
CEM_ITERS = 10


def _make_img_transform(img_size: int = 224):
    stats = dt.dataset_stats.ImageNet
    return v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(**stats),
            v2.Resize(img_size, interpolation=2, antialias=True),
        ]
    )


def _direction_blocks() -> np.ndarray:
    """Return 17 canonical 5-step action blocks: stay + 16 unit L_inf boundary directions."""
    dirs = [(0.0, 0.0)]
    for v in (-1.0, -0.5, 0.0, 0.5, 1.0):
        for u in (-1.0, 1.0):
            dirs.append((u, v))
            dirs.append((v, u))
    unique = sorted(set(dirs))
    arr = np.asarray(unique, dtype=np.float32)  # (17, 2)
    return np.repeat(arr[:, None, :], FRAMESKIP, axis=1)  # (17, 5, 2)


def _render_at(env, xy: np.ndarray) -> np.ndarray:
    u = env.unwrapped
    u._set_state(np.asarray(xy, dtype=np.float32))
    return env.render()


class ActionScaler:
    """StandardScaler parameters mapping env actions [-1, 1] to model normalized space."""

    def __init__(self, mean: np.ndarray | None = None, scale: np.ndarray | None = None):
        self.mean = np.zeros(2, dtype=np.float32) if mean is None else np.asarray(mean, dtype=np.float32)
        self.scale = np.ones(2, dtype=np.float32) if scale is None else np.asarray(scale, dtype=np.float32)

    @classmethod
    def from_sources(
        cls,
        dataset_path: Path | None = None,
        ckpt_path: Path | None = None,
        mean: list[float] | None = None,
        scale: list[float] | None = None,
    ) -> ActionScaler:
        if mean is not None and scale is not None:
            return cls(np.asarray(mean, dtype=np.float32), np.asarray(scale, dtype=np.float32))
        if dataset_path is not None:
            import h5py

            with h5py.File(dataset_path, 'r') as f:
                act = np.asarray(f['action'][:], dtype=np.float64).reshape(-1, 2)
            return cls(act.mean(axis=0), act.std(axis=0))
        if ckpt_path is not None:
            stats_path = ckpt_path.parent / 'action_stats.json'
            if stats_path.exists():
                d = json.loads(stats_path.read_text())
                return cls(d['mean'], d['scale'])
        return cls()

    def env_to_norm(self, plans_env: np.ndarray) -> np.ndarray:
        """Convert env action plans (..., 5, 2) or (..., 25, 2) to normalized (..., 5, 10)."""
        arr = np.asarray(plans_env, dtype=np.float32)
        norm = (arr - self.mean) / self.scale
        return norm.reshape(*arr.shape[:-2], -1)


class LeWMEvaluator:
    """Thin wrapper around a trained LeWM checkpoint for Two-Room planning."""

    def __init__(
        self,
        ckpt_path: Path,
        scaler: ActionScaler | None = None,
        device: str = 'cuda',
        encode_batch: int = 128,
    ):
        resolved_device = 'cpu' if (device.startswith('cuda') and not torch.cuda.is_available()) else device
        self.device = torch.device(resolved_device)
        self.ckpt_path = Path(ckpt_path).resolve()
        self.model = load_pretrained(str(ckpt_path)).to(self.device).eval()
        self.scaler = scaler or ActionScaler()
        self.encode_batch = int(encode_batch)
        self.img_tf = _make_img_transform(224)

    @torch.inference_mode()
    def encode_frames(self, frames: np.ndarray) -> torch.Tensor:
        """Encode (B, H, W, 3) uint8 frames into (B, D) latents in bounded batches."""
        out_parts = []
        for i0 in range(0, len(frames), self.encode_batch):
            chunk = frames[i0 : i0 + self.encode_batch]
            x = torch.as_tensor(chunk, device=self.device).permute(0, 3, 1, 2)
            x = self.img_tf(x).unsqueeze(1)  # (b, 1, 3, 224, 224)
            out = self.model.encode({'pixels': x})
            out_parts.append(out['emb'][:, 0])
        return torch.cat(out_parts, dim=0)

    @torch.inference_mode()
    def rollout_latents(self, z0: torch.Tensor, blocks_norm: torch.Tensor) -> torch.Tensor:
        """Roll out (B, 5, 10) normalized action blocks from z0 (D,), returning end latents (B, D)."""
        b = blocks_norm.size(0)
        z = z0.view(1, 1, -1).expand(b, 1, -1)
        for t in range(blocks_norm.size(1)):
            act_emb = self.model.action_encoder(blocks_norm[:, t : t + 1])
            z = self.model.predict(z, act_emb)
        return z[:, 0]


class Reference:
    """2 px free-space lattice 1-NN position reader mapping latents (B, D) -> 2D coords (B, 2)."""

    def __init__(
        self,
        nodes: np.ndarray,
        latents: np.ndarray,
        device: torch.device,
        chunk_size: int = 1024,
        shortlist: int = 16,
        ckpt: str | None = None,
    ):
        self.nodes = np.asarray(nodes, dtype=np.float64)
        if len(self.nodes) == 0:
            raise ValueError('Reference lattice cannot be empty')
        lat = np.asarray(latents, dtype=np.float32)
        if len(lat) != len(self.nodes):
            raise ValueError(f'Reference length mismatch: {len(self.nodes)} nodes vs {len(lat)} latents')
        self.latents = torch.as_tensor(lat, device=device)
        self.norms = (self.latents * self.latents).sum(dim=1)
        self.chunk_size = int(chunk_size)
        self.shortlist = min(int(shortlist), len(self.nodes))
        self.ckpt = ckpt

    @classmethod
    def build(
        cls,
        lm: LeWMEvaluator,
        env,
        grid_step: float = 2.0,
        render_chunk: int = 1024,
    ) -> Reference:
        xs = np.arange(G.GEOM.lo, G.GEOM.hi + 1e-9, grid_step)
        xx, yy = np.meshgrid(xs, xs, indexing='ij')
        pts = np.c_[xx.ravel(), yy.ravel()]
        nodes = pts[G.is_free(pts)].astype(np.float64)
        parts = []
        for i0 in range(0, len(nodes), render_chunk):
            frames = np.stack([_render_at(env, p) for p in nodes[i0 : i0 + render_chunk]], axis=0)
            parts.append(lm.encode_frames(frames).float().cpu().numpy())
        ckpt = str(lm.ckpt_path) if getattr(lm, 'ckpt_path', None) is not None else None
        return cls(nodes, np.concatenate(parts, axis=0), device=lm.device, ckpt=ckpt)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + '.tmp.npz')
        payload = {'nodes': self.nodes, 'latents': self.latents.cpu().numpy()}
        if self.ckpt is not None:
            payload['ckpt'] = np.array(self.ckpt)
        np.savez(tmp, **payload)
        os.replace(tmp, path)

    @classmethod
    def load(
        cls,
        path: Path,
        device: torch.device,
        chunk_size: int = 1024,
        expect_ckpt: Path | None = None,
    ) -> Reference:
        z = np.load(path, allow_pickle=False)
        saved_ckpt = str(z['ckpt']) if 'ckpt' in z.files else None
        if (
            expect_ckpt is not None
            and saved_ckpt is not None
            and Path(saved_ckpt).resolve() != Path(expect_ckpt).resolve()
        ):
            raise ValueError(f'Reference {path} was built for {saved_ckpt}, expected {expect_ckpt}')
        return cls(z['nodes'], z['latents'], device=device, chunk_size=chunk_size, ckpt=saved_ckpt)

    @torch.inference_mode()
    def nearest_idx(self, z: torch.Tensor) -> np.ndarray:
        """Return nearest lattice node index for each latent row (B, D) with bounded VRAM."""
        z_f = z.float().to(self.latents.device).reshape(-1, self.latents.shape[1])
        out = np.empty(len(z_f), dtype=np.int64)
        for i0 in range(0, len(z_f), self.chunk_size):
            zi = z_f[i0 : i0 + self.chunk_size]
            d = (zi * zi).sum(dim=1, keepdim=True) + self.norms[None] - 2.0 * (zi @ self.latents.T)
            cand = torch.topk(d, self.shortlist, dim=1, largest=False).indices.sort(dim=1).values
            exact = (zi[:, None, :] - self.latents[cand]).pow(2).sum(dim=-1)
            best = cand.gather(1, exact.argmin(dim=1, keepdim=True)).squeeze(1)
            out[i0 : i0 + len(zi)] = best.cpu().numpy()
        return out

    def predict_xy(self, z: torch.Tensor) -> np.ndarray:
        return self.nodes[self.nearest_idx(z)]


def _plan_cem(cost_fn, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """CEM over 5 action blocks (5, 2) in [-1, 1], expanded to 25 steps."""
    mean = np.zeros((N_BLOCKS, 2), dtype=np.float32)
    std = np.ones((N_BLOCKS, 2), dtype=np.float32)
    best_blocks, best_cost = mean.copy(), float('inf')

    for _ in range(CEM_ITERS):
        eps = rng.standard_normal((CEM_SAMPLES, N_BLOCKS, 2)).astype(np.float32)
        cand = np.clip(mean[None] + std[None] * eps, -1.0, 1.0)
        costs = cost_fn(cand)
        order = np.argsort(costs)
        if float(costs[order[0]]) < best_cost:
            best_cost = float(costs[order[0]])
            best_blocks = cand[order[0]].copy()
        elites = cand[order[:CEM_ELITES]]
        mean = elites.mean(axis=0)
        std = np.maximum(elites.std(axis=0), 1e-3)

    plan = np.repeat(best_blocks, FRAMESKIP, axis=0)
    return plan, best_cost


def _plan_sim_grid(pos: np.ndarray, cost_xy_fn) -> tuple[np.ndarray, float]:
    """Enumerate reachable 25-step endpoints on a 2px grid and follow shortest-path waypoints."""
    xs = np.arange(G.GEOM.lo, G.GEOM.hi + 1e-9, 2.0)
    xx, yy = np.meshgrid(xs, xs, indexing='ij')
    pts = np.c_[xx.ravel(), yy.ravel()]
    pts = pts[G.is_free(pts)]
    reach = G.exact_steps_to_goal(pts, pos, speed=G.SPEED) <= PLAN_STEPS
    cand = pts[reach] if np.any(reach) else pts
    costs = cost_xy_fn(cand)
    target = cand[int(np.argmin(costs))]

    waypoints = G.shortest_path_waypoints(pos, target)
    wp_idx = 0
    cur = pos.astype(np.float32).copy()
    actions = np.zeros((PLAN_STEPS, 2), dtype=np.float32)
    for t in range(PLAN_STEPS):
        while wp_idx + 1 < len(waypoints) and float(np.max(np.abs(waypoints[wp_idx] - cur))) < 0.5:
            wp_idx += 1
        delta = (waypoints[wp_idx] - cur) / G.SPEED
        act = np.clip(delta, -1.0, 1.0).astype(np.float32)
        actions[t] = act
        cur = G.step_sim(cur[None], act[None], speed=G.SPEED)[0]
    return actions, float(np.min(costs))


def _plan_lewm_grid(
    lm: LeWMEvaluator,
    z0: torch.Tensor,
    cost_latent_fn,
    cem_plan: np.ndarray,
    cem_cost: float,
    chunk_size: int = 8192,
    n_blocks: int = N_BLOCKS,
) -> tuple[np.ndarray, float]:
    """Enumerate 17^n_blocks directional 5-step blocks through LeWM with streaming final layer."""
    blocks_env = _direction_blocks()  # (17, 5, 2)
    k = len(blocks_env)
    blocks_norm = lm.scaler.env_to_norm(blocks_env)  # (17, 10)
    act_flat = torch.as_tensor(blocks_norm, device=lm.device)
    act_emb = lm.model.action_encoder(act_flat[:, None])  # (17, 1, D)

    best_cost = float(cem_cost)
    best_plan = cem_plan
    step_parents = max(1, chunk_size // k)

    with torch.inference_mode():
        z_cur = z0.view(1, 1, -1)
        idx_cur = np.zeros((1, 0), dtype=np.int16)
        for depth in range(n_blocks):
            n_cur = z_cur.size(0)
            is_last = depth == n_blocks - 1
            z_next_parts = [] if not is_last else None

            for i0 in range(0, n_cur, step_parents):
                zb = z_cur[i0 : i0 + step_parents]
                m = zb.size(0)
                z_rep = zb[:, None].expand(m, k, 1, -1).reshape(m * k, 1, -1)
                a_rep = act_emb[None].expand(m, k, 1, -1).reshape(m * k, 1, -1)
                z_next = lm.model.predict(z_rep, a_rep)

                if is_last:
                    # Stream final-depth leaves to avoid materializing 17^5 latents in VRAM.
                    costs = cost_latent_fn(z_next[:, 0])
                    j = int(np.argmin(costs))
                    c = float(costs[j])
                    if c < best_cost:
                        best_cost = c
                        parent_seq = idx_cur[i0 + j // k]
                        seq = np.append(parent_seq, j % k)
                        best_plan = blocks_env[seq].reshape(n_blocks * FRAMESKIP, 2)
                else:
                    z_next_parts.append(z_next)

            if not is_last:
                z_cur = torch.cat(z_next_parts, dim=0)
                idx_cur = np.hstack([
                    np.repeat(idx_cur, k, axis=0),
                    np.tile(np.arange(k, dtype=np.int16), n_cur)[:, None],
                ])

    return best_plan, best_cost


def _make_cost_fn(row: int, pos: np.ndarray, goal_xy: np.ndarray, z0, z_goal, lm, ref, steps_ref, env):
    use_sim = row in (2, 4, 6, 8)
    use_exact = row in (3, 4, 7, 8)

    def _cost_blocks(blocks: np.ndarray) -> np.ndarray:
        plans = np.repeat(blocks, FRAMESKIP, axis=1)  # (B, 25, 2)
        if use_sim:
            end_xy = G.rollout_sim(np.repeat(pos[None], len(plans), axis=0), plans)[:, -1]
            if use_exact:
                return G.exact_steps_to_goal(end_xy, goal_xy, speed=G.SPEED)
            frames = np.stack([_render_at(env, p) for p in end_xy], axis=0)
            z_end = lm.encode_frames(frames)
            return (z_end - z_goal[None]).pow(2).sum(dim=-1).cpu().numpy()

        blocks_norm = lm.scaler.env_to_norm(plans.reshape(len(plans), N_BLOCKS, FRAMESKIP, 2))
        flat = torch.as_tensor(blocks_norm, device=lm.device)
        z_end = lm.rollout_latents(z0, flat)
        if use_exact:
            return steps_ref[ref.nearest_idx(z_end)]
        return (z_end - z_goal[None]).pow(2).sum(dim=-1).cpu().numpy()

    return _cost_blocks


def _run_episode(row: int, task, lm, ref, env, seed: int) -> dict:
    start_xy = np.array([task.start_x, task.start_y], dtype=np.float32)
    goal_xy = np.array([task.goal_x, task.goal_y], dtype=np.float32)
    budget = int(2 * task.k)
    cur = start_xy.copy()

    if float(np.linalg.norm(cur - goal_xy)) < G.SUCCESS_R:
        return {'task_id': int(task.task_id), 'start_id': int(task.start_id), 'k': int(task.k),
                'solved': True, 'solved_step': 0, 'n_plannings': 0,
                'final_x': float(cur[0]), 'final_y': float(cur[1])}

    z_goal = lm.encode_frames(_render_at(env, goal_xy)[None])[0] if lm is not None else None
    step_idx, n_plans = 0, 0
    solved, solved_step = False, -1
    use_enum = row in (5, 6, 7, 8)
    use_sim = row in (2, 4, 6, 8)
    use_exact = row in (3, 4, 7, 8)
    steps_ref = G.exact_steps_to_goal(ref.nodes, goal_xy, speed=G.SPEED) if (use_exact and not use_sim) else None

    while step_idx < budget and not solved:
        z0 = lm.encode_frames(_render_at(env, cur)[None])[0] if lm is not None else None
        rng = np.random.default_rng([seed, int(task.task_id), int(task.k), n_plans])
        cost_fn = _make_cost_fn(row, cur, goal_xy, z0, z_goal, lm, ref, steps_ref, env)

        if use_enum and use_sim:
            if use_exact:
                plan, _ = _plan_sim_grid(cur, lambda pts: G.exact_steps_to_goal(pts, goal_xy))
            else:
                def _lat_xy(pts):
                    frames = np.stack([_render_at(env, p) for p in pts], axis=0)
                    return (lm.encode_frames(frames) - z_goal[None]).pow(2).sum(-1).cpu().numpy()
                plan, _ = _plan_sim_grid(cur, _lat_xy)
        elif use_enum:
            cem_plan, cem_cost = _plan_cem(cost_fn, rng)
            if use_exact:
                def _leaf_cost(z_end):
                    return steps_ref[ref.nearest_idx(z_end)]
            else:
                def _leaf_cost(z_end):
                    return (z_end - z_goal[None]).pow(2).sum(dim=-1).cpu().numpy()
            plan, _ = _plan_lewm_grid(lm, z0, _leaf_cost, cem_plan, cem_cost)
        else:
            plan, _ = _plan_cem(cost_fn, rng)

        n_plans += 1
        for act in plan:
            if step_idx >= budget:
                break
            cur = G.step_sim(cur[None], act[None], speed=G.SPEED)[0]
            step_idx += 1
            if float(np.linalg.norm(cur - goal_xy)) < G.SUCCESS_R:
                solved, solved_step = True, step_idx
                break

    return {
        'task_id': int(task.task_id),
        'start_id': int(task.start_id),
        'k': int(task.k),
        'solved': solved,
        'solved_step': solved_step,
        'n_plannings': n_plans,
        'final_x': float(cur[0]),
        'final_y': float(cur[1]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Evaluate one row of the Two-Room 2^3 benchmark.')
    parser.add_argument('--row', type=int, choices=range(1, 9), required=True)
    parser.add_argument('--tasks', type=Path, default=Path('benchmark/tworoom/tasks/tasks.parquet'))
    parser.add_argument('--ckpt', type=Path, default=None, help='LeWM checkpoint (required for rows 1,2,3,5,6,7)')
    parser.add_argument('--dataset', type=Path, default=None, help='Training HDF5 dataset for action StandardScaler')
    parser.add_argument(
        '--ref',
        type=Path,
        default=None,
        help='Optional 2px 1-NN reference .npz for rows 3 and 7 (loaded if exists, else built and saved)',
    )
    parser.add_argument('--action-mean', type=float, nargs=2, default=None, help='Override action mean (dx dy)')
    parser.add_argument('--action-scale', type=float, nargs=2, default=None, help='Override action std (dx dy)')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--cem-seed', type=int, default=0)
    parser.add_argument('--max-tasks', type=int, default=None, help='Optional limit for smoke runs')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)

    needs_model = args.row not in (4, 8)
    if needs_model and args.ckpt is None:
        parser.error(f'--ckpt is required for row {args.row}')

    tasks = pd.read_parquet(args.tasks)
    if args.max_tasks is not None:
        tasks = tasks.head(args.max_tasks)

    env = gym.make('swm/TwoRoom-v1', render_mode='rgb_array')
    env.reset(seed=0)
    lm = None
    if needs_model:
        scaler = ActionScaler.from_sources(
            dataset_path=args.dataset,
            ckpt_path=args.ckpt,
            mean=args.action_mean,
            scale=args.action_scale,
        )
        lm = LeWMEvaluator(args.ckpt, scaler=scaler, device=args.device)
    ref = None
    if args.row in (3, 7):
        if args.ref is not None and args.ref.exists():
            ref = Reference.load(args.ref, device=lm.device, expect_ckpt=args.ckpt)
        else:
            ref = Reference.build(lm, env)
            if args.ref is not None:
                ref.save(args.ref)

    rows = [_run_episode(args.row, t, lm, ref, env, args.cem_seed) for t in tasks.itertuples(index=False)]
    env.close()

    out_row = args.out_dir / f'row{args.row}'
    out_row.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_row / 'episodes.parquet', index=False)

    summary = {
        'row': args.row,
        'n_tasks': len(df),
        'by_k': {
            str(int(k)): {'n': len(g), 'success_pct': float(100.0 * g['solved'].mean())}
            for k, g in df.groupby('k')
        },
    }
    (out_row / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
