#!/usr/bin/env python3
"""Evaluate any row (1..8) of the Two-Room 2^3 diagnostic benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_pretraining import data as dt
from stable_worldmodel.wm.utils import load_pretrained
from torchvision.transforms import v2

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


class LeWMEvaluator:
    """Thin wrapper around a trained LeWM checkpoint for Two-Room planning."""

    def __init__(self, ckpt_path: Path, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = load_pretrained(str(ckpt_path)).to(self.device).eval()
        self.img_tf = _make_img_transform(224)

    @torch.inference_mode()
    def encode_frames(self, frames: np.ndarray) -> torch.Tensor:
        """Encode (B, H, W, 3) uint8 frames into (B, D) latents."""
        x = torch.as_tensor(frames, device=self.device).permute(0, 3, 1, 2)
        x = self.img_tf(x).unsqueeze(1)  # (B, 1, 3, 224, 224)
        dummy_act = torch.zeros((x.size(0), 1, FRAMESKIP * 2), device=self.device)
        out = self.model.encode({'pixels': x, 'action': dummy_act})
        return out['emb'][:, 0]

    @torch.inference_mode()
    def rollout_latents(self, z0: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
        """Roll out (B, 5, 10) normalized action blocks from z0 (D,), returning end latents (B, D)."""
        b = blocks.size(0)
        z = z0.view(1, 1, -1).expand(b, 1, -1)
        for t in range(blocks.size(1)):
            act_emb = self.model.action_encoder(blocks[:, t : t + 1])
            z = self.model.predict(z, act_emb)
        return z[:, 0]


class PositionProbe:
    """2px grid kNN readout mapping predicted latents back to 2D agent coordinates."""

    def __init__(self, lm: LeWMEvaluator, env, grid_step: float = 4.0):
        xs = np.arange(G.GEOM.lo, G.GEOM.hi + 0.5 * grid_step, grid_step)
        xx, yy = np.meshgrid(xs, xs, indexing='ij')
        pts = np.c_[xx.ravel(), yy.ravel()]
        self.nodes = pts[G.is_free(pts)]
        latents = []
        for i in range(0, len(self.nodes), 64):
            frames = np.stack([_render_at(env, p) for p in self.nodes[i : i + 64]], axis=0)
            latents.append(lm.encode_frames(frames).cpu())
        self.latents = torch.cat(latents, dim=0).to(lm.device)

    @torch.inference_mode()
    def predict_xy(self, z: torch.Tensor) -> np.ndarray:
        dists = torch.cdist(z.float(), self.latents.float())
        idx = torch.argmin(dists, dim=1).cpu().numpy()
        return self.nodes[idx]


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
    """Enumerate reachable 25-step endpoints on a 2px grid and greedily descend."""
    xs = np.arange(G.GEOM.lo, G.GEOM.hi + 1.0, 2.0)
    xx, yy = np.meshgrid(xs, xs, indexing='ij')
    pts = np.c_[xx.ravel(), yy.ravel()]
    pts = pts[G.is_free(pts)]
    reach = G.exact_steps_to_goal(pts, pos, speed=G.SPEED) <= PLAN_STEPS
    cand = pts[reach] if np.any(reach) else pts
    costs = cost_xy_fn(cand)
    target = cand[int(np.argmin(costs))]

    cur = pos.astype(np.float32).copy()
    actions = np.zeros((PLAN_STEPS, 2), dtype=np.float32)
    for t in range(PLAN_STEPS):
        delta = (target - cur) / G.SPEED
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
) -> tuple[np.ndarray, float]:
    """Enumerate 17^5 directional 5-step blocks through LeWM with CEM fallback."""
    blocks_env = _direction_blocks()  # (17, 5, 2)
    k = len(blocks_env)
    act_flat = torch.as_tensor(
        blocks_env.reshape(k, FRAMESKIP * 2), device=lm.device
    )
    act_emb = lm.model.action_encoder(act_flat[:, None])  # (17, 1, D)

    best_cost = float(cem_cost)
    best_plan = cem_plan

    with torch.inference_mode():
        # Breadth-first expansion across 5 blocks; keep top beam on CPU/GPU memory bounds.
        z_cur = z0.view(1, 1, -1)
        idx_cur = np.zeros((1, 0), dtype=np.int16)
        for depth in range(N_BLOCKS):
            n_cur = z_cur.size(0)
            z_next_parts = []
            for i0 in range(0, n_cur, max(1, chunk_size // k)):
                zb = z_cur[i0 : i0 + max(1, chunk_size // k)]
                m = zb.size(0)
                z_rep = zb[:, None].expand(m, k, 1, -1).reshape(m * k, 1, -1)
                a_rep = act_emb[None].expand(m, k, 1, -1).reshape(m * k, 1, -1)
                z_next_parts.append(lm.model.predict(z_rep, a_rep))
            z_cur = torch.cat(z_next_parts, dim=0)
            idx_cur = np.hstack([
                np.repeat(idx_cur, k, axis=0),
                np.tile(np.arange(k, dtype=np.int16), n_cur)[:, None],
            ])
            if depth == N_BLOCKS - 1:
                costs = cost_latent_fn(z_cur[:, 0])
                j = int(np.argmin(costs))
                if float(costs[j]) < best_cost:
                    best_cost = float(costs[j])
                    best_plan = blocks_env[idx_cur[j]].reshape(PLAN_STEPS, 2)

    return best_plan, best_cost


def _make_cost_fn(row: int, pos: np.ndarray, goal_xy: np.ndarray, z0, z_goal, lm, probe, env):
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

        flat = torch.as_tensor(plans.reshape(len(plans), N_BLOCKS, FRAMESKIP * 2), device=lm.device)
        z_end = lm.rollout_latents(z0, flat)
        if use_exact:
            pred_xy = probe.predict_xy(z_end)
            return G.exact_steps_to_goal(pred_xy, goal_xy, speed=G.SPEED)
        return (z_end - z_goal[None]).pow(2).sum(dim=-1).cpu().numpy()

    return _cost_blocks


def _run_episode(row: int, task, lm, probe, env, seed: int) -> dict:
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

    while step_idx < budget and not solved:
        z0 = lm.encode_frames(_render_at(env, cur)[None])[0] if lm is not None else None
        rng = np.random.default_rng([seed, int(task.task_id), int(task.k), n_plans])
        cost_fn = _make_cost_fn(row, cur, goal_xy, z0, z_goal, lm, probe, env)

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
                    return G.exact_steps_to_goal(probe.predict_xy(z_end), goal_xy, speed=G.SPEED)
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
    lm = LeWMEvaluator(args.ckpt, device=args.device) if needs_model else None
    probe = PositionProbe(lm, env) if args.row in (3, 7) else None

    rows = [_run_episode(args.row, t, lm, probe, env, args.cem_seed) for t in tasks.itertuples(index=False)]
    env.close()

    out_row = args.out_dir / f'row{args.row}'
    out_row.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_row / 'episodes.parquet', index=False)

    summary = {
        'row': args.row,
        'n_tasks': int(len(df)),
        'by_k': {
            str(int(k)): {'n': int(len(g)), 'success_pct': float(100.0 * g['solved'].mean())}
            for k, g in df.groupby('k')
        },
    }
    (out_row / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
