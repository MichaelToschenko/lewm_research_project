#!/usr/bin/env python3
"""Evaluate any row (1..8) of the Two-Room 2^3 diagnostic benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from stable_pretraining import data as dt

from stable_worldmodel.planning import GoalMSE
from stable_worldmodel.wm.utils import load_pretrained

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.research.tworoom import geometry as G
from scripts.research.tworoom import oracles as O
from scripts.research.tworoom.oracles import (
    ActionScaler,
    GpuRenderer,
    Reference,
)

N_BLOCKS = 5
FRAMESKIP = 5
BLOCK_DIM = FRAMESKIP * 2
PLAN_STEPS = N_BLOCKS * FRAMESKIP
CEM_SAMPLES = 300
CEM_ELITES = 30
CEM_ITERS = 10
TOP_M = 256
SEED_SALT = 20261203

STEPS_SCHEMA = pa.schema(
    [
        ('task_id', pa.int64()),
        ('start_id', pa.int64()),
        ('k', pa.int64()),
        ('row', pa.int64()),
        ('t', pa.int64()),
        ('planning_idx', pa.int64()),
        ('x', pa.float32()),
        ('y', pa.float32()),
        ('goal_x', pa.float32()),
        ('goal_y', pa.float32()),
    ]
)

PLANNINGS_SCHEMA = pa.schema(
    [
        ('task_id', pa.int64()),
        ('start_id', pa.int64()),
        ('k', pa.int64()),
        ('row', pa.int64()),
        ('planning_idx', pa.int64()),
        ('env_step_start', pa.int64()),
        ('agent_x', pa.float32()),
        ('agent_y', pa.float32()),
        ('goal_x', pa.float32()),
        ('goal_y', pa.float32()),
        ('plan', pa.list_(pa.float32())),
        ('planner_cost', pa.float64()),
        ('pred_latent', pa.list_(pa.float32())),
        ('pred_x', pa.float64()),
        ('pred_y', pa.float64()),
        ('nn_dist2', pa.float64()),
        ('fallback_used', pa.bool_()),
    ]
)

EPISODES_SCHEMA = pa.schema(
    [
        ('task_id', pa.int64()),
        ('start_id', pa.int64()),
        ('k', pa.int64()),
        ('solved', pa.bool_()),
        ('solved_step', pa.int64()),
        ('n_plannings', pa.int64()),
        ('final_x', pa.float64()),
        ('final_y', pa.float64()),
        ('cem_fallbacks', pa.int64()),
        ('goal_x', pa.float32()),
        ('goal_y', pa.float32()),
        ('mean_nn_dist2', pa.float64()),
        ('max_nn_dist2', pa.float64()),
    ]
)


def _direction_blocks(n_dirs: int = 16) -> np.ndarray:
    """Return 17 canonical 5-step blocks: 16 circular angles + stay."""
    ang = 2.0 * np.pi * np.arange(n_dirs) / n_dirs
    d = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    d[np.abs(d) < 1e-12] = 0.0
    d = d / np.abs(d).max(axis=1, keepdims=True)
    d = np.concatenate([d, np.zeros((1, 2))], axis=0).astype(np.float32)
    return np.repeat(d[:, None, :], FRAMESKIP, axis=1)


def _planning_generator(
    cem_seed: int, task_id: int, k: int, plan_idx: int, device: torch.device
) -> torch.Generator:
    ss = np.random.SeedSequence(
        [int(cem_seed), int(task_id), int(k), int(plan_idx), SEED_SALT]
    )
    seed32 = int(ss.generate_state(1, dtype=np.uint32)[0])
    gen = torch.Generator(device=device)
    gen.manual_seed(seed32)
    return gen


class LeWMEvaluator:
    """Thin wrapper around a trained LeWM checkpoint for Two-Room planning."""

    def __init__(
        self,
        ckpt_path: Path,
        scaler: ActionScaler | None = None,
        device: str = 'cuda',
        encode_batch: int = 256,
    ):
        resolved = (
            'cpu'
            if (device.startswith('cuda') and not torch.cuda.is_available())
            else device
        )
        self.device = torch.device(resolved)
        self.ckpt_path = Path(ckpt_path).resolve()
        self.model = load_pretrained(str(ckpt_path)).to(self.device).eval()
        self.is_fast_lewm = hasattr(
            self.model, 'rollout_terminal'
        ) and hasattr(self.model, 'predict_grid_leaves')
        self.scaler = scaler or ActionScaler()
        self.encode_batch = int(encode_batch)
        stats = dt.dataset_stats.ImageNet
        self.img_mean = torch.as_tensor(
            stats['mean'], dtype=torch.float32, device=self.device
        ).view(-1, 1, 1)
        self.img_std = torch.as_tensor(
            stats['std'], dtype=torch.float32, device=self.device
        ).view(-1, 1, 1)
        self._goal_mse = GoalMSE()

    def _preprocess(self, x_u8: torch.Tensor) -> torch.Tensor:
        x = x_u8.to(dtype=torch.float32, device=self.device).mul_(1.0 / 255.0)
        return x.sub(self.img_mean).div_(self.img_std)

    @torch.inference_mode()
    def encode_one(self, frame_chw: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Encode a single (3, H, W) uint8 frame with batch size 1 in fp32."""
        x = torch.as_tensor(frame_chw, device=self.device)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        xi = self._preprocess(x)
        return self.model.encode({'pixels': xi[:, None]})['emb'][0, 0].float()

    @torch.inference_mode()
    def encode_chw(
        self, frames_chw: torch.Tensor, batch: int | None = None
    ) -> torch.Tensor:
        """Encode (B, 3, H, W) uint8 frames into (B, D) latents in chunks."""
        step = max(1, int(batch or self.encode_batch))
        parts = []
        for i0 in range(0, len(frames_chw), step):
            xi = self._preprocess(frames_chw[i0 : i0 + step])
            out = self.model.encode({'pixels': xi[:, None]})
            parts.append(out['emb'][:, 0].float())
        return torch.cat(parts, dim=0)

    @torch.inference_mode()
    def rollout_all(
        self, z0: torch.Tensor, blocks_norm: torch.Tensor
    ) -> torch.Tensor:
        """Roll out (B, H, 10) normalized blocks from z0 (D,) -> (B, H, D)."""
        if self.is_fast_lewm:
            return self.model.rollout_all(z0, blocks_norm)
        plans = torch.as_tensor(
            blocks_norm, dtype=torch.float32, device=self.device
        )
        b, h = plans.shape[:2]
        z_start = z0.to(dtype=torch.float32, device=self.device).view(1, -1)
        if b > 1:
            z_start = z_start.expand(b, -1)
        act = self.model.action_encoder(plans)
        embs = [z_start]
        for t in range(h):
            emb_trunc = torch.stack(embs[-1:], dim=1)
            nxt = self.model.predict(emb_trunc, act[:, t : t + 1])[:, -1]
            embs.append(nxt)
        return torch.stack(embs[1:], dim=1).float()

    @torch.inference_mode()
    def rollout_latents(
        self, z0: torch.Tensor, blocks_norm: torch.Tensor
    ) -> torch.Tensor:
        if self.is_fast_lewm:
            return self.model.rollout_terminal(z0, blocks_norm)
        return self.rollout_all(z0, blocks_norm)[:, -1]

    @torch.inference_mode()
    def goal_mse_exact(
        self, z0: torch.Tensor, preds: torch.Tensor, z_goal: torch.Tensor
    ) -> torch.Tensor:
        s = preds.shape[0]
        z0_exp = z0.reshape(1, -1).expand(s, -1)
        pe = torch.cat([z0_exp[:, None], preds], dim=1)[None]
        return self._goal_mse(
            {'predicted_emb': pe, 'goal_emb': z_goal.reshape(1, 1, -1)}
        )[0]


@torch.inference_mode()
def _plan_cem_norm(
    cost_norm_fn, generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    """CEM matching CEMSolver (batch 1, 300 samples, 30 elites, 10 steps)."""
    mean = torch.zeros(
        (1, N_BLOCKS, BLOCK_DIM), device=device, dtype=torch.float32
    )
    std = torch.ones(
        (1, N_BLOCKS, BLOCK_DIM), device=device, dtype=torch.float32
    )
    for _ in range(CEM_ITERS):
        cand = torch.randn(
            (1, CEM_SAMPLES, N_BLOCKS, BLOCK_DIM),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        cand = cand * std.unsqueeze(1) + mean.unsqueeze(1)
        cand[:, 0] = mean
        costs = cost_norm_fn(cand[0]).reshape(1, CEM_SAMPLES)
        _, topk_inds = torch.topk(costs, k=CEM_ELITES, dim=1, largest=False)
        bidx = torch.zeros((1, CEM_ELITES), dtype=torch.long, device=device)
        top = cand[bidx, topk_inds]
        mean = top.mean(dim=1)
        std = top.std(dim=1, correction=0)
    return mean[0]


def _plan_sim_grid(
    pos: np.ndarray,
    nodes: np.ndarray,
    node_costs: np.ndarray,
    tie_costs: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Enumerate reachable 25-step 2px endpoints and walk shortest waypoints."""
    pos_eff = (
        pos.astype(np.float64)
        if bool(G.is_free(pos[None])[0])
        else G.project_free(pos)
    )
    r_px = PLAN_STEPS * G.SPEED
    box = np.flatnonzero(np.abs(nodes - pos_eff).max(axis=1) <= r_px + 1e-9)
    reach = box[
        G.exact_steps_to_goal(nodes[box], pos_eff, speed=G.SPEED) <= PLAN_STEPS
    ]
    if len(reach) == 0:
        return np.zeros((PLAN_STEPS, 2), dtype=np.float32), float('nan')

    c = node_costs[reach]
    min_c = float(c.min())
    if tie_costs is not None:
        ties = reach[c <= min_c + G.TIE_TOL_EXACT]
        chosen = int(ties[int(np.argmin(tie_costs[ties]))])
    else:
        chosen = int(reach[int(np.argmin(c))])
    return (
        G.walk_to_target(pos, nodes[chosen], n_steps=PLAN_STEPS),
        float(node_costs[chosen]),
    )


def _decode_leaf_indices(
    indices: np.ndarray, k: int, n_blocks: int
) -> np.ndarray:
    powers = k ** np.arange(n_blocks - 1, -1, -1, dtype=np.int64)
    return (indices.astype(np.int64)[:, None] // powers[None]) % k


@torch.inference_mode()
def _plan_lewm_grid(
    lm: LeWMEvaluator,
    z0: torch.Tensor,
    leaf_cost_fn,
    exact_cost_fn,
    cem_plan_env: np.ndarray,
    cem_cost: float,
    use_exact_cost: bool = False,
    chunk_size: int = 1 << 16,
    n_blocks: int = N_BLOCKS,
    top_m: int = TOP_M,
) -> tuple[np.ndarray, float, bool]:
    """Enumerate 17^n_blocks directional blocks with TOP_M exact reranking."""
    blocks_env = _direction_blocks()
    k = len(blocks_env)
    blocks_norm = lm.scaler.env_to_norm(blocks_env, n_blocks=1)[:, 0]
    n_leaves = k**n_blocks
    cost_dtype = torch.float64 if use_exact_cost else torch.float32

    if getattr(lm, 'is_fast_lewm', False):
        with (
            O.exact_conv(True),
            O.fast_attention_t1(True),
            O.tf32_matmul(False),
        ):
            leaf_costs = lm.model.predict_grid_leaves(
                z0=z0,
                blocks_norm_17=torch.as_tensor(
                    blocks_norm, dtype=torch.float32, device=lm.device
                ),
                leaf_cost_fn=leaf_cost_fn,
                chunk_size=chunk_size,
                n_blocks=n_blocks,
                cost_dtype=cost_dtype,
            )
    else:
        leaf_costs = torch.empty(n_leaves, dtype=cost_dtype, device=lm.device)
        step_parents = max(1, chunk_size // k)

        with (
            O.exact_conv(True),
            O.fast_attention_t1(True),
            O.tf32_matmul(False),
        ):
            act_emb = lm.model.action_encoder(
                torch.as_tensor(
                    blocks_norm, dtype=torch.float32, device=lm.device
                )[:, None]
            )
            level = z0.to(dtype=torch.float32, device=lm.device).reshape(1, -1)
            for depth in range(n_blocks):
                n_cur = level.size(0)
                is_last = depth == n_blocks - 1
                nxt_parts = [] if not is_last else None
                for i0 in range(0, n_cur, step_parents):
                    zb = level[i0 : i0 + step_parents]
                    m = zb.size(0)
                    zz = zb.repeat_interleave(k, dim=0)
                    aa = act_emb.repeat(m, 1, 1)
                    zn = lm.model.predict(zz[:, None], aa)[:, -1].float()
                    if is_last:
                        leaf_costs[i0 * k : (i0 + m) * k] = leaf_cost_fn(zn)
                    else:
                        nxt_parts.append(zn)
                if not is_last:
                    level = torch.cat(nxt_parts, dim=0)

    m_top = min(int(top_m), n_leaves)
    if use_exact_cost:
        top_idx = torch.sort(leaf_costs, stable=True).indices[:m_top]
    else:
        top_idx = torch.topk(leaf_costs, m_top, largest=False).indices
    top_np = top_idx.cpu().numpy()

    digits = _decode_leaf_indices(top_np, k=k, n_blocks=n_blocks)
    cand_env = blocks_env[digits].reshape(m_top, n_blocks * FRAMESKIP, 2)
    cand_norm = torch.as_tensor(
        lm.scaler.env_to_norm(cand_env, n_blocks=n_blocks), device=lm.device
    )
    with O.exact_conv(True):
        rerank_costs = exact_cost_fn(cand_norm)
        best_j = int(np.argmin(rerank_costs.detach().cpu().numpy()))
        grid_cost = float(
            exact_cost_fn(cand_norm[best_j : best_j + 1])[0].item()
        )

    if float(cem_cost) < grid_cost:
        return cem_plan_env, float(cem_cost), True
    return cand_env[best_j], grid_cost, False


def _make_cem_cost_fn(
    row: int,
    pos: np.ndarray,
    goal_xy: np.ndarray,
    z0,
    z_goal,
    lm,
    ref,
    steps_ref,
    renderer,
):
    use_sim = row in (2, 4)
    use_exact = row in (3, 4)

    def _cost(cand_norm: torch.Tensor) -> torch.Tensor:
        if use_sim:
            plans_env = lm.scaler.norm_to_env(cand_norm)
            p0 = np.broadcast_to(pos.reshape(1, 2), (len(plans_env), 2))
            end_xy = G.rollout_sim(p0, plans_env)[:, -1]
            if use_exact:
                s = G.exact_steps_to_goal(end_xy, goal_xy, speed=G.SPEED)
                return torch.as_tensor(
                    s, dtype=torch.float64, device=cand_norm.device
                )
            z_end = lm.encode_chw(
                renderer.render_chw(end_xy), batch=len(end_xy)
            )
            return (z_end - z_goal[None]).pow(2).sum(dim=-1)

        clipped = lm.scaler.clip_norm(cand_norm)
        if use_exact:
            z_end = lm.rollout_latents(z0, clipped)
            return steps_ref[ref.nearest_idx_tensor(z_end, exact=True)]
        if getattr(lm, 'is_fast_lewm', False) and hasattr(
            lm, 'goal_mse_exact'
        ):
            z_end = lm.rollout_latents(z0, clipped)[:, None, :]
            return lm.goal_mse_exact(z0, z_end, z_goal)
        if hasattr(lm, 'goal_mse_exact'):
            preds = lm.rollout_all(z0, clipped)
            return lm.goal_mse_exact(z0, preds, z_goal)
        z_end = lm.rollout_latents(z0, clipped)
        return (z_end - z_goal[None]).pow(2).sum(dim=-1)

    return _cost


def _make_grid_cost_fns(
    use_exact: bool, z0, z_goal, lm, ref, steps_ref, cost_fn
):
    if use_exact:

        def _leaf(zl: torch.Tensor) -> torch.Tensor:
            return steps_ref[ref.nearest_idx_tensor(zl, exact=False)]

        def _exact(pn: torch.Tensor) -> torch.Tensor:
            z_end = lm.rollout_latents(z0, lm.scaler.clip_norm(pn))
            return steps_ref[ref.nearest_idx_tensor(z_end, exact=True)]

        return _leaf, _exact

    def _leaf_lat(zl: torch.Tensor) -> torch.Tensor:
        return (zl - z_goal[None]).pow(2).sum(-1)

    def _exact_lat(pn: torch.Tensor) -> torch.Tensor:
        return cost_fn(pn).double()

    return _leaf_lat, _exact_lat


@torch.inference_mode()
def _predict_terminal_diagnostics(
    row: int,
    plan: np.ndarray,
    z0: torch.Tensor | None,
    lm,
    ref: Reference | None,
    device: torch.device,
) -> tuple[list[float], float, float, float]:
    """Compute Section-7 terminal predicted latent and 2px 1-NN diagnostics."""
    if row not in (1, 3, 5, 7) or lm is None or z0 is None:
        return [], float('nan'), float('nan'), float('nan')

    plan_norm = torch.as_tensor(
        lm.scaler.env_to_norm(plan, n_blocks=N_BLOCKS),
        dtype=torch.float32,
        device=device,
    )[None]
    with O.exact_conv(True), O.fast_attention_t1(True), O.tf32_matmul(False):
        z_end = lm.rollout_latents(z0, lm.scaler.clip_norm(plan_norm))
    pred_latent = z_end[0].detach().float().cpu().tolist()

    if row in (3, 7) and ref is not None:
        idx = int(ref.nearest_idx_tensor(z_end, exact=True)[0].item())
        pred_x = float(ref.nodes[idx, 0])
        pred_y = float(ref.nodes[idx, 1])
        nn_dist2 = float(
            (z_end[0].float() - ref.latents[idx].float())
            .pow(2)
            .sum()
            .clamp(min=0.0)
            .item()
        )
        return pred_latent, pred_x, pred_y, nn_dist2

    return pred_latent, float('nan'), float('nan'), float('nan')


def _plan_step(
    row: int,
    cur: np.ndarray,
    goal_eff: np.ndarray,
    z0,
    z_goal,
    lm,
    ref,
    nodes: np.ndarray,
    steps_ref,
    sim_node_costs,
    sim_tie_costs,
    renderer: GpuRenderer,
    gen: torch.Generator,
    device: torch.device,
) -> tuple[np.ndarray, bool, float, list[float], float, float, float]:
    use_enum = row in (5, 6, 7, 8)
    use_sim = row in (2, 4, 6, 8)
    use_exact = row in (3, 4, 7, 8)

    if use_enum and use_sim:
        plan, planner_cost = _plan_sim_grid(
            cur, nodes, sim_node_costs, tie_costs=sim_tie_costs
        )
        return (
            plan,
            False,
            float(planner_cost),
            [],
            float('nan'),
            float('nan'),
            float('nan'),
        )

    base_row = row - 4 if use_enum else row
    cost_fn = _make_cem_cost_fn(
        base_row, cur, goal_eff, z0, z_goal, lm, ref, steps_ref, renderer
    )
    mean_norm = _plan_cem_norm(cost_fn, gen, device)
    cem_env = np.clip(lm.scaler.norm_to_env(mean_norm), -1.0, 1.0)
    with O.exact_conv(True):
        cem_cost = float(cost_fn(mean_norm[None])[0].item())

    if not use_enum:
        plan, planner_cost, used_fb = cem_env, cem_cost, False
    else:
        leaf_fn, exact_fn = _make_grid_cost_fns(
            use_exact, z0, z_goal, lm, ref, steps_ref, cost_fn
        )
        plan, planner_cost, used_fb = _plan_lewm_grid(
            lm,
            z0,
            leaf_fn,
            exact_fn,
            cem_env,
            cem_cost,
            use_exact_cost=use_exact,
        )

    pred_latent, pred_x, pred_y, nn_dist2 = _predict_terminal_diagnostics(
        row, plan, z0, lm, ref, device
    )
    return (
        plan,
        used_fb,
        float(planner_cost),
        pred_latent,
        pred_x,
        pred_y,
        nn_dist2,
    )


def _run_episode(
    row: int,
    task,
    lm,
    ref,
    renderer: GpuRenderer,
    frames_db,
    cem_seed: int,
    device: torch.device,
) -> tuple[dict, list[dict], list[dict]]:
    start_xy = np.array([task.start_x, task.start_y], dtype=np.float32)
    goal_xy = np.array([task.goal_x, task.goal_y], dtype=np.float32)
    goal_eff = G.project_free(goal_xy)
    budget = int(2 * task.k)
    cur = start_xy.copy()
    task_id = int(task.task_id)
    start_id = int(task.start_id)
    k_val = int(task.k)
    row_val = int(row)
    gx = float(goal_xy[0])
    gy = float(goal_xy[1])

    step_rows = [
        {
            'task_id': task_id,
            'start_id': start_id,
            'k': k_val,
            'row': row_val,
            't': 0,
            'planning_idx': -1,
            'x': float(cur[0]),
            'y': float(cur[1]),
            'goal_x': gx,
            'goal_y': gy,
        }
    ]
    plan_rows: list[dict] = []

    if float(np.linalg.norm(cur - goal_xy)) < G.SUCCESS_R:
        ep = {
            'task_id': task_id,
            'start_id': start_id,
            'k': k_val,
            'solved': True,
            'solved_step': 0,
            'n_plannings': 0,
            'final_x': float(cur[0]),
            'final_y': float(cur[1]),
            'cem_fallbacks': 0,
            'goal_x': gx,
            'goal_y': gy,
            'mean_nn_dist2': float('nan'),
            'max_nn_dist2': float('nan'),
        }
        return ep, step_rows, plan_rows

    use_enum = row in (5, 6, 7, 8)
    use_sim = row in (2, 4, 6, 8)
    use_exact = row in (3, 4, 7, 8)

    if lm is not None and not use_exact:
        g_chw = (
            frames_db.frame_chw(task.goal_row)
            if (frames_db is not None and hasattr(task, 'goal_row'))
            else renderer.render_chw(goal_xy)[0]
        )
        z_goal = lm.encode_one(g_chw)
    else:
        z_goal = None

    nodes = ref.nodes if ref is not None else G.lattice_2px(2.0)
    steps_nodes = (
        G.exact_steps_to_goal(nodes, goal_eff, speed=G.SPEED)
        if (use_exact and (not use_sim or use_enum))
        else None
    )
    steps_ref = (
        torch.as_tensor(steps_nodes, dtype=torch.float64, device=device)
        if (use_exact and not use_sim)
        else None
    )
    sim_node_costs, sim_tie_costs = None, None
    if use_enum and use_sim:
        if use_exact:
            sim_node_costs = steps_nodes
            sim_tie_costs = G.geodesic_to_goal(nodes, goal_eff, metric='l2')
        else:
            sim_node_costs = (
                (ref.latents - z_goal[None])
                .pow(2)
                .sum(-1)
                .double()
                .cpu()
                .numpy()
            )

    step_idx, n_plans, n_fallbacks = 0, 0, 0
    solved, solved_step = False, -1

    while step_idx < budget and not solved:
        if lm is not None and not use_sim:
            s_chw = (
                frames_db.frame_chw(task.start_row)
                if (
                    n_plans == 0
                    and frames_db is not None
                    and hasattr(task, 'start_row')
                )
                else renderer.render_chw(cur)[0]
            )
            z0 = lm.encode_one(s_chw)
        else:
            z0 = None

        cur_plan_idx = n_plans
        env_step_start = step_idx
        agent_x = float(cur[0])
        agent_y = float(cur[1])
        gen = _planning_generator(
            cem_seed, task.task_id, task.k, n_plans, device
        )
        (
            plan,
            used_fb,
            planner_cost,
            pred_latent,
            pred_x,
            pred_y,
            nn_dist2,
        ) = _plan_step(
            row,
            cur,
            goal_eff,
            z0,
            z_goal,
            lm,
            ref,
            nodes,
            steps_ref,
            sim_node_costs,
            sim_tie_costs,
            renderer,
            gen,
            device,
        )
        plan_rows.append(
            {
                'task_id': task_id,
                'start_id': start_id,
                'k': k_val,
                'row': row_val,
                'planning_idx': int(cur_plan_idx),
                'env_step_start': int(env_step_start),
                'agent_x': agent_x,
                'agent_y': agent_y,
                'goal_x': gx,
                'goal_y': gy,
                'plan': np.asarray(plan, dtype=np.float32)
                .reshape(-1)
                .tolist(),
                'planner_cost': float(planner_cost),
                'pred_latent': pred_latent,
                'pred_x': float(pred_x),
                'pred_y': float(pred_y),
                'nn_dist2': float(nn_dist2),
                'fallback_used': bool(used_fb),
            }
        )
        n_fallbacks += int(used_fb)
        n_plans += 1
        for act in plan:
            if step_idx >= budget:
                break
            cur = G.step_sim(cur[None], act[None], speed=G.SPEED)[0]
            step_idx += 1
            step_rows.append(
                {
                    'task_id': task_id,
                    'start_id': start_id,
                    'k': k_val,
                    'row': row_val,
                    't': int(step_idx),
                    'planning_idx': int(cur_plan_idx),
                    'x': float(cur[0]),
                    'y': float(cur[1]),
                    'goal_x': gx,
                    'goal_y': gy,
                }
            )
            if float(np.linalg.norm(cur - goal_xy)) < G.SUCCESS_R:
                solved, solved_step = True, step_idx
                break

    if ref is not None and row in (3, 7) and plan_rows:
        nn_vals = [p['nn_dist2'] for p in plan_rows]
        mean_nn = float(np.mean(nn_vals))
        max_nn = float(np.max(nn_vals))
    else:
        mean_nn = float('nan')
        max_nn = float('nan')

    ep = {
        'task_id': task_id,
        'start_id': start_id,
        'k': k_val,
        'solved': solved,
        'solved_step': solved_step,
        'n_plannings': n_plans,
        'final_x': float(cur[0]),
        'final_y': float(cur[1]),
        'cem_fallbacks': n_fallbacks,
        'goal_x': gx,
        'goal_y': gy,
        'mean_nn_dist2': mean_nn,
        'max_nn_dist2': max_nn,
    }
    return ep, step_rows, plan_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Evaluate one row of the Two-Room 2^3 benchmark.'
    )
    parser.add_argument('--row', type=int, choices=range(1, 9), required=True)
    parser.add_argument(
        '--tasks',
        type=Path,
        default=Path('benchmark/tworoom/tasks/tasks.parquet'),
    )
    parser.add_argument(
        '--ckpt', type=Path, default=None, help='LeWM checkpoint'
    )
    parser.add_argument(
        '--dataset', type=Path, default=None, help='Two-Room HDF5 dataset'
    )
    parser.add_argument(
        '--ref', type=Path, default=None, help='Cached 2px 1-NN .npz'
    )
    parser.add_argument('--action-mean', type=float, nargs=2, default=None)
    parser.add_argument('--action-scale', type=float, nargs=2, default=None)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--cem-seed', type=int, default=0)
    parser.add_argument('--starts', type=str, default=None, help='Slice a:b')
    parser.add_argument('--max-tasks', type=int, default=None)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)

    needs_model = args.row not in (4, 8)
    if needs_model and args.ckpt is None:
        parser.error(f'--ckpt is required for row {args.row}')

    resolved_dev = (
        'cpu'
        if (args.device.startswith('cuda') and not torch.cuda.is_available())
        else args.device
    )
    device = torch.device(resolved_dev)
    stats_cache = (
        args.ref.with_suffix('.action_stats.json')
        if args.ref is not None
        else args.out_dir / 'action_stats.json'
    )
    scaler = (
        ActionScaler()
        if args.row == 8
        else ActionScaler.from_sources(
            args.dataset,
            args.ckpt,
            args.action_mean,
            args.action_scale,
            cache_path=stats_cache if args.dataset is not None else None,
        )
    )
    renderer = None if args.row in (4, 8) else GpuRenderer(device=device)
    frames_db = (
        O.TwoRoomFrames(args.dataset)
        if (needs_model and args.dataset and args.dataset.exists())
        else None
    )

    if needs_model:
        lm = LeWMEvaluator(args.ckpt, scaler=scaler, device=resolved_dev)
        eff_lm = lm
    else:
        holder = type('_ScalerHolder', (), {'scaler': scaler})()
        lm = None
        eff_lm = None if args.row == 8 else holder

    ref = None
    if args.row in (3, 6, 7):
        if args.ref is not None and args.ref.exists():
            ref = Reference.load(
                args.ref, device=device, expect_ckpt=args.ckpt
            )
        else:
            ref = Reference.build(lm, renderer)
            if args.ref is not None:
                ref.save(args.ref)

    tasks = pd.read_parquet(args.tasks)
    if args.starts:
        lo_s, hi_s = args.starts.split(':')
        lo = int(lo_s or 0)
        hi = int(hi_s) if hi_s else None
        keep = np.sort(tasks['start_id'].unique())[lo:hi]
        tasks = tasks[tasks['start_id'].isin(keep)].reset_index(drop=True)
    if args.max_tasks is not None:
        tasks = tasks.head(args.max_tasks)

    rows: list[dict] = []
    all_steps: list[dict] = []
    all_plannings: list[dict] = []
    for t in tasks.itertuples(index=False):
        ep, step_rows, plan_rows = _run_episode(
            args.row,
            t,
            eff_lm,
            ref,
            renderer,
            frames_db,
            args.cem_seed,
            device,
        )
        rows.append(ep)
        all_steps.extend(step_rows)
        all_plannings.extend(plan_rows)
    if frames_db is not None:
        frames_db.close()

    out_row = args.out_dir / f'row_{args.row}'
    out_row.mkdir(parents=True, exist_ok=True)
    episodes_table = pa.Table.from_pylist(rows, schema=EPISODES_SCHEMA)
    pq.write_table(episodes_table, out_row / 'episodes.parquet')
    df = episodes_table.to_pandas()

    steps_table = pa.Table.from_pylist(all_steps, schema=STEPS_SCHEMA)
    pq.write_table(steps_table, out_row / 'steps.parquet')

    plannings_table = pa.Table.from_pylist(
        all_plannings, schema=PLANNINGS_SCHEMA
    )
    pq.write_table(plannings_table, out_row / 'plannings.parquet')

    summary = {
        'row': args.row,
        'n_tasks': len(df),
        'cem_fallbacks': int(df['cem_fallbacks'].sum()) if len(df) else 0,
        'by_k': {
            str(int(k)): {
                'n': len(g),
                'success_pct': float(100.0 * g['solved'].mean()),
            }
            for k, g in df.groupby('k')
        },
    }
    (out_row / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
