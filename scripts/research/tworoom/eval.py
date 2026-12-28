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
from gymnasium.spaces import Box
from stable_pretraining import data as dt

from stable_worldmodel.planning import GoalMSE
from stable_worldmodel.planning.solver import GradientSolver
from stable_worldmodel.policy import PlanConfig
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
PGD_SAMPLES = 45
PGD_STEPS = 30
PGD_LR = 0.25
PGD_ETA_MIN = 0.02
PGD_BETAS = (0.9, 0.999)
PGD_WEIGHT_DECAY = 0.0
PGD_GRAD_CLIP = 100.0
PGD_SOFT_KNN_TAU = 8.0
PGD_CONFIG = {
    'samples': PGD_SAMPLES,
    'steps': PGD_STEPS,
    'optimizer': 'Adam',
    'lr': PGD_LR,
    'eta_min': PGD_ETA_MIN,
    'betas': list(PGD_BETAS),
    'weight_decay': PGD_WEIGHT_DECAY,
    'lr_schedule': 'cosine',
    'grad_clip': PGD_GRAD_CLIP,
    'best_iterate': True,
    'soft_knn_tau': PGD_SOFT_KNN_TAU,
}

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
        ('plan', pa.list_(pa.float32())),
        ('planner_cost', pa.float64()),
        ('pred_x', pa.float64()),
        ('pred_y', pa.float64()),
        ('fallback_used', pa.bool_()),
        ('nn_dist2', pa.float64()),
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
        ('pgd_fallbacks', pa.int64()),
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
        self.model.requires_grad_(False)
        self.is_fast_lewm = hasattr(
            self.model, 'rollout_terminal'
        ) and hasattr(self.model, 'predict_grid_leaves')
        self.has_latent_cost = callable(
            getattr(self.model, 'latent_cost', None)
        )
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
        x = x_u8.to(dtype=torch.float32, device=self.device) * (1.0 / 255.0)
        return (x - self.img_mean) / self.img_std

    @torch.no_grad()
    def encode_one(self, frame_chw: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Encode a single (3, H, W) uint8 frame with batch size 1 in fp32."""
        x = torch.as_tensor(frame_chw, device=self.device)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        xi = self._preprocess(x)
        return self.model.encode({'pixels': xi[:, None]})['emb'][0, 0].float()

    @torch.no_grad()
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

    def encode_pixels_diff(self, frames_f32: torch.Tensor) -> torch.Tensor:
        """Differentiably encode (B, 3, H, W) float32 [0, 255] frames -> (B, D)."""
        xi = self._preprocess(frames_f32)
        return self.model.encode({'pixels': xi[:, None]})['emb'][:, 0].float()

    @torch.no_grad()
    def rollout_all(
        self, z0: torch.Tensor, blocks_norm: torch.Tensor
    ) -> torch.Tensor:
        """Roll out (B, H, 10) normalized blocks from z0 (D,) -> (B, H, D)."""
        plans = torch.as_tensor(
            blocks_norm, dtype=torch.float32, device=self.device
        )
        if self.is_fast_lewm:
            return self.model.rollout_all(z0, plans)
        b, h = plans.shape[:2]
        z_start = z0.to(dtype=torch.float32, device=self.device)
        if z_start.dim() == 1:
            z_start = z_start.view(1, -1)
        if z_start.size(0) == 1 and b > 1:
            z_start = z_start.expand(b, -1)
        elif z_start.size(0) != b:
            raise ValueError(
                f'z0 batch size {z_start.size(0)} != plans batch {b}'
            )
        act = self.model.action_encoder(plans)
        embs = [z_start]
        for t in range(h):
            emb_trunc = torch.stack(embs[-1:], dim=1)
            nxt = self.model.predict(emb_trunc, act[:, t : t + 1])[:, -1]
            embs.append(nxt)
        return torch.stack(embs[1:], dim=1).float()

    @torch.no_grad()
    def rollout_latents(
        self, z0: torch.Tensor, blocks_norm: torch.Tensor
    ) -> torch.Tensor:
        if self.is_fast_lewm:
            plans = torch.as_tensor(
                blocks_norm, dtype=torch.float32, device=self.device
            )
            return self.model.rollout_terminal(z0, plans)
        return self.rollout_all(z0, blocks_norm)[:, -1]

    def rollout_all_diff(
        self, z0: torch.Tensor, blocks_norm: torch.Tensor
    ) -> torch.Tensor:
        """Differentiably roll out (B, H, 10) blocks with history_size=1."""
        plans = blocks_norm.to(dtype=torch.float32, device=self.device)
        if self.is_fast_lewm:
            return self.model.rollout_all(z0, plans)
        b, h = plans.shape[:2]
        z_start = z0.to(dtype=torch.float32, device=self.device)
        if z_start.dim() == 1:
            z_start = z_start.view(1, -1)
        if z_start.size(0) == 1 and b > 1:
            z_start = z_start.expand(b, -1)
        elif z_start.size(0) != b:
            raise ValueError(
                f'z0 batch size {z_start.size(0)} != plans batch {b}'
            )
        act = self.model.action_encoder(plans)
        embs = [z_start]
        for t in range(h):
            emb_trunc = torch.stack(embs[-1:], dim=1)
            nxt = self.model.predict(emb_trunc, act[:, t : t + 1])[:, -1]
            embs.append(nxt)
        return torch.stack(embs[1:], dim=1).float()

    def rollout_latents_diff(
        self, z0: torch.Tensor, blocks_norm: torch.Tensor
    ) -> torch.Tensor:
        if self.is_fast_lewm:
            plans = blocks_norm.to(dtype=torch.float32, device=self.device)
            return self.model.rollout_terminal(z0, plans)
        return self.rollout_all_diff(z0, blocks_norm)[:, -1]

    @torch.no_grad()
    def goal_mse_exact(
        self, z0: torch.Tensor, preds: torch.Tensor, z_goal: torch.Tensor
    ) -> torch.Tensor:
        s = preds.shape[0]
        z0_exp = z0.reshape(1, -1).expand(s, -1)
        pe = torch.cat([z0_exp[:, None], preds], dim=1)[None]
        return self._goal_mse(
            {'predicted_emb': pe, 'goal_emb': z_goal.reshape(1, 1, -1)}
        )[0]

    def latent_cost(
        self, z_source: torch.Tensor, z_target: torch.Tensor
    ) -> torch.Tensor:
        """Compute directed latent distance d(z_source, z_target) >= 0."""
        if self.has_latent_cost:
            return self.model.latent_cost(z_source, z_target)
        if z_target.dim() == 1 and z_source.dim() > 1:
            z_target = z_target.unsqueeze(0)
        return (z_source - z_target).pow(2).sum(dim=-1)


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
    has_lc = bool(getattr(lm, 'has_latent_cost', False))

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
            if has_lc:
                return lm.latent_cost(z_end, z_goal)
            return (z_end - z_goal[None]).pow(2).sum(dim=-1)

        clipped = lm.scaler.clip_norm(cand_norm)
        if use_exact:
            z_end = lm.rollout_latents(z0, clipped)
            return steps_ref[ref.nearest_idx_tensor(z_end, exact=True)]
        if has_lc:
            z_end = lm.rollout_latents(z0, clipped)
            return lm.latent_cost(z_end, z_goal)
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

    has_lc = bool(getattr(lm, 'has_latent_cost', False))

    def _leaf_lat(zl: torch.Tensor) -> torch.Tensor:
        if has_lc:
            return lm.latent_cost(zl, z_goal)
        return (zl - z_goal[None]).pow(2).sum(-1)

    def _exact_lat(pn: torch.Tensor) -> torch.Tensor:
        return cost_fn(pn).double()

    return _leaf_lat, _exact_lat


class _Row1PGDCost:
    def __init__(
        self, lm: LeWMEvaluator, z0: torch.Tensor, z_goal: torch.Tensor
    ):
        self.lm = lm
        self.z0 = z0
        self.z_goal = z_goal

    def criterion(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        return self.get_cost(info_dict, action_candidates)

    def get_cost(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        if getattr(self.lm, 'has_latent_cost', False):
            with O.fast_attention_t1(True):
                z_end = self.lm.rollout_latents_diff(
                    self.z0, action_candidates[0]
                )
            return self.lm.latent_cost(z_end, self.z_goal)[None]
        if getattr(self.lm, 'is_fast_lewm', False):
            with O.fast_attention_t1(True):
                preds = self.lm.rollout_latents_diff(
                    self.z0, action_candidates[0]
                )[:, None, :]
        else:
            with O.fast_attention_t1(True):
                preds = self.lm.rollout_all_diff(self.z0, action_candidates[0])
        z0_exp = self.z0.reshape(1, -1).expand(preds.shape[0], -1)
        pe = torch.cat([z0_exp[:, None], preds], dim=1)[None]
        return self.lm._goal_mse(
            {'predicted_emb': pe, 'goal_emb': self.z_goal.reshape(1, 1, -1)}
        )


class _Row2PGDCost:
    def __init__(
        self,
        lm: LeWMEvaluator,
        renderer: GpuRenderer,
        cur: np.ndarray,
        z_goal: torch.Tensor,
    ):
        self.lm = lm
        self.renderer = renderer
        self.pos0 = torch.as_tensor(
            cur, dtype=torch.float32, device=lm.device
        ).view(1, 2)
        self.z_goal = z_goal

    def criterion(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        return self.get_cost(info_dict, action_candidates)

    def get_cost(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        plans_env = self.lm.scaler.norm_to_env_tensor(action_candidates[0])
        pos0 = self.pos0.expand(plans_env.shape[0], 2)
        end_xy = O.diff_rollout_pushout(pos0, plans_env)[:, -1]
        frames_ste = self.renderer.render_chw_ste(end_xy)
        z_end = self.lm.encode_pixels_diff(frames_ste)
        if getattr(self.lm, 'has_latent_cost', False):
            return self.lm.latent_cost(z_end, self.z_goal)[None]
        return (z_end - self.z_goal[None]).pow(2).sum(dim=-1)[None]


class _Row3PGDCost:
    def __init__(
        self,
        lm: LeWMEvaluator,
        z0: torch.Tensor,
        ref: Reference,
        steps_ref: torch.Tensor,
        tau: float = PGD_SOFT_KNN_TAU,
    ):
        self.lm = lm
        self.z0 = z0
        self.ref = ref
        self.steps_ref = steps_ref
        self.tau = float(tau)

    def criterion(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        return self.get_cost(info_dict, action_candidates)

    def get_cost(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        with O.fast_attention_t1(True), O.tf32_matmul(False):
            z_end = self.lm.rollout_latents_diff(self.z0, action_candidates[0])
            cost, _ = O.soft_knn_cost(
                z_end,
                self.ref.latents,
                self.steps_ref,
                tau=self.tau,
                ref_norms=self.ref.norms,
            )
        return cost[None]


class _Row4PGDCost:
    def __init__(
        self,
        scaler: ActionScaler,
        cur: np.ndarray,
        grid_2d: torch.Tensor,
        device: torch.device,
    ):
        self.scaler = scaler
        self.pos0 = torch.as_tensor(
            cur, dtype=torch.float32, device=device
        ).view(1, 2)
        self.grid_2d = grid_2d

    def criterion(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        return self.get_cost(info_dict, action_candidates)

    def get_cost(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        plans_env = self.scaler.norm_to_env_tensor(action_candidates[0])
        pos0 = self.pos0.expand(plans_env.shape[0], 2)
        end_xy = O.diff_rollout_pushout(pos0, plans_env)[:, -1]
        return O.bilinear_2px_lookup(self.grid_2d, end_xy)[None]


def _pgd_init_blocks(
    scaler: ActionScaler, gen: torch.Generator, device: torch.device
) -> torch.Tensor:
    low_t, high_t = scaler.bounds_tensors(device)
    init = torch.empty(
        (1, PGD_SAMPLES, N_BLOCKS, BLOCK_DIM),
        device=device,
        dtype=torch.float32,
    )
    init[0, 0] = scaler.zero_norm_block(device, n_blocks=N_BLOCKS)
    u = torch.rand(
        (1, PGD_SAMPLES - 1, N_BLOCKS, BLOCK_DIM),
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    init[:, 1:] = low_t + (high_t - low_t) * u
    return init


def _solve_pgd(
    cost_obj,
    scaler: ActionScaler,
    gen: torch.Generator,
    device: torch.device,
    use_sdpa_math: bool = False,
) -> dict:
    solver = GradientSolver(
        cost=cost_obj,
        n_steps=PGD_STEPS,
        num_samples=PGD_SAMPLES,
        optimizer_cls=torch.optim.Adam,
        optimizer_kwargs={
            'lr': PGD_LR,
            'betas': PGD_BETAS,
            'weight_decay': PGD_WEIGHT_DECAY,
        },
        grad_clip=PGD_GRAD_CLIP,
        action_bounds=scaler.bounds_tensors(device),
        lr_schedule={'type': 'cosine', 'eta_min': PGD_ETA_MIN},
        best_iterate=True,
        return_candidates=True,
        device=device,
    )
    solver.configure(
        action_space=Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
        n_envs=1,
        config=PlanConfig(
            horizon=N_BLOCKS,
            receding_horizon=N_BLOCKS,
            action_block=FRAMESKIP,
        ),
    )
    init = _pgd_init_blocks(scaler, gen, device)
    info = {'env_idx': torch.zeros(1, device=device)}
    if use_sdpa_math:
        with torch.nn.attention.sdpa_kernel(
            torch.nn.attention.SDPBackend.MATH
        ):
            return solver.solve(info, init_action=init, generator=gen)
    return solver.solve(info, init_action=init, generator=gen)


def _decode_ref_plan(
    lm: LeWMEvaluator,
    ref: Reference,
    z0: torch.Tensor,
    plan_env: np.ndarray,
    device: torch.device,
) -> tuple[float, float, float]:
    with (
        torch.no_grad(),
        O.exact_conv(True),
        O.fast_attention_t1(True),
        O.tf32_matmul(False),
    ):
        plan_norm = torch.as_tensor(
            lm.scaler.env_to_norm(plan_env, n_blocks=N_BLOCKS),
            dtype=torch.float32,
            device=device,
        )[None]
        z_end = lm.rollout_latents(z0, lm.scaler.clip_norm(plan_norm))
        pred_xy = ref.predict_xy(z_end)[0]
        nn_dist2 = float(
            O.nn_dist2_fp32(z_end, ref.latents, ref_norms=ref.norms)
            .min()
            .clamp(min=0.0)
            .item()
        )
    return float(pred_xy[0]), float(pred_xy[1]), nn_dist2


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
    search: str = 'cem',
    grid_2d: torch.Tensor | None = None,
) -> tuple[np.ndarray, float, float, float, bool, float]:
    use_enum = row in (5, 6, 7, 8)
    use_sim = row in (2, 4, 6, 8)
    use_exact = row in (3, 4, 7, 8)

    if use_enum and use_sim:
        plan, planner_cost = _plan_sim_grid(
            cur, nodes, sim_node_costs, tie_costs=sim_tie_costs
        )
        end_xy = G.rollout_sim(cur[None], plan[None])[0, -1]
        return (
            plan,
            float(planner_cost),
            float(end_xy[0]),
            float(end_xy[1]),
            False,
            float('nan'),
        )

    base_row = row - 4 if use_enum else row

    if search == 'cem':
        cost_fn = _make_cem_cost_fn(
            base_row, cur, goal_eff, z0, z_goal, lm, ref, steps_ref, renderer
        )
        mean_norm = _plan_cem_norm(cost_fn, gen, device)
        cem_env = np.clip(lm.scaler.norm_to_env(mean_norm), -1.0, 1.0)
        if not use_enum:
            with torch.inference_mode():
                planner_cost = float(cost_fn(mean_norm[None])[0].item())
            if use_sim:
                end_xy = G.rollout_sim(cur[None], cem_env[None])[0, -1]
                return (
                    cem_env,
                    planner_cost,
                    float(end_xy[0]),
                    float(end_xy[1]),
                    False,
                    float('nan'),
                )
            if use_exact:
                pred_x, pred_y, nn_dist2 = _decode_ref_plan(
                    lm, ref, z0, cem_env, device
                )
                return cem_env, planner_cost, pred_x, pred_y, False, nn_dist2
            return (
                cem_env,
                planner_cost,
                float('nan'),
                float('nan'),
                False,
                float('nan'),
            )

        with O.exact_conv(True):
            cem_cost = float(cost_fn(mean_norm[None])[0].item())
        leaf_fn, exact_fn = _make_grid_cost_fns(
            use_exact, z0, z_goal, lm, ref, steps_ref, cost_fn
        )
        plan, grid_cost, used_fb = _plan_lewm_grid(
            lm,
            z0,
            leaf_fn,
            exact_fn,
            cem_env,
            cem_cost,
            use_exact_cost=use_exact,
        )
        if use_exact:
            pred_x, pred_y, nn_dist2 = _decode_ref_plan(
                lm, ref, z0, plan, device
            )
            return plan, float(grid_cost), pred_x, pred_y, used_fb, nn_dist2
        return (
            plan,
            float(grid_cost),
            float('nan'),
            float('nan'),
            used_fb,
            float('nan'),
        )

    # PGD search dispatch across Rows 1..5, 7.
    if base_row == 1:
        out = _solve_pgd(_Row1PGDCost(lm, z0, z_goal), lm.scaler, gen, device)
        pgd_norm = out['actions'][0]
        pgd_env = np.clip(lm.scaler.norm_to_env(pgd_norm), -1.0, 1.0)
        if not use_enum:
            return (
                pgd_env,
                float(out['costs'][0]),
                float('nan'),
                float('nan'),
                False,
                float('nan'),
            )
        with (
            torch.no_grad(),
            O.exact_conv(True),
            O.fast_attention_t1(True),
            O.tf32_matmul(False),
        ):
            pgd_clipped = lm.scaler.clip_norm(pgd_norm.to(device=device))[None]
            if getattr(lm, 'has_latent_cost', False):
                z_end_pgd = lm.rollout_latents(z0, pgd_clipped)
                pgd_cost = float(lm.latent_cost(z_end_pgd, z_goal)[0].item())
            elif getattr(lm, 'is_fast_lewm', False):
                preds_pgd = lm.rollout_latents(z0, pgd_clipped)[:, None, :]
                pgd_cost = float(
                    lm.goal_mse_exact(z0, preds_pgd, z_goal)[0].item()
                )
            else:
                preds_pgd = lm.rollout_all(z0, pgd_clipped)
                pgd_cost = float(
                    lm.goal_mse_exact(z0, preds_pgd, z_goal)[0].item()
                )
        cost_fn = _make_cem_cost_fn(
            1, cur, goal_eff, z0, z_goal, lm, ref, steps_ref, renderer
        )
        leaf_fn, base_exact_fn = _make_grid_cost_fns(
            False, z0, z_goal, lm, ref, steps_ref, cost_fn
        )

        def exact_fn(pn: torch.Tensor) -> torch.Tensor:
            with O.fast_attention_t1(True), O.tf32_matmul(False):
                return base_exact_fn(pn)

        plan, grid_cost, used_fb = _plan_lewm_grid(
            lm, z0, leaf_fn, exact_fn, pgd_env, pgd_cost, use_exact_cost=False
        )
        return (
            plan,
            float(grid_cost),
            float('nan'),
            float('nan'),
            used_fb,
            float('nan'),
        )

    if base_row == 2:
        out = _solve_pgd(
            _Row2PGDCost(lm, renderer, cur, z_goal),
            lm.scaler,
            gen,
            device,
            use_sdpa_math=True,
        )
        cands_norm = out['candidates'][0]
        with torch.no_grad():
            plans_env = np.clip(lm.scaler.norm_to_env(cands_norm), -1.0, 1.0)
            p0 = np.broadcast_to(cur.reshape(1, 2), (len(plans_env), 2))
            end_xy = G.rollout_sim(p0, plans_env)[:, -1]
            z_end = lm.encode_chw(
                renderer.render_chw(end_xy), batch=len(end_xy)
            )
            if getattr(lm, 'has_latent_cost', False):
                exact_costs = lm.latent_cost(z_end, z_goal)
            else:
                exact_costs = (z_end - z_goal[None]).pow(2).sum(dim=-1)
            best_s = int(torch.argmin(exact_costs).item())
        return (
            plans_env[best_s],
            float(exact_costs[best_s].item()),
            float(end_xy[best_s, 0]),
            float(end_xy[best_s, 1]),
            False,
            float('nan'),
        )

    if base_row == 3:
        out = _solve_pgd(
            _Row3PGDCost(lm, z0, ref, steps_ref), lm.scaler, gen, device
        )
        pgd_norm = out['actions'][0]
        pgd_env = np.clip(lm.scaler.norm_to_env(pgd_norm), -1.0, 1.0)
        if not use_enum:
            pred_x, pred_y, nn_dist2 = _decode_ref_plan(
                lm, ref, z0, pgd_env, device
            )
            return (
                pgd_env,
                float(out['costs'][0]),
                pred_x,
                pred_y,
                False,
                nn_dist2,
            )
        with (
            torch.no_grad(),
            O.exact_conv(True),
            O.fast_attention_t1(True),
            O.tf32_matmul(False),
        ):
            pgd_clipped = lm.scaler.clip_norm(pgd_norm.to(device=device))[None]
            z_end_pgd = lm.rollout_latents(z0, pgd_clipped)
            pgd_hard_1nn_cost = float(
                steps_ref[ref.nearest_idx_tensor(z_end_pgd, exact=True)][
                    0
                ].item()
            )
        leaf_fn, base_exact_fn = _make_grid_cost_fns(
            True, z0, z_goal, lm, ref, steps_ref, cost_fn=None
        )

        def exact_fn(pn: torch.Tensor) -> torch.Tensor:
            with O.fast_attention_t1(True), O.tf32_matmul(False):
                return base_exact_fn(pn)

        plan, grid_cost, used_fb = _plan_lewm_grid(
            lm,
            z0,
            leaf_fn,
            exact_fn,
            pgd_env,
            pgd_hard_1nn_cost,
            use_exact_cost=True,
        )
        pred_x, pred_y, nn_dist2 = _decode_ref_plan(lm, ref, z0, plan, device)
        return plan, float(grid_cost), pred_x, pred_y, used_fb, nn_dist2

    if base_row == 4:
        out = _solve_pgd(
            _Row4PGDCost(lm.scaler, cur, grid_2d, device),
            lm.scaler,
            gen,
            device,
        )
        cands_norm = out['candidates'][0]
        with torch.no_grad():
            plans_env = np.clip(lm.scaler.norm_to_env(cands_norm), -1.0, 1.0)
            p0 = np.broadcast_to(cur.reshape(1, 2), (len(plans_env), 2))
            end_xy = G.rollout_sim(p0, plans_env)[:, -1]
            exact_costs = G.exact_steps_to_goal(
                end_xy, goal_eff, speed=G.SPEED
            )
            best_s = int(np.argmin(exact_costs))
        return (
            plans_env[best_s],
            float(exact_costs[best_s]),
            float(end_xy[best_s, 0]),
            float(end_xy[best_s, 1]),
            False,
            float('nan'),
        )

    raise ValueError(
        f'Unsupported row/search combination: row={row}, {search}'
    )


def _run_episode(
    row: int,
    task,
    lm,
    ref,
    renderer: GpuRenderer,
    frames_db,
    search_seed: int,
    device: torch.device,
    search: str = 'cem',
) -> tuple[dict, list[dict], list[dict]]:
    start_xy = np.array([task.start_x, task.start_y], dtype=np.float32)
    goal_xy = np.array([task.goal_x, task.goal_y], dtype=np.float32)
    goal_eff = G.project_free(goal_xy)
    budget = int(2 * task.k)
    cur = start_xy.copy()

    step_rows = [
        {
            'task_id': int(task.task_id),
            'start_id': int(task.start_id),
            'k': int(task.k),
            'row': int(row),
            't': 0,
            'planning_idx': -1,
            'x': float(cur[0]),
            'y': float(cur[1]),
        }
    ]
    plan_rows: list[dict] = []

    if float(np.linalg.norm(cur - goal_xy)) < G.SUCCESS_R:
        ep = {
            'task_id': int(task.task_id),
            'start_id': int(task.start_id),
            'k': int(task.k),
            'solved': True,
            'solved_step': 0,
            'n_plannings': 0,
            'final_x': float(cur[0]),
            'final_y': float(cur[1]),
            'cem_fallbacks': 0,
            'pgd_fallbacks': 0,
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
    grid_2d = (
        O.build_steps_grid_2px(goal_eff, device)
        if (row == 4 and search == 'pgd')
        else None
    )
    sim_node_costs, sim_tie_costs = None, None
    if use_enum and use_sim:
        if use_exact:
            sim_node_costs = steps_nodes
            sim_tie_costs = G.geodesic_to_goal(nodes, goal_eff, metric='l2')
        elif getattr(lm, 'has_latent_cost', False):
            with torch.no_grad():
                sim_node_costs = (
                    lm.latent_cost(ref.latents, z_goal).double().cpu().numpy()
                )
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
        agent_x, agent_y = float(cur[0]), float(cur[1])
        gen = _planning_generator(
            search_seed, task.task_id, task.k, cur_plan_idx, device
        )
        plan, planner_cost, pred_x, pred_y, used_fb, nn_dist2 = _plan_step(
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
            search=search,
            grid_2d=grid_2d,
        )
        plan_rows.append(
            {
                'task_id': int(task.task_id),
                'start_id': int(task.start_id),
                'k': int(task.k),
                'row': int(row),
                'planning_idx': int(cur_plan_idx),
                'env_step_start': int(env_step_start),
                'agent_x': agent_x,
                'agent_y': agent_y,
                'plan': np.asarray(plan, dtype=np.float32)
                .reshape(-1)
                .tolist(),
                'planner_cost': float(planner_cost),
                'pred_x': float(pred_x),
                'pred_y': float(pred_y),
                'fallback_used': bool(used_fb),
                'nn_dist2': float(nn_dist2),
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
                    'task_id': int(task.task_id),
                    'start_id': int(task.start_id),
                    'k': int(task.k),
                    'row': int(row),
                    't': int(step_idx),
                    'planning_idx': int(cur_plan_idx),
                    'x': float(cur[0]),
                    'y': float(cur[1]),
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
        'task_id': int(task.task_id),
        'start_id': int(task.start_id),
        'k': int(task.k),
        'solved': solved,
        'solved_step': solved_step,
        'n_plannings': n_plans,
        'final_x': float(cur[0]),
        'final_y': float(cur[1]),
        'cem_fallbacks': n_fallbacks if search == 'cem' else 0,
        'pgd_fallbacks': n_fallbacks if search == 'pgd' else 0,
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
    parser.add_argument('--search', choices=('cem', 'pgd'), default='cem')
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
            cache_path=stats_cache,
            require_stats=(args.row == 4),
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

    rows = []
    all_steps = []
    all_plannings = []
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
            search=args.search,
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
        'search': args.search,
        'n_tasks': len(df),
        'cem_fallbacks': int(df['cem_fallbacks'].sum()) if len(df) else 0,
        'pgd_fallbacks': int(df['pgd_fallbacks'].sum()) if len(df) else 0,
        'search_seed': int(args.cem_seed),
        'by_k': {
            str(int(k)): {
                'n': len(g),
                'success_pct': float(100.0 * g['solved'].mean()),
            }
            for k, g in df.groupby('k')
        },
    }
    if args.search == 'pgd':
        summary['pgd_config'] = dict(PGD_CONFIG)
    (out_row / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
