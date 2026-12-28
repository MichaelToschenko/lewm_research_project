"""Two-stage (Sep) and joint training entrypoint for Value-Guided JEPA."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import numpy as np
import stable_pretraining as spt
import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import Logger, WandbLogger
from omegaconf import OmegaConf, open_dict

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import stable_worldmodel as swm
from scripts.train.fast_lewm import (
    CkptCSVLogger,
    SaveCkptCallback,
    TrackioLogger,
    get_img_preprocessor,
    resolve_disjoint_episodes,
)
from stable_worldmodel.data import column_normalizer as get_column_normalizer
from stable_worldmodel.wm.loss import SIGReg
from stable_worldmodel.wm.utils import save_pretrained
from stable_worldmodel.wm.vg_jepa import VGJEPA

_STAGE1_MODULE_REGEX = r'^model\.(encoder|projector|quasimetric)$'
_STAGE2_MODULE_REGEX = r'^model\.(action_encoder|predictor|pred_proj)$'


class EpisodeGoalClipDataset(torch.utils.data.Dataset):
    """Split-isolated clip wrapper sampling trajectory goals on the frameskip grid."""

    def __init__(
        self,
        dataset: swm.data.Dataset,
        clip_indices_subset: Sequence[int],
        allowed_episodes: set[int],
        forbidden_episodes: set[int] | None = None,
        *,
        segment_blocks: int = 16,
        seed: int = 0,
        deterministic_eval: bool = False,
    ):
        self.dataset = dataset
        self.segment_blocks = int(segment_blocks)
        self.seed = int(seed)
        self.deterministic_eval = bool(deterministic_eval)
        self.frameskip = int(dataset.frameskip)

        if self.segment_blocks < 1:
            raise ValueError(
                f'segment_blocks must be >= 1, got {self.segment_blocks}.'
            )
        if self.frameskip < 1:
            raise ValueError(f'frameskip must be >= 1, got {self.frameskip}.')
        if int(dataset.num_steps) != 2:
            raise ValueError(
                f'EpisodeGoalClipDataset expects base num_steps == 2, '
                f'got {dataset.num_steps}.'
            )

        self.allowed_episodes = {int(e) for e in allowed_episodes}
        self.forbidden_episodes = (
            {int(e) for e in forbidden_episodes}
            if forbidden_episodes is not None
            else set()
        )
        if not self.allowed_episodes:
            raise ValueError('allowed_episodes must be non-empty.')
        if self.allowed_episodes & self.forbidden_episodes:
            raise ValueError(
                'allowed_episodes overlaps forbidden_episodes (split leak).'
            )

        self.subset_indices = np.asarray(clip_indices_subset, dtype=np.int64)
        if len(self.subset_indices) == 0:
            raise ValueError('clip_indices_subset must be non-empty.')

        all_clips = dataset.clip_indices
        eps = np.empty(len(self.subset_indices), dtype=np.int64)
        starts = np.empty(len(self.subset_indices), dtype=np.int64)
        for pos, raw_idx in enumerate(self.subset_indices):
            ep, st = all_clips[int(raw_idx)]
            ep_i = int(ep)
            if (
                ep_i not in self.allowed_episodes
                or ep_i in self.forbidden_episodes
            ):
                raise ValueError(
                    f'Clip index {int(raw_idx)} belongs to disallowed '
                    f'episode {ep_i}.'
                )
            eps[pos] = ep_i
            starts[pos] = int(st)

        self.ep_arr = eps
        self.start_arr = starts
        self.lengths = np.asarray(dataset.lengths, dtype=np.int64)
        self.offsets = np.asarray(dataset.offsets, dtype=np.int64)

        raw_m_max = (
            self.lengths[self.ep_arr] - 1 - self.start_arr
        ) // self.frameskip
        if np.any(raw_m_max < 1):
            bad = int(np.flatnonzero(raw_m_max < 1)[0])
            raise ValueError(
                f'Clip at local_idx={bad} (ep={self.ep_arr[bad]}, '
                f'start={self.start_arr[bad]}) has m_max={raw_m_max[bad]} < 1.'
            )
        self.max_m_arr = np.minimum(self.segment_blocks, raw_m_max).astype(
            np.int64
        )

        self._eval_m: np.ndarray | None = None
        if self.deterministic_eval:
            rng = np.random.default_rng(self.seed)
            self._eval_m = rng.integers(1, self.max_m_arr + 1, dtype=np.int64)

        self._worker_rng: np.random.Generator | None = None
        self._rng_pid: int | None = None
        self._rng_worker_id: int | None = None

    @property
    def clip_indices(self) -> list[tuple[int, int]]:
        return list(
            zip(self.ep_arr.tolist(), self.start_arr.tolist(), strict=True)
        )

    def __len__(self) -> int:
        return len(self.subset_indices)

    def _get_rng(self) -> np.random.Generator:
        pid = os.getpid()
        winfo = torch.utils.data.get_worker_info()
        wid = -1 if winfo is None else int(winfo.id)
        if (
            self._worker_rng is None
            or self._rng_pid != pid
            or self._rng_worker_id != wid
        ):
            base_seed = self.seed if winfo is None else int(winfo.seed)
            self._worker_rng = np.random.default_rng(base_seed)
            self._rng_pid = pid
            self._rng_worker_id = wid
        return self._worker_rng

    def _sample_m(self, local_idx: int) -> int:
        if self._eval_m is not None:
            return int(self._eval_m[local_idx])
        max_m = int(self.max_m_arr[local_idx])
        if max_m <= 1:
            return 1
        return int(self._get_rng().integers(1, max_m + 1))

    def __getitem__(self, local_idx: int) -> dict:
        wrapped_idx = int(self.subset_indices[local_idx])
        ep_idx = int(self.ep_arr[local_idx])
        start = int(self.start_arr[local_idx])
        m = self._sample_m(local_idx)
        goal_local = start + m * self.frameskip

        steps = dict(self.dataset[wrapped_idx])
        if m == 1:
            goal_px = steps['pixels'][1:2].clone()
        else:
            goal_px = self.dataset._load_slice(
                ep_idx, goal_local, goal_local + 1
            )['pixels']

        steps['pixels'] = torch.cat((steps['pixels'], goal_px), dim=0)
        ep_offset = int(self.offsets[ep_idx])
        steps['frame_rows'] = torch.tensor(
            [
                ep_offset + start,
                ep_offset + start + self.frameskip,
                ep_offset + goal_local,
            ],
            dtype=torch.long,
        )
        steps['episode_id'] = torch.tensor(ep_idx, dtype=torch.long)
        steps['goal_offset_blocks'] = torch.tensor(m, dtype=torch.long)
        return steps


def load_vg_jepa_splits(
    cfg, dataset: swm.data.Dataset, ckpt_dir: Path
) -> tuple[np.ndarray, np.ndarray, set[int], set[int], set[int]]:
    """Resolve strictly disjoint train, val, and held-out test episode splits."""
    test_eps: set[int] = set()
    if cfg.get('splits_dir'):
        base = Path(cfg.splits_dir)
        train_eps = {
            int(x)
            for x in np.loadtxt(
                base / 'train_episodes.txt', dtype=np.int64, ndmin=1
            ).tolist()
        }
        val_eps = {
            int(x)
            for x in np.loadtxt(
                base / 'val_episodes.txt', dtype=np.int64, ndmin=1
            ).tolist()
        }
        test_file = base / 'test_episodes.txt'
        if test_file.exists():
            test_eps = {
                int(x)
                for x in np.loadtxt(
                    test_file, dtype=np.int64, ndmin=1
                ).tolist()
            }
    else:
        train_eps, val_eps = resolve_disjoint_episodes(cfg, dataset, ckpt_dir)
        split_json = ckpt_dir / 'split.json'
        if split_json.is_file():
            payload = json.loads(split_json.read_text())
            test_eps = {int(x) for x in payload.get('test', [])}

    if train_eps & val_eps:
        raise ValueError('Train and validation episode splits overlap.')
    if (train_eps | val_eps) & test_eps:
        raise ValueError('Train/val splits overlap held-out test episodes.')

    ep_ids = np.array(
        [int(ep) for ep, _ in dataset.clip_indices], dtype=np.int64
    )
    train_idx = np.flatnonzero(np.isin(ep_ids, list(train_eps)))
    val_idx = np.flatnonzero(np.isin(ep_ids, list(val_eps)))
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError(
            f'Empty split clips: train={len(train_idx)}, val={len(val_idx)}.'
        )

    val_gen = torch.Generator().manual_seed(
        int(cfg.get('split_seed', cfg.seed))
    )
    val_perm = torch.randperm(len(val_idx), generator=val_gen).numpy()
    val_idx = val_idx[val_perm]
    return train_idx, val_idx, train_eps, val_eps, test_eps


def compute_frame_equality(
    px_a: torch.Tensor,
    px_b: torch.Tensor,
    row_a: torch.Tensor | None = None,
    row_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact batch frame equality from raw uint8 pixels and optional row IDs."""
    eq = (px_a == px_b).flatten(1).all(dim=1)
    if row_a is not None and row_b is not None:
        eq = eq | (row_a == row_b)
    return eq


def expectile_bellman_loss(
    model: VGJEPA,
    z_curr: torch.Tensor,
    z_next: torch.Tensor,
    z_goal: torch.Tensor,
    curr_eq: torch.Tensor,
    next_eq: torch.Tensor,
    *,
    discount: float = 0.93,
    expectile: float = 0.60,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute fp32 IQL expectile Bellman loss for one goal batch (Eq. 1)."""
    with torch.amp.autocast(device_type=z_curr.device.type, enabled=False):
        zc = z_curr.float()
        zn = z_next.detach().float()
        zg = z_goal.float()

        v_curr = model.value(zc, zg)
        with torch.no_grad():
            v_next_raw = model.value(zn, zg.detach())
            v_next = torch.where(
                next_eq, torch.zeros_like(v_next_raw), v_next_raw
            )
            not_at_goal = (~curr_eq).float()
            target = not_at_goal * (-1.0 + float(discount) * v_next)

        td_error = target - v_curr
        weight = torch.abs(float(expectile) - (td_error < 0.0).float())
        loss = (weight * td_error.pow(2)).mean()

    stats = {
        'v_curr': v_curr.detach(),
        'v_next': v_next.detach(),
        'target': target.detach(),
    }
    return loss, stats


def compute_vg_jepa_vf_loss(
    model: VGJEPA,
    z_curr: torch.Tensor,
    z_next: torch.Tensor,
    z_goal_traj: torch.Tensor,
    raw_pixels: torch.Tensor,
    frame_rows: torch.Tensor | None = None,
    *,
    discount: float = 0.93,
    expectile: float = 0.60,
    num_random_goals: int = 1,
    deterministic_perm: bool = False,
    perm_seed: int = 0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute 0.5 * (L_VF(traj) + L_VF(rand)) in fp32 with exact goal masks."""
    raw_curr = raw_pixels[:, 0]
    raw_next = raw_pixels[:, 1]
    raw_goal = raw_pixels[:, 2]

    row_curr = frame_rows[:, 0] if frame_rows is not None else None
    row_next = frame_rows[:, 1] if frame_rows is not None else None
    row_goal = frame_rows[:, 2] if frame_rows is not None else None

    curr_eq_traj = compute_frame_equality(
        raw_curr, raw_goal, row_curr, row_goal
    )
    next_eq_traj = compute_frame_equality(
        raw_next, raw_goal, row_next, row_goal
    )

    loss_traj, stats_traj = expectile_bellman_loss(
        model,
        z_curr,
        z_next,
        z_goal_traj,
        curr_eq_traj,
        next_eq_traj,
        discount=discount,
        expectile=expectile,
    )

    n_rand = int(num_random_goals)
    if n_rand > 0:
        b = int(z_curr.size(0))
        rand_losses = []
        for r_idx in range(n_rand):
            if deterministic_perm:
                gen = torch.Generator(device='cpu').manual_seed(
                    int(perm_seed) + r_idx * 9973 + b
                )
                perm = torch.randperm(b, generator=gen).to(
                    device=z_curr.device
                )
            else:
                perm = torch.randperm(b, device=z_curr.device)
            raw_goal_r = raw_goal[perm]
            row_goal_r = row_goal[perm] if row_goal is not None else None
            curr_eq_r = compute_frame_equality(
                raw_curr, raw_goal_r, row_curr, row_goal_r
            )
            next_eq_r = compute_frame_equality(
                raw_next, raw_goal_r, row_next, row_goal_r
            )
            loss_r, _ = expectile_bellman_loss(
                model,
                z_curr,
                z_next,
                z_goal_traj[perm],
                curr_eq_r,
                next_eq_r,
                discount=discount,
                expectile=expectile,
            )
            rand_losses.append(loss_r)
        loss_rand = torch.stack(rand_losses).mean()
        vf_loss = 0.5 * (loss_traj + loss_rand)
    else:
        loss_rand = torch.zeros_like(loss_traj)
        vf_loss = loss_traj

    v_curr = stats_traj['v_curr']
    metrics = {
        'vf_loss': vf_loss.detach(),
        'vf_loss_traj': loss_traj.detach(),
        'vf_loss_rand': loss_rand.detach(),
        'v_curr_mean': v_curr.mean(),
        'v_curr_std': v_curr.std(correction=0),
    }
    return vf_loss, metrics


def vg_jepa_stage1_forward(self, batch, stage, cfg, img_preprocessor=None):
    """Stage 1 forward: single batched encode of [s_t, s_{t+5}, g_traj] + L_VF."""
    raw_px = batch['pixels']
    frame_rows = batch.get('frame_rows')
    b, t = raw_px.shape[:2]

    if img_preprocessor is not None:
        px_norm = img_preprocessor(
            raw_px.reshape(b * t, *raw_px.shape[2:])
        ).reshape(b, t, *raw_px.shape[2:])
    else:
        px_norm = raw_px

    output = self.model.encode({'pixels': px_norm})
    emb = output['emb']

    vg_cfg = cfg.vg_jepa
    vf_loss, vf_metrics = compute_vg_jepa_vf_loss(
        self.model,
        emb[:, 0],
        emb[:, 1],
        emb[:, 2],
        raw_px,
        frame_rows=frame_rows,
        discount=float(vg_cfg.discount),
        expectile=float(vg_cfg.expectile),
        num_random_goals=int(vg_cfg.get('num_random_goals', 1)),
        deterministic_perm=(stage != 'train'),
        perm_seed=int(cfg.seed),
    )

    lambd = float(cfg.loss.sigreg.weight)
    if lambd > 0.0:
        with torch.amp.autocast(device_type=emb.device.type, enabled=False):
            sigreg_loss = self.sigreg(emb[:, :2].float().transpose(0, 1))
        total_loss = vf_loss + lambd * sigreg_loss
    else:
        sigreg_loss = torch.zeros((), device=emb.device, dtype=torch.float32)
        total_loss = vf_loss

    output['vf_loss'] = vf_loss
    output['sigreg_loss'] = sigreg_loss
    output['loss'] = total_loss

    log_payload = {
        f'{stage}/loss': total_loss.detach(),
        f'{stage}/vf_loss': vf_metrics['vf_loss'],
        f'{stage}/vf_loss_traj': vf_metrics['vf_loss_traj'],
        f'{stage}/vf_loss_rand': vf_metrics['vf_loss_rand'],
        f'{stage}/v_curr_mean': vf_metrics['v_curr_mean'],
        f'{stage}/v_curr_std': vf_metrics['v_curr_std'],
        f'{stage}/sigreg_loss': sigreg_loss.detach(),
    }
    if getattr(self.model, 'quasimetric', None) is not None:
        log_payload[f'{stage}/iqe_alpha'] = (
            self.model.quasimetric.raw_alpha.detach().float().sigmoid()
        )
    self.log_dict(
        log_payload,
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        batch_size=int(b),
    )
    return output


def vg_jepa_stage2_forward(self, batch, stage, cfg, img_preprocessor=None):
    """Stage 2 forward: frozen encoder/projector in eval() + dynamics L_pred."""
    if not self.model.state_representation_frozen:
        raise RuntimeError(
            'Stage 2 requires VGJEPA.freeze_state_representation(True).'
        )
    if self.model.encoder.training or self.model.projector.training:
        raise RuntimeError(
            'Encoder and projector must remain in eval() mode during Stage 2.'
        )

    ctx_len = int(cfg.wm.history_size)
    n_preds = int(cfg.wm.num_preds)
    px = batch['pixels']
    b, t = px.shape[:2]

    if img_preprocessor is not None:
        px = img_preprocessor(px.reshape(b * t, *px.shape[2:])).reshape(
            b, t, *px.shape[2:]
        )
        batch = dict(batch)
        batch['pixels'] = px
    else:
        batch = dict(batch)

    batch['action'] = torch.nan_to_num(batch['action'], 0.0)
    output = self.model.encode(batch)

    emb = output['emb'].detach()
    act_emb = output['act_emb']
    pred_emb = self.model.predict(emb[:, :ctx_len], act_emb[:, :ctx_len])
    tgt_emb = emb[:, n_preds:]

    pred_loss = (pred_emb - tgt_emb).pow(2).mean()
    output['pred_loss'] = pred_loss
    output['loss'] = pred_loss

    self.log_dict(
        {
            f'{stage}/loss': pred_loss.detach(),
            f'{stage}/pred_loss': pred_loss.detach(),
        },
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        batch_size=int(b),
    )
    return output


def vg_jepa_joint_forward(self, batch, stage, cfg, img_preprocessor=None):
    """Joint mode forward: single batched encode + L_pred + L_VF (+ SIGReg)."""
    ctx_len = int(cfg.wm.history_size)
    n_preds = int(cfg.wm.num_preds)
    raw_px = batch['pixels']
    frame_rows = batch.get('frame_rows')
    b, t = raw_px.shape[:2]

    if img_preprocessor is not None:
        px_norm = img_preprocessor(
            raw_px.reshape(b * t, *raw_px.shape[2:])
        ).reshape(b, t, *raw_px.shape[2:])
    else:
        px_norm = raw_px

    act = torch.nan_to_num(batch['action'], 0.0)
    output = self.model.encode({'pixels': px_norm, 'action': act})
    emb = output['emb']
    act_emb = output['act_emb']

    vg_cfg = cfg.vg_jepa
    vf_loss, vf_metrics = compute_vg_jepa_vf_loss(
        self.model,
        emb[:, 0],
        emb[:, 1],
        emb[:, 2],
        raw_px,
        frame_rows=frame_rows,
        discount=float(vg_cfg.discount),
        expectile=float(vg_cfg.expectile),
        num_random_goals=int(vg_cfg.get('num_random_goals', 1)),
        deterministic_perm=(stage != 'train'),
        perm_seed=int(cfg.seed),
    )

    seq_emb = emb[:, : ctx_len + n_preds]
    pred_emb = self.model.predict(seq_emb[:, :ctx_len], act_emb[:, :ctx_len])
    tgt_emb = seq_emb[:, n_preds:]
    pred_loss = (pred_emb - tgt_emb).pow(2).mean()

    lambd = float(cfg.loss.sigreg.weight)
    if lambd > 0.0:
        with torch.amp.autocast(device_type=emb.device.type, enabled=False):
            sigreg_loss = self.sigreg(seq_emb.float().transpose(0, 1))
    else:
        sigreg_loss = torch.zeros((), device=emb.device, dtype=torch.float32)

    vf_w = float(vg_cfg.get('joint_vf_weight', 1.0))
    pred_w = float(vg_cfg.get('joint_pred_weight', 1.0))
    total_loss = pred_w * pred_loss + vf_w * vf_loss + lambd * sigreg_loss

    output['vf_loss'] = vf_loss
    output['pred_loss'] = pred_loss
    output['sigreg_loss'] = sigreg_loss
    output['loss'] = total_loss

    log_payload = {
        f'{stage}/loss': total_loss.detach(),
        f'{stage}/vf_loss': vf_metrics['vf_loss'],
        f'{stage}/vf_loss_traj': vf_metrics['vf_loss_traj'],
        f'{stage}/vf_loss_rand': vf_metrics['vf_loss_rand'],
        f'{stage}/pred_loss': pred_loss.detach(),
        f'{stage}/v_curr_mean': vf_metrics['v_curr_mean'],
        f'{stage}/v_curr_std': vf_metrics['v_curr_std'],
        f'{stage}/sigreg_loss': sigreg_loss.detach(),
    }
    if getattr(self.model, 'quasimetric', None) is not None:
        log_payload[f'{stage}/iqe_alpha'] = (
            self.model.quasimetric.raw_alpha.detach().float().sigmoid()
        )
    self.log_dict(
        log_payload,
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        batch_size=int(b),
    )
    return output


def _resolve_stage_steps(
    cfg, stage_key: str, batches_per_epoch: int, nominal_epochs: int
) -> int:
    vg_cfg = cfg.get('vg_jepa', {}) or {}
    trainer_max = int(cfg.trainer.get('max_steps', -1) or -1)
    explicit = vg_cfg.get(stage_key)
    if trainer_max > 0 and (explicit is None or trainer_max < int(explicit)):
        return trainer_max
    if explicit is not None and int(explicit) > 0:
        return int(explicit)
    if trainer_max > 0:
        return trainer_max
    return int(nominal_epochs) * int(batches_per_epoch)


def _is_valid_stage1_checkpoint(
    ckpt_dir: Path, expected_steps: int
) -> tuple[bool, dict]:
    weights_path = ckpt_dir / 'stage1_weights.pt'
    result_path = ckpt_dir / 'stage1_result.json'
    if not weights_path.is_file() or not result_path.is_file():
        return False, {}
    if weights_path.stat().st_size == 0:
        return False, {}
    try:
        data = json.loads(result_path.read_text())
    except Exception:  # noqa: BLE001
        return False, {}
    step_val = int(data.get('global_step', data.get('stage1_global_step', -1)))
    if step_val != int(expected_steps):
        return False, {}
    rec_sha = data.get('stage1_weights_sha256')
    if not isinstance(rec_sha, str) or not rec_sha:
        return False, {}
    actual_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if actual_sha != rec_sha:
        return False, {}
    return True, data


def _build_stage_loggers(
    cfg, ckpt_dir: Path, csv_name: str, name_suffix: str = ''
) -> tuple[CkptCSVLogger, list[Logger]]:
    csv_logger = CkptCSVLogger(
        save_dir=str(ckpt_dir), name=csv_name, version='0'
    )
    loggers: list[Logger] = [csv_logger]
    if cfg.wandb.enabled:
        wb_cfg = dict(OmegaConf.to_container(cfg.wandb.config, resolve=True))
        if name_suffix:
            wb_cfg['name'] = f'{wb_cfg.get("name", "vg-jepa")}{name_suffix}'
        loggers.append(WandbLogger(**wb_cfg))
    if cfg.get('trackio', {}).get('enabled', False):
        tr_cfg = OmegaConf.create(
            OmegaConf.to_container(cfg.trackio.config, resolve=True)
        )
        if name_suffix:
            tr_cfg.name = f'{tr_cfg.get("name", "vg-jepa")}{name_suffix}'
        loggers.append(TrackioLogger(tr_cfg))
    hparams = OmegaConf.to_container(cfg, resolve=True)
    for lgr in loggers:
        lgr.log_hyperparams(hparams)
    return csv_logger, loggers


def _build_trainer_kwargs(
    cfg,
    *,
    target_steps: int,
    batches_per_epoch: int,
    nominal_epochs: int,
    stage_subdir: str,
) -> dict:
    tr_kwargs = dict(OmegaConf.to_container(cfg.trainer, resolve=True))
    needed_epochs = max(
        int(nominal_epochs),
        math.ceil(int(target_steps) / max(1, int(batches_per_epoch))) + 1,
    )
    if int(target_steps) == int(nominal_epochs) * int(batches_per_epoch):
        tr_kwargs['max_epochs'] = int(nominal_epochs)
    else:
        tr_kwargs['max_epochs'] = needed_epochs
    tr_kwargs['max_steps'] = int(target_steps)
    root_dir = tr_kwargs.get('default_root_dir')
    if root_dir:
        stage_root = Path(root_dir) / stage_subdir
        stage_root.mkdir(parents=True, exist_ok=True)
        tr_kwargs['default_root_dir'] = str(stage_root)
    return tr_kwargs


def _run_stage_fit(
    *,
    trainer_kwargs: dict,
    callbacks: list[Callback],
    loggers: list[Logger],
    module: spt.Module,
    data_module: spt.data.DataModule,
    seed: int,
    stage_tag: str,
) -> tuple[pl.Trainer, float]:
    trainer = pl.Trainer(
        **trainer_kwargs,
        callbacks=callbacks,
        num_sanity_val_steps=1,
        logger=loggers,
        enable_checkpointing=True,
    )
    prev_env_cache = os.environ.get('SPT_CACHE_DIR')
    spt_cfg = spt.get_config()
    prev_spt_cache = getattr(spt_cfg, 'cache_dir', None)
    base_cache = prev_env_cache or (
        str(prev_spt_cache) if prev_spt_cache is not None else None
    )
    if base_cache:
        stage_cache = Path(base_cache) / stage_tag
        stage_cache.mkdir(parents=True, exist_ok=True)
        os.environ['SPT_CACHE_DIR'] = str(stage_cache)
        spt.set(cache_dir=str(stage_cache))
    try:
        manager = spt.Manager(
            trainer=trainer,
            module=module,
            data=data_module,
            seed=int(seed),
            ckpt_path=None,
        )
        t0 = time.perf_counter()
        manager()
        elapsed = round(time.perf_counter() - t0, 2)
    finally:
        if prev_env_cache is not None:
            os.environ['SPT_CACHE_DIR'] = prev_env_cache
        elif 'SPT_CACHE_DIR' in os.environ:
            del os.environ['SPT_CACHE_DIR']
        if base_cache:
            spt.set(cache_dir=prev_spt_cache)
    return trainer, elapsed


def run_vg_jepa_training(cfg, dataset: swm.data.Dataset | None = None) -> Path:
    """Execute full Value-Guided JEPA training (two-stage Sep or Joint)."""
    pl.seed_everything(int(cfg.seed), workers=True)

    training_mode = str(cfg.vg_jepa.get('training_mode', 'sep')).lower()
    if training_mode not in ('sep', 'joint'):
        raise ValueError(
            f"Unsupported vg_jepa.training_mode='{training_mode}'. "
            "Expected 'sep' or 'joint'."
        )

    ckpt_dir = Path(
        swm.data.utils.get_cache_dir(sub_folder='checkpoints'),
        cfg.output_model_name,
    )
    if (
        ckpt_dir.exists()
        and not cfg.get('overwrite', False)
        and (
            any(ckpt_dir.glob('weights_epoch_*.pt'))
            or any(ckpt_dir.glob('weights_step_*.pt'))
        )
    ):
        raise FileExistsError(
            f'Checkpoints already exist in {ckpt_dir}; '
            'set overwrite=true to replace.'
        )
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if dataset is None:
        ds_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
        dataset_name = ds_cfg.pop('name')
        cache_dir = os.environ.get('LOCAL_DATASET_DIR', None)
        print(
            f'Loading dataset "{dataset_name}" from '
            f'{"local cache: " + cache_dir if cache_dir else "default location"}',
            flush=True,
        )
        dataset = swm.data.load_dataset(
            dataset_name, transform=None, cache_dir=cache_dir, **ds_cfg
        )

    img_preprocessor = get_img_preprocessor(img_size=int(cfg.img_size))
    transforms = []
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith('pixels'):
                continue
            transforms.append(get_column_normalizer(dataset, col, col))
        cfg.model.action_encoder.input_dim = int(
            cfg.data.dataset.frameskip
        ) * int(dataset.get_dim('action'))

    if transforms and dataset.transform is None:
        dataset.transform = spt.data.transforms.Compose(*transforms)

    train_idx, val_idx, train_eps, val_eps, test_eps = load_vg_jepa_splits(
        cfg, dataset, ckpt_dir
    )
    segment_blocks = int(cfg.vg_jepa.get('segment_blocks', 16))
    print(
        f'VG-JEPA ({training_mode}) splits: train_clips={len(train_idx)} '
        f'(train_eps={len(train_eps)}), val_clips={len(val_idx)} '
        f'(val_eps={len(val_eps)}), heldout_test_eps={len(test_eps)}, '
        f'segment_blocks={segment_blocks}',
        flush=True,
    )

    train_goal_set = EpisodeGoalClipDataset(
        dataset,
        train_idx,
        allowed_episodes=train_eps,
        forbidden_episodes=(val_eps | test_eps),
        segment_blocks=segment_blocks,
        seed=int(cfg.seed),
        deterministic_eval=False,
    )
    val_goal_set = EpisodeGoalClipDataset(
        dataset,
        val_idx,
        allowed_episodes=val_eps,
        forbidden_episodes=(train_eps | test_eps),
        segment_blocks=segment_blocks,
        seed=int(cfg.get('split_seed', cfg.seed)) + 17,
        deterministic_eval=True,
    )

    loader_cfg = dict(OmegaConf.to_container(cfg.loader, resolve=True))
    val_loader_cfg = dict(loader_cfg)
    val_loader_cfg['shuffle'] = False
    val_loader_cfg['drop_last'] = False

    world_model: VGJEPA = hydra.utils.instantiate(cfg.model)
    if not isinstance(world_model, VGJEPA):
        raise TypeError(
            f'Expected VGJEPA model instance, got {type(world_model)}.'
        )

    with open(ckpt_dir / 'config.yaml', 'w') as f:
        OmegaConf.save(cfg, f)

    nominal_epochs = int(cfg.get('nominal_epochs', cfg.trainer.max_epochs))

    if training_mode == 'joint':
        rnd_gen = torch.Generator().manual_seed(int(cfg.seed))
        train_loader = torch.utils.data.DataLoader(
            train_goal_set, generator=rnd_gen, **loader_cfg
        )
        val_loader = torch.utils.data.DataLoader(
            val_goal_set, **val_loader_cfg
        )
        target_steps = _resolve_stage_steps(
            cfg, 'stage2_steps', len(train_loader), nominal_epochs
        )
        lr_max_steps = int(cfg.get('lr_max_steps') or target_steps)
        warmup_steps = max(1, int(0.01 * lr_max_steps))

        optimizers = {
            'model_opt': {
                'modules': 'model',
                'optimizer': dict(cfg.optimizer),
                'scheduler': {
                    'type': 'LinearWarmupCosineAnnealingLR',
                    'warmup_steps': warmup_steps,
                    'max_steps': lr_max_steps,
                },
                'interval': 'step',
            },
        }
        module = spt.Module(
            model=world_model,
            sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
            forward=partial(
                vg_jepa_joint_forward,
                cfg=cfg,
                img_preprocessor=img_preprocessor,
            ),
            optim=optimizers,
        )
        csv_logger, loggers = _build_stage_loggers(cfg, ckpt_dir, 'csv_logs')
        save_cb = SaveCkptCallback(
            run_name=cfg.output_model_name,
            cfg=cfg.model,
            nominal_epochs=nominal_epochs,
            target_steps=target_steps,
            epoch_interval=1,
        )
        tr_kwargs = _build_trainer_kwargs(
            cfg,
            target_steps=target_steps,
            batches_per_epoch=len(train_loader),
            nominal_epochs=nominal_epochs,
            stage_subdir='joint',
        )
        trainer, wall_sec = _run_stage_fit(
            trainer_kwargs=tr_kwargs,
            callbacks=[save_cb],
            loggers=loggers,
            module=module,
            data_module=spt.data.DataModule(
                train=train_loader, val=val_loader
            ),
            seed=int(cfg.seed),
            stage_tag='joint',
        )
        csv_logger.save()
        final = ckpt_dir / f'weights_epoch_{nominal_epochs}.pt'
        if (
            trainer.global_step == target_steps
            and not trainer.interrupted
            and final.exists()
        ):
            payload = {
                'seed': int(cfg.seed),
                'training_mode': 'joint',
                'epochs': int(nominal_epochs),
                'trainer_epochs': int(trainer.current_epoch),
                'stage1_global_step': int(trainer.global_step),
                'global_step': int(trainer.global_step),
                'train_wall_time_sec': wall_sec,
                'final_weights': final.name,
                'final_weights_sha256': hashlib.sha256(
                    final.read_bytes()
                ).hexdigest(),
            }
            (ckpt_dir / 'train_result.json').write_text(
                json.dumps(payload, indent=2)
            )
        return ckpt_dir

    # Canonical two-stage Sep training: Stage 1 (value geometry) -> Stage 2 (dynamics)
    rnd_gen_s1 = torch.Generator().manual_seed(int(cfg.seed))
    train_loader_s1 = torch.utils.data.DataLoader(
        train_goal_set, generator=rnd_gen_s1, **loader_cfg
    )
    val_loader_s1 = torch.utils.data.DataLoader(
        val_goal_set, **val_loader_s1_cfg(val_loader_cfg)
    )
    stage1_steps = _resolve_stage_steps(
        cfg, 'stage1_steps', len(train_loader_s1), nominal_epochs
    )

    s1_valid, s1_meta = (
        (False, {})
        if cfg.get('overwrite', False)
        else _is_valid_stage1_checkpoint(ckpt_dir, stage1_steps)
    )
    if s1_valid:
        s1_path = ckpt_dir / 'stage1_weights.pt'
        print(
            f'[VG-JEPA] Valid Stage 1 checkpoint found at {s1_path} '
            f'(steps={stage1_steps}) - skipping Stage 1.',
            flush=True,
        )
        world_model.load_state_dict(
            torch.load(s1_path, map_location='cpu'), strict=True
        )
        stage1_done_steps = int(stage1_steps)
        stage1_wall_sec = float(s1_meta.get('stage1_wall_time_sec', 0.0))
    else:
        world_model.freeze_state_representation(False)
        s1_lr_max = int(cfg.get('lr_max_steps') or stage1_steps)
        s1_warmup = max(1, int(0.01 * s1_lr_max))
        print(
            f'[VG-JEPA Stage 1] batches/epoch={len(train_loader_s1)}, '
            f'target_steps={stage1_steps}, lr_max_steps={s1_lr_max}, '
            f'warmup_steps={s1_warmup}',
            flush=True,
        )
        s1_optimizers = {
            'state_rep_opt': {
                'modules': _STAGE1_MODULE_REGEX,
                'optimizer': dict(cfg.optimizer),
                'scheduler': {
                    'type': 'LinearWarmupCosineAnnealingLR',
                    'warmup_steps': s1_warmup,
                    'max_steps': s1_lr_max,
                },
                'interval': 'step',
            },
        }
        s1_module = spt.Module(
            model=world_model,
            sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
            forward=partial(
                vg_jepa_stage1_forward,
                cfg=cfg,
                img_preprocessor=img_preprocessor,
            ),
            optim=s1_optimizers,
        )
        s1_csv, s1_loggers = _build_stage_loggers(
            cfg, ckpt_dir, 'csv_logs_stage1', name_suffix='_stage1'
        )
        s1_tr_kwargs = _build_trainer_kwargs(
            cfg,
            target_steps=stage1_steps,
            batches_per_epoch=len(train_loader_s1),
            nominal_epochs=nominal_epochs,
            stage_subdir='stage1',
        )
        trainer1, stage1_wall_sec = _run_stage_fit(
            trainer_kwargs=s1_tr_kwargs,
            callbacks=[],
            loggers=s1_loggers,
            module=s1_module,
            data_module=spt.data.DataModule(
                train=train_loader_s1, val=val_loader_s1
            ),
            seed=int(cfg.seed),
            stage_tag='stage1',
        )
        s1_csv.save()
        if trainer1.interrupted or trainer1.global_step != stage1_steps:
            raise RuntimeError(
                f'Stage 1 stopped at step {trainer1.global_step} '
                f'(expected {stage1_steps}, interrupted={trainer1.interrupted}).'
            )
        save_pretrained(
            world_model,
            run_name=cfg.output_model_name,
            config=cfg.model,
            filename='stage1_weights.pt',
        )
        s1_weights_path = ckpt_dir / 'stage1_weights.pt'
        s1_sha = hashlib.sha256(s1_weights_path.read_bytes()).hexdigest()
        stage1_done_steps = int(trainer1.global_step)
        (ckpt_dir / 'stage1_result.json').write_text(
            json.dumps(
                {
                    'seed': int(cfg.seed),
                    'training_mode': 'sep',
                    'stage': 1,
                    'epochs': int(nominal_epochs),
                    'trainer_epochs': int(trainer1.current_epoch),
                    'global_step': stage1_done_steps,
                    'stage1_global_step': stage1_done_steps,
                    'stage1_wall_time_sec': stage1_wall_sec,
                    'stage1_weights': s1_weights_path.name,
                    'stage1_weights_sha256': s1_sha,
                },
                indent=2,
            )
        )
        del trainer1, s1_module, train_loader_s1, val_loader_s1

    # Stage 2: lock encoder, projector (BatchNorm1d!), and quasimetric in .eval()
    world_model.freeze_state_representation(True)
    if (
        not world_model.state_representation_frozen
        or world_model.encoder.training
        or world_model.projector.training
    ):
        raise RuntimeError(
            'Failed to lock VGJEPA state representation in eval() before Stage 2.'
        )

    train_s2_set = torch.utils.data.Subset(dataset, train_idx.tolist())
    val_s2_set = torch.utils.data.Subset(dataset, val_idx.tolist())
    rnd_gen_s2 = torch.Generator().manual_seed(int(cfg.seed) + 10000)
    train_loader_s2 = torch.utils.data.DataLoader(
        train_s2_set, generator=rnd_gen_s2, **loader_cfg
    )
    val_loader_s2 = torch.utils.data.DataLoader(val_s2_set, **val_loader_cfg)

    stage2_steps = _resolve_stage_steps(
        cfg, 'stage2_steps', len(train_loader_s2), nominal_epochs
    )
    s2_lr_max = int(cfg.get('lr_max_steps') or stage2_steps)
    s2_warmup = max(1, int(0.01 * s2_lr_max))
    print(
        f'[VG-JEPA Stage 2] batches/epoch={len(train_loader_s2)}, '
        f'target_steps={stage2_steps}, lr_max_steps={s2_lr_max}, '
        f'warmup_steps={s2_warmup}',
        flush=True,
    )

    s2_optimizers = {
        'dynamics_opt': {
            'modules': _STAGE2_MODULE_REGEX,
            'optimizer': dict(cfg.optimizer),
            'scheduler': {
                'type': 'LinearWarmupCosineAnnealingLR',
                'warmup_steps': s2_warmup,
                'max_steps': s2_lr_max,
            },
            'interval': 'step',
        },
    }
    s2_module = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(
            vg_jepa_stage2_forward,
            cfg=cfg,
            img_preprocessor=img_preprocessor,
        ),
        optim=s2_optimizers,
    )
    s2_csv, s2_loggers = _build_stage_loggers(cfg, ckpt_dir, 'csv_logs')
    save_ckpt_callback = SaveCkptCallback(
        run_name=cfg.output_model_name,
        cfg=cfg.model,
        nominal_epochs=nominal_epochs,
        target_steps=stage2_steps,
        epoch_interval=1,
    )
    s2_tr_kwargs = _build_trainer_kwargs(
        cfg,
        target_steps=stage2_steps,
        batches_per_epoch=len(train_loader_s2),
        nominal_epochs=nominal_epochs,
        stage_subdir='stage2',
    )
    trainer2, stage2_wall_sec = _run_stage_fit(
        trainer_kwargs=s2_tr_kwargs,
        callbacks=[save_ckpt_callback],
        loggers=s2_loggers,
        module=s2_module,
        data_module=spt.data.DataModule(
            train=train_loader_s2, val=val_loader_s2
        ),
        seed=int(cfg.seed) + 10000,
        stage_tag='stage2',
    )
    s2_csv.save()

    final = ckpt_dir / f'weights_epoch_{nominal_epochs}.pt'
    if (
        trainer2.global_step == stage2_steps
        and not trainer2.interrupted
        and final.exists()
    ):
        step_file = ckpt_dir / f'weights_step_{int(trainer2.global_step)}.pt'
        payload = {
            'seed': int(cfg.seed),
            'training_mode': 'sep',
            'epochs': int(nominal_epochs),
            'trainer_epochs': int(trainer2.current_epoch),
            'stage1_global_step': int(stage1_done_steps),
            'global_step': int(trainer2.global_step),
            'stage1_wall_time_sec': stage1_wall_sec,
            'stage2_wall_time_sec': stage2_wall_sec,
            'train_wall_time_sec': round(stage1_wall_sec + stage2_wall_sec, 2),
            'stage1_weights': 'stage1_weights.pt',
            'final_weights': final.name,
            'final_weights_sha256': hashlib.sha256(
                final.read_bytes()
            ).hexdigest(),
        }
        if step_file.exists():
            payload['step_weights'] = step_file.name
        (ckpt_dir / 'train_result.json').write_text(
            json.dumps(payload, indent=2)
        )

    return ckpt_dir


def val_loader_s1_cfg(val_loader_cfg: dict) -> dict:
    return dict(val_loader_cfg)


@hydra.main(
    version_base=None,
    config_path='./config',
    config_name='tworoom_vg_jepa',
)
def run(cfg):
    run_vg_jepa_training(cfg)


if __name__ == '__main__':
    run()
