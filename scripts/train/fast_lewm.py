# Copyright (c) 2026 Yuntian Gao (MIT License, see stable_worldmodel/wm/fast_lewm/LICENSE).
"""Training entrypoint for Fast-LeWorldModel under strict episode splits."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import numpy as np
import stable_pretraining as spt
import torch
import torch.distributed as dist
from einops import rearrange
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import CSVLogger, Logger, WandbLogger
from omegaconf import OmegaConf, open_dict
from stable_pretraining import data as dt
from torchvision.transforms import v2

import stable_worldmodel as swm
from stable_worldmodel.data import column_normalizer as get_column_normalizer
from stable_worldmodel.wm.loss import SIGReg
from stable_worldmodel.wm.utils import save_pretrained


def get_img_preprocessor(img_size: int = 224):
    """GPU batch image transform (uint8 -> normalized resized float32)."""
    imagenet_stats = dt.dataset_stats.ImageNet
    return v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(**imagenet_stats),
            v2.Resize(img_size, interpolation=2, antialias=True),
        ]
    )


class FixedCoverageMaxTransitionsBatchSampler(torch.utils.data.BatchSampler):
    """Homogeneous-horizon batch sampler over fixed T=1 base anchors."""

    def __init__(
        self,
        num_samples: int,
        batch_size: int,
        resolved_transitions_by_local: list[int],
        *,
        drop_last: bool = True,
        seed: int = 0,
    ):
        self.num_samples = int(num_samples)
        self.batch_size = int(batch_size)
        self.resolved_transitions_by_local = [
            int(v) for v in resolved_transitions_by_local
        ]
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

        if self.num_samples <= 0:
            raise ValueError(
                f'num_samples must be > 0, got {self.num_samples}.'
            )
        if self.batch_size <= 0:
            raise ValueError(f'batch_size must be > 0, got {self.batch_size}.')
        if len(self.resolved_transitions_by_local) != self.num_samples:
            raise ValueError(
                'resolved_transitions_by_local length must equal num_samples: '
                f'{len(self.resolved_transitions_by_local)} vs '
                f'{self.num_samples}.'
            )
        if any(v < 1 for v in self.resolved_transitions_by_local):
            raise ValueError(
                'resolved_transitions_by_local must all be >= 1, '
                f'got min={min(self.resolved_transitions_by_local)}.'
            )

    @staticmethod
    def _dist_info() -> tuple[int, int]:
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _buckets_for_len_estimation(self) -> dict[int, list[int]]:
        buckets: dict[int, list[int]] = defaultdict(list)
        for local_idx, t_len in enumerate(self.resolved_transitions_by_local):
            buckets[int(t_len)].append(local_idx)
        return buckets

    def __iter__(self):
        rank, world_size = self._dist_info()
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        self.epoch += 1

        ordered = torch.randperm(
            self.num_samples, generator=generator
        ).tolist()

        if world_size > 1:
            if self.drop_last:
                unit = world_size * self.batch_size
                total_usable = (self.num_samples // unit) * unit
                ordered = ordered[:total_usable]
                total_size = len(ordered)
            else:
                per_rank = math.ceil(self.num_samples / world_size)
                total_size = per_rank * world_size
                if total_size > len(ordered):
                    ordered = ordered + ordered[: total_size - len(ordered)]
            ordered = ordered[rank:total_size:world_size]

        buckets: dict[int, list[int]] = defaultdict(list)
        for local_idx in ordered:
            t_len = self.resolved_transitions_by_local[local_idx]
            buckets[int(t_len)].append(local_idx)

        batched = []
        for t_len, bucket_indices in buckets.items():
            perm = torch.randperm(
                len(bucket_indices), generator=generator
            ).tolist()
            ordered_bucket = [bucket_indices[p] for p in perm]
            if self.drop_last:
                usable = (
                    len(ordered_bucket) // self.batch_size
                ) * self.batch_size
                ordered_bucket = ordered_bucket[:usable]

            for i in range(0, len(ordered_bucket), self.batch_size):
                batch_indices = ordered_bucket[i : i + self.batch_size]
                if len(batch_indices) < self.batch_size and self.drop_last:
                    continue
                batched.append([(idx, int(t_len)) for idx in batch_indices])

        if batched:
            order = torch.randperm(len(batched), generator=generator).tolist()
            for i in order:
                yield batched[i]

    def __len__(self) -> int:
        _, world_size = self._dist_info()
        if world_size == 1:
            buckets = self._buckets_for_len_estimation()
            if self.drop_last:
                return sum(len(b) // self.batch_size for b in buckets.values())
            return sum(
                math.ceil(len(b) / self.batch_size) for b in buckets.values()
            )
        if self.drop_last:
            unit = world_size * self.batch_size
            total_usable = (self.num_samples // unit) * unit
            return (total_usable // world_size) // self.batch_size
        per_rank = math.ceil(self.num_samples / world_size)
        return math.ceil(per_rank / self.batch_size)


class FixedStartVariableTransitionsDataset(torch.utils.data.Dataset):
    """Aligns fixed (ep_idx, start) base keys across T in 1..max_transitions."""

    def __init__(
        self,
        datasets_by_transitions: dict[int, swm.data.Dataset],
        base_keys: list[tuple[int, int]],
        fallback_transitions: int = 1,
    ):
        if not datasets_by_transitions:
            raise ValueError('datasets_by_transitions must be non-empty.')
        if not base_keys:
            raise ValueError('base_keys must be non-empty.')

        self.datasets_by_transitions = {
            int(k): v for k, v in datasets_by_transitions.items()
        }
        self.supported_transitions = sorted(
            self.datasets_by_transitions.keys()
        )
        self.fallback_transitions = int(fallback_transitions)
        if self.fallback_transitions not in self.datasets_by_transitions:
            raise ValueError(
                f'fallback_transitions={self.fallback_transitions} not in '
                f'{self.supported_transitions}.'
            )

        self.base_keys = [(int(ep), int(st)) for ep, st in base_keys]
        self.key_to_row_by_transitions: dict[
            int, dict[tuple[int, int], int]
        ] = {}
        for t, ds in self.datasets_by_transitions.items():
            mapping: dict[tuple[int, int], int] = {}
            for row_idx, (ep, st) in enumerate(ds.clip_indices):
                key = (int(ep), int(st))
                mapping[key] = row_idx
            self.key_to_row_by_transitions[t] = mapping

        fallback_map = self.key_to_row_by_transitions[
            self.fallback_transitions
        ]
        missing = [k for k in self.base_keys if k not in fallback_map]
        if missing:
            raise ValueError(
                f'fallback_transitions={self.fallback_transitions} misses '
                f'{len(missing)} base keys (first: {missing[:3]}).'
            )

        self.valid_transitions_by_local: list[set[int]] = []
        for key in self.base_keys:
            valid_t = {
                t
                for t, mapping in self.key_to_row_by_transitions.items()
                if key in mapping
            }
            self.valid_transitions_by_local.append(valid_t)

    def __len__(self) -> int:
        return len(self.base_keys)

    def resolve_local_transitions(
        self, local_idx: int, requested_max_transitions: int
    ) -> int:
        local_idx = int(local_idx)
        req = int(requested_max_transitions)
        if local_idx < 0 or local_idx >= len(self.base_keys):
            raise IndexError(
                f'local_idx={local_idx} out of [0, {len(self.base_keys)}).'
            )
        valid = self.valid_transitions_by_local[local_idx]
        eligible = [t for t in valid if t <= req]
        return int(max(eligible)) if eligible else int(min(valid))

    def __getitem__(self, key: tuple[int, int]) -> dict:
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError(
                'Expected (local_train_idx, effective_transitions) key.'
            )
        local_idx, eff_t = int(key[0]), int(key[1])
        sample_key = self.base_keys[local_idx]
        row_idx = self.key_to_row_by_transitions[eff_t][sample_key]
        sample = dict(self.datasets_by_transitions[eff_t][row_idx])
        sample['dense_transitions'] = torch.tensor(eff_t, dtype=torch.long)
        return sample

    def __getitems__(self, keys: list[tuple[int, int]]) -> list[dict]:
        if not keys:
            return []
        t_set = {int(k[1]) for k in keys}
        if len(t_set) != 1:
            return [self[k] for k in keys]
        eff_t = next(iter(t_set))
        ds = self.datasets_by_transitions[eff_t]
        mapping = self.key_to_row_by_transitions[eff_t]
        row_indices = [mapping[self.base_keys[int(k[0])]] for k in keys]
        if hasattr(ds, '__getitems__'):
            fetched = ds.__getitems__(row_indices)
        else:
            fetched = [ds[r] for r in row_indices]
        dt_tensor = torch.tensor(eff_t, dtype=torch.long)
        out = []
        for item in fetched:
            d = dict(item)
            d['dense_transitions'] = dt_tensor
            out.append(d)
        return out


def resolve_disjoint_episodes(
    cfg, reference_dataset: swm.data.Dataset, ckpt_dir: Path
) -> tuple[set[int], set[int]]:
    """Resolve strictly disjoint (train_eps, val_eps) from splits_dir or seed."""
    if cfg.get('splits_dir'):
        base = Path(cfg.splits_dir)
        train_eps = set(
            np.loadtxt(
                base / 'train_episodes.txt', dtype=np.int64, ndmin=1
            ).tolist()
        )
        val_eps = set(
            np.loadtxt(
                base / 'val_episodes.txt', dtype=np.int64, ndmin=1
            ).tolist()
        )
        test_file = base / 'test_episodes.txt'
        test_eps = (
            set(np.loadtxt(test_file, dtype=np.int64, ndmin=1).tolist())
            if test_file.exists()
            else set()
        )
        if train_eps & val_eps:
            raise ValueError('Train and validation episode splits overlap.')
        if (train_eps | val_eps) & test_eps:
            raise ValueError(
                'Train/val splits overlap held-out test episodes.'
            )
        return train_eps, val_eps

    if not cfg.get('shared_episode_split', True):
        raise ValueError(
            'Fast-LeWM training requires splits_dir or shared_episode_split=true '
            'to prevent sliding-window leakage.'
        )

    names = set(reference_dataset.column_names) | set(
        getattr(reference_dataset, '_schema_names', ())
    )
    if 'episode_idx' in names or 'ep_idx' in names:
        col = 'episode_idx' if 'episode_idx' in names else 'ep_idx'
        episodes = np.unique(reference_dataset.get_col_data(col))
    else:
        episodes = np.arange(len(reference_dataset.lengths), dtype=np.int64)

    fractions = [
        float(cfg.train_split),
        float(cfg.val_split),
        float(cfg.test_split),
    ]
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(f'Split fractions must sum to 1.0, got {fractions}')

    split_gen = torch.Generator().manual_seed(int(cfg.split_seed))
    order = episodes[
        torch.randperm(len(episodes), generator=split_gen).numpy()
    ]
    bounds = np.cumsum([round(f * len(episodes)) for f in fractions[:-1]])
    train_arr, val_arr, test_arr = np.split(order, bounds)

    train_eps = {int(x) for x in train_arr.tolist()}
    val_eps = {int(x) for x in val_arr.tolist()}
    test_eps = {int(x) for x in test_arr.tolist()}
    if (train_eps & val_eps) or ((train_eps | val_eps) & test_eps):
        raise ValueError('Generated episode splits are not disjoint.')

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    split_payload = {
        'train': train_arr.tolist(),
        'val': val_arr.tolist(),
        'test': test_arr.tolist(),
    }
    (ckpt_dir / 'split.json').write_text(json.dumps(split_payload))
    return train_eps, val_eps


class CkptCSVLogger(Logger):
    """Offline CSV logger writing to <ckpt_dir>/csv_logs/version_0/metrics.csv.

    Wraps Lightning's CSVLogger by composition so spt.Manager._inject_registry_logger
    preserves it alongside RegistryLogger instead of stripping it.
    """

    def __init__(
        self,
        save_dir: str | Path,
        name: str = 'csv_logs',
        version: int | str = '0',
        flush_logs_every_n_steps: int = 100,
    ):
        super().__init__()
        norm_version: int | str = (
            int(version)
            if isinstance(version, str) and version.isdigit()
            else version
        )
        self._csv = CSVLogger(
            save_dir=str(save_dir),
            name=name,
            version=norm_version,
            flush_logs_every_n_steps=flush_logs_every_n_steps,
        )

    @property
    def name(self) -> str:
        return self._csv.name

    @property
    def version(self) -> int | str:
        return self._csv.version

    @property
    def root_dir(self) -> str:
        return self._csv.root_dir

    @property
    def log_dir(self) -> str:
        return self._csv.log_dir

    @property
    def save_dir(self) -> str:
        return self._csv.save_dir

    @property
    def experiment(self):
        return self._csv.experiment

    def log_hyperparams(self, params) -> None:
        self._csv.log_hyperparams(params)

    def log_metrics(self, metrics, step: int | None = None) -> None:
        self._csv.log_metrics(metrics, step=step)

    def save(self) -> None:
        self._csv.save()

    def finalize(self, status: str) -> None:
        self._csv.finalize(status)


class TrackioLogger(Logger):
    """Offline-resilient Lightning logger backed by trackio."""

    def __init__(self, cfg):
        super().__init__()
        import trackio

        self._trackio = trackio
        self._warned = False
        kwargs = dict(OmegaConf.to_container(cfg, resolve=True))
        kwargs.pop('private', None)
        server_url = kwargs.get('server_url') or os.environ.get(
            'TRACKIO_SERVER_URL'
        )
        if server_url:
            kwargs['server_url'] = server_url
        else:
            kwargs.pop('server_url', None)
        self._name = kwargs.get('name', 'fast-lewm')
        try:
            self._trackio.init(**kwargs)
        except Exception as exc:  # noqa: BLE001
            print(
                f'[TrackioLogger] remote init failed ({exc}); '
                'falling back to offline local tracking.'
            )
            kwargs.pop('server_url', None)
            self._trackio.init(**kwargs)

    @property
    def name(self):
        return self._name

    @property
    def version(self):
        return '0'

    def log_hyperparams(self, params):
        try:
            self._trackio.config.update(params, allow_val_change=True)
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                print(f'[TrackioLogger] log_hyperparams warning: {exc}')
                self._warned = True

    def log_metrics(self, metrics, step=None):
        clean = {k: float(v) for k, v in metrics.items()}
        try:
            self._trackio.log(clean, step=step)
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                print(f'[TrackioLogger] log_metrics warning: {exc}')
                self._warned = True

    def finalize(self, status):
        del status
        try:
            self._trackio.finish()
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                print(f'[TrackioLogger] finish warning: {exc}')
                self._warned = True


class SaveCkptCallback(Callback):
    """Save clean state_dict checkpoints at epoch boundaries and target step."""

    def __init__(
        self,
        run_name: str,
        cfg,
        nominal_epochs: int = 10,
        target_steps: int = -1,
        epoch_interval: int = 1,
    ):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.nominal_epochs = int(nominal_epochs)
        self.target_steps = int(target_steps)
        self.epoch_interval = int(epoch_interval)

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        if not trainer.is_global_zero:
            return
        epoch = trainer.current_epoch + 1
        if (
            self.target_steps > 0
            and epoch == self.nominal_epochs
            and trainer.global_step < self.target_steps
        ):
            # Defer weights_epoch_10.pt until exact target_steps is reached.
            return
        if epoch <= self.nominal_epochs and (
            epoch % self.epoch_interval == 0 or epoch == self.nominal_epochs
        ):
            self._save(pl_module.model, f'weights_epoch_{epoch}.pt')

    def on_train_end(self, trainer, pl_module):
        if not trainer.is_global_zero or trainer.interrupted:
            return
        if self.target_steps > 0 and trainer.global_step == self.target_steps:
            self._save(
                pl_module.model, f'weights_epoch_{self.nominal_epochs}.pt'
            )
            self._save(
                pl_module.model, f'weights_step_{trainer.global_step}.pt'
            )

    def _save(self, model, filename: str):
        save_pretrained(
            model,
            run_name=self.run_name,
            config=self.cfg,
            filename=filename,
        )


def fast_lejepa_forward(self, batch, stage, cfg, img_preprocessor=None):
    """Encode anchor + future frames, predict multi-horizon latents, score."""
    lambd = float(cfg.loss.sigreg.weight)
    dense_cfg = cfg.wm.dense_supervision
    supervise_last_only = bool(
        dense_cfg.get('supervise_last_state_only', False)
    )
    action_frame_skip = int(cfg.wm.get('action_frame_skip', 5))

    if img_preprocessor is not None and 'pixels' in batch:
        px = batch['pixels']
        b, t = px.shape[:2]
        px = img_preprocessor(px.reshape(b * t, *px.shape[2:]))
        batch['pixels'] = px.reshape(b, t, *px.shape[1:])

    batch['action'] = torch.nan_to_num(batch['action'], 0.0)
    model_batch = dict(batch)

    action = model_batch['action']
    pixels = model_batch['pixels']
    enc_action_dim = self.model._action_encoder_input_dim()

    # Support both native frameskip=5 pre-packed blocks and raw frameskip=1 clips
    if action_frame_skip > 1 and action.size(-1) != enc_action_dim:
        raw_transitions = min(int(action.size(1)), int(pixels.size(1) - 1))
        packed_transitions = raw_transitions // action_frame_skip
        usable_raw = packed_transitions * action_frame_skip
        action = rearrange(
            action[:, :usable_raw],
            'b (f k) a -> b f (k a)',
            f=packed_transitions,
            k=action_frame_skip,
        )
        pixels = pixels[:, : usable_raw + 1][:, ::action_frame_skip]

    available_prefix = min(int(action.size(1)), int(pixels.size(1) - 1))
    min_t = int(dense_cfg.get('min_transitions', 1))
    max_t = int(dense_cfg.get('max_transitions', 5))
    effective_max = min(max_t, available_prefix)

    if 'dense_transitions' in batch:
        dt_val = batch['dense_transitions']
        if not torch.is_tensor(dt_val):
            dt_val = torch.as_tensor(dt_val, device=action.device)
        uniq = torch.unique(dt_val.to(dtype=torch.long))
        if uniq.numel() != 1:
            raise ValueError(
                f'Expected homogeneous dense_transitions batch, got {uniq.tolist()}'
            )
        sampled_t = max(min_t, min(int(uniq.item()), effective_max))
    else:
        sampled_t = effective_max

    model_batch['action'] = action[:, :sampled_t]
    if supervise_last_only:
        model_batch['pixels'] = torch.stack(
            (pixels[:, 0], pixels[:, sampled_t]), dim=1
        )
    else:
        model_batch['pixels'] = pixels[:, : sampled_t + 1]

    output = self.model.encode(model_batch)
    emb = output['emb']
    act_prefix = output['act_emb']

    if supervise_last_only:
        ctx_act = act_prefix[:, sampled_t - 1 : sampled_t]
        tgt_emb = emb[:, -1:]
    else:
        ctx_act = act_prefix[:, :sampled_t]
        tgt_emb = emb[:, 1 : sampled_t + 1]

    ctx_emb = emb[:, 0]
    pred_emb = self.model.predict(ctx_emb, ctx_act)

    output['pred_loss'] = self.model.prediction_loss(
        pred_emb, tgt_emb, supervise_last_state_only=supervise_last_only
    )
    with torch.amp.autocast(device_type=emb.device.type, enabled=False):
        output['sigreg_loss'] = self.sigreg(emb.float().transpose(0, 1))
    output['loss'] = output['pred_loss'] + lambd * output['sigreg_loss']

    losses_dict = {
        f'{stage}/{k}': v.detach()
        for k, v in output.items()
        if k in ('loss', 'pred_loss', 'sigreg_loss')
    }
    if not supervise_last_only:
        for k_idx in range(sampled_t):
            losses_dict[f'{stage}/pred_loss_k{k_idx + 1}'] = (
                (pred_emb[:, k_idx] - tgt_emb[:, k_idx]).pow(2).mean().detach()
            )
    self.log_dict(
        losses_dict,
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        batch_size=int(pixels.size(0)),
    )
    return output


@hydra.main(
    version_base=None,
    config_path='./config',
    config_name='tworoom_fast_lewm',
)
def run(cfg):
    pl.seed_everything(int(cfg.seed), workers=True)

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

    dense_cfg = cfg.wm.dense_supervision
    min_t = int(dense_cfg.get('min_transitions', 1))
    max_t = int(dense_cfg.get('max_transitions', 5))
    action_frame_skip = int(cfg.wm.get('action_frame_skip', 5))

    base_ds_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = base_ds_cfg.pop('name')
    frameskip = int(base_ds_cfg.get('frameskip', action_frame_skip))
    if frameskip != action_frame_skip:
        raise ValueError(
            f'Expected native dataset.frameskip ({frameskip}) == '
            f'wm.action_frame_skip ({action_frame_skip}).'
        )
    cache_dir = os.environ.get('LOCAL_DATASET_DIR', None)

    datasets_by_transitions: dict[int, swm.data.Dataset] = {}
    ref_kwargs = dict(base_ds_cfg)
    ref_kwargs['num_steps'] = min_t + 1
    ref_ds = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **ref_kwargs
    )

    img_preprocessor = get_img_preprocessor(img_size=int(cfg.img_size))
    transforms = []
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith('pixels'):
                continue
            transforms.append(get_column_normalizer(ref_ds, col, col))
        base_action_dim = int(ref_ds.get_dim('action'))
        cfg.model.action_encoder.action_base_dim = base_action_dim
        cfg.model.action_encoder.action_frame_skip = action_frame_skip
        cfg.model.action_encoder.input_dim = (
            action_frame_skip * base_action_dim
        )

    composed_transform = (
        spt.data.transforms.Compose(*transforms) if transforms else None
    )
    ref_ds.transform = composed_transform
    datasets_by_transitions[min_t] = ref_ds

    for t in range(min_t + 1, max_t + 1):
        cur_kwargs = dict(base_ds_cfg)
        cur_kwargs['num_steps'] = t + 1
        ds_t = swm.data.load_dataset(
            dataset_name,
            transform=composed_transform,
            cache_dir=cache_dir,
            **cur_kwargs,
        )
        datasets_by_transitions[t] = ds_t

    train_eps, val_eps = resolve_disjoint_episodes(cfg, ref_ds, ckpt_dir)
    if train_eps & val_eps:
        raise ValueError('Train and val episodes overlap.')

    base_keys = [
        (int(ep), int(st))
        for ep, st in ref_ds.clip_indices
        if int(ep) in train_eps
    ]
    train_set = FixedStartVariableTransitionsDataset(
        datasets_by_transitions=datasets_by_transitions,
        base_keys=base_keys,
        fallback_transitions=min_t,
    )
    resolved_by_local = [
        train_set.resolve_local_transitions(i, max_t)
        for i in range(len(train_set))
    ]
    hist = defaultdict(int)
    for t_val in resolved_by_local:
        hist[int(t_val)] += 1
    hist_str = ', '.join(f'{k}:{hist[k]}' for k in sorted(hist))
    print(
        f'Fast-LeWM train starts={len(train_set)} '
        f'(train_eps={len(train_eps)}, val_eps={len(val_eps)}), '
        f'max_adaptive buckets: {hist_str}'
    )

    val_source = datasets_by_transitions[max_t]
    val_indices = np.array(
        [
            idx
            for idx, (ep, _) in enumerate(val_source.clip_indices)
            if int(ep) in val_eps
        ],
        dtype=np.int64,
    )
    if len(val_indices) == 0:
        raise ValueError('Validation subset has 0 clips.')
    val_gen = torch.Generator().manual_seed(
        int(cfg.get('split_seed', cfg.seed))
    )
    val_perm = torch.randperm(len(val_indices), generator=val_gen).numpy()
    val_set = torch.utils.data.Subset(
        val_source, val_indices[val_perm].tolist()
    )

    batch_size = int(cfg.loader.batch_size)
    drop_last = bool(cfg.loader.get('drop_last', True))
    train_sampler = FixedCoverageMaxTransitionsBatchSampler(
        num_samples=len(train_set),
        batch_size=batch_size,
        resolved_transitions_by_local=resolved_by_local,
        drop_last=drop_last,
        seed=int(cfg.seed),
    )

    rnd_gen = torch.Generator().manual_seed(int(cfg.seed))
    train_loader_kwargs = dict(
        OmegaConf.to_container(cfg.loader, resolve=True)
    )
    train_loader_kwargs.pop('batch_size', None)
    train_loader_kwargs.pop('shuffle', None)
    train_loader_kwargs.pop('drop_last', None)
    train = torch.utils.data.DataLoader(
        train_set,
        batch_sampler=train_sampler,
        generator=rnd_gen,
        **train_loader_kwargs,
    )

    val_loader_kwargs = dict(OmegaConf.to_container(cfg.loader, resolve=True))
    val_loader_kwargs['shuffle'] = False
    val_loader_kwargs['drop_last'] = False
    val = torch.utils.data.DataLoader(val_set, **val_loader_kwargs)

    world_model = hydra.utils.instantiate(cfg.model)

    nominal_epochs = int(cfg.get('nominal_epochs', 10))
    configured_max_steps = int(cfg.trainer.get('max_steps', -1))
    if configured_max_steps > 0:
        total_steps = configured_max_steps
        needed_epochs = math.ceil(total_steps / max(1, len(train))) + 1
        with open_dict(cfg):
            if int(cfg.trainer.get('max_epochs', 10)) < needed_epochs:
                cfg.trainer.max_epochs = needed_epochs
    else:
        total_steps = int(cfg.trainer.max_epochs) * len(train)

    lr_max_steps = int(cfg.get('lr_max_steps') or total_steps)
    warmup_steps = max(1, int(0.01 * lr_max_steps))
    print(
        f'Fast-LeWM schedule: batches/epoch={len(train)}, '
        f'target_steps={total_steps}, lr_max_steps={lr_max_steps}, '
        f'warmup_steps={warmup_steps}',
        flush=True,
    )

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

    data_module = spt.data.DataModule(train=train, val=val)
    module = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(
            fast_lejepa_forward, cfg=cfg, img_preprocessor=img_preprocessor
        ),
        optim=optimizers,
    )

    csv_logger = CkptCSVLogger(
        save_dir=str(ckpt_dir), name='csv_logs', version='0'
    )
    loggers: list[Logger] = [csv_logger]
    if cfg.wandb.enabled:
        loggers.append(WandbLogger(**cfg.wandb.config))
    if cfg.get('trackio', {}).get('enabled', False):
        loggers.append(TrackioLogger(cfg.trackio.config))
    hparams_dict = OmegaConf.to_container(cfg, resolve=True)
    for lgr in loggers:
        lgr.log_hyperparams(hparams_dict)

    with open(ckpt_dir / 'config.yaml', 'w') as f:
        OmegaConf.save(cfg, f)

    save_ckpt_callback = SaveCkptCallback(
        run_name=cfg.output_model_name,
        cfg=cfg.model,
        nominal_epochs=nominal_epochs,
        target_steps=configured_max_steps,
        epoch_interval=1,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[save_ckpt_callback],
        num_sanity_val_steps=1,
        logger=loggers,
        enable_checkpointing=True,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=module,
        data=data_module,
        seed=int(cfg.seed),
        ckpt_path=None,
    )
    t0_train = time.perf_counter()
    manager()
    train_wall_time_sec = round(time.perf_counter() - t0_train, 2)
    csv_logger.save()

    final = ckpt_dir / f'weights_epoch_{nominal_epochs}.pt'
    reached_target = (
        trainer.global_step == configured_max_steps
        if configured_max_steps > 0
        else trainer.current_epoch == int(cfg.trainer.max_epochs)
    )
    if reached_target and not trainer.interrupted and final.exists():
        step_file = ckpt_dir / f'weights_step_{int(trainer.global_step)}.pt'
        payload = {
            'seed': int(cfg.seed),
            'epochs': int(nominal_epochs),
            'trainer_epochs': int(trainer.current_epoch),
            'global_step': int(trainer.global_step),
            'train_wall_time_sec': train_wall_time_sec,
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


if __name__ == '__main__':
    run()
