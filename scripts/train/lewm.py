import hashlib
import json
import os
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


def load_episode_splits(splits_dir: str, dataset, generator=None):
    """Build disjoint train/val subsets from episode ID lists."""
    base = Path(splits_dir)
    train_eps = set(
        np.loadtxt(
            base / 'train_episodes.txt', dtype=np.int64, ndmin=1
        ).tolist()
    )
    val_eps = set(
        np.loadtxt(base / 'val_episodes.txt', dtype=np.int64, ndmin=1).tolist()
    )
    if train_eps & val_eps:
        raise ValueError('Train and validation episode splits overlap.')
    ep_ids = np.array([ep for ep, _ in dataset.clip_indices], dtype=np.int64)
    train_idx = np.flatnonzero(np.isin(ep_ids, list(train_eps)))
    val_idx = np.flatnonzero(np.isin(ep_ids, list(val_eps)))
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError(
            f'Empty split in {splits_dir}: train={len(train_idx)}, val={len(val_idx)}'
        )
    # Shuffle val indices so SIGReg sees diverse episodes per batch (val loader uses shuffle=False).
    if generator is not None:
        perm = torch.randperm(len(val_idx), generator=generator).numpy()
        val_idx = val_idx[perm]
    return (
        torch.utils.data.Subset(dataset, train_idx.tolist()),
        torch.utils.data.Subset(dataset, val_idx.tolist()),
    )


class TrackioLogger(Logger):
    """Lightweight Lightning logger backed by trackio."""

    def __init__(self, cfg):
        super().__init__()
        import trackio

        self._trackio = trackio
        kwargs = OmegaConf.to_container(cfg, resolve=True)
        self._name = kwargs.get('name', 'lewm')
        self._trackio.init(**kwargs)

    @property
    def name(self):
        return self._name

    @property
    def version(self):
        return '0'

    def log_hyperparams(self, params):
        self._trackio.config.update(params, allow_val_change=True)

    def log_metrics(self, metrics, step=None):
        clean = {k: float(v) for k, v in metrics.items()}
        self._trackio.log(clean, step=step)

    def finalize(self, status):
        self._trackio.finish()


class SaveCkptCallback(Callback):
    """Callback to save model checkpoint after each epoch using save_pretrained."""

    def __init__(self, run_name, cfg, epoch_interval: int = 1):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.epoch_interval = epoch_interval

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._save(pl_module.model, trainer.current_epoch + 1)

            # save final epoch
            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._save(pl_module.model, trainer.current_epoch + 1)

    def _save(self, model, epoch):
        save_pretrained(
            model,
            run_name=self.run_name,
            config=self.cfg,
            filename=f'weights_epoch_{epoch}.pt',
        )


def lejepa_forward(self, batch, stage, cfg, img_preprocessor=None):
    """Encode observations, predict next states, and compute LeWM losses."""

    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    lambd = cfg.loss.sigreg.weight

    if img_preprocessor is not None and 'pixels' in batch:
        px = batch['pixels']
        b, t = px.shape[:2]
        px = img_preprocessor(px.reshape(b * t, *px.shape[2:]))
        batch['pixels'] = px.reshape(b, t, *px.shape[1:])

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch['action'] = torch.nan_to_num(batch['action'], 0.0)

    output = self.model.encode(batch)

    emb = output['emb']  # (B, T, D)
    act_emb = output['act_emb']

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]

    tgt_emb = emb[:, n_preds:]  # label
    pred_emb = self.model.predict(ctx_emb, ctx_act)  # pred

    # LeWM loss
    output['pred_loss'] = (pred_emb - tgt_emb).pow(2).mean()
    output['sigreg_loss'] = self.sigreg(emb.transpose(0, 1))
    output['loss'] = output['pred_loss'] + lambd * output['sigreg_loss']

    losses_dict = {
        f'{stage}/{k}': v.detach() for k, v in output.items() if 'loss' in k
    }
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output


@hydra.main(version_base=None, config_path='./config', config_name='lewm')
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop('name')
    cache_dir = os.environ.get('LOCAL_DATASET_DIR', None)
    print(
        f'Loading dataset "{dataset_name}" from {"local cache: " + cache_dir if cache_dir else "default location"}'
    )
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )
    img_preprocessor = get_img_preprocessor(img_size=cfg.img_size)
    transforms = []

    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith('pixels'):
                continue

            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

        cfg.model.action_encoder.input_dim = (
            cfg.data.dataset.frameskip * dataset.get_dim('action')
        )

    dataset.transform = (
        spt.data.transforms.Compose(*transforms) if transforms else None
    )

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    if cfg.get('splits_dir'):
        train_set, val_set = load_episode_splits(
            cfg.splits_dir, dataset, generator=rnd_gen
        )
    else:
        train_set, val_set = spt.data.random_split(
            dataset,
            lengths=[cfg.train_split, 1 - cfg.train_split],
            generator=rnd_gen,
        )

    train = torch.utils.data.DataLoader(
        train_set,
        **cfg.loader,
        generator=rnd_gen,
    )
    val_cfg = {**cfg.loader}
    val_cfg['shuffle'] = False
    val_cfg['drop_last'] = False
    val = torch.utils.data.DataLoader(val_set, **val_cfg)

    ##############################
    ##       model / optim      ##
    ##############################

    world_model = hydra.utils.instantiate(cfg.model)

    total_steps = cfg.trainer.max_epochs * len(train)
    optimizers = {
        'model_opt': {
            'modules': 'model',
            'optimizer': dict(cfg.optimizer),
            'scheduler': {
                'type': 'LinearWarmupCosineAnnealingLR',
                'warmup_steps': max(1, int(0.01 * total_steps)),
                'max_steps': total_steps,
            },
            'interval': 'step',
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(
            lejepa_forward, cfg=cfg, img_preprocessor=img_preprocessor
        ),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    ckpt_dir = Path(
        swm.data.utils.get_cache_dir(sub_folder='checkpoints'),
        cfg.output_model_name,
    )
    if (
        ckpt_dir.exists()
        and not cfg.get('overwrite', False)
        and any(ckpt_dir.glob('weights_epoch_*.pt'))
    ):
        raise FileExistsError(
            f'Checkpoints already exist in {ckpt_dir}; set overwrite=true to replace.'
        )
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    loggers = []
    if cfg.wandb.enabled:
        loggers.append(WandbLogger(**cfg.wandb.config))
    if cfg.get('trackio', {}).get('enabled', False):
        loggers.append(TrackioLogger(cfg.trackio.config))
    for lgr in loggers:
        lgr.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
    logger = loggers or None

    with open(ckpt_dir / 'config.yaml', 'w') as f:
        OmegaConf.save(cfg, f)

    save_ckpt_callback = SaveCkptCallback(
        run_name=cfg.output_model_name,
        cfg=cfg.model,
        epoch_interval=1,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[save_ckpt_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        seed=cfg.seed,
        ckpt_path=None,
    )

    manager()

    final = ckpt_dir / f'weights_epoch_{cfg.trainer.max_epochs}.pt'
    if (
        trainer.current_epoch == cfg.trainer.max_epochs
        and not trainer.interrupted
        and final.exists()
    ):
        (ckpt_dir / 'train_result.json').write_text(
            json.dumps(
                {
                    'seed': int(cfg.seed),
                    'epochs': int(trainer.current_epoch),
                    'global_step': int(trainer.global_step),
                    'final_weights': final.name,
                    'final_weights_sha256': hashlib.sha256(
                        final.read_bytes()
                    ).hexdigest(),
                },
                indent=2,
            )
        )


if __name__ == '__main__':
    run()
