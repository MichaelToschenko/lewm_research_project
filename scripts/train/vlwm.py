"""Train VLWM with SWM's standard module, manager and checkpoint callback."""

import json
import math
import os
from functools import partial

import hydra
import lightning as pl
import numpy as np
import stable_pretraining as spt
import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

import stable_worldmodel as swm
from stable_worldmodel.wm.loss import SIGReg
from stable_worldmodel.wm.vlwm.module import (
    HorizonCurriculum,
    sample_history_lengths,
)

if __package__:
    from .lewm import SaveCkptCallback, get_img_preprocessor
else:
    from lewm import SaveCkptCallback, get_img_preprocessor


def split_episodes(dataset, fractions, generator):
    """Split whole episodes so overlapping windows cannot leak into validation."""
    total = sum(fractions)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f'split fractions must sum to 1, got {total}')

    episodes = np.unique([ep for ep, _ in dataset.clip_indices])
    order = episodes[
        torch.randperm(len(episodes), generator=generator).numpy()
    ]
    bounds = np.cumsum([round(f * len(episodes)) for f in fractions[:-1]])
    return np.split(order, bounds)


def windows_of(dataset, episodes, generator=None):
    """Select episode windows and mix their order for representative SIGReg batches."""
    window_episode = np.array([ep for ep, _ in dataset.clip_indices])
    keep = np.nonzero(np.isin(window_episode, episodes))[0]
    if generator is not None:
        keep = keep[torch.randperm(len(keep), generator=generator).numpy()]
    return torch.utils.data.Subset(dataset, keep.tolist())


def vlwm_forward(self, batch, stage, cfg, img_preprocessor):
    """Identical task sampling and SIGReg for training and validation."""
    is_training = stage in ('fit', 'train')
    batch['pixels'] = img_preprocessor(batch['pixels'])
    batch['action'] = torch.nan_to_num(batch['action'], nan=0.0)
    output = self.model.encode(batch)
    emb, acts = output['emb'], output['act_emb']
    # Resolve the actual train loader even during Lightning's sanity validation.
    _ = self.trainer.estimated_stepping_batches
    steps_per_epoch = math.ceil(
        self.trainer.num_training_batches
        / self.trainer.accumulate_grad_batches
    )
    curriculum = HorizonCurriculum(
        cfg.wm.max_horizon,
        max(1, math.ceil(cfg.curriculum.epochs * steps_per_epoch)),
        cfg.seed,
    )
    horizons = curriculum.sample(
        self.global_step, emb.size(0), batch.get('batch_idx', 0)
    ).to(emb.device)
    histories = sample_history_lengths(
        emb.size(0), cfg.wm.history_weights, emb.device
    )
    preds, targets = self.model.training_predictions(
        emb, acts, horizons, histories
    )
    errors = (preds.float() - targets.float()).square().mean(dim=-1)
    pred_loss = errors.mean()
    with torch.autocast(device_type=emb.device.type, enabled=False):
        reg = self.sigreg(emb.float().transpose(0, 1))
    loss = pred_loss + cfg.loss.sigreg.weight * reg
    for name, value in {
        'loss': loss,
        'pred_loss': pred_loss,
        'sigreg_loss': reg,
    }.items():
        self.log(
            f'{stage}/{name}',
            value,
            on_step=is_training,
            on_epoch=True,
            batch_size=emb.size(0),
            prog_bar=name == 'loss',
        )
    for k in horizons.unique():
        selected = horizons == k
        self.log(
            f'{stage}/pred_loss_k{int(k)}',
            errors[selected].mean(),
            on_step=False,
            on_epoch=True,
            batch_size=int(selected.sum()),
        )
    if is_training:
        self.log(
            f'{stage}/horizon',
            horizons.float().mean(),
            on_step=True,
            on_epoch=False,
        )
        self.log(
            f'{stage}/curriculum_stage',
            float(curriculum.stage(self.global_step)),
            on_step=True,
            on_epoch=False,
        )
    return {'loss': loss}


@hydra.main(version_base=None, config_path='./config', config_name='vlwm')
def run(cfg):
    pl.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision('high')
    if cfg.trainer.devices != 1:
        raise ValueError(
            'this trainer and SWM SIGReg currently support one device'
        )
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    name = dataset_cfg.pop('name')
    dataset = swm.data.load_dataset(
        name, cache_dir=os.environ.get('LOCAL_DATASET_DIR'), **dataset_cfg
    )
    transforms = [
        swm.data.column_normalizer(dataset, col, col)
        for col in cfg.data.dataset.keys_to_load
        if not col.startswith('pixels')
    ]
    dataset.transform = spt.data.transforms.Compose(*transforms)
    with open_dict(cfg):
        cfg.action_dim = cfg.data.dataset.frameskip * dataset.get_dim('action')
    generator = torch.Generator().manual_seed(cfg.seed)
    train_eps, val_eps, test_eps = split_episodes(
        dataset, [cfg.train_split, cfg.val_split, cfg.test_split], generator
    )
    train_set = windows_of(dataset, train_eps, generator)
    val_set = windows_of(dataset, val_eps, generator)
    loader_options = dict(cfg.loader)
    if loader_options['num_workers'] == 0:
        loader_options.update(persistent_workers=False, prefetch_factor=None)
    train = torch.utils.data.DataLoader(
        train_set, generator=generator, **loader_options
    )
    val_options = {**loader_options, 'shuffle': False, 'drop_last': False}
    if val_options['num_workers'] == 0:
        val_options.update(persistent_workers=False, prefetch_factor=None)
    val = torch.utils.data.DataLoader(val_set, **val_options)
    if not len(train):
        raise ValueError('training split is smaller than one batch')
    run_dir = (
        swm.data.get_cache_dir(sub_folder='checkpoints')
        / cfg.output_model_name
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'split.json').write_text(
        json.dumps(
            {
                'train': train_eps.tolist(),
                'val': val_eps.tolist(),
                'test': test_eps.tolist(),
            }
        )
    )
    OmegaConf.save(cfg, run_dir / 'training_config.yaml')
    model = hydra.utils.instantiate(cfg.model)
    if cfg.encoder_grad_ckpt:
        model.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False}
        )
    if len(cfg.wm.history_weights) != cfg.wm.history_size:
        raise ValueError(
            'history_weights must have one entry per history length'
        )
    module = spt.Module(
        model=model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(
            vlwm_forward,
            cfg=cfg,
            img_preprocessor=get_img_preprocessor(cfg.img_size),
        ),
        optim={
            'optimizer': dict(cfg.optimizer),
            # spt resolves warmup/max_steps from Trainer.estimated_stepping_batches.
            'scheduler': 'LinearWarmupCosineAnnealingLR',
            'interval': 'step',
        },
    )
    logger = False
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
    trainer = pl.Trainer(
        **cfg.trainer,
        logger=logger,
        callbacks=[SaveCkptCallback(cfg.output_model_name, cfg.model)],
    )
    data = spt.data.DataModule(train=train, val=val)
    spt.Manager(trainer=trainer, module=module, data=data)()


if __name__ == '__main__':
    run()
