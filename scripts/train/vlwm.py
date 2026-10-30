"""Train VLWM with endpoint supervision and a cumulative horizon curriculum."""

import json
import math
import time
from functools import partial

import hydra
import lightning as pl
import stable_pretraining as spt
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint, Timer
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf, open_dict

import stable_worldmodel as swm
from stable_worldmodel.wm.loss import SIGReg
from stable_worldmodel.wm.utils import save_pretrained

if __package__:
    from .lewm import get_img_preprocessor, split_episodes, windows_of
    from .trackio_logger import TrackioLogger
else:
    from lewm import get_img_preprocessor, split_episodes, windows_of
    from trackio_logger import TrackioLogger


def vlwm_forward(self, batch, stage, cfg, img_preprocessor):
    """SWM-style forward, kept separate from the model and optimizer loop."""
    batch['pixels'] = img_preprocessor(batch['pixels'])
    batch['action'] = torch.nan_to_num(batch['action'], nan=0.0)
    output = self.model.encode(batch)
    emb, acts = output['emb'], output['act_emb']
    supervision = cfg.loss.get('prediction', 'endpoint')
    if supervision not in ('endpoint', 'all_prefixes'):
        raise ValueError('loss.prediction must be endpoint or all_prefixes')
    all_prefixes = supervision == 'all_prefixes'
    horizons = (
        [self.curriculum.sample(self.global_step)]
        if stage == 'train'
        else (
            [cfg.wm.max_horizon]
            if all_prefixes
            else range(1, cfg.wm.max_horizon + 1)
        )
    )
    losses = []
    for k in horizons:
        preds, targets = self.model.training_predictions(
            emb,
            acts,
            k,
            detach_target=cfg.loss.detach_target,
            all_actions=all_prefixes,
        )
        squared_error = (preds.float() - targets.float()).square()
        losses.append(squared_error.mean())
        if all_prefixes:
            by_k = squared_error.reshape(
                emb.size(0), cfg.wm.history_size, k, emb.size(-1)
            ).mean(dim=(0, 1, 3))
            metrics = {j + 1: value for j, value in enumerate(by_k)}
        else:
            metrics = {k: squared_error.mean()}
        for depth, value in metrics.items():
            self.log(
                f'{stage}/pred_loss_k{depth}',
                value,
                on_step=False,
                on_epoch=True,
                batch_size=emb.size(0),
            )
    # Characteristic-function statistics need fp32 even under bf16 autocast.
    with torch.autocast(device_type=emb.device.type, enabled=False):
        reg = self.sigreg(emb.float().transpose(0, 1))
    pred_loss = torch.stack(losses).mean()
    loss = pred_loss + cfg.loss.sigreg.weight * reg
    for name, value in {
        'loss': loss,
        'pred_loss': pred_loss,
        'sigreg_loss': reg,
    }.items():
        self.log(
            f'{stage}/{name}',
            value,
            on_step=stage == 'train',
            on_epoch=True,
            batch_size=emb.size(0),
            prog_bar=name == 'loss',
        )
    if stage == 'train':
        if self._trainer is not None:
            self.log(
                'train/lr',
                self.optimizers().param_groups[0]['lr'],
                on_step=True,
                on_epoch=False,
            )
        self.log(
            'train/horizon', float(horizons[0]), on_step=True, on_epoch=False
        )
        self.log(
            'train/curriculum_stage',
            float(self.curriculum.stage(self.global_step)),
            on_step=True,
            on_epoch=False,
        )
    return {'loss': loss}


def build_loggers(cfg, run_dir):
    """Keep CSV history and optionally mirror metrics to local Trackio."""
    loggers = [CSVLogger(str(run_dir), name='metrics')]
    options = cfg.get('trackio', {})
    if options.get('enabled', False):
        logger = TrackioLogger(**options['config'])
        logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
        loggers.append(logger)
    return loggers


def build_curriculum(config, *, max_horizon, steps_per_epoch, seed):
    """Build a horizon sampler from legacy options or a Hydra _target_.

    Epochs/duration are trainer metadata; the sampler receives a resolved
    duration_steps, max_horizon, seed and its remaining constructor options.
    Samplers expose sample(step)/stage(step). They must either be stateless
    functions of step/seed or implement state_dict/load_state_dict together.
    """
    options = (
        OmegaConf.to_container(config, resolve=True)
        if OmegaConf.is_config(config)
        else dict(config)
    )
    duration = options.pop('duration_steps', None)
    epochs = options.pop('epochs', 10)
    if duration is None:
        duration = max(1, math.ceil(epochs * steps_per_epoch))
    target = options.pop(
        '_target_', 'stable_worldmodel.wm.vlwm.module.HorizonCurriculum'
    )
    sampler = hydra.utils.instantiate(
        {
            '_target_': target,
            **options,
            'max_horizon': max_horizon,
            'duration_steps': duration,
            'seed': seed,
        }
    )
    if not all(
        callable(getattr(sampler, key, None)) for key in ('sample', 'stage')
    ):
        raise TypeError('curriculum must expose sample(step) and stage(step)')
    state_methods = [
        callable(getattr(sampler, key, None))
        for key in ('state_dict', 'load_state_dict')
    ]
    if any(state_methods) and not all(state_methods):
        raise TypeError(
            'stateful curriculum needs both state_dict and load_state_dict'
        )
    return sampler


class SessionTimer(Timer):
    """Apply max_time to this fit session, keeping old model/optimizer state.

    Lightning's Timer normally restores elapsed training time. A new
    two-hour budget must not immediately expire after a ten-hour checkpoint.
    Keep the legacy state key so existing checkpoint callback states load.
    """

    @property
    def state_key(self):
        return Timer.__qualname__

    def load_state_dict(self, state_dict):
        previous = state_dict.get('time_elapsed', {}).get('train', 0)
        super().load_state_dict({})
        print(
            f'Session time budget restarted; previous training time '
            f'{previous:.1f}s is not charged to this session.',
            flush=True,
        )


class VLWMTrainingModule(pl.LightningModule):
    """Single-optimizer Lightning loop with SWM's separate forward function."""

    def __init__(self, cfg, steps_per_epoch):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters(
            {
                'config': OmegaConf.to_container(cfg, resolve=True),
                'steps_per_epoch': steps_per_epoch,
            }
        )
        self.model = hydra.utils.instantiate(cfg.model)
        if cfg.encoder_grad_ckpt:
            self.model.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False}
            )
        self.sigreg = SIGReg(**cfg.loss.sigreg.kwargs)
        self.steps_per_epoch = steps_per_epoch
        self.curriculum = build_curriculum(
            cfg.curriculum,
            max_horizon=cfg.wm.max_horizon,
            steps_per_epoch=steps_per_epoch,
            seed=cfg.seed,
        )
        self.forward_fn = partial(
            vlwm_forward,
            cfg=cfg,
            img_preprocessor=get_img_preprocessor(cfg.img_size),
        )

    def forward(self, batch, stage='train'):
        return self.forward_fn(self, batch, stage)

    def training_step(self, batch, batch_idx):
        return self(batch, 'train')['loss']

    def validation_step(self, batch, batch_idx):
        return self(batch, 'val')['loss']

    def configure_optimizers(self):
        options = dict(self.cfg.optimizer)
        optimizer_class = getattr(torch.optim, options.pop('type'))
        optimizer = optimizer_class(self.model.parameters(), **options)
        # The paper configures 100 epochs but evaluates epoch 10. Keep the
        # LR schedule independent of max_steps/max_time and early stopping.
        total = self.cfg.schedule.duration_steps
        if total is None:
            total = max(
                1, math.ceil(self.cfg.schedule.epochs * self.steps_per_epoch)
            )
        warmup = max(1, int(self.cfg.schedule.warmup_fraction * total))

        def multiplier(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': torch.optim.lr_scheduler.LambdaLR(
                    optimizer, multiplier
                ),
                'interval': 'step',
            },
        }

    def on_save_checkpoint(self, checkpoint):
        state_dict = getattr(self.curriculum, 'state_dict', None)
        if callable(state_dict):
            checkpoint['vlwm_curriculum_state'] = state_dict()

    def on_load_checkpoint(self, checkpoint):
        reset_curriculum = False
        previous = checkpoint['hyper_parameters']
        if previous['steps_per_epoch'] != self.steps_per_epoch:
            raise ValueError(
                'resume requires the same batches/steps per epoch'
            )
        saved = previous['config']
        for key in ('batch_size', 'shuffle', 'drop_last'):
            if self.cfg.loader[key] != saved['loader'][key]:
                raise ValueError(f'resume changed loader.{key}')
        for key in (
            'curriculum',
            'wm',
            'model',
            'seed',
            'loss',
            'schedule',
            'data',
            'optimizer',
        ):
            if (
                OmegaConf.to_container(self.cfg, resolve=True)[key]
                != saved[key]
            ):
                if key == 'curriculum' and self.cfg.get(
                    'resume_allow_curriculum_change', False
                ):
                    reset_curriculum = True
                    print(
                        'Explicit curriculum reschedule on resume:',
                        saved[key],
                        '->',
                        OmegaConf.to_container(self.cfg.curriculum),
                        flush=True,
                    )
                    continue
                raise ValueError(
                    f'resume changed {key}; start a new run instead'
                )

        if 'vlwm_curriculum_state' in checkpoint and not reset_curriculum:
            load_state = getattr(self.curriculum, 'load_state_dict', None)
            if not callable(load_state):
                raise ValueError(
                    'checkpoint curriculum state cannot be restored by this sampler'
                )
            load_state(checkpoint['vlwm_curriculum_state'])


class ExportWeights(Callback):
    """Export portable SWM weights and a resumable final training state."""

    def __init__(self, cfg, run_dir):
        self.cfg = cfg
        self.run_dir = run_dir
        self.best_val = math.inf
        self.started = None
        self.last_export_step = -1

    def state_dict(self):
        return {'best_val': self.best_val}

    def load_state_dict(self, state_dict):
        self.best_val = state_dict.get('best_val', math.inf)

    def on_train_start(self, trainer, pl_module):
        self.started = time.monotonic()
        self.start_step = trainer.global_step

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        value = trainer.callback_metrics.get('val/pred_loss')
        if value is None or not math.isfinite(float(value)):
            return
        if float(value) < self.best_val:
            self.best_val = float(value)
            self.export(pl_module, 'weights_best_val.pt')
            (self.run_dir / 'best_val.json').write_text(
                json.dumps(
                    {
                        'global_step': trainer.global_step,
                        'epoch': trainer.current_epoch,
                        'val_pred_loss': self.best_val,
                        'meaning': 'lowest mean validation latent MSE; not a control score',
                    },
                    indent=2,
                )
            )

    def export(self, module, filename):
        save_pretrained(
            module.model,
            self.cfg.output_model_name,
            config=self.cfg.model,
            filename=filename,
        )

    def on_train_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx
    ):
        self.last_batch_idx = batch_idx
        if (
            trainer.is_global_zero
            and trainer.global_step > 0
            and trainer.global_step != self.last_export_step
            and trainer.global_step % self.cfg.checkpoint.every_n_train_steps
            == 0
        ):
            self.export(pl_module, 'weights_last.pt')
            self.last_export_step = trainer.global_step

    def on_train_epoch_end(self, trainer, pl_module):
        if (
            trainer.is_global_zero
            and self.last_batch_idx + 1 >= trainer.num_training_batches
        ):
            self.export(
                pl_module, f'weights_epoch_{trainer.current_epoch + 1}.pt'
            )

    def on_train_end(self, trainer, pl_module):
        if trainer.is_global_zero:
            self.export(pl_module, 'weights_last.pt')
            trainer.save_checkpoint(self.run_dir / 'last.ckpt')
            summary = {
                'global_step': trainer.global_step,
                'epoch': trainer.current_epoch,
                'elapsed_seconds': time.monotonic() - self.started,
                'steps_this_session': trainer.global_step - self.start_step,
                'best_val_pred_loss': self.best_val
                if math.isfinite(self.best_val)
                else None,
                'curriculum_stage': pl_module.curriculum.stage(
                    trainer.global_step
                ),
                'peak_cuda_allocated_gib': (
                    torch.cuda.max_memory_allocated() / 1024**3
                    if torch.cuda.is_available()
                    else None
                ),
                'peak_cuda_reserved_gib': (
                    torch.cuda.max_memory_reserved() / 1024**3
                    if torch.cuda.is_available()
                    else None
                ),
            }
            (self.run_dir / 'summary.json').write_text(
                json.dumps(summary, indent=2)
            )
            print(f'VLWM training summary: {summary}', flush=True)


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
        name, cache_dir=cfg.cache_dir, **dataset_cfg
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
    val_options['num_workers'] = cfg.validation.num_workers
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
    split = {
        'train': train_eps.tolist(),
        'val': val_eps.tolist(),
        'test': test_eps.tolist(),
    }
    if cfg.resume and (run_dir / 'split.json').exists():
        if json.loads((run_dir / 'split.json').read_text()) != split:
            raise ValueError('resume changed the episode split')
    elif (run_dir / 'last.ckpt').exists():
        raise ValueError(
            'run already exists; set resume or choose a new output_model_name'
        )
    (run_dir / 'split.json').write_text(json.dumps(split))
    OmegaConf.save(cfg, run_dir / 'training_config.yaml')
    print(
        f'VLWM: {len(train_eps)} train / {len(val_eps)} val / {len(test_eps)} test '
        f'episodes; {len(train)} train batches/epoch; run_dir={run_dir}',
        flush=True,
    )
    module = VLWMTrainingModule(
        cfg, math.ceil(len(train) / cfg.trainer.accumulate_grad_batches)
    )
    checkpoint = ModelCheckpoint(
        dirpath=run_dir,
        filename='step-{step}',
        auto_insert_metric_name=False,
        monitor='step',
        mode='max',
        save_top_k=cfg.checkpoint.keep_last,
        every_n_train_steps=cfg.checkpoint.every_n_train_steps,
        save_last=True,
    )
    trainer_options = dict(cfg.trainer)
    max_time = trainer_options.pop('max_time')
    callbacks = [checkpoint, ExportWeights(cfg, run_dir)]
    if max_time is not None:
        callbacks.append(SessionTimer(duration=max_time, interval='step'))
    trainer = pl.Trainer(
        **trainer_options,
        logger=build_loggers(cfg, run_dir),
        callbacks=callbacks,
    )
    trainer.fit(
        module,
        train_dataloaders=train,
        val_dataloaders=val,
        ckpt_path=cfg.resume,
    )


if __name__ == '__main__':
    run()
