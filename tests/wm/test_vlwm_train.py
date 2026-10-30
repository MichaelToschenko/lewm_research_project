"""The composed SWM config runs the actual training and validation forward."""

from pathlib import Path

import pytest
import torch


def test_composed_config_and_training_forward(monkeypatch):
    pytest.importorskip('lightning')
    pytest.importorskip('stable_pretraining')
    from hydra import compose, initialize_config_dir

    from scripts.train.vlwm import VLWMTrainingModule

    config_dir = Path(__file__).resolve().parents[2] / 'scripts/train/config'
    with initialize_config_dir(str(config_dir), version_base=None):
        cfg = compose(
            config_name='vlwm',
            overrides=[
                'action_dim=2',
                'img_size=14',
                'trainer.max_steps=2',
                'loss.sigreg.kwargs.num_proj=8',
            ],
        )
    module = VLWMTrainingModule(cfg, steps_per_epoch=20)
    assert module.curriculum.duration_steps == 200
    metrics = {}
    monkeypatch.setattr(
        module, 'log', lambda key, value, **kw: metrics.update({key: value})
    )

    def batch():
        return {
            'pixels': torch.randint(
                0, 256, (2, 8, 3, 14, 14), dtype=torch.uint8
            ),
            'action': torch.randn(2, 8, 2),
        }

    loss = module.training_step(batch(), 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in module.model.encoder.parameters())
    module.eval()
    with torch.no_grad():
        module.validation_step(batch(), 0)
    assert {f'val/pred_loss_k{k}' for k in range(1, 6)} <= metrics.keys()


def test_resume_uses_a_fresh_session_time_budget(tmp_path):
    pl = pytest.importorskip('lightning')
    from lightning.pytorch.callbacks import Timer
    from torch.utils.data import DataLoader, TensorDataset

    pytest.importorskip('stable_pretraining')
    from scripts.train.vlwm import SessionTimer

    class TinyModule(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def training_step(self, batch, batch_idx):
            return self.linear(batch[0]).square().mean()

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=0.01)

    loader = DataLoader(TensorDataset(torch.ones(16, 1)), batch_size=4)
    first = pl.Trainer(
        accelerator='cpu',
        max_steps=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[Timer()],
    )
    first.fit(TinyModule(), train_dataloaders=loader)
    path = tmp_path / 'expired.ckpt'
    first.save_checkpoint(path)
    state = torch.load(path, weights_only=False)
    state['callbacks'][Timer().state_key] = {
        'time_elapsed': {'train': 39000.0}
    }
    torch.save(state, path)

    timer = SessionTimer(duration='00:00:00:30')
    second = pl.Trainer(
        accelerator='cpu',
        max_steps=4,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[timer],
    )
    second.fit(TinyModule(), train_dataloaders=loader, ckpt_path=path)
    assert second.global_step == 4
    assert timer.time_elapsed('train') < 30
    assert timer.state_key == Timer().state_key
    optimizer_steps = [
        int(value['step']) for value in second.optimizers[0].state.values()
    ]
    assert optimizer_steps and all(step == 4 for step in optimizer_steps)


@pytest.mark.parametrize('enabled', [False, True])
def test_trackio_config_and_disabled_logging(tmp_path, monkeypatch, enabled):
    pytest.importorskip('lightning')
    pytest.importorskip('stable_pretraining')
    from unittest.mock import Mock

    from omegaconf import OmegaConf

    from scripts.train import vlwm

    factory = Mock()
    monkeypatch.setattr(vlwm, 'TrackioLogger', factory)
    cfg = OmegaConf.create(
        {
            'trackio': {
                'enabled': enabled,
                'config': {
                    'project': 'test',
                    'name': 'vlwm',
                    'resume': 'allow',
                },
            }
        }
    )
    loggers = vlwm.build_loggers(cfg, tmp_path)
    assert len(loggers) == (2 if enabled else 1)
    if enabled:
        factory.assert_called_once_with(
            project='test', name='vlwm', resume='allow'
        )
        factory.return_value.log_hyperparams.assert_called_once_with(
            OmegaConf.to_container(cfg, resolve=True)
        )
    else:
        factory.assert_not_called()


def test_cell_c_config_and_full_prefix_forward(monkeypatch):
    pytest.importorskip('lightning')
    pytest.importorskip('stable_pretraining')
    from hydra import compose, initialize_config_dir

    from scripts.train.vlwm import VLWMTrainingModule
    from stable_worldmodel.wm.vlwm import VLWM

    config_dir = Path(__file__).resolve().parents[2] / 'scripts/train/config'
    with initialize_config_dir(str(config_dir), version_base=None):
        cfg = compose(
            config_name='vlwm_cell_c',
            overrides=[
                'action_dim=10',
                'img_size=14',
                'loss.sigreg.kwargs.num_proj=8',
            ],
        )
    module = VLWMTrainingModule(cfg, steps_per_epoch=20)
    assert isinstance(module.model, VLWM)
    assert cfg.model.predictor.layout == 'interleaved'
    assert cfg.model.chunk_size == cfg.model.predictor.max_actions == 5
    assert cfg.data.dataset.num_steps == 8
    assert cfg.model.action_encoder._target_.endswith('.Embedder')
    assert not cfg.loss.detach_target and not cfg.curriculum.enabled
    assert module.curriculum.sample(0) == module.curriculum.sample(99999) == 5
    assert cfg.schedule.epochs == cfg.trainer.max_epochs == 10
    metrics = {}
    monkeypatch.setattr(
        module, 'log', lambda key, value, **kw: metrics.update({key: value})
    )

    def batch():
        return {
            'pixels': torch.randint(
                0, 256, (2, 8, 3, 14, 14), dtype=torch.uint8
            ),
            'action': torch.randn(2, 8, 10),
        }

    loss = module(batch(), 'train')['loss']
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in module.model.encoder.parameters())
    expected = torch.stack(
        [metrics[f'train/pred_loss_k{k}'] for k in range(1, 6)]
    ).mean()
    torch.testing.assert_close(metrics['train/pred_loss'], expected)
    assert metrics['train/horizon'] == metrics['train/curriculum_stage'] == 5
    module.eval()
    with torch.no_grad():
        module(batch(), 'val')
    assert {f'val/pred_loss_k{k}' for k in range(1, 6)} <= metrics.keys()


def test_curriculum_profile_preserves_cell_c_model_and_objective():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    config_dir = Path(__file__).resolve().parents[2] / 'scripts/train/config'
    with initialize_config_dir(str(config_dir), version_base=None):
        working = compose(
            config_name='vlwm_cell_c', overrides=['action_dim=10']
        )
        curriculum = compose(
            config_name='vlwm_cell_c_curriculum', overrides=['action_dim=10']
        )
    for key in ['model', 'loss', 'optimizer', 'schedule', 'data', 'trainer']:
        assert OmegaConf.to_container(
            working[key], resolve=True
        ) == OmegaConf.to_container(curriculum[key], resolve=True), key
    assert curriculum.curriculum.enabled
    assert curriculum.curriculum.fixed_horizon is None
