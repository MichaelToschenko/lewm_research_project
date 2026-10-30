"""Configurable schedules preserve the classic curriculum and resume state."""

from importlib import import_module
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from stable_worldmodel.wm.vlwm.module import HorizonCurriculum

pytest.importorskip('lightning')
pytest.importorskip('stable_pretraining')
_training = import_module('scripts.train.vlwm')
VLWMTrainingModule = _training.VLWMTrainingModule
build_curriculum = _training.build_curriculum


class CountingCurriculum:
    """A custom stateful sampler used to verify checkpoint integration."""

    def __init__(self, max_horizon, duration_steps, seed, offset=0, **kwargs):
        self.max_horizon = max_horizon
        self.duration_steps = duration_steps
        self.seed = seed
        self.offset = offset
        self.calls = 0

    def stage(self, step):
        return self.max_horizon

    def sample(self, step):
        self.calls += 1
        return 1 + (self.calls + self.offset) % self.max_horizon

    def state_dict(self):
        return {'calls': self.calls}

    def load_state_dict(self, state):
        self.calls = state['calls']


def config(name='vlwm'):
    from hydra import compose, initialize_config_dir

    directory = Path(__file__).resolve().parents[2] / 'scripts/train/config'
    with initialize_config_dir(str(directory), version_base=None):
        return compose(
            config_name=name,
            overrides=[
                'action_dim=10',
                'img_size=14',
                'model.predictor.depth=1',
                'loss.sigreg.kwargs.num_proj=8',
            ],
        )


@pytest.mark.parametrize('explicit_target', [False, True])
def test_classic_draws_are_unchanged_by_factory(explicit_target):
    options = {
        'enabled': True,
        'epochs': 10,
        'duration_steps': None,
        'fixed_horizon': None,
    }
    if explicit_target:
        options['_target_'] = (
            'stable_worldmodel.wm.vlwm.module.HorizonCurriculum'
        )
    sampler = build_curriculum(
        options, max_horizon=5, steps_per_epoch=20, seed=3072
    )
    original = HorizonCurriculum(5, 200, seed=3072)
    assert sampler.duration_steps == 200
    assert [sampler.stage(i) for i in [0, 39, 40, 79, 80, 159, 160, 199]] == [
        1,
        1,
        2,
        2,
        3,
        4,
        5,
        5,
    ]
    assert [sampler.sample(i) for i in range(250)] == [
        original.sample(i) for i in range(250)
    ]
    options['duration_steps'] = 43
    assert (
        build_curriculum(
            options, max_horizon=5, steps_per_epoch=20, seed=3072
        ).duration_steps
        == 43
    )


def test_custom_curriculum_state_is_restored_and_explicit_change_resets_it():
    cfg = config()
    OmegaConf.update(
        cfg,
        'curriculum._target_',
        f'{__name__}.CountingCurriculum',
        force_add=True,
    )
    module = VLWMTrainingModule(cfg, steps_per_epoch=20)
    module.curriculum.sample(0)
    module.curriculum.sample(1)
    checkpoint = {'hyper_parameters': dict(module.hparams)}
    module.on_save_checkpoint(checkpoint)
    assert checkpoint['vlwm_curriculum_state'] == {'calls': 2}
    restored = VLWMTrainingModule(cfg, steps_per_epoch=20)
    restored.on_load_checkpoint(checkpoint)
    assert restored.curriculum.sample(2) == module.curriculum.sample(2)

    changed = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    OmegaConf.update(changed, 'curriculum.offset', 1, force_add=True)
    different = VLWMTrainingModule(changed, steps_per_epoch=20)
    with pytest.raises(ValueError, match='resume changed curriculum'):
        different.on_load_checkpoint(checkpoint)
    changed.resume_allow_curriculum_change = True
    rescheduled = VLWMTrainingModule(changed, steps_per_epoch=20)
    rescheduled.on_load_checkpoint(checkpoint)
    assert rescheduled.curriculum.calls == 0


def test_custom_sampler_is_used_by_the_actual_training_forward(monkeypatch):
    import torch

    cfg = config()
    OmegaConf.update(
        cfg,
        'curriculum._target_',
        f'{__name__}.CountingCurriculum',
        force_add=True,
    )
    module = VLWMTrainingModule(cfg, steps_per_epoch=20)
    metrics = {}
    monkeypatch.setattr(
        module,
        'log',
        lambda key, value, **kwargs: metrics.update({key: value}),
    )
    batch = {
        'pixels': torch.randint(0, 256, (2, 8, 3, 14, 14), dtype=torch.uint8),
        'action': torch.randn(2, 8, 10),
    }
    loss = module(batch, 'train')['loss']
    assert torch.isfinite(loss)
    assert metrics['train/horizon'] == 2
    assert (
        'train/pred_loss_k2' in metrics and 'train/pred_loss_k3' not in metrics
    )
    loss.backward()
    assert module.curriculum.calls == 1


def test_sampler_contract_is_checked_before_training():
    with pytest.raises(TypeError, match='sample.*stage'):
        build_curriculum(
            {'_target_': 'torch.nn.Identity'},
            max_horizon=5,
            steps_per_epoch=20,
            seed=3072,
        )
