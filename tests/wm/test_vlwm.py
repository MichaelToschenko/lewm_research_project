"""VLWM endpoint alignment, causal prefixes, chunking and SWM integration."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from torch import nn

from stable_worldmodel.planning import GoalMSE, ShootingCostEvaluator
from stable_worldmodel.planning.solver.cem import CEMSolver
from stable_worldmodel.policy import PlanConfig
from stable_worldmodel.protocols import Dynamics
from stable_worldmodel.wm.utils import load_pretrained, save_pretrained
from stable_worldmodel.wm.vlwm import VLWM
from stable_worldmodel.wm.vlwm.module import (
    HorizonCurriculum,
    Predictor,
    sample_history_lengths,
)


class FakeEncoder(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.proj = nn.Linear(3, dim)

    def forward(self, pixels, interpolate_pos_encoding=True):
        emb = self.proj(pixels.mean(dim=(-1, -2)))
        return SimpleNamespace(last_hidden_state=emb[:, None])


def model(chunk_size=3):
    torch.manual_seed(123)
    return VLWM(
        FakeEncoder(),
        Predictor(
            num_frames=3,
            max_actions=5,
            input_dim=8,
            hidden_dim=8,
            output_dim=8,
            depth=2,
            heads=2,
            dim_head=4,
            mlp_dim=16,
        ),
        nn.Linear(2, 8),
        chunk_size=chunk_size,
    ).eval()


def test_curriculum_boundaries():
    """Verify stage boundaries and saturation at the maximum horizon."""
    schedule = HorizonCurriculum(5, 100)
    assert [
        schedule.stage(i) for i in [0, 19, 20, 39, 40, 79, 80, 99, 1000]
    ] == [1, 1, 2, 2, 3, 4, 5, 5, 5]
    for i in range(120):
        values = schedule.sample(i, 128)
        assert ((values >= 1) & (values <= schedule.stage(i))).all()
    assert schedule.sample(100, 128).unique().tolist() == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        HorizonCurriculum(0, 100)
    with pytest.raises(ValueError):
        schedule.stage(-1)


def test_two_epoch_curriculum_horizon_shares_over_ten_epochs():
    """Check horizon frequencies for a two-epoch warmup over ten epochs."""
    steps_per_epoch = 100
    sampler = HorizonCurriculum(5, 2 * steps_per_epoch)
    counts = torch.zeros(5, dtype=torch.long)
    for step in range(10 * steps_per_epoch):
        counts += torch.bincount(sampler.sample(step, 128) - 1, minlength=5)
    torch.testing.assert_close(
        counts / counts.sum(),
        torch.tensor([0.251333, 0.211333, 0.191333, 0.178, 0.168]),
        atol=0.005,
        rtol=0,
    )


@pytest.mark.parametrize('batch_size', [10, 100, 128])
def test_history_batch_proportions(batch_size):
    """Preserve history proportions up to integer batch-size rounding."""
    lengths = sample_history_lengths(batch_size, [0.3, 0.1, 0.6], 'cpu')
    counts = torch.bincount(lengths, minlength=4)[1:]
    assert counts.sum() == batch_size
    assert (
        counts - batch_size * torch.tensor([0.3, 0.1, 0.6])
    ).abs().max() < 1


@pytest.mark.parametrize(
    'weights', [[0.2, 0.2], [-0.1, 1.1], [float('nan'), 1.0], []]
)
def test_invalid_history_weights(weights):
    """Reject empty, negative, non-finite or unnormalized weights."""
    with pytest.raises(ValueError):
        sample_history_lengths(10, weights, 'cpu')


def test_prefix_readouts_match_endpoint_and_are_causal():
    """Match endpoint calls and prevent future actions from leaking."""
    wm = model()
    states = torch.randn(2, 3, 8)
    acts = torch.randn(2, 7, 8)
    prefixes = wm.predict(states, acts, all_actions=True)
    for k in range(1, 6):
        endpoint = wm.predict(states, acts[:, : 2 + k])
        torch.testing.assert_close(prefixes[:, k - 1], endpoint)
    changed = acts.clone()
    changed[:, -1] += 100
    torch.testing.assert_close(
        wm.predict(states, changed, all_actions=True)[:, :-1], prefixes[:, :-1]
    )


@pytest.mark.parametrize('k', [1, 3, 5])
def test_training_targets_and_excluded_future(k):
    """Align targets, retain their gradients and ignore future inputs."""
    wm = model()
    emb = torch.randn(3, 8, 8, requires_grad=True)
    acts = torch.randn(3, 8, 8)
    histories = torch.tensor([1, 2, 3])
    predictions, targets = wm.training_predictions(emb, acts, k, histories)
    assert predictions.shape == targets.shape == (3, 8)
    torch.testing.assert_close(
        targets, emb[torch.arange(3), histories + k - 1]
    )
    assert targets.requires_grad
    for row, n in enumerate(histories.tolist()):
        expected = wm.predict(
            emb[row : row + 1, :n], acts[row : row + 1, : n - 1 + k]
        )
        torch.testing.assert_close(predictions[row], expected[0])
    changed = emb.detach().clone()
    changed_acts = acts.clone()
    for row, n in enumerate(histories.tolist()):
        changed[row, n:] += 100
        changed_acts[row, n - 1 + k :] += 100
    alternate, _ = wm.training_predictions(changed, changed_acts, k, histories)
    torch.testing.assert_close(predictions, alternate)
    targets.sum().backward()
    torch.testing.assert_close(
        emb.grad[torch.arange(3), histories + k - 1], torch.ones(3, 8)
    )


def test_mixed_horizon_readouts_select_before_batchnorm(monkeypatch):
    """Select mixed horizons in one pass before applying BatchNorm."""
    wm = model().train()
    wm.pred_proj = nn.BatchNorm1d(8)
    emb, acts = torch.randn(4, 8, 8), torch.randn(4, 8, 8)
    horizons = torch.tensor([1, 5, 2, 3])
    histories = torch.tensor([3, 1, 2, 3])
    calls = []
    original = wm.predictor.forward

    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(wm.predictor, 'forward', record)
    predictions, targets = wm.training_predictions(
        emb, acts, horizons, histories
    )
    assert len(calls) == 1
    torch.testing.assert_close(
        targets, emb[torch.arange(4), histories + horizons - 1]
    )
    expected_raw = torch.cat(
        [
            original(emb[i : i + 1, :n], acts[i : i + 1, : n - 1 + k])
            for i, (n, k) in enumerate(
                zip(histories.tolist(), horizons.tolist())
            )
        ]
    )
    torch.testing.assert_close(predictions, wm.pred_proj(expected_raw))


class AdditivePredictor(nn.Module):
    """Known dynamics: every action is a state increment."""

    num_frames = 3
    max_actions = 5

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, c, num_states=None, all_actions=False):
        self.calls.append((x.detach().clone(), c.detach().clone()))
        out = x[:, -1:] + c[:, x.size(1) - 1 :].cumsum(dim=1)
        return out if all_actions else out[:, -1]


@pytest.mark.parametrize('history', [1, 3])
@pytest.mark.parametrize('chunk', [1, 3, 5])
@pytest.mark.parametrize('horizon', [0, 1, 5, 8])
def test_chunked_rollout_preserves_dense_time_and_tail(
    history, chunk, horizon
):
    """Preserve dense rollout steps, context and a partial final chunk."""
    predictor = AdditivePredictor()
    wm = VLWM(nn.Identity(), predictor, nn.Identity(), chunk_size=chunk)
    initial = (
        torch.arange(history).float()[None, None, :, None].expand(2, 4, -1, 2)
    )
    actions = (
        torch.arange(1, horizon + 1)
        .float()[None, None, :, None]
        .expand(2, 4, -1, 2)
    )
    info = {
        'pixels': torch.zeros(2, 4, history, 3, 2, 2),
        'emb': initial,
        'action_history': torch.ones(2, 4, history - 1, 2),
    }
    result = wm.rollout(info, actions)['predicted_emb']
    expected = torch.cat(
        [initial, initial[:, :, -1:] + actions.cumsum(dim=2)], dim=2
    )
    torch.testing.assert_close(result, expected)
    assert len(predictor.calls) == math.ceil(horizon / chunk)
    for start, (context, _) in zip(range(0, horizon, chunk), predictor.calls):
        end = history + start
        torch.testing.assert_close(
            context, expected[:, :, max(0, end - 3) : end].reshape(8, -1, 2)
        )


def test_rollout_requires_executed_action_history():
    """Require executed actions for multi-frame rollout history."""
    wm = model()
    with pytest.raises(ValueError, match='action_history'):
        wm.rollout(
            {'pixels': torch.zeros(1, 2, 3, 3, 2, 2)}, torch.zeros(1, 2, 5, 2)
        )


@pytest.mark.parametrize('chunk', [1, 3, 5])
def test_real_predictor_cost_and_action_gradients(chunk):
    """Produce finite costs and finite, nonzero action gradients."""
    wm = model(chunk_size=chunk)
    actions = torch.randn(2, 4, 7, 2, requires_grad=True)
    info = {
        'pixels': torch.rand(2, 4, 3, 3, 4, 4),
        'action_history': torch.randn(2, 4, 2, 2),
        'goal_emb': torch.randn(2, 1, 8),
    }
    cost = ShootingCostEvaluator(wm, GoalMSE()).get_cost(info, actions)
    assert cost.shape == (2, 4) and torch.isfinite(cost).all()
    cost.sum().backward()
    assert actions.grad is not None and torch.isfinite(actions.grad).all()
    assert actions.grad.abs().sum() > 0


def test_end_to_end_cem():
    """Produce a valid action plan using VLWM and CEM."""
    wm = model()
    cost = ShootingCostEvaluator(wm, GoalMSE())
    solver = CEMSolver(cost, num_samples=8, n_steps=2, topk=2)
    solver.configure(
        action_space=Box(-1, 1, shape=(2, 2), dtype=np.float32),
        n_envs=2,
        config=PlanConfig(horizon=5, receding_horizon=1),
    )
    output = solver.solve(
        {
            'pixels': torch.rand(2, 1, 3, 4, 4),
            'goal': torch.rand(2, 1, 3, 4, 4),
            'action': torch.zeros(2, 1, 2),
        }
    )
    assert output['actions'].shape == (2, 5, 2)
    assert torch.isfinite(output['actions']).all()


def test_swm_checkpoint_round_trip(tmp_path):
    """Preserve saved predictions while allowing a chunk-size override."""
    cfg = {
        '_target_': 'stable_worldmodel.wm.vlwm.VLWM',
        'encoder': {'_target_': 'torch.nn.Identity'},
        'action_encoder': {
            '_target_': 'torch.nn.Linear',
            'in_features': 2,
            'out_features': 8,
        },
        'predictor': {
            '_target_': 'stable_worldmodel.wm.vlwm.module.Predictor',
            'num_frames': 3,
            'max_actions': 5,
            'input_dim': 8,
            'hidden_dim': 8,
            'depth': 2,
            'heads': 2,
            'dim_head': 4,
            'mlp_dim': 16,
        },
        'chunk_size': 5,
    }
    from hydra.utils import instantiate

    original = instantiate(cfg).eval()
    save_pretrained(original, 'vlwm', cfg, cache_dir=tmp_path)
    restored = load_pretrained(
        'vlwm', cache_dir=tmp_path, extra_args={'chunk_size': 3}
    ).eval()
    x, a = torch.randn(2, 3, 8), torch.randn(2, 7, 8)
    torch.testing.assert_close(original.predict(x, a), restored.predict(x, a))
    assert restored.chunk_size == 3


def test_vlwm_satisfies_dynamics_protocol():
    """Implement Dynamics without coupling the model to its cost."""
    wm = model()
    assert isinstance(wm, Dynamics)
    assert not hasattr(wm, 'get_cost')


def test_cost_evaluator_encodes_goal_once_as_3d(monkeypatch):
    """Encode each goal once with a time dimension and cache its embeddings."""
    wm = model()
    original_encode = wm.encode
    goal_calls = []

    def record_encode(info):
        if info['pixels'].size(1) == 1:
            goal_calls.append(info['pixels'].shape)
        return original_encode(info)

    monkeypatch.setattr(wm, 'encode', record_encode)
    info = {
        'pixels': torch.rand(2, 4, 3, 3, 4, 4),
        'goal': torch.rand(2, 4, 1, 3, 4, 4),
        'action': torch.zeros(2, 4, 3, 2),
        'action_history': torch.zeros(2, 4, 2, 2),
    }
    cost = ShootingCostEvaluator(wm, GoalMSE())
    with torch.no_grad():
        first = cost.get_cost(info, torch.randn(2, 4, 5, 2))
        second = cost.get_cost(info, torch.randn(2, 4, 5, 2))
    assert first.shape == second.shape == (2, 4)
    assert torch.isfinite(first).all() and torch.isfinite(second).all()
    assert goal_calls == [torch.Size([2, 1, 3, 4, 4])]
    assert info['goal_emb'].shape == (2, 1, 8)


def test_executed_history_actions_reach_interleaved_predictor():
    """Make rollout predictions depend on executed history actions."""
    wm = model(chunk_size=1)
    info = {
        'pixels': torch.randn(2, 4, 3, 3, 4, 4),
        'action_history': torch.randn(2, 4, 2, 2),
    }
    actions = torch.randn(2, 4, 5, 2)
    before = wm.rollout(info, actions)['predicted_emb'].clone()
    info['action_history'] = info['action_history'] + 10
    after = wm.rollout(info, actions)['predicted_emb']
    assert not torch.allclose(before[:, :, 3:], after[:, :, 3:])
