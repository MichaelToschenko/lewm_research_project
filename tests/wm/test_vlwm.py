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
from stable_worldmodel.wm.vlwm.module import HorizonCurriculum, Predictor


class FakeEncoder(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.proj = nn.Linear(3, dim)

    def forward(self, pixels, interpolate_pos_encoding=True):
        emb = self.proj(pixels.mean(dim=(-1, -2)))
        return SimpleNamespace(last_hidden_state=emb[:, None])


def model(layout='blocked', chunk_size=3):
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
            layout=layout,
        ),
        nn.Linear(2, 8),
        chunk_size=chunk_size,
    ).eval()


def test_curriculum_boundaries_and_resume():
    schedule = HorizonCurriculum(5, 100)
    assert [
        schedule.stage(i) for i in [0, 19, 20, 39, 40, 79, 80, 99, 1000]
    ] == [1, 1, 2, 2, 3, 4, 5, 5, 5]
    resumed = HorizonCurriculum(5, 100)
    assert [schedule.sample(i) for i in range(42, 100)] == [
        resumed.sample(i) for i in range(42, 100)
    ]
    for i in range(100):
        assert 1 <= schedule.sample(i) <= schedule.stage(i)
    assert {schedule.sample(i) for i in range(100, 1000)} == set(range(1, 6))
    assert HorizonCurriculum(5, 100, enabled=False).stage(0) == 5
    assert HorizonCurriculum(5, 100, fixed_horizon=4).sample(0) == 4
    with pytest.raises(ValueError):
        HorizonCurriculum(5, 100, fixed_horizon=6)


@pytest.mark.parametrize('layout', ['blocked', 'interleaved'])
def test_prefix_readouts_match_endpoint_and_are_causal(layout):
    wm = model(layout)
    states = torch.randn(2, 3, 8)
    acts = torch.randn(2, 5 if layout == 'blocked' else 7, 8)
    prefixes = wm.predict(states, acts, all_actions=True)
    for k in range(1, 6):
        length = k if layout == 'blocked' else 2 + k
        endpoint = wm.predict(states, acts[:, :length])
        torch.testing.assert_close(prefixes[:, k - 1], endpoint)
    changed = acts.clone()
    changed[:, -1] += 100
    torch.testing.assert_close(
        wm.predict(states, changed, all_actions=True)[:, :-1], prefixes[:, :-1]
    )


@pytest.mark.parametrize('layout', ['blocked', 'interleaved'])
@pytest.mark.parametrize('k', [1, 3, 5])
def test_training_targets_and_excluded_future(layout, k):
    wm = model(layout)
    emb = torch.randn(2, 8, 8, requires_grad=True)
    acts = torch.randn(2, 8, 8)
    predictions, targets = wm.training_predictions(emb, acts, k)
    assert predictions.shape == targets.shape == (2, 3, 8)
    torch.testing.assert_close(targets, emb[:, k : k + 3])
    assert not targets.requires_grad
    _, online_targets = wm.training_predictions(
        emb, acts, k, detach_target=False
    )
    assert online_targets.requires_grad
    for n in range(1, 4):
        actions = (
            acts[:, n - 1 : n - 1 + k]
            if layout == 'blocked'
            else acts[:, : n - 1 + k]
        )
        torch.testing.assert_close(
            predictions[:, n - 1], wm.predict(emb[:, :n], actions)
        )
    changed = emb.detach().clone()
    changed[:, 3:] += 100
    changed_acts = acts.clone()
    changed_acts[:, 3 - 1 + k :] += 100
    alternate, _ = wm.training_predictions(changed, changed_acts, k)
    torch.testing.assert_close(predictions, alternate)


class AdditivePredictor(nn.Module):
    """Known dynamics: every action is a state increment."""

    num_frames = 3
    max_actions = 5
    layout = 'blocked'

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, c, num_states=None, all_actions=False):
        self.calls.append((x.detach().clone(), c.detach().clone()))
        out = x[:, -1:] + c.cumsum(dim=1)
        return out if all_actions else out[:, -1]


@pytest.mark.parametrize('history', [1, 3])
@pytest.mark.parametrize('chunk', [1, 3, 5])
@pytest.mark.parametrize('horizon', [0, 1, 5, 8])
def test_chunked_rollout_preserves_dense_time_and_tail(
    history, chunk, horizon
):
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
    wm = model()
    with pytest.raises(ValueError, match='action_history'):
        wm.rollout(
            {'pixels': torch.zeros(1, 2, 3, 3, 2, 2)}, torch.zeros(1, 2, 5, 2)
        )


@pytest.mark.parametrize('chunk', [1, 3, 5])
def test_real_predictor_cost_and_action_gradients(chunk):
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
    x, a = torch.randn(2, 3, 8), torch.randn(2, 5, 8)
    torch.testing.assert_close(original.predict(x, a), restored.predict(x, a))
    assert restored.chunk_size == 3


def test_vlwm_satisfies_dynamics_protocol():
    wm = model()
    assert isinstance(wm, Dynamics)
    assert not hasattr(wm, 'get_cost')


def test_cost_evaluator_encodes_goal_once_as_3d(monkeypatch):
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


def test_k1_matches_lewm_action_tokens_including_target_gradients():
    """Same inputs/weights/loss must give the same learning signal as LeWM."""
    import copy

    from stable_worldmodel.wm.lewm.lewm import LeWMActTok
    from stable_worldmodel.wm.lewm.module import MLP

    wm = model('interleaved', chunk_size=1)
    wm.pred_proj = MLP(8, 16, 8, norm_fn=nn.BatchNorm1d)
    wm.train()
    baseline = LeWMActTok(
        encoder=copy.deepcopy(wm.encoder),
        predictor=copy.deepcopy(wm.predictor),
        action_encoder=copy.deepcopy(wm.action_encoder),
        projector=copy.deepcopy(wm.projector),
        pred_proj=copy.deepcopy(wm.pred_proj),
    ).train()
    pixels = torch.randn(2, 4, 3, 4, 4)
    actions = torch.randn(2, 4, 2)
    out = wm.encode({'pixels': pixels, 'action': actions})
    ref = baseline.encode({'pixels': pixels, 'action': actions})
    pred, target = wm.training_predictions(
        out['emb'], out['act_emb'], 1, detach_target=False
    )
    ref_pred = baseline.predict(ref['emb'][:, :3], ref['act_emb'][:, :3])
    torch.testing.assert_close(pred, ref_pred)
    torch.testing.assert_close(target, ref['emb'][:, 1:])
    (pred - target).square().mean().backward()
    (ref_pred - ref['emb'][:, 1:]).square().mean().backward()
    for name, parameter in wm.named_parameters():
        expected = dict(baseline.named_parameters())[name]
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, expected.grad)


@pytest.mark.parametrize('history', [1, 2, 3])
@pytest.mark.parametrize('chunk', [1, 5])
def test_interleaved_rollout_matches_lewm_with_executed_history(
    history, chunk
):
    import copy

    from stable_worldmodel.wm.lewm.lewm import LeWMActTok

    wm = model('interleaved', chunk_size=chunk)
    baseline = LeWMActTok(
        encoder=copy.deepcopy(wm.encoder),
        predictor=copy.deepcopy(wm.predictor),
        action_encoder=copy.deepcopy(wm.action_encoder),
        regime='iterative' if chunk == 1 else 'parallel',
    ).eval()
    info = {
        'pixels': torch.randn(2, 4, history, 3, 4, 4),
        'action_history': torch.randn(2, 4, history - 1, 2),
    }
    actions = torch.randn(2, 4, 5, 2)
    actual = wm.rollout(copy.deepcopy(info), actions)['predicted_emb']
    expected = baseline.rollout(copy.deepcopy(info), actions)['predicted_emb']
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('layout', ['blocked', 'interleaved'])
def test_executed_history_actions_reach_interleaved_predictor(layout):
    wm = model(layout, chunk_size=1)
    info = {
        'pixels': torch.randn(2, 4, 3, 3, 4, 4),
        'action_history': torch.randn(2, 4, 2, 2),
    }
    actions = torch.randn(2, 4, 5, 2)
    before = wm.rollout(info, actions)['predicted_emb'].clone()
    info['action_history'] = info['action_history'] + 10
    after = wm.rollout(info, actions)['predicted_emb']
    if layout == 'blocked':
        torch.testing.assert_close(before, after)
    else:
        assert not torch.allclose(before[:, :, 3:], after[:, :, 3:])


def test_all_prefix_training_matches_teacher_cell_c_loss_and_gradients():
    """The VLWM class must match cell C, including its shared BatchNorm batch."""
    import copy

    from stable_worldmodel.wm.lewm.lewm import LeWMActTok
    from stable_worldmodel.wm.lewm.module import MLP, Embedder

    wm = model('interleaved', chunk_size=5)
    wm.action_encoder = Embedder(input_dim=2, smoothed_dim=2, emb_dim=8)
    wm.projector = MLP(8, 16, 8, norm_fn=nn.BatchNorm1d)
    wm.pred_proj = MLP(8, 16, 8, norm_fn=nn.BatchNorm1d)
    wm.train()
    baseline = LeWMActTok(
        encoder=copy.deepcopy(wm.encoder),
        predictor=copy.deepcopy(wm.predictor),
        action_encoder=copy.deepcopy(wm.action_encoder),
        projector=copy.deepcopy(wm.projector),
        pred_proj=copy.deepcopy(wm.pred_proj),
        regime='parallel',
    ).train()
    assert wm.state_dict().keys() == baseline.state_dict().keys()
    pixels = torch.randn(2, 8, 3, 4, 4)
    actions = torch.randn(2, 8, 2)
    out = wm.encode({'pixels': pixels, 'action': actions})
    ref = baseline.encode({'pixels': pixels, 'action': actions})
    pred, target = wm.training_predictions(
        out['emb'], out['act_emb'], 5, detach_target=False, all_actions=True
    )
    ref_pred, ref_target, _ = baseline.predict_parallel_train(
        ref['emb'], ref['act_emb'], history_size=3, num_preds=5
    )
    assert pred.shape == target.shape == (2, 15, 8)
    assert target.requires_grad
    torch.testing.assert_close(pred, ref_pred)
    torch.testing.assert_close(target, ref_target)
    loss = (pred - target).square().mean()
    ref_loss = (ref_pred - ref_target).square().mean()
    torch.testing.assert_close(loss, ref_loss)
    loss.backward()
    ref_loss.backward()
    for name, parameter in wm.named_parameters():
        expected = dict(baseline.named_parameters())[name]
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, expected.grad)
    for name, value in wm.named_buffers():
        torch.testing.assert_close(value, dict(baseline.named_buffers())[name])
