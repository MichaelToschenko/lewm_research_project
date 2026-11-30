"""VLWM endpoint alignment, causal prefixes, chunking and SWM integration."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from stable_worldmodel.planning import GoalMSE, ShootingCostEvaluator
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


def model(chunk_size=3, **planner_options):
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
        **planner_options,
    ).eval()


def test_curriculum():
    """Check stage boundaries, saturation and two-epoch horizon shares."""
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
    # Two-epoch warmup over ten epochs.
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
def test_history_lengths(batch_size):
    """Keep history proportions up to rounding and reject invalid weights."""
    lengths = sample_history_lengths(batch_size, [0.3, 0.1, 0.6], 'cpu')
    counts = torch.bincount(lengths, minlength=4)[1:]
    assert counts.sum() == batch_size
    assert (
        counts - batch_size * torch.tensor([0.3, 0.1, 0.6])
    ).abs().max() < 1
    for weights in [[0.2, 0.2], [-0.1, 1.1]]:
        with pytest.raises(ValueError):
            sample_history_lengths(batch_size, weights, 'cpu')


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
    changed[:, -1] = torch.randn_like(changed[:, -1])
    torch.testing.assert_close(
        wm.predict(states, changed, all_actions=True)[:, :-1], prefixes[:, :-1]
    )
    assert not torch.allclose(wm.predict(states, changed), prefixes[:, -1])


def test_training_predictions(monkeypatch):
    """Select mixed horizons and histories in one pass before BatchNorm."""
    wm = model().train()
    wm.pred_proj = nn.BatchNorm1d(8)
    emb = torch.randn(4, 8, 8, requires_grad=True)
    acts = torch.randn(4, 8, 8)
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
    assert predictions.shape == targets.shape == (4, 8)
    rows = torch.arange(4)
    torch.testing.assert_close(targets, emb[rows, histories + horizons - 1])
    assert targets.requires_grad
    pairs = list(zip(histories.tolist(), horizons.tolist()))
    expected_raw = torch.cat(
        [
            original(emb[i : i + 1, :n], acts[i : i + 1, : n - 1 + k])
            for i, (n, k) in enumerate(pairs)
        ]
    )
    torch.testing.assert_close(predictions, wm.pred_proj(expected_raw))
    changed = emb.detach().clone()
    changed_acts = acts.clone()
    for row, (n, k) in enumerate(pairs):
        changed[row, n:] = torch.randn_like(changed[row, n:])
        changed_acts[row, n - 1 + k :] = torch.randn_like(
            changed_acts[row, n - 1 + k :]
        )
    alternate, _ = wm.training_predictions(
        changed, changed_acts, horizons, histories
    )
    torch.testing.assert_close(predictions, alternate)
    targets.sum().backward()
    torch.testing.assert_close(
        emb.grad[rows, histories + horizons - 1], torch.ones(4, 8)
    )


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


@pytest.mark.parametrize('planner', ['p1', 'p2', 'p3'])
@pytest.mark.parametrize('history', [1, 3])
@pytest.mark.parametrize('chunk', [1, 3, 5])
@pytest.mark.parametrize('horizon', [0, 8])
def test_rollout_dense_trajectory(
    planner, history, chunk, horizon, monkeypatch
):
    """Share one schedule, keep dense steps and pass the right context."""
    predictor = AdditivePredictor()
    wm = VLWM(
        nn.Identity(),
        predictor,
        nn.Identity(),
        chunk_size=chunk,
        planner=planner,
        max_chunk_size=chunk,
    )
    original = wm._chunk_sizes
    schedules = []

    def record(length):
        sizes = original(length)
        schedules.append(sizes)
        return sizes

    monkeypatch.setattr(wm, '_chunk_sizes', record)
    initial = torch.randn(2, 4, history, 2)
    actions = torch.randn(2, 4, horizon, 2)
    info = {
        'pixels': torch.zeros(2, 4, history, 3, 2, 2),
        'emb': initial,
        'action_history': torch.randn(2, 4, history - 1, 2),
    }
    result = wm.rollout(info, actions)['predicted_emb']
    assert len(schedules) == 1
    schedule = schedules[0]
    assert sum(schedule) == horizon
    assert all(1 <= size <= chunk for size in schedule)
    if planner == 'p1':
        tail = [horizon % chunk] if horizon % chunk else []
        assert schedule == [chunk] * (horizon // chunk) + tail
    expected = torch.cat(
        [initial, initial[:, :, -1:] + actions.cumsum(dim=2)], dim=2
    )
    torch.testing.assert_close(result, expected)
    assert len(predictor.calls) == len(schedule)
    end = history
    for size, (context, _) in zip(schedule, predictor.calls):
        torch.testing.assert_close(
            context, expected[:, :, max(0, end - 3) : end].reshape(8, -1, 2)
        )
        end += size


def test_rollout_requires_executed_action_history():
    """Require executed actions for multi-frame rollout history."""
    wm = model()
    with pytest.raises(ValueError, match='action_history'):
        wm.rollout(
            {'pixels': torch.zeros(1, 2, 3, 3, 2, 2)}, torch.zeros(1, 2, 5, 2)
        )


@pytest.mark.parametrize('planner', ['p1', 'p2', 'p3'])
def test_real_predictor_cost_and_action_gradients(planner):
    """Produce finite costs and finite, nonzero action gradients."""
    wm = model(planner=planner)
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


def test_swm_checkpoint_round_trip(tmp_path):
    """Preserve saved predictions while allowing planner overrides on load."""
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
        'planner': 'p1',
        'max_chunk_size': 5,
        'planner_bias': 1.0,
        'planner_seed': 3072,
    }
    from hydra.utils import instantiate

    original = instantiate(cfg).eval()
    save_pretrained(original, 'vlwm', cfg, cache_dir=tmp_path)
    restored = load_pretrained(
        'vlwm',
        cache_dir=tmp_path,
        extra_args={
            'chunk_size': 3,
            'planner': 'p3',
            'max_chunk_size': 3,
            'planner_bias': 0.5,
            'planner_seed': 42,
        },
    ).eval()
    x, a = torch.randn(2, 3, 8), torch.randn(2, 7, 8)
    torch.testing.assert_close(original.predict(x, a), restored.predict(x, a))
    assert restored.chunk_size == 3
    assert restored.planner == 'p3'
    assert restored.max_chunk_size == 3
    assert restored.planner_bias == 0.5
    assert restored.planner_seed == 42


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


@pytest.mark.parametrize('planner', ['p2', 'p3'])
def test_planner_rng_is_private_reproducible_and_advances(planner):
    """Resample on each call without consuming or depending on global RNG."""
    wm = model(planner=planner, planner_seed=15)
    global_state = torch.get_rng_state().clone()
    schedules = [wm._chunk_sizes(20) for _ in range(8)]
    assert torch.equal(torch.get_rng_state(), global_state)
    assert len({tuple(s) for s in schedules}) > 1
    restored = model(planner=planner, planner_seed=15)
    torch.manual_seed(999)
    assert [restored._chunk_sizes(20) for _ in range(8)] == schedules


def test_planner_limits_follow_predictor():
    """Bound jumps by max_actions; P2/P3 use max_chunk_size, not chunk_size."""
    predictor = AdditivePredictor()
    predictor.max_actions = 8
    VLWM(
        nn.Identity(), predictor, nn.Identity(), chunk_size=8, max_chunk_size=8
    )
    predictor.max_actions = 3
    with pytest.raises(ValueError, match='max_chunk_size'):
        VLWM(
            nn.Identity(),
            predictor,
            nn.Identity(),
            chunk_size=3,
            max_chunk_size=4,
        )
    with pytest.raises(ValueError, match='^chunk_size'):
        model(chunk_size=6)
    for planner in ('p2', 'p3'):
        sizes = model(
            chunk_size=0, planner=planner, max_chunk_size=3
        )._chunk_sizes(11)
        assert sum(sizes) == 11 and max(sizes) <= 3


def test_p3_softmax_shifts_from_long_to_short_and_clips_tail(monkeypatch):
    """Apply P3 logits at each chunk boundary, then clip the tail."""
    wm = model(planner='p3', max_chunk_size=3, planner_bias=0.5)
    weights = []

    def choose_three(probs, num_samples, generator):
        assert generator is wm._planner_generator
        weights.append(probs.clone())
        return torch.tensor([2])

    monkeypatch.setattr(torch, 'multinomial', choose_three)
    assert wm._chunk_sizes(5) == [3, 2]
    torch.testing.assert_close(
        weights[0],
        torch.tensor([-0.5, 0.0, 0.5], dtype=torch.float64).softmax(0),
    )
    torch.testing.assert_close(
        weights[1],
        torch.tensor([0.1, 0.0, -0.1], dtype=torch.float64).softmax(0),
    )
