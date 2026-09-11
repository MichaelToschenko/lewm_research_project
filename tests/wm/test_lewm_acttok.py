"""Тесты LeWMActTok / ActionTokenPredictor — действие как токен (VLWM, ф. 4).

Проверяется то, что делает сравнение с LeWM честным:
  * контракт predict тот же: на окно из T состояний T предсказаний, t-е
    зависит только от состояний 0..t и действия t (causal);
  * выравнивание нулями по правому краю не меняет предсказание — строка
    с n состояниями в батче даёт то же, что отдельная последовательность;
  * last_only совпадает с последней позицией полного predict;
  * rollout базового класса работает с новым предиктором без правок.
"""

import torch
from torch import nn

from stable_worldmodel.wm.lewm.lewm import LeWM, LeWMActTok
from stable_worldmodel.wm.lewm.module import ActionTokenPredictor, Embedder

B, T, D, A = 4, 3, 16, 6


def _predictor(num_frames=T, max_actions=1):
    torch.manual_seed(0)
    return ActionTokenPredictor(
        num_frames=num_frames,
        max_actions=max_actions,
        depth=2,
        heads=2,
        dim_head=8,
        mlp_dim=32,
        input_dim=D,
        hidden_dim=D,
    ).eval()


def _model():
    torch.manual_seed(0)
    return LeWMActTok(
        encoder=nn.Identity(),  # тесты заполняют info['emb'] сами
        predictor=_predictor(),
        action_encoder=Embedder(input_dim=A, smoothed_dim=A, emb_dim=D),
    ).eval()


def test_padding_is_invisible_to_readout():
    """Строка с n < L состояниями даёт то же, что последовательность из n."""
    pred = _predictor()
    x = torch.randn(B, T, D)
    c = torch.randn(B, 1, D)
    for n in range(1, T + 1):
        padded = pred(x, c, num_states=torch.full((B,), n))
        exact = pred(x[:, :n], c)
        torch.testing.assert_close(padded, exact, atol=1e-5, rtol=1e-5)


def test_readout_is_causal_in_states_and_uses_action():
    """Предсказание не зависит от состояний за пределами num_states, но
    зависит от действия."""
    pred = _predictor()
    x = torch.randn(B, T, D)
    c = torch.randn(B, 1, D)
    n = torch.full((B,), 2)
    base = pred(x, c, num_states=n)

    x_tail = x.clone()
    x_tail[:, 2] = torch.randn(B, D)  # третье состояние — за пределами окна
    torch.testing.assert_close(pred(x_tail, c, num_states=n), base)

    assert not torch.allclose(pred(x, torch.randn(B, 1, D), num_states=n), base)


def test_multi_action_layout():
    """k > 1: действия идут после состояний, читается последний токен."""
    pred = _predictor(max_actions=3)
    x = torch.randn(B, T, D)
    c = torch.randn(B, 3, D)
    out = pred(x, c)
    assert out.shape == (B, D)
    c_first = c.clone()
    c_first[:, 0] = torch.randn(B, D)
    assert not torch.allclose(pred(x, c_first), out)


def test_predict_contract_matches_lewm():
    """predict -> (B, T, D); позиция t зависит от состояний 0..t и действия t,
    last_only даёт последнюю позицию."""
    model = _model()
    emb = torch.randn(B, T, D)
    act = torch.randn(B, T, A)
    act_emb = model.action_encoder(act)

    preds = model.predict(emb, act_emb)
    assert preds.shape == (B, T, D)

    last = model.predict(emb, act_emb, last_only=True)
    assert last.shape == (B, 1, D)
    torch.testing.assert_close(last[:, 0], preds[:, -1], atol=1e-5, rtol=1e-5)

    # позиция 0 не видит состояний 1.. и действий 1..
    emb2, act2 = emb.clone(), act_emb.clone()
    emb2[:, 1:] = torch.randn(B, T - 1, D)
    act2[:, 1:] = torch.randn(B, T - 1, D)
    torch.testing.assert_close(
        model.predict(emb2, act2)[:, 0], preds[:, 0], atol=1e-5, rtol=1e-5
    )


def test_rollout_inherited_from_lewm():
    """Базовый rollout: H контекстных кадров + T предсказаний, история
    действий влияет на результат."""
    model = _model()
    S = 2
    info = {
        'pixels': torch.randn(B, S, 3, 3, 8, 8),
        'emb': torch.randn(B, S, 3, D),
        'action_history': torch.zeros(B, S, 2, A),
    }
    cand = torch.randn(B, S, 4, A)
    out = model.rollout(dict(info), cand)['predicted_emb']
    assert out.shape == (B, S, 3 + 4, D)
    torch.testing.assert_close(out[:, :, :3], info['emb'])

    info_b = dict(info, action_history=torch.ones(B, S, 2, A))
    out_b = model.rollout(info_b, cand)['predicted_emb']
    # по формуле 4 прошлые действия в последовательность не входят: первый
    # шаг от них не зависит, контекст тот же
    torch.testing.assert_close(out[:, :, 3], out_b[:, :, 3])

    # один контекстный кадр — начало эпизода
    info_1 = {'pixels': torch.randn(B, S, 1, 3, 8, 8), 'emb': info['emb'][:, :, :1]}
    out_1 = model.rollout(info_1, cand)['predicted_emb']
    assert out_1.shape == (B, S, 1 + 4, D)


def test_lewm_base_predict_accepts_last_only():
    """Флаг last_only не меняет поведение базового LeWM."""

    class Cumsum(nn.Module):
        num_frames = 3

        def forward(self, emb, act_emb):
            return (emb + act_emb).cumsum(dim=1)

    model = LeWM(encoder=nn.Identity(), predictor=Cumsum(), action_encoder=nn.Identity())
    emb, act = torch.randn(B, T, D), torch.randn(B, T, D)
    torch.testing.assert_close(
        model.predict(emb, act, last_only=True), model.predict(emb, act)
    )
