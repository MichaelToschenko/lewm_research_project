"""Тесты LeWMActTok / ActionTokenPredictor — действие как токен (VLWM).

Проверяется то, что делает сравнение с LeWM честным:
  * контракт predict тот же: на окно из T состояний T предсказаний, t-е
    зависит только от состояний 0..t (causal);
  * выравнивание нулями по правому краю не меняет предсказание — строка
    с n состояниями в батче даёт то же, что отдельная последовательность;
  * last_only совпадает с последней позицией полного predict;
  * rollout базового класса работает с новым предиктором без правок;
  * **паритет по информации о действиях**: при чередовании модель видит всю
    историю действий, как LeWM через AdaLN, при блочной раскладке (формула 4
    статьи) — только последнее. Это главное различие двух прочтений статьи, и
    ради него чередующийся вариант и обучается.
"""

import pytest
import torch
from torch import nn

from stable_worldmodel.wm.lewm.lewm import LeWM, LeWMActTok
from stable_worldmodel.wm.lewm.module import ActionTokenPredictor, Embedder

B, T, D, A = 4, 3, 16, 6
LAYOUTS = ('blocked', 'interleaved')


def _predictor(layout='blocked', num_frames=T, max_actions=1):
    torch.manual_seed(0)
    return ActionTokenPredictor(
        num_frames=num_frames,
        max_actions=max_actions,
        layout=layout,
        depth=2,
        heads=2,
        dim_head=8,
        mlp_dim=32,
        input_dim=D,
        hidden_dim=D,
    ).eval()


def _model(layout='blocked'):
    torch.manual_seed(0)
    return LeWMActTok(
        encoder=nn.Identity(),  # тесты заполняют info['emb'] сами
        predictor=_predictor(layout),
        action_encoder=Embedder(input_dim=A, smoothed_dim=A, emb_dim=D),
    ).eval()


def _actions_for(layout, n_states):
    """Сколько токенов действий ждёт раскладка: по одному на состояние или один."""
    return torch.randn(B, n_states if layout == 'interleaved' else 1, D)


##########################
## Раскладка и маскинг  ##
##########################


@pytest.mark.parametrize('layout', LAYOUTS)
def test_padding_is_invisible_to_readout(layout):
    """Строка с n < L состояниями даёт то же, что последовательность из n."""
    pred = _predictor(layout)
    x = torch.randn(B, T, D)
    c = _actions_for(layout, T)
    for n in range(1, T + 1):
        padded = pred(x, c, num_states=torch.full((B,), n))
        exact = pred(x[:, :n], c[:, :n] if layout == 'interleaved' else c)
        torch.testing.assert_close(padded, exact, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('layout', LAYOUTS)
def test_readout_is_causal_in_states(layout):
    """Предсказание не зависит от состояний за пределами num_states."""
    pred = _predictor(layout)
    x = torch.randn(B, T, D)
    c = _actions_for(layout, T)
    n = torch.full((B,), 2)
    base = pred(x, c, num_states=n)

    x_tail = x.clone()
    x_tail[:, 2] = torch.randn(B, D)  # третье состояние — за пределами окна
    torch.testing.assert_close(pred(x_tail, c, num_states=n), base)


@pytest.mark.parametrize('layout', LAYOUTS)
def test_current_action_always_matters(layout):
    """Действие, выходящее из последнего состояния, влияет в обеих раскладках."""
    pred = _predictor(layout)
    x = torch.randn(B, T, D)
    c = _actions_for(layout, T)
    n = torch.full((B,), 2)
    base = pred(x, c, num_states=n)

    c2 = c.clone()
    c2[:, 1 if layout == 'interleaved' else 0] = torch.randn(B, D)
    assert not torch.allclose(pred(x, c2, num_states=n), base)


def test_past_actions_reach_readout_only_when_interleaved():
    """Ключевое различие прочтений статьи.

    Формула (4) кладёт в последовательность только будущие действия, поэтому
    прошлое действие a_0 до предсказания не доходит. Чередование (введение,
    стр. 2) даёт модели ту же историю действий, что AdaLN в LeWM.
    """
    x = torch.randn(B, T, D)
    n = torch.full((B,), 2)  # два состояния, значит есть прошлое действие a_0

    inter = _predictor('interleaved')
    c = torch.randn(B, T, D)
    c_past = c.clone()
    c_past[:, 0] = torch.randn(B, D)  # меняем только a_0
    assert not torch.allclose(
        inter(x, c_past, num_states=n), inter(x, c, num_states=n)
    ), 'при чередовании прошлое действие обязано влиять на предсказание'

    # у блочной раскладки прошлого действия в последовательности нет вовсе:
    # c содержит только будущее действие, менять в нём нечего
    blocked = _predictor('blocked')
    assert blocked.pos_embedding.shape[1] == T + 1
    assert inter.pos_embedding.shape[1] == 2 * T


def test_interleaved_rejects_wrong_action_count():
    pred = _predictor('interleaved')
    with pytest.raises(AssertionError, match='по действию на состояние'):
        pred(torch.randn(B, T, D), torch.randn(B, 1, D))


def test_interleaved_rejects_multi_step():
    with pytest.raises(ValueError, match='k = 1'):
        _predictor('interleaved', max_actions=3)


def test_unknown_layout_rejected():
    with pytest.raises(ValueError, match='неизвестная раскладка'):
        _predictor('zigzag')


def test_blocked_multi_action_layout():
    """k > 1 для формулы (4): действия идут после состояний, читается последний."""
    pred = _predictor('blocked', max_actions=3)
    x = torch.randn(B, T, D)
    c = torch.randn(B, 3, D)
    out = pred(x, c)
    assert out.shape == (B, D)
    c_first = c.clone()
    c_first[:, 0] = torch.randn(B, D)
    assert not torch.allclose(pred(x, c_first), out)


####################################
## Контракт predict и rollout     ##
####################################


@pytest.mark.parametrize('layout', LAYOUTS)
def test_predict_contract_matches_lewm(layout):
    """predict -> (B, T, D); позиция t зависит от состояний 0..t,
    last_only даёт последнюю позицию."""
    model = _model(layout)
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


def test_interleaved_predict_uses_past_actions():
    """В обучающем проходе позиция t обусловлена на действия 0..t."""
    model = _model('interleaved')
    emb = torch.randn(B, T, D)
    act_emb = model.action_encoder(torch.randn(B, T, A))
    base = model.predict(emb, act_emb)

    act2 = act_emb.clone()
    act2[:, 0] = torch.randn(B, D)  # меняем самое раннее действие
    changed = model.predict(emb, act2)

    assert not torch.allclose(changed[:, 2], base[:, 2]), (
        'последняя позиция должна видеть действие 0'
    )


@pytest.mark.parametrize('layout', LAYOUTS)
def test_rollout_inherited_from_lewm(layout):
    """Базовый rollout: H контекстных кадров + T предсказаний."""
    model = _model(layout)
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

    # один контекстный кадр — начало эпизода
    info_1 = {
        'pixels': torch.randn(B, S, 1, 3, 8, 8),
        'emb': info['emb'][:, :, :1],
    }
    out_1 = model.rollout(info_1, cand)['predicted_emb']
    assert out_1.shape == (B, S, 1 + 4, D)


def test_rollout_action_history_matters_only_when_interleaved():
    """При планировании чередующаяся модель обусловлена на исполненные блоки.

    Это ровно тот сигнал, которого лишена блочная раскладка, и ровно тот,
    который базовый LeWM получает через AdaLN.
    """
    S = 2
    emb = torch.randn(B, S, 3, D)
    cand = torch.randn(B, S, 4, A)

    def rollout_with(model, history):
        info = {
            'pixels': torch.randn(B, S, 3, 3, 8, 8),
            'emb': emb,
            'action_history': history,
        }
        return model.rollout(info, cand)['predicted_emb']

    zeros, ones = torch.zeros(B, S, 2, A), torch.ones(B, S, 2, A)

    inter = _model('interleaved')
    assert not torch.allclose(
        rollout_with(inter, zeros)[:, :, 3], rollout_with(inter, ones)[:, :, 3]
    ), 'чередующаяся модель обязана реагировать на историю действий'

    blocked = _model('blocked')
    torch.testing.assert_close(
        rollout_with(blocked, zeros)[:, :, 3],
        rollout_with(blocked, ones)[:, :, 3],
    )


def test_lewm_base_predict_accepts_last_only():
    """Флаг last_only не меняет поведение базового LeWM."""

    class Cumsum(nn.Module):
        num_frames = 3

        def forward(self, emb, act_emb):
            return (emb + act_emb).cumsum(dim=1)

    model = LeWM(
        encoder=nn.Identity(), predictor=Cumsum(), action_encoder=nn.Identity()
    )
    emb, act = torch.randn(B, T, D), torch.randn(B, T, D)
    torch.testing.assert_close(
        model.predict(emb, act, last_only=True), model.predict(emb, act)
    )
