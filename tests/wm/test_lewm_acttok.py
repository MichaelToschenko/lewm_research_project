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
    """При чередовании нужно L - 1 прошлых и 1..K будущих действий."""
    pred = _predictor('interleaved')  # K = 1: ровно L действий
    with pytest.raises(AssertionError, match='L - 1 \\+ K'):
        pred(torch.randn(B, T, D), torch.randn(B, 1, D))
    with pytest.raises(AssertionError, match='L - 1 \\+ K'):
        pred(torch.randn(B, T, D), torch.randn(B, T + 1, D))


def test_interleaved_k1_layout_unchanged():
    """Регрессия для чекпойнта B-чередования: при K = 1 таблица позиций
    прежней длины 2L и предсказание не зависит от паддинга."""
    pred = _predictor('interleaved')
    assert pred.pos_embedding.shape[1] == 2 * T
    x, c = torch.randn(B, T, D), torch.randn(B, T, D)
    out = pred(x, c)
    torch.testing.assert_close(pred(x, c, all_actions=True)[:, 0], out)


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


##########################################################
## Параллельный режим: K будущих действий одним проходом ##
##########################################################

K = 5
W = T + K  # окно: H кадров контекста + K целей


def _predictor_k(layout):
    return _predictor(layout, max_actions=K)


def _actions_k(layout, n_states):
    """Контракт c для K будущих: blocked — K, interleaved — n_states-1+K."""
    n_act = K if layout == 'blocked' else n_states - 1 + K
    return torch.randn(B, n_act, D)


def _ppt(model, emb, act_emb):
    """predict_parallel_train в старой форме (B, H, K, D) для тестов C.

    Заодно проверяет плоский контракт: depth = 1..K на каждый из H наборов.
    """
    preds, tgts, depth = model.predict_parallel_train(emb, act_emb, T, K)
    assert preds.shape == (B, T * K, D) and tgts.shape == (B, T * K, D)
    assert depth.tolist() == list(range(1, K + 1)) * T
    return preds.view(B, T, K, D), tgts.view(B, T, K, D)


def _model_k(layout, regime='parallel'):
    torch.manual_seed(0)
    return LeWMActTok(
        encoder=nn.Identity(),
        predictor=_predictor_k(layout),
        action_encoder=Embedder(input_dim=A, smoothed_dim=A, emb_dim=D),
        regime=regime,
    ).eval()


@pytest.mark.parametrize('layout', LAYOUTS)
def test_all_actions_shape_and_last_matches_readout(layout):
    pred = _predictor_k(layout)
    x, c = torch.randn(B, T, D), _actions_k(layout, T)
    out = pred(x, c, all_actions=True)
    assert out.shape == (B, K, D)
    torch.testing.assert_close(out[:, -1], pred(x, c))


@pytest.mark.parametrize('layout', LAYOUTS)
def test_all_actions_ignores_padding(layout):
    """Строка с n < L состояниями даёт те же K выходов, что и без паддинга."""
    pred = _predictor_k(layout)
    x, c = torch.randn(B, T, D), _actions_k(layout, T)
    for n in range(1, T + 1):
        padded = pred(x, c, num_states=torch.full((B,), n), all_actions=True)
        c_n = c if layout == 'blocked' else c[:, : n - 1 + K]
        exact = pred(x[:, :n], c_n, all_actions=True)
        torch.testing.assert_close(padded, exact, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('layout', LAYOUTS)
def test_all_actions_causal_in_future_actions(layout):
    """Выход j зависит от будущих действий 0..j и не зависит от j+1.."""
    pred = _predictor_k(layout)
    x, c = torch.randn(B, T, D), _actions_k(layout, T)
    base = pred(x, c, all_actions=True)
    first_future = 0 if layout == 'blocked' else T - 1
    for jj in range(K - 1):
        c2 = c.clone()
        c2[:, first_future + jj + 1 :] = torch.randn_like(c2[:, first_future + jj + 1 :])
        out = pred(x, c2, all_actions=True)
        torch.testing.assert_close(out[:, : jj + 1], base[:, : jj + 1])
        assert not torch.allclose(out[:, jj + 1], base[:, jj + 1])


@pytest.mark.parametrize('layout', LAYOUTS)
def test_all_actions_causal_in_states(layout):
    pred = _predictor_k(layout)
    x, c = torch.randn(B, T, D), _actions_k(layout, T)
    n = torch.full((B,), 2)
    base = pred(x, c, num_states=n, all_actions=True)
    x2 = x.clone()
    x2[:, 2] = torch.randn(B, D)
    torch.testing.assert_close(pred(x2, c, num_states=n, all_actions=True), base)


@pytest.mark.parametrize('layout', LAYOUTS)
def test_first_future_output_equals_single_action_predictor(layout):
    """Тождество C↔B на уровне предиктора: выход первого будущего действия
    равен выходу того же предиктора с одним будущим действием."""
    pred = _predictor_k(layout)
    x, c = torch.randn(B, T, D), _actions_k(layout, T)
    for n in range(1, T + 1):
        ns = torch.full((B,), n)
        full = pred(x, c, num_states=ns, all_actions=True)[:, 0]
        n_keep = 1 if layout == 'blocked' else T - 1 + 1
        single = pred(x, c[:, :n_keep], num_states=ns)
        torch.testing.assert_close(full, single, atol=1e-5, rtol=1e-5)


def test_interleaved_past_actions_matter_in_parallel():
    """При чередовании прошлое действие e_0 влияет на все K выходов."""
    pred = _predictor_k('interleaved')
    x, c = torch.randn(B, T, D), _actions_k('interleaved', T)
    base = pred(x, c, all_actions=True)
    c2 = c.clone()
    c2[:, 0] = torch.randn(B, D)
    out = pred(x, c2, all_actions=True)
    for jj in range(K):
        assert not torch.allclose(out[:, jj], base[:, jj])


def test_too_many_future_actions_rejected():
    pred = _predictor_k('interleaved')
    with pytest.raises(AssertionError, match='позиционных|L - 1'):
        pred(torch.randn(B, T, D), torch.randn(B, T - 1 + K + 1, D))
    pred = _predictor_k('blocked')
    with pytest.raises(AssertionError, match='позиционных'):
        pred(torch.randn(B, T, D), torch.randn(B, K + 1, D))


# --- модель -------------------------------------------------------------


@pytest.mark.parametrize('layout', LAYOUTS)
def test_predict_parallel_shape(layout):
    model = _model_k(layout)
    ctx = torch.randn(B, T, D)
    assert model.predict_parallel(ctx, _actions_k(layout, T)).shape == (B, K, D)
    ctx1 = torch.randn(B, 1, D)
    assert model.predict_parallel(ctx1, _actions_k(layout, 1)).shape == (B, K, D)


@pytest.mark.parametrize('layout', LAYOUTS)
def test_predict_parallel_train_rows_and_targets(layout):
    model = _model_k(layout)
    emb = torch.randn(B, W, D)
    act_emb = model.action_encoder(torch.randn(B, W, A))
    preds, tgts = _ppt(model, emb, act_emb)
    assert preds.shape == (B, T, K, D) and tgts.shape == (B, T, K, D)
    for n in range(1, T + 1):
        for jj in range(K):
            torch.testing.assert_close(tgts[:, n - 1, jj], emb[:, n + jj])
    with pytest.raises(AssertionError, match='короче'):
        model.predict_parallel_train(emb[:, : W - 1], act_emb[:, : W - 1], T, K)


@pytest.mark.parametrize('layout', LAYOUTS)
def test_predict_parallel_train_j1_matches_iterative_predict(layout):
    """C = B + члены на шаги 2..K: предсказания глубины 1 совпадают с
    predict итеративного режима на том же окне (eval-режим, BatchNorm
    по бегущим статистикам)."""
    model = _model_k(layout)
    emb = torch.randn(B, W, D)
    act_emb = model.action_encoder(torch.randn(B, W, A))
    preds, _ = _ppt(model, emb, act_emb)
    iterative = model.predict(emb[:, :T], act_emb[:, :T])  # (B, T, D)
    torch.testing.assert_close(preds[:, :, 0], iterative, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('layout', LAYOUTS)
def test_predict_parallel_train_action_window(layout):
    """Граничное действие a_7 не используется; a_6 влияет только на строку
    с полным контекстом (её последняя глубина)."""
    model = _model_k(layout)
    emb = torch.randn(B, W, D)
    act = torch.randn(B, W, A)
    base, _ = _ppt(model, emb, model.action_encoder(act))

    act2 = act.clone()
    act2[:, W - 1] = torch.randn(B, A)
    out, _ = _ppt(model, emb, model.action_encoder(act2))
    torch.testing.assert_close(out, base)

    act3 = act.clone()
    act3[:, W - 2] = torch.randn(B, A)  # e_6: только строка n=3, глубина 5
    out, _ = _ppt(model, emb, model.action_encoder(act3))
    torch.testing.assert_close(out[:, : T - 1], base[:, : T - 1])
    torch.testing.assert_close(out[:, T - 1, : K - 1], base[:, T - 1, : K - 1])
    assert not torch.allclose(out[:, T - 1, K - 1], base[:, T - 1, K - 1])


@pytest.mark.parametrize('layout', LAYOUTS)
def test_rollout_parallel_shape_and_context(layout):
    model = _model_k(layout)
    S = 2
    emb = torch.randn(B, S, 3, D)
    info = {
        'pixels': torch.randn(B, S, 3, 3, 8, 8),
        'emb': emb,
        'action_history': torch.randn(B, S, 2, A),
    }
    cand = torch.randn(B, S, K, A)
    out = model.rollout(dict(info), cand)['predicted_emb']
    assert out.shape == (B, S, 3 + K, D)
    torch.testing.assert_close(out[:, :, :3], emb)
    out2 = model.rollout(dict(info), torch.randn(B, S, K, A))['predicted_emb']
    assert not torch.allclose(out2[:, :, 3:], out[:, :, 3:])

    # история действий влияет только при чередовании
    info_h = dict(info, action_history=torch.randn(B, S, 2, A))
    out_h = model.rollout(info_h, cand)['predicted_emb']
    same = torch.allclose(out_h[:, :, 3:], out[:, :, 3:])
    assert same == (layout == 'blocked')

    # один кадр контекста, без истории — первый план эпизода
    info1 = {'pixels': torch.randn(B, S, 1, 3, 8, 8), 'emb': emb[:, :, :1]}
    assert model.rollout(info1, cand)['predicted_emb'].shape == (B, S, 1 + K, D)


@pytest.mark.parametrize('layout', LAYOUTS)
def test_rollout_parallel_is_one_predictor_call(layout):
    calls = []
    for regime, expected in (('parallel', 1), ('iterative', K)):
        model = _model_k(layout, regime=regime)
        if regime == 'iterative':
            model.predictor = _predictor(layout, max_actions=1)
        orig = model.predictor.forward
        calls.clear()
        model.predictor.forward = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
        info = {'pixels': torch.randn(B, 1, 1, 3, 8, 8), 'emb': torch.randn(B, 1, 1, D)}
        model.rollout(info, torch.randn(B, 1, K, A))
        assert len(calls) == expected


@pytest.mark.parametrize('layout', LAYOUTS)
def test_rollout_short_context_matches_training_row(layout):
    """Планирование с H=1 даёт те же K предсказаний, что строка n=1
    обучения на том же окне (num_states=None против паддинга)."""
    model = _model_k(layout)
    emb = torch.randn(B, W, D)
    act = torch.randn(B, W, A)
    preds, _ = _ppt(model, emb, model.action_encoder(act))
    info = {'pixels': torch.randn(B, 1, 1, 3, 8, 8), 'emb': emb[:, None, :1]}
    out = model.rollout(info, act[:, None, :K])['predicted_emb'][:, 0, 1:]
    torch.testing.assert_close(out, preds[:, 0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('layout', LAYOUTS)
def test_rollout_iterative_bit_identical_after_refactor(layout):
    """Итеративный rollout после рефакторинга — torch.equal с ручным циклом."""
    model = _model(layout)
    S, H, Tn = 2, 3, 4
    emb = torch.randn(B, S, H, D)
    past = torch.randn(B, S, H - 1, A)
    cand = torch.randn(B, S, Tn, A)
    info = {'pixels': torch.randn(B, S, H, 3, 8, 8), 'emb': emb, 'action_history': past}
    out = model.rollout(info, cand)['predicted_emb']

    e = emb.reshape(B * S, H, D)
    acts = model.action_encoder(torch.cat([past, cand], dim=2).reshape(B * S, -1, A))
    frames = list(e.unbind(1))
    for t in range(Tn):
        lo = max(0, H + t - 3)
        frames.append(
            model.predict(torch.stack(frames[lo:], 1), acts[:, lo : H + t], last_only=True)[:, -1]
        )
    ref = torch.stack(frames, 1).reshape(B, S, H + Tn, D)
    assert torch.equal(out, ref)


def test_regime_validation():
    with pytest.raises(ValueError, match='режим'):
        _model_k('blocked', regime='bogus')
    assert _model('blocked').regime == 'iterative'
    # предиктор без forward_parallel (токенный) в базовом классе не годится
    base = LeWM(
        encoder=nn.Identity(), predictor=_predictor('blocked'),
        action_encoder=nn.Identity(), regime='parallel',
    )
    with pytest.raises(NotImplementedError, match='forward_parallel'):
        base.predict_parallel(torch.randn(B, T, D), torch.randn(B, T - 1 + K, D))


def test_regime_survives_hydra_instantiate():
    """Ключ regime из конфига доходит до модели, а не проглатывается **kwargs."""
    from hydra.utils import instantiate

    cfg = {
        '_target_': 'stable_worldmodel.wm.lewm.LeWMActTok',
        'regime': 'parallel',
        'encoder': {'_target_': 'torch.nn.Identity'},
        'action_encoder': {'_target_': 'torch.nn.Identity'},
        'predictor': {
            '_target_': 'stable_worldmodel.wm.lewm.module.ActionTokenPredictor',
            'num_frames': 3, 'max_actions': 5, 'layout': 'interleaved',
            'depth': 1, 'heads': 1, 'dim_head': 8, 'mlp_dim': 8,
            'input_dim': D, 'hidden_dim': D,
        },
    }
    model = instantiate(cfg)
    assert model.regime == 'parallel'
    assert model.predictor.pos_embedding.shape[1] == 2 * 3 - 1 + 5
