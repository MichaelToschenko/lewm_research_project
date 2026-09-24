"""Тесты ячейки D: AdaLN-предиктор с местами + параллельное предсказание.

Что должно выполняться, чтобы сравнение с A и C было честным:
  * при num_slots = 0 предиктор — ровно базовый: те же ключи весов, та же
    таблица позиций, конфиг A инстанцируется;
  * выходы позиций кадров в forward_parallel совпадают с forward базовой
    модели на том же контексте — члены потери A остаются членами потери A;
  * место j видит контекст, своё действие и действия предыдущих мест, но не
    действия следующих (causal);
  * обучающие наборы: 3 + 15 предсказаний с метками глубины, цели по
    индексам, граничное действие не используется;
  * rollout при parallel — один вызов, короткий контекст совпадает с
    обучающим набором; итеративный rollout не изменился.
"""

import pytest
import torch
from torch import nn

from stable_worldmodel.wm.lewm.lewm import LeWM
from stable_worldmodel.wm.lewm.module import Embedder, Predictor

B, H, D, A, K = 4, 3, 16, 6, 5
W = H + K  # окно: H кадров контекста + K целей


def _predictor(num_slots=K, num_frames=H):
    torch.manual_seed(0)
    return Predictor(
        num_frames=num_frames,
        num_slots=num_slots,
        depth=2,
        heads=2,
        dim_head=8,
        mlp_dim=32,
        input_dim=D,
        hidden_dim=D,
    ).eval()


def _model(num_slots=K, regime='parallel'):
    torch.manual_seed(0)
    return LeWM(
        encoder=nn.Identity(),  # тесты заполняют info['emb'] сами
        predictor=_predictor(num_slots),
        action_encoder=Embedder(input_dim=A, smoothed_dim=A, emb_dim=D),
        regime=regime,
    ).eval()


def _nonzero_adaln(pred):
    """adaLN-zero даёт тождественные блоки; для тестов на зависимость
    включаем модуляцию случайными весами."""
    for blk in pred.transformer.layers:
        nn.init.normal_(blk.adaLN_modulation[-1].weight, std=0.1)
        nn.init.normal_(blk.adaLN_modulation[-1].bias, std=0.1)
    return pred


#############################
## Предиктор: базовый режим ##
#############################


def test_num_slots_zero_is_the_base_predictor():
    base = _predictor(num_slots=0)
    assert 'slot' not in dict(base.named_parameters())
    assert base.pos_embedding.shape[1] == H
    with pytest.raises(AssertionError, match='num_slots'):
        base.forward_parallel(torch.randn(B, H, D), torch.randn(B, H + 1, D))


def test_base_config_from_lewm_yaml_instantiates():
    """Секция predictor из lewm.yaml без num_slots — прежняя модель."""
    from hydra.utils import instantiate

    cfg = {
        '_target_': 'stable_worldmodel.wm.lewm.module.Predictor',
        'num_frames': 3, 'input_dim': D, 'hidden_dim': D, 'output_dim': D,
        'depth': 1, 'heads': 2, 'mlp_dim': 32, 'dim_head': 8,
        'dropout': 0.1, 'emb_dropout': 0.0,
    }
    pred = instantiate(cfg)
    assert pred.num_slots == 0 and pred.pos_embedding.shape[1] == 3


def test_forward_unchanged_by_slots():
    """forward с местами и без — одни и те же веса дают одни выходы."""
    torch.manual_seed(1)
    with_slots, without = _predictor(K), _predictor(0)
    sd = {k: v for k, v in with_slots.state_dict().items() if k != 'slot'}
    sd['pos_embedding'] = sd['pos_embedding'][:, :H]
    without.load_state_dict(sd)
    x, c = torch.randn(B, H, D), torch.randn(B, H, D)
    assert torch.equal(with_slots(x, c), without(x, c))


##################################
## Предиктор: параллельный режим ##
##################################


def test_forward_parallel_shape_and_bounds():
    pred = _predictor()
    out = pred.forward_parallel(torch.randn(B, H, D), torch.randn(B, H + K, D))
    assert out.shape == (B, H + K, D)
    out1 = pred.forward_parallel(torch.randn(B, 1, D), torch.randn(B, 1 + K, D))
    assert out1.shape == (B, 1 + K, D)
    with pytest.raises(AssertionError, match='мест'):
        pred.forward_parallel(torch.randn(B, H, D), torch.randn(B, H + K + 1, D))
    with pytest.raises(AssertionError, match='кадров'):
        pred.forward_parallel(torch.randn(B, H + 1, D), torch.randn(B, H + 2, D))


@pytest.mark.parametrize('L', [1, 2, 3])
def test_context_outputs_match_base_forward(L):
    """Позиции кадров в forward_parallel = forward базовой модели: члены
    потери A в D остаются членами потери A (с точностью до порядка
    суммирования в GEMM, побитово не выйдет)."""
    pred = _nonzero_adaln(_predictor())
    x, c = torch.randn(B, L, D), torch.randn(B, L + K, D)
    out = pred.forward_parallel(x, c)
    torch.testing.assert_close(out[:, :L], pred(x, c[:, :L]), atol=1e-5, rtol=1e-5)


def test_slots_are_causal_and_use_their_actions():
    pred = _nonzero_adaln(_predictor())
    x, c = torch.randn(B, H, D), torch.randn(B, H + K, D)
    base = pred.forward_parallel(x, c)[:, H:]
    for j in range(K):
        c2 = c.clone()
        c2[:, H + j] = torch.randn(B, D)  # действие места j
        out = pred.forward_parallel(x, c2)[:, H:]
        torch.testing.assert_close(out[:, :j], base[:, :j])  # раньше — не видят
        for jj in range(j, K):  # своё и все позже — видят
            assert not torch.allclose(out[:, jj], base[:, jj])


def test_slots_see_context_actions_and_frames():
    pred = _nonzero_adaln(_predictor())
    x, c = torch.randn(B, H, D), torch.randn(B, H + K, D)
    base = pred.forward_parallel(x, c)[:, H:]
    c2 = c.clone()
    c2[:, 0] = torch.randn(B, D)  # действие первого кадра контекста
    assert not torch.allclose(pred.forward_parallel(x, c2)[:, H:], base)
    x2 = x.clone()
    x2[:, 0] = torch.randn(B, D)
    assert not torch.allclose(pred.forward_parallel(x2, c)[:, H:], base)


def test_slots_at_adaln_zero_init_are_batch_constant():
    """Документируем: при нулевой инициализации AdaLN блоки тождественны и
    выходы мест не зависят ни от батча, ни от действий. Не дефект — градиент
    через веса модуляции есть."""
    pred = _predictor()  # adaLN-zero как в конфиге
    out = pred.forward_parallel(torch.randn(B, H, D), torch.randn(B, H + K, D))[:, H:]
    torch.testing.assert_close(out, out[:1].expand_as(out))


############
## Модель ##
############


def test_slot_cond_layout():
    acts = torch.arange(H - 1 + K).float()[None, :, None].expand(1, -1, D)
    cond = LeWM._slot_cond(acts, H)[0, :, 0].tolist()
    # кадры: a0 a1 a2; места: a2 a3 a4 a5 a6
    assert cond == [0, 1, 2, 2, 3, 4, 5, 6]


def test_predict_parallel_train_rows_targets_depth():
    model = _model()
    emb = torch.randn(B, W, D)
    act_emb = model.action_encoder(torch.randn(B, W, A))
    preds, tgts, depth = model.predict_parallel_train(emb, act_emb, H, K)
    assert preds.shape == (B, 3 + H * K, D) and tgts.shape == preds.shape
    assert depth.tolist() == [0] * H + list(range(1, K + 1)) * H
    # цели: члены A — кадры 1..3; места набора n — кадры n..n+4
    torch.testing.assert_close(tgts[:, :H], emb[:, 1 : H + 1])
    for n in range(1, H + 1):
        rows = H + (n - 1) * K
        torch.testing.assert_close(tgts[:, rows : rows + K], emb[:, n : n + K])
    with pytest.raises(AssertionError, match='короче'):
        model.predict_parallel_train(emb[:, : W - 1], act_emb[:, : W - 1], H, K)


def test_context_terms_equal_base_predict():
    """Три члена A в D — это predict базовой модели на том же окне."""
    model = _model()
    _nonzero_adaln(model.predictor)
    emb = torch.randn(B, W, D)
    act_emb = model.action_encoder(torch.randn(B, W, A))
    preds, _, _ = model.predict_parallel_train(emb, act_emb, H, K)
    base = model.predict(emb[:, :H], act_emb[:, :H])  # путь A, (B, H, D)
    torch.testing.assert_close(preds[:, :H], base, atol=1e-5, rtol=1e-5)


def test_action_window_per_row():
    """Седьмое действие не используется; шестое влияет только на последнее
    место набора с полным контекстом."""
    model = _model()
    _nonzero_adaln(model.predictor)
    emb, act = torch.randn(B, W, D), torch.randn(B, W, A)
    base, _, _ = model.predict_parallel_train(emb, model.action_encoder(act), H, K)

    a7 = act.clone(); a7[:, W - 1] = torch.randn(B, A)
    out, _, _ = model.predict_parallel_train(emb, model.action_encoder(a7), H, K)
    torch.testing.assert_close(out, base)

    a6 = act.clone(); a6[:, W - 2] = torch.randn(B, A)
    out, _, _ = model.predict_parallel_train(emb, model.action_encoder(a6), H, K)
    last = preds_last = out.size(1) - 1
    torch.testing.assert_close(out[:, :last], base[:, :last])
    assert not torch.allclose(out[:, last], base[:, last])


def test_rollout_parallel_shape_context_and_one_call():
    model = _model()
    _nonzero_adaln(model.predictor)
    S = 2
    emb = torch.randn(B, S, H, D)
    info = {
        'pixels': torch.randn(B, S, H, 3, 8, 8),
        'emb': emb,
        'action_history': torch.randn(B, S, H - 1, A),
    }
    cand = torch.randn(B, S, K, A)
    calls = []
    orig = model.predictor.forward_parallel
    model.predictor.forward_parallel = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    out = model.rollout(dict(info), cand)['predicted_emb']
    assert len(calls) == 1
    assert out.shape == (B, S, H + K, D)
    torch.testing.assert_close(out[:, :, :H], emb)
    out2 = model.rollout(dict(info), torch.randn(B, S, K, A))['predicted_emb']
    assert not torch.allclose(out2[:, :, H:], out[:, :, H:])
    out3 = model.rollout(dict(info, action_history=torch.randn(B, S, H - 1, A)), cand)['predicted_emb']
    assert not torch.allclose(out3[:, :, H:], out[:, :, H:])  # история влияет
    with pytest.raises(AssertionError, match='мест'):
        model.rollout(dict(info), torch.randn(B, S, K + 1, A))


def test_rollout_short_context_matches_training_row():
    """Первый план эпизода (один кадр, без истории) = обучающий набор n=1."""
    model = _model()
    _nonzero_adaln(model.predictor)
    emb, act = torch.randn(B, W, D), torch.randn(B, W, A)
    preds, _, depth = model.predict_parallel_train(emb, model.action_encoder(act), H, K)
    row1 = preds[:, H : H + K]  # места набора n = 1
    info = {'pixels': torch.randn(B, 1, 1, 3, 8, 8), 'emb': emb[:, None, :1]}
    out = model.rollout(info, act[:, None, :K])['predicted_emb'][:, 0, 1:]
    torch.testing.assert_close(out, row1, atol=1e-5, rtol=1e-5)


def test_iterative_rollout_unchanged_with_slots_present():
    """Модель с местами, но regime='iterative' — прежний цикл, torch.equal."""
    model = _model(regime='iterative')
    S, Tn = 2, 4
    emb = torch.randn(B, S, H, D)
    past, cand = torch.randn(B, S, H - 1, A), torch.randn(B, S, Tn, A)
    info = {'pixels': torch.randn(B, S, H, 3, 8, 8), 'emb': emb, 'action_history': past}
    out = model.rollout(info, cand)['predicted_emb']
    e = emb.reshape(B * S, H, D)
    acts = model.action_encoder(torch.cat([past, cand], dim=2).reshape(B * S, -1, A))
    frames = list(e.unbind(1))
    for t in range(Tn):
        lo = max(0, H + t - 3)
        frames.append(model.predict(torch.stack(frames[lo:], 1), acts[:, lo : H + t], last_only=True)[:, -1])
    assert torch.equal(out, torch.stack(frames, 1).reshape(B, S, H + Tn, D))


def test_hydra_roundtrip_regime_and_slots():
    from hydra.utils import instantiate

    cfg = {
        '_target_': 'stable_worldmodel.wm.lewm.LeWM',
        'regime': 'parallel',
        'encoder': {'_target_': 'torch.nn.Identity'},
        'action_encoder': {'_target_': 'torch.nn.Identity'},
        'predictor': {
            '_target_': 'stable_worldmodel.wm.lewm.module.Predictor',
            'num_frames': 3, 'num_slots': 5, 'depth': 1, 'heads': 1,
            'dim_head': 8, 'mlp_dim': 8, 'input_dim': D, 'hidden_dim': D,
        },
    }
    model = instantiate(cfg)
    assert model.regime == 'parallel'
    assert model.predictor.pos_embedding.shape[1] == 8
    assert model.predictor.slot.shape == (1, 1, D)
