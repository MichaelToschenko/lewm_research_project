import torch
from einops import rearrange
from torch import nn


class LeWM(nn.Module):
    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
        regime='iterative',
        **kwargs,
    ):
        super().__init__()

        # Режим предсказания (абляция 2×2): 'iterative' — по одному шагу с
        # авторегрессивной раскаткой, 'parallel' — K шагов одним проходом.
        # Параметр явный намеренно: **kwargs проглотил бы опечатку в конфиге
        # молча, и прогон обучился бы не той целью.
        if regime not in ('iterative', 'parallel'):
            raise ValueError(f'неизвестный режим предсказания: {regime}')
        self.regime = regime

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()

    def encode(self, info):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """
        pixels = info['pixels'].to(next(self.encoder.parameters()).dtype)
        b = pixels.size(0)
        pixels = rearrange(
            pixels, 'b t ... -> (b t) ...'
        )  # объединение батча и временной размерности, чтобы подать в энкодер
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        pixels_emb = output.last_hidden_state[:, 0]  # cls token
        emb = self.projector(pixels_emb)
        info['emb'] = rearrange(emb, '(b t) d -> b t d', b=b)

        if 'action' in info:
            info['act_emb'] = self.action_encoder(info['action'])

        return info

    def predict(self, emb, act_emb, last_only=False):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        last_only: вызывающему нужна только последняя позиция. Causal
            трансформер с AdaLN считает все позиции за один проход, поэтому
            здесь флаг ничего не меняет; его использует LeWMActTok.
        """
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, 'b t d -> (b t) d'))
        preds = rearrange(preds, '(b t) d -> b t d', b=emb.size(0))
        return preds

    @staticmethod
    def _slot_cond(acts, L):
        """Модуляция для forward_parallel из действий в контракте раскатки.

        acts: (B, L - 1 + K, A_emb) — L - 1 блоков между кадрами контекста и
        K будущих. Позиции кадров получают блоки, выходящие из них (последний
        кадр — первый будущий блок, как в итеративном режиме), места — K
        будущих блоков: [a_0..a_{L-1} | a_{L-1}..a_{L+K-2}], длина L + K.
        Действие a_{L-1} входит дважды: оно модулирует и последний кадр, и
        первое место, оба предсказывают кадр t+1.
        """
        return torch.cat([acts[:, :L], acts[:, L - 1 :]], dim=1)

    def predict_parallel(self, ctx_emb, acts, num_states=None):
        """K будущих латентов одним проходом через места (ячейка D).

        ctx_emb: (B, L, D) — контекст без паддинга; acts: (B, L - 1 + K,
        A_emb) — блоки между кадрами контекста и K будущих (тот же контракт,
        что у чередующейся раскладки). Возвращает (B, K, D) — выходы мест
        после pred_proj.
        """
        if not hasattr(self.predictor, 'forward_parallel'):
            raise NotImplementedError(
                'параллельный режим требует предиктора с forward_parallel '
                '(Predictor с num_slots > 0) или LeWMActTok'
            )
        B, L, _ = ctx_emb.shape
        out = self.predictor.forward_parallel(ctx_emb, self._slot_cond(acts, L))
        slots = out[:, L:]  # (B, K, D_out)
        K = slots.size(1)
        preds = self.pred_proj(rearrange(slots, 'b k d -> (b k) d'))
        return rearrange(preds, '(b k) d -> b k d', b=B, k=K)

    def predict_parallel_train(self, emb, act_emb, history_size, num_preds):
        """Обучающие предсказания параллельного режима (ячейка D).

        emb, act_emb: (B, T, ·), T >= H + K, действие t ведёт из кадра t в
        t + 1. На окно — H наборов с контекстом n = 1..H (первый план эпизода
        идёт с одним кадром, см. LeWMActTok): кадры z_0..z_{n-1}, модуляция
        [e_0..e_{n-1} | e_{n-1}..e_{n+K-2}], цели мест z_n..z_{n+K-1}. Из
        набора с полным контекстом дополнительно берутся одношаговые
        предсказания с позиций кадров — ровно члены потери базовой модели
        (в остальных наборах они дублируются). Все H·K + H предсказаний
        проходят pred_proj одним вызовом (одна партия BatchNorm).

        Возвращает preds, targets формы (B, R, D) и depth формы (R,): 0 —
        члены базовой модели, j = 1..K — глубина места.
        """
        B, T, D = emb.shape
        H, K = history_size, num_preds
        assert T >= H + K, f'окно {T} короче H + K = {H + K}'
        by_n = {}
        for n in range(1, H + 1):
            acts = act_emb[:, : n - 1 + K]
            by_n[n] = self.predictor.forward_parallel(
                emb[:, :n], self._slot_cond(acts, n)
            )  # (B, n + K, D_out)
        # порядок: сначала H членов базовой модели, затем места наборов n = 1..H
        outs = [by_n[H][:, :H]] + [by_n[n][:, n:] for n in range(1, H + 1)]
        tgts = [emb[:, 1 : H + 1]] + [emb[:, n : n + K] for n in range(1, H + 1)]
        depth = [0] * H + list(range(1, K + 1)) * H
        outs = torch.cat(outs, dim=1)  # (B, R, D_out)
        R = outs.size(1)
        preds = self.pred_proj(rearrange(outs, 'b r d -> (b r) d'))
        preds = rearrange(preds, '(b r) d -> b r d', b=B, r=R)
        depth = torch.tensor(depth, device=emb.device)
        return preds, torch.cat(tgts, dim=1), depth

    ####################
    ## Inference only ##
    ####################

    def _rollout_inputs(self, info, action_sequence):
        """Общая подготовка раскатки для обоих режимов.

        Проверяет историю действий, пишет info['action'], кодирует контекст
        (если эмбеддинги ещё не посчитаны) и действия, схлопывает (b s).
        Возвращает emb_init (BS, H, D), all_act_emb (BS, H - 1 + T, A_emb),
        где индекс k — блок, выходящий из кадра k, и размеры H, B, S, T.
        """
        assert 'pixels' in info, 'pixels not in info_dict'
        H = info['pixels'].size(2)
        B, S, T = action_sequence.shape[:3]
        act_past = info.get('action_history')
        if act_past is None:
            act_past = action_sequence.new_zeros(
                B, S, 0, action_sequence.size(-1)
            )
        assert act_past.size(2) == H - 1, (
            f'action_history must hold H-1={H - 1} executed blocks, '
            f'got {act_past.size(2)}'
        )
        # action paired with context frame k is the block leaving it; the
        # current frame (k = H-1) pairs with the first candidate
        info['action'] = torch.cat(
            [act_past, action_sequence[:, :, :1]], dim=2
        )

        # encode initial state, or reuse cached embedding from a prior rollout.
        # detach: to avoid backprop in encoder
        if 'emb' not in info:
            _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
            _init = self.encode(_init)
            info['emb'] = (
                _init['emb'].detach().unsqueeze(1).expand(B, S, -1, -1)
            )

        # flatten batch and sample dimensions for rollout
        emb_init = rearrange(info['emb'], 'b s ... -> (b s) ...')
        act_past_flat = rearrange(act_past, 'b s ... -> (b s) ...')
        act_cand_flat = rearrange(action_sequence, 'b s ... -> (b s) ...')
        all_act_emb = self.action_encoder(
            torch.cat([act_past_flat, act_cand_flat], dim=1)
        )  # (BS, H - 1 + T, A_emb); index k = block leaving frame k
        return emb_init, all_act_emb, H, B, S, T

    def rollout(self, info, action_sequence, history_size: int = None):
        """Rollout the model given an initial info dict and action sequence.
        pixels: (B, S, H, C, h, w) — H context frames (block timesteps)
        action_sequence: (B, S, T, action_dim) — strictly-future candidates
        info['action_history']: (B, S, H - 1, action_dim) — executed action
            blocks between the context frames (required when H > 1)
         - S is the number of action plan samples
         - T is the planning horizon
        Returns ``info`` with ``predicted_emb`` of shape (B, S, H + T, D);
        the first H entries are the encoded context frames.

        info['pixels']          (B, S, H, C, h, w)   контекст (реальные кадры)
        info['action_history']  (B, S, H-1, A)       действия МЕЖДУ контекстными кадрами
        action_sequence         (B, S, T, A)         кандидаты — то, что оптимизирует солвер
        """
        if history_size is None:
            history_size = getattr(self.predictor, 'num_frames', 3)

        emb_init, all_act_emb, H, B, S, T = self._rollout_inputs(
            info, action_sequence
        )
        HS = history_size

        if getattr(self, 'regime', 'iterative') == 'parallel':
            # один проход: последние HS кадров контекста и все T кандидатов.
            # Какие действия нужны, решает предиктор: блочная раскладка
            # токенов — только будущие; чередование и AdaLN с местами (у него
            # атрибута layout нет) — блоки между кадрами контекста плюс будущие
            L = min(H, HS)
            ctx = emb_init[:, H - L :]  # (BS, L, D)
            blocked = getattr(self.predictor, 'layout', None) == 'blocked'
            acts = all_act_emb[:, H - 1 :] if blocked else all_act_emb[:, H - L :]
            preds = self.predict_parallel(ctx, acts)  # (BS, T, D)
            emb = torch.cat([emb_init, preds], dim=1)  # (BS, H + T, D)
        else:
            # rollout predictor autoregressively, one step per candidate
            # emb_list holds individual (BS, D) frames, each with its own grad_fn
            emb_list = list(emb_init.unbind(dim=1))  # H tensors of shape (BS, D)
            for t in range(T):
                lo = max(0, H + t - HS)
                emb_trunc = torch.stack(emb_list[lo:], dim=1)  # (BS, HS, D)
                act_trunc = all_act_emb[:, lo : H + t]  # (BS, HS, A_emb)
                emb_list.append(
                    self.predict(emb_trunc, act_trunc, last_only=True)[:, -1]
                )

            emb = torch.stack(emb_list, dim=1)  # (BS, H + T, D)

        # unflatten batch and sample dimensions
        pred_rollout = rearrange(emb, '(b s) ... -> b s ...', b=B, s=S)
        info['predicted_emb'] = pred_rollout

        return info


class LeWMActTok(LeWM):
    """LeWM, у которого действие подаётся предиктору токеном, а не через AdaLN.

    Предиктор — ActionTokenPredictor (VLWM, формула 4) при k = 1. Всё
    остальное — энкодер, энкодер действий, проекторы, потери, rollout —
    наследуется без изменений, поэтому разница в success rate относится
    только к способу обуславливания на действие.

    Контракт predict тот же, что у LeWM: на окно из T состояний выдаётся T
    предсказаний, t-е — из состояний 0..t и действий по t включительно. У LeWM
    causal трансформер даёт их за один проход; здесь каждое предсказание —
    своя последовательность, и они считаются одним батчем из B·T строк с
    разным числом состояний. Так обучение получает те же T слагаемых потери с
    контекстом 1..T, что и у LeWM, и планировщик с укороченной историей в
    начале эпизода не выходит из распределения обучения.

    Сколько действий видит строка, задаёт раскладка предиктора: при
    ``'blocked'`` только действие t, при ``'interleaved'`` все действия 0..t,
    как у LeWM. Подробности — в ActionTokenPredictor.

    Режим ``regime='parallel'`` (ячейка C абляции 2×2, VLWM без curriculum):
    предиктор получает контекст и K = ``max_actions`` токенов будущих
    действий и за один проход выдаёт K латентов, обучение — MSE по всем K
    (``predict_parallel_train``), при планировании ``rollout`` делает один
    вызов вместо K. Обучающие строки те же, что в итеративном режиме:
    контексты 1..H на окно, поэтому первый план эпизода с одним кадром
    остаётся в распределении обучения. Выход на позиции первого будущего
    действия causal-маской отрезан от остальных, так что C с одним токеном —
    в точности B, а C целиком — B плюс члены потери на шаги 2..K.
    """

    def predict(self, emb, act_emb, last_only=False):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        last_only: только предсказание из полного окна, (B, 1, D)
        """
        B, T, D = emb.shape
        interleaved = getattr(self.predictor, 'layout', 'blocked') == 'interleaved'

        if last_only:
            # при чередовании нужны действия всех кадров контекста, при
            # блочной раскладке — только выходящее из текущего кадра
            acts = act_emb if interleaved else act_emb[:, -1:]
            preds = self.predictor(emb, acts)  # (B, D)
            return self.pred_proj(preds)[:, None]

        # строка (b, t): состояния 0..t окна b; действия — см. раскладку
        states = emb[:, None].expand(B, T, T, D).reshape(B * T, T, D)
        if interleaved:
            A = act_emb.size(-1)
            actions = act_emb[:, None].expand(B, T, T, A).reshape(B * T, T, A)
        else:
            actions = act_emb.reshape(B * T, 1, -1)
        num_states = torch.arange(1, T + 1, device=emb.device).repeat(B)
        preds = self.predictor(states, actions, num_states=num_states)
        preds = self.pred_proj(preds)  # (B*T, D), как у LeWM — BatchNorm по B·T
        return rearrange(preds, '(b t) d -> b t d', b=B)

    def predict_parallel(self, ctx_emb, fut_act_emb, num_states=None):
        """K будущих латентов одним проходом.

        ctx_emb: (B, L, D) — контекст; fut_act_emb — эмбеддинги действий в
        контракте раскладки (blocked: K будущих; interleaved: L - 1 прошлых
        и K будущих). Возвращает (B, K, D).
        """
        B = ctx_emb.size(0)
        preds = self.predictor(
            ctx_emb, fut_act_emb, num_states=num_states, all_actions=True
        )  # (B, K, D)
        preds = self.pred_proj(rearrange(preds, 'b k d -> (b k) d'))
        return rearrange(preds, '(b k) d -> b k d', b=B)

    def predict_parallel_train(self, emb, act_emb, history_size, num_preds):
        """Обучающие строки параллельного режима.

        emb, act_emb: (B, T, ·) — окно из T >= H + K кадров и действий, где
        действие t ведёт из кадра t в t + 1. На окно строится H строк с
        контекстом n = 1..H: состояния z_0..z_{n-1}, будущие действия
        e_{n-1}..e_{n+K-2}, цели z_n..z_{n+K-1}. При чередовании строка
        получает все действия окна e_0..e_{H+K-2}, предиктор выбирает нужные
        по num_states; при блочной раскладке — только свои K будущих.
        Возвращает preds, targets формы (B, H·K, D) и depth формы (H·K,) —
        глубина j = 1..K каждого предсказания (строки идут подряд по n).
        """
        B, T, D = emb.shape
        H, K = history_size, num_preds
        assert T >= H + K, f'окно {T} короче H + K = {H + K}'
        dev = emb.device
        n = torch.arange(1, H + 1, device=dev)  # (H,) состояний в строке
        j = torch.arange(K, device=dev)  # (K,) глубина предсказания

        states = emb[:, None, :H].expand(B, H, H, D).reshape(B * H, H, D)
        if getattr(self.predictor, 'layout', 'blocked') == 'interleaved':
            A = act_emb.size(-1)
            acts = act_emb[:, : H - 1 + K]  # e_0..e_{H+K-2}, одни на все строки
            actions = acts[:, None].expand(B, H, -1, A).reshape(B * H, -1, A)
        else:
            act_idx = n[:, None] - 1 + j[None]  # (H, K): e_{n-1}..e_{n+K-2}
            actions = act_emb[:, act_idx].reshape(B * H, K, -1)
        targets = emb[:, n[:, None] + j[None]]  # (B, H, K, D): z_n..z_{n+K-1}
        num_states = n.repeat(B)  # 1..H, 1..H, ... — порядок как в predict

        preds = self.predict_parallel(states, actions, num_states=num_states)
        depth = (j + 1).repeat(H)  # 1..K для каждого из H наборов
        return preds.view(B, H * K, D), targets.reshape(B, H * K, D), depth


__all__ = ['LeWM', 'LeWMActTok']
