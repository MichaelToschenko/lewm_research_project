"""Логирование сходимости CEM по итерациям — диагностика, не изменение поведения.

Вопрос: сходится ли CEM за свои 30 итераций и к чему. На каждой итерации
солвер уже посчитал стоимости всех N кандидатов; здесь из них берутся только
агрегаты, без лишних проходов модели и без сохранения самих тензоров:

  cost_best       минимальная стоимость среди кандидатов
  cost_mean       средняя стоимость
  cost_elite_mean средняя по элите (top-k), по ней CEM обновляет распределение
  cost_of_mean    стоимость нулевого кандидата — солвер подставляет туда
                  текущее среднее распределения, то есть это стоимость плана,
                  который был бы возвращён, остановись CEM на этой итерации
  latent_spread   средняя попарная L2 между терминальными латентами кандидатов
  action_spread   средняя попарная L2 между последовательностями действий,
                  уплощёнными в (N, H·A)

Три части, все навесные:

* ``Callback`` солвера — он получает ``step``, ``candidates``, ``costs`` и
  ``topk_vals`` после подсчёта стоимостей на каждой итерации;
* обёртка над ``cost.get_cost``: терминальные латенты в колбэк не передаются,
  но после раскатки они лежат в словаре под ``predicted_emb`` — обёртка
  запоминает последний шаг и отдаёт его колбэку;
* обёртка над ``policy.get_action``: солвер не знает, какие среды он сейчас
  планирует (в режиме ожидания успевшие среды замораживаются, и пачка
  сужается). Среды, перепланировавшие на этом шаге, восстанавливаются по
  буферу действий политики: сразу после вызова у них ровно ``plan_len - 1``
  действий в буфере, а до вызова буфер был пуст или сброшен.

Ключи строки: ``env`` (индекс среды), ``plan_call`` (порядковый номер вызова
планировщика для этой среды), ``env_step``, ``iteration``. Номер эпизода
датасета, старт, цель и метка успеха приклеиваются снаружи в ``to_frame``.

Проверки корректности, которые имеет смысл смотреть в сводке: на первой
итерации ``action_spread`` при N(0, var_scale²) в d = H·A измерениях равен
примерно ``sqrt(2 d) · var_scale``; ``cost_mean`` должен падать по итерациям. А вот
``cost_best`` расти может: CEM каждую итерацию сэмплирует новых кандидатов и
элиту не хранит.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from stable_worldmodel.planning.solver.callbacks import Callback


def _mean_pairwise_l2(x: torch.Tensor) -> torch.Tensor:
    """Средняя попарная L2 по верхнему треугольнику без диагонали.

    x: (B, N, F). Матрица расстояний симметрична с нулевой диагональю, поэтому
    сумма всех её элементов — удвоенная сумма верхнего треугольника.
    """
    x = x.detach().float()
    n = x.size(1)
    if n < 2:
        return torch.full((x.size(0),), float('nan'), device=x.device)
    d = torch.cdist(x, x)  # (B, N, N)
    return d.sum(dim=(1, 2)) / (n * (n - 1))


class CEMConvergenceLog(Callback):
    """Колбэк CEM, собирающий агрегаты по кандидатам на каждой итерации."""

    name = 'cem_convergence'

    def __init__(self) -> None:
        super().__init__(reduction='none')
        self.rows: list[dict[str, Any]] = []  # готовые строки с env/plan_call
        self._solve_rows: list[dict[str, Any]] = []  # строки текущего solve
        self._batch_offset = 0
        self._last_bs = 0
        self._latents: torch.Tensor | None = None
        self._env_step = 0
        self._plan_calls: dict[int, int] = {}

    # --- протокол Callback: солвер зовёт reset в начале solve, start_batch
    # --- перед каждой пачкой сред, __call__ на каждой итерации, end_solve в конце

    def reset(self) -> None:
        super().reset()
        self._solve_rows = []
        self._batch_offset = 0
        self._last_bs = 0
        self._latents = None

    def start_batch(self) -> None:
        super().start_batch()
        self._batch_offset += self._last_bs
        self._last_bs = 0

    def compute(self, **state: Any) -> None:
        step = int(state['step'])
        candidates: torch.Tensor = state['candidates'].detach()  # (bs, N, H, A)
        costs: torch.Tensor = state['costs'].detach().float()  # (bs, N)
        topk_vals: torch.Tensor = state['topk_vals'].detach().float()
        bs, n = costs.shape
        self._last_bs = bs

        action_spread = _mean_pairwise_l2(candidates.reshape(bs, n, -1))
        if self._latents is not None and self._latents.shape[:2] == (bs, n):
            latent_spread = _mean_pairwise_l2(self._latents)
        else:
            latent_spread = torch.full((bs,), float('nan'))
        self._latents = None

        cost_best = costs.min(dim=1).values
        cost_mean = costs.mean(dim=1)
        cost_elite = topk_vals.mean(dim=1)
        cost_of_mean = costs[:, 0]  # кандидат 0 — текущее среднее распределения

        for b in range(bs):
            self._solve_rows.append(
                {
                    'env_in_solve': self._batch_offset + b,
                    'iteration': step,
                    'n_candidates': n,
                    'cost_best': float(cost_best[b]),
                    'cost_mean': float(cost_mean[b]),
                    'cost_elite_mean': float(cost_elite[b]),
                    'cost_of_mean': float(cost_of_mean[b]),
                    'latent_spread': float(latent_spread[b]),
                    'action_spread': float(action_spread[b]),
                }
            )
        return None  # в history базового класса ничего не кладём

    # --- навешивание на оценщик стоимости и политику

    def attach(self, solver: Any, policy: Any) -> 'CEMConvergenceLog':
        """Подключить к солверу (колбэк + обёртка get_cost) и к политике."""
        if not hasattr(solver, 'callbacks'):
            raise TypeError('солвер без списка callbacks — не CEMSolver')
        solver.callbacks.append(self)
        self._wrap_cost(solver.cost)
        self._wrap_policy(policy)
        return self

    def _wrap_cost(self, cost: Any) -> None:
        original = cost.get_cost

        def get_cost(info_dict: dict, candidates: torch.Tensor) -> torch.Tensor:
            out = original(info_dict, candidates)
            pred = info_dict.get('predicted_emb')
            # (B, S, H + T, D) → терминальный латент каждого кандидата
            self._latents = pred[:, :, -1].detach() if pred is not None else None
            return out

        cost.get_cost = get_cost

    @staticmethod
    def match_replanned(
        before: list[int],
        after: list[int],
        flushed: Any,
        plan_len: int,
    ) -> list[int]:
        """Какие среды перепланировали за этот вызов get_action.

        Политика кладёт в буфер plan_len действий и тут же снимает одно, так
        что после перепланирования в буфере ровно plan_len - 1. До вызова
        буфер был пуст (или среду сбросили и буфер вычистили). Замороженная
        среда действий не снимает, её буфер не меняется.
        """
        assert plan_len > 1, 'при плане из одного действия перепланирование не отличить'
        out = []
        for i, (b, a) in enumerate(zip(before, after)):
            was_empty = b == 0 or (flushed is not None and bool(flushed[i]))
            if was_empty and a == plan_len - 1:
                out.append(i)
        return out

    def _wrap_policy(self, policy: Any) -> None:
        original = policy.get_action
        log = self

        def get_action(info_dict: dict, **kwargs: Any) -> np.ndarray:
            buffers: list[deque] = policy._action_buffer
            flushed = info_dict.get('_needs_flush')
            if flushed is not None:
                flushed = np.asarray(flushed).copy()
            before = [len(b) for b in buffers]
            step = log._env_step

            out = original(info_dict, **kwargs)

            after = [len(b) for b in buffers]
            replanned = log.match_replanned(
                before, after, flushed, policy.flatten_receding_horizon
            )
            if log._solve_rows:
                n_seen = max(r['env_in_solve'] for r in log._solve_rows) + 1
                assert n_seen == len(replanned), (
                    f'солвер обработал {n_seen} сред, а по буферу перепланировали '
                    f'{len(replanned)}: {replanned}'
                )
                for r in log._solve_rows:
                    env = replanned[r.pop('env_in_solve')]
                    r['env'] = env
                    r['plan_call'] = log._plan_calls.get(env, 0)
                    r['env_step'] = step
                for env in replanned:
                    log._plan_calls[env] = log._plan_calls.get(env, 0) + 1
                log.rows.extend(log._solve_rows)
                log._solve_rows = []
            log._env_step += 1
            return out

        policy.get_action = get_action

    # --- выгрузка

    def to_frame(
        self,
        episode_ids: Any = None,
        start_steps: Any = None,
        successes: Any = None,
        **constants: Any,
    ):
        """DataFrame со строкой на (env, plan_call, iteration).

        episode_ids / start_steps / successes индексируются номером среды и
        приклеиваются к строкам; constants (model, goal_offset, ...) — одним
        значением на все строки.
        """
        import pandas as pd

        df = pd.DataFrame(self.rows)
        if df.empty:
            return df
        env = df['env'].to_numpy()
        if episode_ids is not None:
            df['episode_id'] = np.asarray(episode_ids)[env]
        if start_steps is not None:
            df['start_step'] = np.asarray(start_steps)[env]
        if successes is not None:
            df['success'] = np.asarray(successes).astype(bool)[env]
        for k, v in constants.items():
            df[k] = v
        front = [
            c
            for c in ('model', 'episode_id', 'env', 'plan_call', 'env_step',
                      'iteration', 'goal_offset', 'success')
            if c in df.columns
        ]
        return df[front + [c for c in df.columns if c not in front]]

    def save(self, path: str | Path, **kwargs: Any):
        df = self.to_frame(**kwargs)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        return df

    @staticmethod
    def summary(df, var_scale: float = 1.0) -> dict[str, float]:
        """Сводка для проверки корректности и беглого взгляда на сходимость."""
        if df.empty:
            return {}
        first = df[df['iteration'] == 0]
        last = df[df['iteration'] == df['iteration'].max()]
        d = None
        # ожидаемый разброс действий на старте: N(0, var) в d измерениях
        key = ['env', 'plan_call']
        g = df.sort_values(key + ['iteration']).groupby(key)['cost_best']
        increases = g.diff().dropna()
        out = {
            'rows': int(len(df)),
            'plans': int(df.groupby(key).ngroups),
            'action_spread_iter0': float(first['action_spread'].mean()),
            'cost_mean_iter0': float(first['cost_mean'].mean()),
            'cost_mean_last': float(last['cost_mean'].mean()),
            'cost_best_iter0': float(first['cost_best'].mean()),
            'cost_best_last': float(last['cost_best'].mean()),
            'cost_of_mean_last': float(last['cost_of_mean'].mean()),
            'latent_spread_iter0': float(first['latent_spread'].mean()),
            'latent_spread_last': float(last['latent_spread'].mean()),
            'action_spread_last': float(last['action_spread'].mean()),
            'frac_cost_best_increases': float((increases > 0).mean()),
        }
        return out

    @staticmethod
    def expected_action_spread(horizon: int, action_dim: int, var_scale: float = 1.0) -> float:
        """E‖x − y‖ для стартовых кандидатов CEM.

        Солвер умножает N(0, 1) на ``var_scale`` напрямую (несмотря на имя,
        это масштаб стандартного отклонения), поэтому в d = H·A измерениях
        E‖x − y‖ ≈ sqrt(2 d) · var_scale.
        """
        d = horizon * action_dim
        return math.sqrt(2.0 * d) * var_scale


__all__ = ['CEMConvergenceLog']
