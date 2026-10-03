"""Тесты CEMConvergenceLog: агрегаты по итерациям CEM без изменения поведения."""

import math
from collections import deque

import numpy as np
import pytest
import torch
from gymnasium import spaces as gym_spaces

from stable_worldmodel.planning.cem_log import CEMConvergenceLog
from stable_worldmodel.planning.solver.cem import CEMSolver
from stable_worldmodel.policy import PlanConfig

N_ENVS, A, H, N, D = 3, 2, 4, 50, 8
STEPS, TOPK = 6, 10


class QuadraticCostWithLatents:
    """Стоимость ‖a‖², плюс кладёт в словарь терминальные латенты, как раскатка."""

    def get_cost(self, info_dict, candidates):
        b, n = candidates.shape[:2]
        # терминальный латент — линейная функция действий, чтобы разброс был
        # ненулевым и детерминированным
        flat = candidates.reshape(b, n, -1)
        lat = flat[..., :D] if flat.size(-1) >= D else flat.repeat(1, 1, D)[..., :D]
        info_dict['predicted_emb'] = lat[:, :, None, :].repeat(1, 1, 2, 1)
        return candidates.pow(2).sum(dim=(-1, -2))


class QuadraticCost:
    def get_cost(self, info_dict, candidates):
        return candidates.pow(2).sum(dim=(-1, -2))


def _solver(cost, batch_size=1, seed=0, var_scale=1.0):
    s = CEMSolver(
        cost=cost, batch_size=batch_size, num_samples=N, var_scale=var_scale,
        n_steps=STEPS, topk=TOPK, device='cpu', seed=seed,
    )
    s.configure(
        action_space=gym_spaces.Box(-1, 1, shape=(N_ENVS, A)),
        n_envs=N_ENVS,
        config=PlanConfig(horizon=H, receding_horizon=H, action_block=1),
    )
    return s


def _info():
    return {'pixels': torch.zeros(N_ENVS, 1, 3, 4, 4)}


class _Policy:
    """Минимум от WorldModelPolicy: буферы действий и flatten_receding_horizon."""

    def __init__(self, plan_len):
        self._action_buffer = [deque() for _ in range(N_ENVS)]
        self.flatten_receding_horizon = plan_len

    def get_action(self, info_dict, **kw):
        return np.zeros(N_ENVS)


##############################
## Колбэк и обёртка стоимости ##
##############################


@pytest.mark.parametrize('batch_size', [1, 2])
def test_rows_per_env_and_iteration(batch_size):
    log = CEMConvergenceLog()
    solver = _solver(QuadraticCostWithLatents(), batch_size=batch_size)
    solver.callbacks.append(log)
    log._wrap_cost(solver.cost)
    solver.solve(_info())
    rows = log._solve_rows
    assert len(rows) == N_ENVS * STEPS
    assert sorted({r['env_in_solve'] for r in rows}) == list(range(N_ENVS))
    assert sorted({r['iteration'] for r in rows}) == list(range(STEPS))
    for r in rows:
        assert r['cost_best'] <= r['cost_elite_mean'] <= r['cost_mean'] + 1e-6
        assert r['latent_spread'] > 0 and r['action_spread'] > 0
        assert r['n_candidates'] == N


def test_action_spread_at_start_matches_gaussian():
    """На первой итерации кандидаты ~ N(0, var_scale²): E‖x−y‖ ≈ sqrt(2·H·A)·var_scale."""
    for var_scale in (1.0, 0.25):
        log = CEMConvergenceLog()
        solver = _solver(QuadraticCost(), var_scale=var_scale)
        solver.callbacks.append(log)
        solver.solve(_info())
        first = [r['action_spread'] for r in log._solve_rows if r['iteration'] == 0]
        expected = CEMConvergenceLog.expected_action_spread(H, A, var_scale)
        assert expected == pytest.approx(math.sqrt(2 * H * A) * var_scale)
        # по 50 кандидатам в 8 измерениях разброс оценки заметный — 10 %
        assert np.mean(first) == pytest.approx(expected, rel=0.10)


def test_latent_spread_nan_without_predicted_emb():
    log = CEMConvergenceLog()
    solver = _solver(QuadraticCost())
    solver.callbacks.append(log)
    log._wrap_cost(solver.cost)
    solver.solve(_info())
    assert all(math.isnan(r['latent_spread']) for r in log._solve_rows)


def test_cost_of_mean_is_candidate_zero():
    """Солвер подставляет текущее среднее нулевым кандидатом."""
    log = CEMConvergenceLog()
    solver = _solver(QuadraticCost())
    solver.callbacks.append(log)
    solver.solve(_info())
    first = [r for r in log._solve_rows if r['iteration'] == 0]
    # на старте среднее нулевое → стоимость нулевого кандидата ровно 0
    assert all(r['cost_of_mean'] == pytest.approx(0.0) for r in first)


def test_solver_output_unchanged_by_logging():
    """Поведение солвера не меняется: те же действия при том же сиде."""
    plain = _solver(QuadraticCostWithLatents(), seed=3).solve(_info())
    log = CEMConvergenceLog()
    solver = _solver(QuadraticCostWithLatents(), seed=3)
    solver.callbacks.append(log)
    log._wrap_cost(solver.cost)
    logged = solver.solve(_info())
    assert torch.equal(plain['actions'], logged['actions'])
    assert plain['costs'] == logged['costs']


def test_reset_between_solves_restarts_offsets():
    log = CEMConvergenceLog()
    solver = _solver(QuadraticCost(), batch_size=2)
    solver.callbacks.append(log)
    solver.solve(_info())
    first = list(log._solve_rows)
    solver.solve(_info())  # reset() солвера должен обнулить смещение пачек
    assert max(r['env_in_solve'] for r in log._solve_rows) == N_ENVS - 1
    assert len(log._solve_rows) == len(first)


######################
## Обёртка политики ##
######################


def test_match_replanned():
    m = CEMConvergenceLog.match_replanned
    plan_len = 25
    # среда 0 перепланировала, 1 посреди плана, 2 мертва с пустым буфером
    assert m([0, 10, 0], [24, 9, 0], None, plan_len) == [0]
    # среда 1 сброшена (flush) — буфер был непустой, но вычищен и заполнен
    assert m([0, 7, 0], [24, 24, 0], [False, True, False], plan_len) == [0, 1]
    # мёртвая среда с замороженным буфером длины 24 не считается
    assert m([24, 0], [24, 24], None, plan_len) == [1]
    with pytest.raises(AssertionError):
        m([0], [0], None, 1)


def test_policy_wrapper_assigns_env_and_plan_call():
    """Строки solve получают индексы сред по буферу политики, plan_call растёт."""
    plan_len = 5
    policy = _Policy(plan_len)
    solver = _solver(QuadraticCost(), batch_size=1)
    log = CEMConvergenceLog()
    log.attach(solver, policy)

    def fake_get_action(info_dict, replan):
        # имитация политики: перепланировать среды replan, снять по действию
        if replan:
            sub = {k: v[replan] for k, v in info_dict.items()}
            solver.solve(sub)
            for i in replan:
                policy._action_buffer[i].extend(range(plan_len))
        for i in range(N_ENVS):
            if policy._action_buffer[i]:
                policy._action_buffer[i].popleft()
        return np.zeros(N_ENVS)

    # первый шаг: планируют все; потом среда 1 «умирает» и не планирует
    info = _info()
    wrapped = policy.get_action
    policy.get_action = lambda info_dict, **kw: fake_get_action(info_dict, [0, 1, 2])
    inner = policy.get_action
    policy.get_action = wrapped  # обёртка зовёт оригинал, подменяем его
    log_orig = log  # noqa: F841

    # обёртка захватила original = _Policy.get_action (нулевой); заменим
    # поведение через новый attach на свежую политику с нужной имитацией
    policy = _Policy(plan_len)
    policy.get_action = lambda info_dict, **kw: fake_get_action2(info_dict)
    state = {'step': 0}

    def fake_get_action2(info_dict):
        step = state['step']
        replan = [0, 1, 2] if step == 0 else ([0, 2] if step == plan_len else [])
        return fake_get_action_on(policy, info_dict, replan)

    def fake_get_action_on(pol, info_dict, replan):
        if replan:
            sub = {k: v[replan] for k, v in info_dict.items()}
            solver.solve(sub)
            for i in replan:
                pol._action_buffer[i].extend(range(plan_len))
        for i in range(N_ENVS):
            if i == 1 and state['step'] > 0:
                continue  # мёртвая среда: действий не снимает
            if pol._action_buffer[i]:
                pol._action_buffer[i].popleft()
        return np.zeros(N_ENVS)

    log = CEMConvergenceLog()
    solver.callbacks.clear()
    log.attach(solver, policy)
    for step in range(plan_len + 1):
        state['step'] = step
        policy.get_action(info)
    rows = log.rows
    assert {r['env'] for r in rows if r['plan_call'] == 0} == {0, 1, 2}
    assert {r['env'] for r in rows if r['plan_call'] == 1} == {0, 2}
    assert {r['env_step'] for r in rows} == {0, plan_len}
    assert len(rows) == (3 + 2) * STEPS


def test_to_frame_and_save(tmp_path):
    log = CEMConvergenceLog()
    log.rows = [
        {'env': 0, 'plan_call': 0, 'env_step': 0, 'iteration': i, 'n_candidates': N,
         'cost_best': 1.0 / (i + 1), 'cost_mean': 2.0, 'cost_elite_mean': 1.5,
         'cost_of_mean': 1.2, 'latent_spread': 0.5, 'action_spread': 9.9}
        for i in range(3)
    ] + [
        {'env': 2, 'plan_call': 0, 'env_step': 0, 'iteration': i, 'n_candidates': N,
         'cost_best': 0.5, 'cost_mean': 1.0, 'cost_elite_mean': 0.7,
         'cost_of_mean': 0.9, 'latent_spread': 0.4, 'action_spread': 10.1}
        for i in range(3)
    ]
    df = log.save(
        tmp_path / 'log.parquet',
        episode_ids=[100, 200, 300], start_steps=[5, 6, 7],
        successes=[True, False, False], model='m', goal_offset=25,
    )
    import pandas as pd

    back = pd.read_parquet(tmp_path / 'log.parquet')
    assert len(back) == 6
    assert set(back['episode_id']) == {100, 300}
    assert bool(back.loc[back['env'] == 0, 'success'].iloc[0]) is True
    assert bool(back.loc[back['env'] == 2, 'success'].iloc[0]) is False
    assert list(back.columns[:8]) == [
        'model', 'episode_id', 'env', 'plan_call', 'env_step', 'iteration',
        'goal_offset', 'success',
    ]
    s = CEMConvergenceLog.summary(df)
    assert s['rows'] == 6 and s['plans'] == 2
    assert s['frac_cost_best_increases'] == 0.0
