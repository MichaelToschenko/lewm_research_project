#!/usr/bin/env python3
"""Воспроизведение результата LeWM на PushT (ожидаемый success rate — 96%).

Рецепт взят из статьи arXiv 2603.19312: приложение D задаёт batch 128,
кадры 224x224, frameskip 5, историю 3 и ViT-Tiny с патчем 14; приложение E
говорит, что модель обучали 10 эпох. Всё это уже лежит в конфиге фреймворка
scripts/train/config/lewm.yaml, кроме числа эпох — в конфиге стоит 100, и
только оно передаётся здесь переопределением.

Скрипт ничего не вычисляет сам. Он по очереди вызывает две точки входа
фреймворка и складывает их вывод в одну папку прогона:

    scripts/train/lewm.py     обучение; пишет metrics.csv и чекпойнт на эпоху
    scripts/plan/eval_wm.py   планирование; считает success rate по чекпойнту

Запуск на сервере — под tmux, чтобы прогон пережил отключение ноутбука:

    tmux new -d -s lewm 'python stable-worldmodel/scripts/research/lewm_pusht_repro.py'
    tmux attach -t lewm          # посмотреть, что происходит
    Ctrl-b d                     # отцепиться, не прерывая прогон

Ключи: --seed N (сид прогона, по умолчанию 3072; разбиение эпизодов от него
не зависит), --final-n N (финальная оценка последней эпохи на N отложенных
эпизодах, по умолчанию 400; 0 — пропустить), --smoke.

Success rate каждой оценки уходит в тот же прогон trackio, что и потери
обучения (метрики eval/success_rate и eval/success_rate_<N>).

Время на 4090: около 7 часов на обучение и ещё ~15 минут на десять оценок.
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


# Скрипт лежит в stable-worldmodel/scripts/research/, рядом с репозиторием —
# папка experiments (не под git): /root/ на vast.ai, ~/stable-wm/ на caradhras,
# корень проекта на ноутбуке.
REPO = Path(__file__).resolve().parents[2]

# Результаты прогонов — в experiments/runs рядом с репозиторием, не в git.
RUNS_DIR = REPO.parent / 'experiments' / 'runs'

# Ячейка в trackio (group). Имя модели — RUN_BASE_s<сид>: под ним фреймворк
# сохраняет чекпойнты в <кэш>/checkpoints/<имя>/, и по нему же eval_wm.py их
# находит, поэтому у каждого сида своя папка.
RUN_BASE = 'lewm_pusht_10ep'

EPOCHS = 10

# Success rate считаем после каждой эпохи: одна оценка занимает полторы
# минуты, зато на выходе кривая, по которой видно, вышло обучение на полку
# или ещё растёт.
EVAL_EPOCHS = range(1, EPOCHS + 1)


def make_run_dir(run_name):
    """Отдельная папка на каждый запуск, чтобы прогоны не затирали друг друга."""
    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_dir = RUNS_DIR / f'{stamp}_{run_name}'
    run_dir.mkdir(parents=True)
    return run_dir


def run_step(name, args, run_dir, env):
    """Запустить точку входа фреймворка, вывод писать в файл.

    Вывод уходит прямо в файл, а не через канал. Воркеры загрузчика наследуют
    канал от обучения, и если обучение убивают, они остаются жить и держат
    канал открытым — читающая сторона виснет навсегда вместо того, чтобы
    заметить смерть процесса. Следить за ходом: tail -f <лог>.

    Args:
        name: Имя шага; под ним же будет создан <name>.log.
        args: Аргументы для python — путь до скрипта и переопределения hydra.
        run_dir: Папка прогона.
        env: Переменные окружения для дочернего процесса.
    Returns:
        int: Код возврата дочернего процесса.
    """
    log_path = run_dir / f'{name}.log'
    started = datetime.now()

    print(f'\n>>> {name}  ({started:%H:%M:%S})')
    print(f'    {" ".join(args)}')
    print(f'    лог: {log_path}', flush=True)

    with log_path.open('w') as log:
        code = subprocess.call(
            [sys.executable, *args],
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    elapsed = datetime.now() - started
    print(f'<<< {name}: код {code}, заняло {elapsed}', flush=True)
    return code


def checkpoints_dir():
    """Папка с чекпойнтами — спрашиваем у фреймворка, а не собираем руками."""
    import stable_worldmodel as swm

    return swm.data.utils.get_cache_dir(sub_folder='checkpoints')


def last_success_rate(results_path):
    """Последний success rate из pusht_results.txt (eval_wm.py дописывает)."""
    found = re.findall(r"'success_rate': ([0-9.]+)", results_path.read_text())
    return float(found[-1]) if found else None


def epoch_end_steps(run_dir):
    """Глобальный шаг конца каждой эпохи по metrics.csv обучения.

    Нужен, чтобы success rate эпохи лёг в trackio на ту же ось шагов, что и
    потери. Эпохи в CSV нумеруются с нуля.
    """
    ends = {}
    for path in run_dir.rglob('metrics.csv'):
        with path.open() as f:
            for row in csv.DictReader(f):
                try:
                    e, st = int(float(row['epoch'])), int(float(row['step']))
                except (KeyError, TypeError, ValueError):
                    continue
                ends[e + 1] = max(ends.get(e + 1, 0), st)
    return ends


def log_eval(trackio_run, metrics, step):
    """Дописать метрики оценки в прогон trackio, созданный обучением.

    Сервер берётся из TRACKIO_SERVER_URL/TRACKIO_WRITE_TOKEN, как у lewm.py.
    Сбой трекера оценку не прерывает.
    """
    try:
        import trackio

        trackio.init(
            **trackio_run, resume='allow', embed=False,
            auto_log_gpu=False, auto_log_cpu=False,
        )
        trackio.log(metrics, step=step)
        trackio.finish()
    except Exception as e:  # noqa: BLE001
        print(f'trackio: не записал {metrics}: {e}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    # Короткий прогон, чтобы за минуту проверить, что весь конвейер живой.
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--seed', type=int, default=3072)
    parser.add_argument('--final-n', type=int, default=400)
    args = parser.parse_args()
    smoke = args.smoke
    epochs = 1 if smoke else EPOCHS
    eval_epochs = [1] if smoke else EVAL_EPOCHS
    final_n = 8 if smoke and args.final_n else args.final_n
    RUN_NAME = f'{RUN_BASE}_s{args.seed}'

    run_dir = make_run_dir(RUN_NAME)
    # До импорта trackio: он читает каталог при импорте (нужно log_eval).
    os.environ['TRACKIO_DIR'] = str(run_dir / 'trackio')
    trackio_run = {
        'project': 'lewm-smoke' if smoke else 'lewm',
        'name': run_dir.name,
        'group': RUN_BASE,
    }

    # Метрики, гиперпараметры и чекпойнты Lightning фреймворк пишет в свой
    # кэш; переменной окружения уводим его внутрь папки прогона, чтобы всё
    # лежало в одном месте.
    # SQLite trackio тоже кладём в папку прогона: она уезжает на ноутбук
    # вместе с остальным и переживает удаление инстанса. Своя база на прогон,
    # чтобы rsync с разных серверов не затирал одну общую.
    env = dict(
        os.environ,
        SPT_CACHE_DIR=str(run_dir / 'stable_pretraining'),
        TRACKIO_DIR=str(run_dir / 'trackio'),
    )

    print(f'папка прогона: {run_dir}')
    print(f'эпох: {epochs}, оценка после эпох: {list(eval_epochs)}', flush=True)

    train_args = [
        'scripts/train/lewm.py',
        f'trainer.max_epochs={epochs}',
        f'output_model_name={RUN_NAME}',
        f'seed={args.seed}',
        f'hydra.run.dir={run_dir}/hydra/train',
        # В trackio прогон называется так же, как его папка в experiments/runs;
        # сиды одной ячейки — одна группа. Проверочные прогоны — в lewm-smoke.
        f'trackio.config.name={trackio_run["name"]}',
        f'trackio.config.group={trackio_run["group"]}',
        f'trackio.config.project={trackio_run["project"]}',
    ]
    # Общий сервер trackio подключается переменными TRACKIO_SERVER_URL и
    # TRACKIO_WRITE_TOKEN, их подхватывает сам lewm.py; без них — только
    # локальная база в папке прогона.
    if smoke:
        train_args += [
            '+trainer.limit_train_batches=20',
            '+trainer.limit_val_batches=2',
        ]

    # stable-pretraining оставляет в рабочей папке trackio_resume.json с именем
    # прошлого прогона и при старте следующего в том же проекте «продолжает»
    # его — новые кривые легли бы в чужой прогон. Каждый наш запуск — новый.
    (REPO / 'trackio_resume.json').unlink(missing_ok=True)

    if run_step('train', train_args, run_dir, env) != 0:
        raise SystemExit('обучение не завершилось — оценку не запускаю')

    results = checkpoints_dir() / RUN_NAME / 'pusht_results.txt'
    steps = epoch_end_steps(run_dir)
    evals = [(epoch, None) for epoch in eval_epochs]
    if final_n:
        evals.append((max(eval_epochs), final_n))

    for epoch, n_eval in evals:
        eval_args = [
            'scripts/plan/eval_wm.py',
            '--config-name=pusht',
            f'policy={RUN_NAME}/weights_epoch_{epoch}.pt',
            # датасет у нас в формате lance, а в конфиге оценки указан h5
            'eval.dataset_name=pusht_expert_train.lance',
            # в конфиге оценки history_len закомментирован, а по умолчанию он
            # равен 1 — планировщик подал бы модели один кадр вместо трёх, на
            # которых она обучена. Держим его равным wm.history_size обучения.
            '+plan_config.history_len=3',
        ]
        name = f'eval_epoch_{epoch}' + (f'_n{n_eval}' if n_eval else '')
        eval_args.append(f'hydra.run.dir={run_dir}/hydra/{name}')
        if n_eval:
            eval_args.append(f'eval.num_eval={n_eval}')
        elif smoke:
            eval_args.append('eval.num_eval=4')

        if run_step(name, eval_args, run_dir, env) != 0:
            print(f'оценка {name} не удалась, иду дальше', flush=True)
            continue
        sr = last_success_rate(results) if results.exists() else None
        if sr is not None:
            key = f'eval/success_rate_{n_eval}' if n_eval else 'eval/success_rate'
            print(f'    {key} = {sr}', flush=True)
            log_eval(trackio_run, {key: sr, 'eval/epoch': epoch}, steps.get(epoch))

    # eval_wm.py дописывает результат каждой оценки в один файл рядом с
    # чекпойнтами — забираем его копию в папку прогона.
    if results.exists():
        shutil.copy(results, run_dir / 'pusht_results.txt')

    print('\n===== итог =====')
    print(f'папка прогона   : {run_dir}')
    print(f'логи            : train.log, eval_epoch_*.log')
    for metrics in sorted(run_dir.rglob('metrics.csv')):
        print(f'потери по шагам : {metrics}')
    print(f'success rate    : {run_dir / "pusht_results.txt"}')
    print(f'чекпойнты       : {checkpoints_dir() / RUN_NAME}')
    print(f'закончено       : {datetime.now():%Y-%m-%d %H:%M:%S}', flush=True)


if __name__ == '__main__':
    main()
