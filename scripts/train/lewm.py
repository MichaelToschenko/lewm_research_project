import json
import os
from pathlib import Path

import hydra
import numpy as np
import lightning as pl
import stable_pretraining as spt
from stable_pretraining import data as dt
import stable_worldmodel as swm
import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict
from torchvision.transforms import v2

from functools import partial
from stable_worldmodel.data import column_normalizer as get_column_normalizer
from stable_worldmodel.wm.loss import SIGReg
from lightning.pytorch.callbacks import Callback
from stable_worldmodel.wm.utils import save_pretrained


def get_img_preprocessor(img_size: int = 224):
    """
    Фабрика, не обработчик. Возвращает трансформы для обработки изображений.

    Применяется не в воркерах загрузчика, а на GPU к целому батчу (см.
    lejepa_forward). Из воркеров кадры приезжают как uint8 — 77 МБ на батч
    вместо 308 МБ во float32, то есть вчетверо меньше данных в очереди
    загрузчика и в разделяемой памяти. Набор операций и их порядок те же, что
    и при обработке в воркерах, поэтому значения совпадают побитово.

    Args:
        img_size (int, optional): Размер изображения после ресайза. Defaults to 224.
    Returns:
        v2.Compose: Композиция трансформов для обработки изображений.
    """
    imagenet_stats = dt.dataset_stats.ImageNet
    return v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True), # Приведение uint8 -> float32 с масштабированием в [0, 1]
            v2.Normalize(**imagenet_stats), # Нормализация по статистикам ImageNet
            v2.Resize(img_size, interpolation=2, antialias=True), # Ресайз изображения до img_size x img_size
        ]
    )


def split_episodes(dataset, fractions, generator):
    """
    Разделить эпизоды датасета на части в заданных долях.

    Делим именно эпизоды, а не окна. Окна нарезаются со сдвигом в один кадр
    и перекрываются на 19 кадров из 20, поэтому при разделении по окнам почти
    каждое валидационное окно стоит на тех же кадрах, что и соседнее
    тренировочное, и валидация ничего не измеряет.

    Args:
        dataset: Датасет с полем clip_indices — списком пар (эпизод, старт).
        fractions: Доли эпизодов по частям; должны давать в сумме 1.
        generator: Генератор случайных чисел для перемешивания эпизодов.
    Returns:
        list[np.ndarray]: Номера эпизодов в каждой части.
    """
    total = sum(fractions)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f'Доли частей должны давать в сумме 1, а дают {total}')

    episodes = np.unique([ep for ep, _ in dataset.clip_indices])
    order = episodes[torch.randperm(len(episodes), generator=generator).numpy()]
    bounds = np.cumsum([round(f * len(episodes)) for f in fractions[:-1]])
    return np.split(order, bounds)


def windows_of(dataset, episodes, generator=None):
    """
    Подмножество окон, целиком лежащих в перечисленных эпизодах.

    Порядок окон перемешивается. Подряд они идут эпизод за эпизодом, а
    валидационный загрузчик работает без shuffle — тогда батч целиком состоит
    из соседних почти одинаковых окон двух-трёх эпизодов. На pred_loss это не
    влияет, а SIGReg меряет разброс эмбеддингов внутри батча и на таком батче
    показывает 34 вместо 1.3.

    Args:
        dataset: Датасет с полем clip_indices.
        episodes: Номера эпизодов, которые нужно оставить.
        generator: Генератор для перемешивания; без него порядок исходный.
    Returns:
        torch.utils.data.Subset: Окна только из этих эпизодов.
    """
    window_episode = np.array([ep for ep, _ in dataset.clip_indices])
    keep = np.nonzero(np.isin(window_episode, episodes))[0]
    if generator is not None:
        keep = keep[torch.randperm(len(keep), generator=generator).numpy()]
    return torch.utils.data.Subset(dataset, keep.tolist())


class SaveCkptCallback(Callback):
    """Callback to save model checkpoint after each epoch using save_pretrained."""

    def __init__(self, run_name, cfg, epoch_interval: int = 1):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.epoch_interval = epoch_interval

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._save(pl_module.model, trainer.current_epoch + 1)

            # save final epoch
            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._save(pl_module.model, trainer.current_epoch + 1)

    def _save(self, model, epoch):
        save_pretrained(
            model,
            run_name=self.run_name,
            config=self.cfg,
            filename=f'weights_epoch_{epoch}.pt',
        )


def lejepa_forward(self, batch, stage, cfg, img_preprocessor):
    """
    Один шаг обучения LeWM
    Args:
        self: Модель LeWM
        batch: dict с ключами observation (кадры), action (действия) и т.п. Батч окон из траекторий
        stage: (train/val/test)
        cfg: Конфигурация обучения
        img_preprocessor: Трансформы кадров; применяются здесь, на GPU
    Returns:
        output: Словарь, в который дописаны три числа: pred_loss, sigreg_loss, loss
    """

    ctx_len = cfg.wm.history_size     # H — сколько предсказаний делаем(= контекст)
    n_preds = cfg.wm.num_preds        # k — как далеко вперёд каждое из них
    lambd = cfg.loss.sigreg.weight    # λ — вес регуляризатора

    # Кадры приезжают из загрузчика в uint8 — приводим их к float и нормализуем
    # здесь, на GPU, а не в воркерах
    batch['pixels'] = img_preprocessor(batch['pixels'])

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch['action'] = torch.nan_to_num(batch['action'], 0.0)

    if getattr(self.model, 'regime', 'iterative') == 'iterative':
        # Итеративному режиму нужно ровно history_size + num_preds кадров.
        # Если окно длиннее (lewm_8f.yaml: датасет режется на 8 кадров, как
        # у C и D, чтобы набор стартов окон совпадал), лишние кадры
        # отбрасываются до энкодера: и потеря, и SIGReg, и память — как у
        # базовой модели, отличается только то, откуда берутся окна
        need = ctx_len + n_preds
        batch['pixels'] = batch['pixels'][:, :need]
        batch['action'] = batch['action'][:, :need]

    output = self.model.encode(batch) # Энкодер выдаёт эмбеддинги для кадров и действий

    emb = output['emb']  # (B, T, D)
    act_emb = output['act_emb']

    if getattr(self.model, 'regime', 'iterative') == 'parallel':
        # Ячейка C абляции 2×2: K = num_preds шагов одним проходом, окно из
        # H + K кадров, строки с контекстом 1..H. Ошибка считается по всем
        # H·K членам и дополнительно по каждой глубине j — эти ключи
        # содержат 'loss' и уходят в metrics.csv вместе с остальными
        preds, tgts, depth = self.model.predict_parallel_train(
            emb, act_emb, ctx_len, n_preds
        )
        # pred_loss — среднее по всем предсказаниям окна (у C — 15 членов с
        # мест действий, у D — 3 члена базовой модели плюс 15 с мест). Именно
        # среднее, а не сумма: так масштаб потери и её баланс с SIGReg те же,
        # что у A, B и C
        err = (preds - tgts).pow(2).mean(dim=(0, 2))  # (R,) по предсказаниям
        output['pred_loss'] = err.mean()
        for d in depth.unique().tolist():
            name = 'pred_loss_ctx' if d == 0 else f'pred_loss_k{d}'
            output[name] = err[depth == d].mean()
    else:
        ctx_emb = emb[:, :ctx_len]
        ctx_act = act_emb[:, :ctx_len]

        tgt_emb = emb[:, n_preds:]  # label
        pred_emb = self.model.predict(ctx_emb, ctx_act)  # pred

        # LeWM loss
        output['pred_loss'] = (pred_emb - tgt_emb).pow(2).mean()
    output['sigreg_loss'] = self.sigreg(emb.transpose(0, 1))
    output['loss'] = output['pred_loss'] + lambd * output['sigreg_loss']

    losses_dict = {
        f'{stage}/{k}': v.detach() for k, v in output.items() if 'loss' in k
    }
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output


def make_trackio_logger(options):
    """TrackioLogger из stable-pretraining с рабочим режимом своего сервера.

    В spt 0.1.8 режим server_url собран вокруг gradio_client, которого trackio
    0.45 уже не ставит, и не передаёт серверу write-токен: запись падает.
    Поэтому адрес сервера (из конфига или TRACKIO_SERVER_URL) отдаём самому
    trackio.init — он берёт токен из TRACKIO_WRITE_TOKEN, а при недоступном
    сервере копит метрики локально и дошлёт их позже, обучение не падает.
    """
    from stable_pretraining.loggers.trackio import TrackioLogger

    options = dict(options)
    server_url = options.pop('server_url', None) or os.environ.get(
        'TRACKIO_SERVER_URL'
    )
    logger = TrackioLogger(**options)
    if server_url:
        logger._server_url = None
        logger._trackio_kwargs['server_url'] = server_url
        # private и embed относятся к Space на Hugging Face
        logger._trackio_kwargs.pop('private', None)
    return logger


@hydra.main(version_base=None, config_path='./config', config_name='lewm')
def run(cfg):
    # Веса модели создаются раньше, чем spt.Manager сеет глобальный генератор,
    # поэтому сеем здесь. До 16.11.2026 этого не было: инициализация у всех
    # прошлых прогонов не была зафиксирована.
    pl.seed_everything(cfg.seed, workers=True)

    #########################
    ##       dataset       ##
    #########################

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop('name')
    cache_dir = os.environ.get('LOCAL_DATASET_DIR', None)
    print(
        f'Loading dataset "{dataset_name}" from {"local cache: " + cache_dir if cache_dir else "default location"}'
    )
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )
    # Кадры остаются uint8 вплоть до GPU, где их обрабатывает img_preprocessor;
    # в загрузчике нормализуются только числовые колонки
    img_preprocessor = get_img_preprocessor(cfg.img_size)

    transforms = []

    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith('pixels'):
                continue

            normalizer = get_column_normalizer(dataset, col, col)
            # Нормализатор для действий и других колонок, кроме пикселей. !!! Перед разделением на train/val
            transforms.append(normalizer)

        cfg.model.action_encoder.input_dim = (
            cfg.data.dataset.frameskip * dataset.get_dim('action') # Конкатенация действий frame skip * размерность действия
        )

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    # Разбиение — от split_seed, всё остальное — от seed прогона (см. lewm.yaml).
    # До 16.11.2026 оба брались из одного генератора от seed.
    train_eps, val_eps, test_eps = split_episodes(
        dataset,
        [cfg.train_split, cfg.val_split, cfg.test_split],
        generator=torch.Generator().manual_seed(cfg.split_seed),
    )
    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set = windows_of(dataset, train_eps, generator=rnd_gen)
    val_set = windows_of(dataset, val_eps, generator=rnd_gen)
    # Тестовые эпизоды в обучении не участвуют вовсе: на них eval_wm.py
    # считает success rate, поэтому список сохраняем рядом с чекпойнтами
    ckpt_dir = Path(
        swm.data.utils.get_cache_dir(sub_folder='checkpoints'),
        cfg.output_model_name,
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(ckpt_dir / 'split.json', 'w') as f:
        json.dump(
            {
                'train': train_eps.tolist(),
                'val': val_eps.tolist(),
                'test': test_eps.tolist(),
            },
            f,
        )
    print(
        f'Эпизодов: обучение {len(train_eps)}, валидация {len(val_eps)}, '
        f'тест {len(test_eps)}; окон: обучение {len(train_set)}, '
        f'валидация {len(val_set)}'
    )

    train = torch.utils.data.DataLoader(
        train_set,
        **cfg.loader,
        generator=rnd_gen,
    )
    val_cfg = {**cfg.loader}
    val_cfg['shuffle'] = False
    val_cfg['drop_last'] = False
    val = torch.utils.data.DataLoader(val_set, **val_cfg)

    ##############################
    ##       model / optim      ##
    ##############################

    world_model = hydra.utils.instantiate(cfg.model) # На выходе nn.Module с предиктором и энкодером
    if cfg.get('encoder_grad_ckpt', False):
        # Окна из 8 кадров удваивают активации энкодера; checkpointing
        # пересчитывает их на обратном проходе. Математика та же, батч и
        # гиперпараметры не меняются, цена — около трети времени шага
        world_model.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False}
        )

    total_steps = cfg.trainer.max_epochs * len(train)
    optimizers = {
        'model_opt': {
            'modules': 'model',
            'optimizer': dict(cfg.optimizer),
            'scheduler': {
                'type': 'LinearWarmupCosineAnnealingLR',
                'warmup_steps': max(1, int(0.01 * total_steps)),
                'max_steps': total_steps,
            },
            'interval': 'step', # Собственный патч для оптимизатора, чтобы scheduler работал на шаге, а не на эпохе
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(
            lejepa_forward, cfg=cfg, img_preprocessor=img_preprocessor
        ),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get('subdir') or ''
    run_dir = Path(
        swm.data.utils.get_cache_dir(sub_folder='checkpoints'), run_id
    )

    # CSV-логгер stable-pretraining добавляет сам, здесь только внешние трекеры.
    loggers = []
    if cfg.wandb.enabled:
        loggers.append(WandbLogger(**cfg.wandb.config))
    if cfg.get('trackio', {}).get('enabled', False):
        loggers.append(make_trackio_logger(cfg.trackio.config))
    for lgr in loggers:
        lgr.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
    logger = loggers or None

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / 'config.yaml', 'w') as f:
        OmegaConf.save(cfg, f)

    save_ckpt_callback = SaveCkptCallback(
        run_name=cfg.output_model_name,
        cfg=cfg.model,
        epoch_interval=1,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[save_ckpt_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    ckpt_path = run_dir / f'{cfg.output_model_name}_weights.ckpt'
    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        seed=cfg.seed,
        ckpt_path=ckpt_path if ckpt_path.exists() else None,
    )

    manager() # Один этап обучения. Внутри manager() вызывается trainer.fit(module, data), где module.forward = lejepa_forward
    return


if __name__ == '__main__':
    run()
