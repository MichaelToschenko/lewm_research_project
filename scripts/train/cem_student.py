"""Ученик для CEM: дистилляция поиска LeWM в сеть, дающую план за один проход.

Шаг 1, один раз (кэш ``data.cache``): кортежи «кадр t, цель t + k» из эпизодов
train и val разбиения, лежащего рядом с чекпойнтом world model. Для каждого —
латенты кадра и цели, план эксперта (действия записи t..t+24) и учитель:
кандидаты CEM со своими стоимостями на итерациях ``teacher.snapshots``.
Контекст учителя — один кадр, как у ученика и в первом планировании эпизода.

Шаг 2 — обучение ученика:
    L = α · MSE(план, план эксперта) + (1 − α) · MSE(план, цель учителя),
где цель учителя — среднее кандидатов с весами softmax(−стоимость / (τ · std)).
τ = 0 даёт лучший план учителя (жёсткая цель), чем больше τ, тем мягче цель.
"""

import json
import math

import gymnasium as gym
import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

import stable_worldmodel as swm
from stable_worldmodel.planning.solver.callbacks import Callback

# план — 5 блоков по 5 шагов среды, как в scripts/plan/config/pusht.yaml
PLAN = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5)


class Snapshots(Callback):
    """Кандидаты CEM и их стоимости на выбранных итерациях — данные учителя."""

    def __init__(self, iters):
        super().__init__()
        self.iters = set(iters)

    def compute(self, step, candidates, costs, **_):
        if step + 1 in self.iters:
            return candidates.half().cpu(), costs.cpu()


def sample_tuples(ds, episodes, n, k_min, k_max, rng):
    """Случайные (эпизод, t, k), у которых кадр t + k есть в эпизоде."""
    ep = rng.choice(episodes, size=4 * n)
    k = rng.integers(k_min, k_max + 1, size=4 * n)
    room = ds.lengths[ep] - k
    ep, k, room = ep[room > 0][:n], k[room > 0][:n], room[room > 0][:n]
    assert len(ep) == n, 'мало эпизодов нужной длины'
    return ep, rng.integers(0, room), k


@torch.no_grad()
def collect(cfg, model, ds, episodes, n, rng):
    """Латенты кадра и цели, план эксперта и снимки учителя для n кортежей."""
    assert cfg.data.k_min >= PLAN.horizon * PLAN.action_block
    ep, t, k = sample_tuples(
        ds, episodes, n, cfg.data.k_min, cfg.data.k_max, rng
    )

    # действия нормируются так же, как для CEM в scripts/plan/eval_wm.py
    actions = ds.get_col_data('action')
    actions = preprocessing.StandardScaler().fit(actions).transform(actions)
    steps = np.arange(PLAN.horizon * PLAN.action_block)
    expert = actions[ds.offsets[ep][:, None] + t[:, None] + steps]

    norm = transforms.Compose(
        [
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        ]
    )

    def frames(ep, step):
        """Кадры (B, 1, C, H, W): один кадр контекста, как у ученика."""
        chunk = ds.load_chunk(ep, step, step + 1)
        return norm(torch.cat([c['pixels'] for c in chunk]))[:, None].cuda()

    snapshots = Snapshots(cfg.teacher.snapshots)
    solver = swm.planning.CEMSolver(
        swm.planning.ShootingCostEvaluator(model, swm.planning.GoalMSE()),
        batch_size=cfg.teacher.batch_size,
        num_samples=cfg.teacher.num_samples,
        topk=cfg.teacher.topk,
        var_scale=cfg.teacher.var_scale,
        n_steps=max(cfg.teacher.snapshots),
        device='cuda',
        seed=cfg.seed,
        callbacks=[snapshots],
    )
    bs = cfg.teacher.batch_size
    action_space = gym.spaces.Box(-1, 1, (bs, actions.shape[1]))
    solver.configure(action_space=action_space, n_envs=bs, config=PLAN)

    out = {'emb': [], 'goal_emb': [], 'cand': [], 'cost': []}
    for i in range(0, n, bs):
        b = slice(i, i + bs)
        x, g = frames(ep[b], t[b]), frames(ep[b], t[b] + k[b])
        # ключ action нужен кодированию цели (flat_goal_encode его убирает),
        # значение перезапишет rollout
        info = {
            'pixels': x,
            'goal': g,
            'action': torch.zeros(len(x), 1, actions.shape[1]),
        }
        (snaps,) = solver.solve(info)['callbacks'][snapshots.output_key]
        out['emb'].append(model.encode({'pixels': x})['emb'][:, 0].cpu())
        out['goal_emb'].append(model.encode({'pixels': g})['emb'][:, 0].cpu())
        out['cand'].append(torch.stack([c for c, _ in snaps], dim=1))
        out['cost'].append(torch.stack([c for _, c in snaps], dim=1))
        print(f'[teacher] {i + len(x)}/{n}', flush=True)

    out = {key: torch.cat(v) for key, v in out.items()}
    out['expert'] = torch.as_tensor(expert, dtype=torch.float32).reshape(
        n, PLAN.horizon, -1
    )
    out['tuples'] = torch.as_tensor(np.stack([ep, t, k], axis=1))
    return out


def teacher_target(cand, cost, tau):
    """Среднее кандидатов с весами softmax(−cost / (τ · std)).

    τ = 0 — лучший кандидат.
    """
    if tau == 0:
        return cand[torch.arange(len(cand)), cost.argmin(1)]
    w = torch.softmax(-cost / (tau * cost.std(1, keepdim=True)), dim=1)
    return torch.einsum('ns,nshd->nhd', w, cand)


@hydra.main(
    version_base=None, config_path='./config', config_name='cem_student'
)
def run(cfg):
    checkpoints = swm.data.utils.get_cache_dir(sub_folder='checkpoints')
    cache = swm.data.utils.get_cache_dir() / cfg.data.cache
    # настройки, с которыми собран кэш: при чтении должны совпасть
    source = OmegaConf.to_container(cfg, resolve=True)
    keys = ('world_model', 'dataset_name', 'seed', 'data', 'teacher')
    source = {key: source[key] for key in keys}

    if not cache.exists():
        model = swm.wm.utils.load_pretrained(cfg.world_model)
        model = model.cuda().eval().requires_grad_(False)
        ds = swm.data.load_dataset(cfg.dataset_name, keys_to_cache=['action'])
        split = json.loads(
            (checkpoints / cfg.world_model).with_name('split.json').read_text()
        )
        rng = np.random.default_rng(cfg.seed)
        data = {
            part: collect(
                cfg, model, ds, split[part], cfg.data[f'n_{part}'], rng
            )
            for part in ('train', 'val')
        }
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'source': source, **data}, cache)
    data = torch.load(cache)
    assert data.pop('source') == source, f'{cache}: другие настройки сбора'

    # цели: план эксперта и цель учителя выбранной силы и температуры;
    # снимки в кэше идут по возрастанию итерации
    snap = sorted(set(cfg.teacher.snapshots)).index(cfg.loss.teacher_iters)
    for d in data.values():
        d['teacher'] = teacher_target(
            d['cand'][:, snap].float(), d['cost'][:, snap], cfg.loss.tau
        )
        for key in ('emb', 'goal_emb', 'expert', 'teacher'):
            d[key] = d[key].cuda()

    torch.manual_seed(cfg.seed)
    tr, va = data['train'], data['val']
    arch = {
        '_target_': 'stable_worldmodel.planning.PlanStudent',
        'emb_dim': tr['emb'].shape[1],
        'horizon': PLAN.horizon,
        'action_dim': tr['expert'].shape[2],
    }
    student = hydra.utils.instantiate(arch).cuda()
    opt = torch.optim.AdamW(
        student.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    bs, n_train = cfg.train.batch_size, len(tr['emb'])
    n_steps = cfg.train.epochs * math.ceil(n_train / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    mse = torch.nn.functional.mse_loss
    alpha = cfg.loss.alpha

    def losses(d, idx=slice(None)):
        plan = student(d['emb'][idx], d['goal_emb'][idx])
        return mse(plan, d['expert'][idx]), mse(plan, d['teacher'][idx])

    log = []
    for epoch in range(cfg.train.epochs):
        student.train()
        for idx in torch.randperm(n_train, device='cuda').split(bs):
            expert_loss, teacher_loss = losses(tr, idx)
            loss = alpha * expert_loss + (1 - alpha) * teacher_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        student.eval()
        with torch.no_grad():
            val = [v.item() for v in losses(va)]
        log.append(
            {
                'epoch': epoch + 1,
                'val_expert_mse': val[0],
                'val_teacher_mse': val[1],
            }
        )
        print(log[-1], flush=True)

    swm.wm.utils.save_pretrained(
        student, cfg.output_model_name, config=arch, filename='student.pt'
    )
    out = checkpoints / cfg.output_model_name
    (out / 'train_log.json').write_text(
        json.dumps(
            {'config': OmegaConf.to_container(cfg), 'log': log}, indent=1
        )
    )
    print(f'[student] saved to {out / "student.pt"}')


if __name__ == '__main__':
    run()
