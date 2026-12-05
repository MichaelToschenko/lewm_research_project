"""Разбиение по демонстрациям для ученика CEM (docs/guides/cem_student.md).

pusht_expert_train.lance — 185 демонстраций по 101 эпизоду подряд (чистый и
100 повторов с шумом), демонстрация = эпизод // 101. Разбиение world model
делит эпизоды, поэтому у тестового эпизода около 90 «братьев» в train, и
ученик, который учится на действиях эксперта, может вспомнить демонстрацию.
Здесь делятся демонстрации:

  train (111) — обучение ученика;
  select (28) — val-потеря ученика и выбор настроек;
  test (46)   — итог.

Ученик берёт кортежи из эпизодов train и val модели мира, старты оценки
(select, test) — только из её val и test. Модель мира — та, на которой
собран кэш учителя. Пишет папку <модель>_groups (split.json и ссылки на веса
и config.json модели) и кэш <кэш>_groups.pt — отфильтрованный общий кэш, тот
же сбор. Печатает переопределения для scripts/train/cem_student.py.

python scripts/research/cem_student_split.py cem_student/teacher.pt
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

import stable_worldmodel as swm

SEED, N_TEST, N_SELECT, GROUP = 20261205, 46, 28, 101
cache_name = Path(sys.argv[1])
ckpt = swm.data.utils.get_cache_dir(sub_folder='checkpoints')
cache_dir = swm.data.utils.get_cache_dir()
data = torch.load(cache_dir / cache_name)
source = data.pop('source')
wm = Path(source['world_model'])  # папка модели мира / файл весов

ds = swm.data.load_dataset('pusht_expert_train.lance')
n_groups, rest = divmod(len(ds.lengths), GROUP)
assert (n_groups, rest) == (185, 0)
lengths = np.asarray(ds.lengths).reshape(n_groups, GROUP)
assert (lengths == lengths[:, :1]).all(), 'в демонстрации эпизоды разной длины'

perm = np.random.default_rng(SEED).permutation(n_groups)
groups = {
    'test': sorted(perm[:N_TEST].tolist()),
    'select': sorted(perm[N_TEST : N_TEST + N_SELECT].tolist()),
    'train': sorted(perm[N_TEST + N_SELECT :].tolist()),
}
wm_split = json.loads((ckpt / wm.parent / 'split.json').read_text())


def of(episodes, part):
    return sorted(e for e in episodes if e // GROUP in groups[part])


split = {
    'train': of(wm_split['train'] + wm_split['val'], 'train'),
    'val': of(wm_split['train'] + wm_split['val'], 'select'),
    'select': of(wm_split['val'] + wm_split['test'], 'select'),
    'test': of(wm_split['val'] + wm_split['test'], 'test'),
    'groups': groups,
}
out = ckpt / f'{wm.parent}_groups'
out.mkdir(exist_ok=True)
(out / 'split.json').write_text(json.dumps(split))
for name in (wm.name, 'config.json'):
    if not (out / name).exists():
        (out / name).symlink_to(ckpt / wm.parent / name)

every = {
    key: torch.cat([data['train'][key], data['val'][key]])
    for key in data['train']
}
for part in ('train', 'val'):
    keep = np.isin(every['tuples'][:, 0].numpy(), split[part])
    data[part] = {key: v[torch.from_numpy(keep)] for key, v in every.items()}
source['world_model'] = f'{wm.parent}_groups/{wm.name}'
source['data'] |= {
    'cache': str(cache_name.with_stem(f'{cache_name.stem}_groups')),
    'n_train': len(data['train']['tuples']),
    'n_val': len(data['val']['tuples']),
}
torch.save({'source': source, **data}, cache_dir / source['data']['cache'])

print('демонстрации', {k: len(v) for k, v in groups.items()})
print('эпизоды', {k: len(v) for k, v in split.items() if k != 'groups'})
print(
    'для cem_student.py:'
    f' world_model={source["world_model"]}'
    f' data.cache={source["data"]["cache"]}'
    f' data.n_train={source["data"]["n_train"]}'
    f' data.n_val={source["data"]["n_val"]}'
)
