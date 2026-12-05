"""Ученик для CEM: сеть, которая по латентам кадра и цели сразу выдаёт план.

Обучается дистилляцией CEM-учителя (``scripts/train/cem_student.py``). В
планировании её план становится стартовым средним CEM: решатели берут его у
объекта стоимости через ``get_action`` (``prepare_init_action`` в
``planning/solver/utils.py``), а без него начинают с нулевого плана.
"""

import torch
from torch import nn

from stable_worldmodel.planning.evaluator import ShootingCostEvaluator


class PlanStudent(nn.Module):
    """MLP: латенты текущего кадра и цели -> план ``(horizon, action_dim)``.

    План — в нормированных действиях, тех же, в которых ищет CEM.
    """

    def __init__(self, emb_dim=192, horizon=5, action_dim=10, hidden=512):
        super().__init__()
        self.plan_shape = (horizon, action_dim)
        self.net = nn.Sequential(
            nn.Linear(2 * emb_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, horizon * action_dim),
        )

    def forward(self, emb, goal_emb):
        plan = self.net(torch.cat([emb, goal_emb], dim=-1))
        return plan.unflatten(-1, self.plan_shape)


class StudentPriorCost(ShootingCostEvaluator):
    """Стоимость world model, отдающая решателю план ученика как стартовый."""

    def __init__(self, model, objective, student, **kwargs):
        super().__init__(model, objective, **kwargs)
        self.student = student

    def get_action(self, info, horizon=1, prefix_actions=None):
        # префикс бывает только при тёплом старте, а он выключен, пока план
        # исполняется целиком (receding_horizon == horizon)
        assert prefix_actions is None, 'тёплый старт с префиксом не поддержан'
        device = next(self.student.parameters()).device
        emb = self.model.encode({'pixels': info['pixels'][:, -1:].to(device)})
        # последний кадр цели — тот, с которым сравнивает GoalMSE
        goal = self.model.encode({'pixels': info['goal'][:, -1:].to(device)})
        plan = self.student(emb['emb'][:, 0], goal['emb'][:, 0])
        # короткий план решатель молча дополнил бы нулями
        assert plan.shape[1] >= horizon, 'план ученика короче горизонта'
        return plan[:, :horizon]
