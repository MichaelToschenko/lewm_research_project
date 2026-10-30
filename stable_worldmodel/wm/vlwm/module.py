"""Variable-length latent world model components.

The token predictor is shared with the action-token LeWM ablations. Its
``blocked`` layout implements Eq. (4) of arXiv:2606.21775v1.
"""

import math
from dataclasses import dataclass

import torch

from stable_worldmodel.wm.lewm.module import ActionTokenPredictor as Predictor


class LinearActionEncoder(torch.nn.Linear):
    """Appendix C action head, with SWM's input_dim/emb_dim config names."""

    def __init__(self, input_dim, emb_dim):
        super().__init__(input_dim, emb_dim)


@dataclass(frozen=True)
class HorizonCurriculum:
    """Cumulative-uniform curriculum, Eqs. (5)-(6), using zero-based steps.

    ``duration_steps`` is independent of the trainer's stopping limit. A
    stateless, step-seeded draw makes resumed training select the same k.
    Set ``enabled=False`` for uniform sampling from the full range, or set
    ``fixed_horizon`` for a fixed-k training ablation.
    """

    max_horizon: int
    duration_steps: int
    seed: int = 3072
    enabled: bool = True
    fixed_horizon: int | None = None

    def __post_init__(self):
        if self.max_horizon < 1 or self.duration_steps < 1:
            raise ValueError('max_horizon and duration_steps must be positive')
        if self.fixed_horizon is not None and not (
            1 <= self.fixed_horizon <= self.max_horizon
        ):
            raise ValueError('fixed_horizon must be in 1..max_horizon')

    def stage(self, step: int) -> int:
        if step < 0:
            raise ValueError('step must be nonnegative')
        if not self.enabled:
            return self.max_horizon
        return min(
            self.max_horizon,
            math.ceil(self.max_horizon * (step + 1) / self.duration_steps),
        )

    def sample(self, step: int) -> int:
        if self.fixed_horizon is not None:
            return self.fixed_horizon
        generator = torch.Generator().manual_seed(self.seed + step)
        return int(
            torch.randint(1, self.stage(step) + 1, (), generator=generator)
        )


__all__ = ['HorizonCurriculum', 'LinearActionEncoder', 'Predictor']
