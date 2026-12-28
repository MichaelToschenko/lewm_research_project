"""Interval Quasimetric Embedding with MaxMean reduction (Wang & Isola, arXiv:2211.15120)."""

from __future__ import annotations

import torch
from torch import nn


def iqe_components(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Lebesgue measure of the union of intervals [x_{i,j}, max(x_{i,j}, y_{i,j})].

    Args:
        x: Source tensor of shape ``(..., num_components, dim_per_component)``.
        y: Target tensor broadcastable with ``x``.

    Returns:
        Component-wise directed distances of shape ``(..., num_components)``,
        all non-negative and zero when ``x == y``.
    """
    xf, yf = torch.broadcast_tensors(x, y)
    a_sort, idx = torch.sort(xf, dim=-1)
    b_sort = torch.gather(torch.maximum(xf, yf), dim=-1, index=idx)
    cum_b = torch.cummax(b_sort, dim=-1).values
    prev_b = torch.cat((a_sort[..., :1], cum_b[..., :-1]), dim=-1)
    return (cum_b - torch.maximum(a_sort, prev_b)).sum(dim=-1).clamp_min(0.0)


class IQEMaxMean(nn.Module):
    """IQE quasimetric with learnable MaxMean convex reduction."""

    def __init__(self, input_size: int = 192, dim_per_component: int = 16):
        super().__init__()
        if dim_per_component <= 0 or input_size <= 0:
            raise ValueError(
                f'input_size={input_size} and '
                f'dim_per_component={dim_per_component} must be positive.'
            )
        if input_size % dim_per_component != 0:
            raise ValueError(
                f'input_size={input_size} must be divisible by '
                f'dim_per_component={dim_per_component}.'
            )
        self.input_size = int(input_size)
        self.dim_per_component = int(dim_per_component)
        self.num_components = self.input_size // self.dim_per_component
        self.latent_2d_shape = (self.num_components, self.dim_per_component)
        self.raw_alpha = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.input_size or y.shape[-1] != self.input_size:
            raise ValueError(
                f'Expected last dimension {self.input_size}, '
                f'got x={tuple(x.shape)} and y={tuple(y.shape)}.'
            )
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float().unflatten(-1, self.latent_2d_shape)
            yf = y.float().unflatten(-1, self.latent_2d_shape)
            comps = iqe_components(xf, yf)
            alpha = self.raw_alpha.float().sigmoid()
            return torch.lerp(
                comps.mean(dim=-1), comps.max(dim=-1).values, alpha
            ).clamp_min(0.0)


__all__ = ['IQEMaxMean', 'iqe_components']
