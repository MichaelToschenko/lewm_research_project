"""Value-Guided JEPA world model (Destrade et al., arXiv:2601.00844)."""

from __future__ import annotations

import torch
from torch import nn

from stable_worldmodel.wm.fast_lewm.fast_lewm import _remap_vit_encoder_keys
from stable_worldmodel.wm.lewm.lewm import LeWM

from .iqe import IQEMaxMean


def _infer_embed_dim(
    projector: nn.Module,
    predictor: nn.Module,
    action_encoder: nn.Module,
    encoder: nn.Module,
    explicit: int | None,
) -> int:
    if explicit is not None:
        return int(explicit)
    for cand in (
        getattr(projector, 'output_dim', None),
        getattr(predictor, 'input_dim', None),
        getattr(predictor, 'output_dim', None),
        getattr(action_encoder, 'emb_dim', None),
        getattr(getattr(encoder, 'config', None), 'hidden_size', None),
    ):
        if cand is not None:
            return int(cand)
    return 192


class VGJEPA(LeWM):
    """LeWM backbone augmented with an IQL value / quasimetric latent cost."""

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        action_encoder: nn.Module,
        projector: nn.Module | None = None,
        pred_proj: nn.Module | None = None,
        distance_type: str = 'iqe',
        iqe_dim_per_component: int = 16,
        embed_dim: int | None = None,
        **kwargs,
    ):
        super().__init__(
            encoder=encoder,
            predictor=predictor,
            action_encoder=action_encoder,
            projector=projector,
            pred_proj=pred_proj,
            **kwargs,
        )
        dist = str(distance_type).lower()
        if dist not in ('iqe', 'l2'):
            raise ValueError(
                f"Unsupported distance_type='{distance_type}'. "
                "Expected 'iqe' or 'l2'."
            )
        self.distance_type = dist
        self.iqe_dim_per_component = int(iqe_dim_per_component)
        self.embed_dim = _infer_embed_dim(
            self.projector,
            self.predictor,
            self.action_encoder,
            self.encoder,
            embed_dim,
        )
        if self.distance_type == 'iqe':
            self.quasimetric: IQEMaxMean | None = IQEMaxMean(
                input_size=self.embed_dim,
                dim_per_component=self.iqe_dim_per_component,
            )
        else:
            self.quasimetric = None
        self._encoder_frozen = False

    @property
    def state_representation_frozen(self) -> bool:
        """Whether encoder, projector, and quasimetric are frozen in eval."""
        return self._encoder_frozen

    def _lock_state_representation_eval(self) -> None:
        self.encoder.eval()
        self.encoder.requires_grad_(False)
        self.projector.eval()
        self.projector.requires_grad_(False)
        if self.quasimetric is not None:
            self.quasimetric.eval()
            self.quasimetric.requires_grad_(False)

    def freeze_state_representation(self, frozen: bool = True) -> VGJEPA:
        """Freeze or unfreeze encoder, projector, and quasimetric in eval()."""
        self._encoder_frozen = bool(frozen)
        if self._encoder_frozen:
            self._lock_state_representation_eval()
        else:
            self.encoder.requires_grad_(True)
            self.projector.requires_grad_(True)
            if self.quasimetric is not None:
                self.quasimetric.requires_grad_(True)
            if self.training:
                self.encoder.train(True)
                self.projector.train(True)
                if self.quasimetric is not None:
                    self.quasimetric.train(True)
        return self

    def train(self, mode: bool = True) -> VGJEPA:
        """Keep frozen state representation locked in eval() during Stage 2."""
        super().train(mode)
        if getattr(self, '_encoder_frozen', False):
            self._lock_state_representation_eval()
        return self

    def encode(self, info: dict) -> dict:
        """Encode observations (and optional actions), guarding frozen eval."""
        if getattr(self, '_encoder_frozen', False) and (
            self.encoder.training or self.projector.training
        ):
            self._lock_state_representation_eval()
        return super().encode(info)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        modern = hasattr(self.encoder, 'layers') and not hasattr(
            self.encoder, 'encoder'
        )
        legacy = hasattr(self.encoder, 'encoder') and not hasattr(
            self.encoder, 'layers'
        )
        if modern or legacy:
            _remap_vit_encoder_keys(
                state_dict, prefix=prefix, modern_target=modern
            )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def latent_cost(
        self, z_source: torch.Tensor, z_target: torch.Tensor
    ) -> torch.Tensor:
        """Return fp32 directed latent distance d(z_source, z_target) >= 0."""
        with torch.amp.autocast(
            device_type=z_source.device.type, enabled=False
        ):
            zs = z_source.float()
            zt = z_target.float()
            if self.distance_type == 'iqe':
                assert self.quasimetric is not None
                return self.quasimetric(zs, zt)
            zb_s, zb_t = torch.broadcast_tensors(zs, zt)
            sq = (zb_s - zb_t).pow(2).sum(dim=-1)
            return torch.where(
                sq > 0.0,
                torch.sqrt(sq.clamp(min=1e-24)),
                torch.zeros_like(sq),
            )

    def value(
        self, z_source: torch.Tensor, z_target: torch.Tensor
    ) -> torch.Tensor:
        """Return fp32 state-goal value V(z_source, z_target) = -d <= 0."""
        return -self.latent_cost(z_source, z_target)


__all__ = ['VGJEPA']
