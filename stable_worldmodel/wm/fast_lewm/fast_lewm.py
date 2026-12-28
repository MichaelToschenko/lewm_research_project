# Copyright (c) 2026 Yuntian Gao (MIT License, see stable_worldmodel/wm/fast_lewm/LICENSE).
"""Fast-LeWorldModel implementation (Gao & Xu, arXiv:2606.26217)."""

from __future__ import annotations

from collections.abc import Callable

import torch
from einops import rearrange
from torch import nn

_LEGACY_TO_MODERN_VIT = (
    ('.attention.attention.query.', '.attention.q_proj.'),
    ('.attention.attention.key.', '.attention.k_proj.'),
    ('.attention.attention.value.', '.attention.v_proj.'),
    ('.attention.output.dense.', '.attention.o_proj.'),
    ('.intermediate.dense.', '.mlp.fc1.'),
    ('.output.dense.', '.mlp.fc2.'),
)


def _remap_vit_encoder_keys(
    state_dict: dict[str, torch.Tensor],
    prefix: str,
    modern_target: bool,
) -> None:
    """Remap ViT layer keys in-place across transformers 5.3 <-> 5.15+."""
    enc_prefix = f'{prefix}encoder.'
    old_root = f'{enc_prefix}encoder.layer.'
    new_root = f'{enc_prefix}layers.'

    if modern_target:
        to_move = [k for k in state_dict if k.startswith(old_root)]
        for k in to_move:
            tail = k[len(old_root) :]
            for old_s, new_s in _LEGACY_TO_MODERN_VIT:
                tail = tail.replace(old_s, new_s)
            state_dict[f'{new_root}{tail}'] = state_dict.pop(k)
    else:
        to_move = [k for k in state_dict if k.startswith(new_root)]
        for k in to_move:
            tail = k[len(new_root) :]
            for old_s, new_s in _LEGACY_TO_MODERN_VIT:
                tail = tail.replace(new_s, old_s)
            state_dict[f'{old_root}{tail}'] = state_dict.pop(k)


class FastLeWM(nn.Module):
    """Action-prefix parallel multi-step latent world model."""

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        action_encoder: nn.Module,
        projector: nn.Module | None = None,
        pred_proj: nn.Module | None = None,
        history_size: int = 1,
        action_frame_skip: int = 5,
        consistency_loss_weight: float = 0.0,
    ):
        super().__init__()
        if int(history_size) != 1:
            raise ValueError(
                f'FastLeWM fixes history_size == 1, got {history_size}'
            )
        if float(consistency_loss_weight) != 0.0:
            raise ValueError(
                'Canonical FastLeWM locks consistency_loss_weight == 0.0, '
                f'got {consistency_loss_weight}'
            )
        if int(action_frame_skip) < 1:
            raise ValueError(
                f'action_frame_skip must be >= 1, got {action_frame_skip}'
            )

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()
        self.history_size = 1
        self.action_frame_skip = int(action_frame_skip)
        self.consistency_loss_weight = 0.0
        self.action_num_blocks_per_step = None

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

    @staticmethod
    def _initial_action_condition_latent(
        action: torch.Tensor, latent: torch.Tensor
    ) -> torch.Tensor:
        del action
        return latent[:, :1]

    def _action_encoder_impl(self) -> nn.Module:
        return getattr(self.action_encoder, 'impl', self.action_encoder)

    def _action_encoder_input_dim(self) -> int:
        enc = self._action_encoder_impl()
        return int(getattr(enc, 'input_dim', 0) or 0)

    def encode(self, info: dict) -> dict:
        """Encode observation frames and optional action prefixes."""
        enc_dtype = next(self.encoder.parameters()).dtype
        pixels = info['pixels'].to(enc_dtype)
        b = pixels.size(0)
        pixels = rearrange(pixels, 'b t ... -> (b t) ...')
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        pixels_emb = output.last_hidden_state[:, 0]
        emb = self.projector(pixels_emb)
        info['emb'] = rearrange(emb, '(b t) d -> b t d', b=b)

        if 'action' in info:
            cond = self._initial_action_condition_latent(
                info['action'], info['emb']
            )
            info['act_emb'] = self.action_encoder(info['action'], latent=cond)

        return info

    def predict(
        self, emb: torch.Tensor, act_emb: torch.Tensor
    ) -> torch.Tensor:
        """Predict next-state embeddings from anchor state and prefix tokens."""
        preds = self.predictor(emb, act_emb)
        if preds.dim() == 2:
            return self.pred_proj(preds)
        if preds.dim() == 3:
            b, t, _ = preds.shape
            preds = self.pred_proj(rearrange(preds, 'b t d -> (b t) d'))
            return rearrange(preds, '(b t) d -> b t d', b=b, t=t)
        raise ValueError(f'Unexpected predictor output rank: {preds.dim()}')

    @staticmethod
    def prediction_loss(
        pred_emb: torch.Tensor,
        target_emb: torch.Tensor,
        *,
        supervise_last_state_only: bool = False,
    ) -> torch.Tensor:
        """MSE prediction loss over all predicted horizons or terminal step."""
        if supervise_last_state_only:
            pred_emb = pred_emb[..., -1:, :]
            target_emb = target_emb[..., -1:, :]
        return (pred_emb - target_emb).pow(2).mean()

    def _prepare_z0_batch(
        self, z0: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        param_dtype = next(self.predictor.parameters()).dtype
        device = next(self.predictor.parameters()).device
        z = z0.to(device=device, dtype=param_dtype)
        if z.dim() == 1:
            z = z.view(1, 1, -1)
        elif z.dim() == 2:
            z = z.unsqueeze(1)
        elif z.dim() != 3 or z.size(1) != 1:
            raise ValueError(
                f'Expected z0 of shape (D,), (B, D), or (B, 1, D), got {tuple(z.shape)}'
            )
        if z.size(0) == 1 and batch_size > 1:
            z = z.expand(batch_size, 1, -1)
        elif z.size(0) != batch_size:
            raise ValueError(
                f'z0 batch size {z.size(0)} does not match plans batch {batch_size}'
            )
        return z

    def rollout_all(
        self, z0: torch.Tensor, blocks_norm: torch.Tensor
    ) -> torch.Tensor:
        """Roll out (B, H, action_dim) normalized blocks -> (B, H, D) fp32."""
        param_dtype = next(self.predictor.parameters()).dtype
        device = next(self.predictor.parameters()).device
        plans = (
            blocks_norm.to(dtype=param_dtype, device=device)
            if torch.is_tensor(blocks_norm)
            else torch.as_tensor(blocks_norm, dtype=param_dtype, device=device)
        )
        if plans.dim() != 3:
            raise ValueError(
                f'blocks_norm must be 3D (B, H, A), got {tuple(plans.shape)}'
            )
        z_start = self._prepare_z0_batch(z0, plans.size(0))
        act_emb = self.action_encoder(
            plans, return_last_only=False, latent=z_start
        )
        return self.predict(z_start, act_emb).float()

    def rollout_terminal(
        self, z0: torch.Tensor, blocks_norm: torch.Tensor
    ) -> torch.Tensor:
        """Roll out only the terminal horizon token c_H -> (B, D) fp32."""
        param_dtype = next(self.predictor.parameters()).dtype
        device = next(self.predictor.parameters()).device
        plans = (
            blocks_norm.to(dtype=param_dtype, device=device)
            if torch.is_tensor(blocks_norm)
            else torch.as_tensor(blocks_norm, dtype=param_dtype, device=device)
        )
        if plans.dim() != 3:
            raise ValueError(
                f'blocks_norm must be 3D (B, H, A), got {tuple(plans.shape)}'
            )
        z_start = self._prepare_z0_batch(z0, plans.size(0))
        act_last = self.action_encoder(
            plans, return_last_only=True, latent=z_start
        )
        return self.predict(z_start, act_last)[:, 0].float()

    @torch.inference_mode()
    def predict_grid_leaves(
        self,
        z0: torch.Tensor,
        blocks_norm_17: torch.Tensor,
        leaf_cost_fn: Callable[[torch.Tensor], torch.Tensor],
        chunk_size: int = 1 << 16,
        n_blocks: int = 5,
        cost_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Evaluate all k^n_blocks action-prefix leaves with KV-tree caching."""
        if n_blocks < 1:
            raise ValueError(f'n_blocks must be >= 1, got {n_blocks}')
        ae = self._action_encoder_impl()
        if ae.temporal_mixer_type != 'transformer':
            raise NotImplementedError(
                'predict_grid_leaves requires transformer ActionPrefixEmbedder'
            )

        device = next(self.predictor.parameters()).device
        param_dtype = ae.token_proj.weight.dtype
        blocks = torch.as_tensor(
            blocks_norm_17, dtype=param_dtype, device=device
        )
        if blocks.dim() != 2:
            raise ValueError(
                f'blocks_norm_17 must be (K, A), got {tuple(blocks.shape)}'
            )
        k = int(blocks.size(0))
        n_leaves = k**n_blocks
        leaf_costs = torch.empty(n_leaves, dtype=cost_dtype, device=device)

        z_anchor = self._prepare_z0_batch(z0, 1)  # (1, 1, D)
        act_base = ae.embed(ae.token_proj(blocks))  # (K, D)

        has_prefix = bool(ae.use_latent_condition)
        total_len = n_blocks + (1 if has_prefix else 0)
        pe = (
            ae._sinusoidal_pos_encoding(
                length=total_len,
                dim=ae.emb_dim,
                device=device,
                dtype=param_dtype,
            )
            if ae.use_positional_encoding
            else torch.zeros(
                (1, total_len, ae.emb_dim), device=device, dtype=param_dtype
            )
        )

        tm = ae.temporal_mixer
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None

        if has_prefix:
            if getattr(ae, 'use_learnable_latent_token', False):
                lat0 = ae.learnable_latent_token.to(param_dtype)
            else:
                lat0 = z_anchor[:, :1]
            x0 = tm.input_proj(ae.latent_proj(lat0) + pe[:, 0:1, :])
            kv_caches = []
            cur = x0
            for block in tm.layers:
                cur, kv = block.forward_step(cur, kv_cache=None)
                kv_caches.append(kv)

        # Expand interior prefix levels d = 0 .. n_blocks - 2.
        for depth in range(n_blocks - 1):
            pos_idx = depth + (1 if has_prefix else 0)
            tok_k = tm.input_proj(
                (act_base + pe[0, pos_idx : pos_idx + 1, :]).unsqueeze(1)
            )  # (K, 1, D)
            if kv_caches is None:
                cur = tok_k
                kv_caches = []
                for block in tm.layers:
                    cur, kv = block.forward_step(cur, kv_cache=None)
                    kv_caches.append(kv)
            else:
                n_parents = kv_caches[0][0].size(0)
                cur = tok_k.repeat(n_parents, 1, 1)
                next_caches = []
                for layer_idx, block in enumerate(tm.layers):
                    kp, vp = kv_caches[layer_idx]
                    parent_kv = (
                        kp.repeat_interleave(k, dim=0),
                        vp.repeat_interleave(k, dim=0),
                    )
                    cur, kv = block.forward_step(cur, kv_cache=parent_kv)
                    next_caches.append(kv)
                kv_caches = next_caches

        # Evaluate leaf level d = n_blocks - 1 in bounded chunks.
        pos_last = (n_blocks - 1) + (1 if has_prefix else 0)
        tok_last_k = tm.input_proj(
            (act_base + pe[0, pos_last : pos_last + 1, :]).unsqueeze(1)
        )  # (K, 1, D)

        if kv_caches is None:
            cur = tok_last_k
            for block in tm.layers:
                cur, _ = block.forward_step(cur, kv_cache=None)
            c_last = ae.out_norm(tm.output_proj(tm.norm(cur)))
            z_rep = z_anchor.expand(k, 1, -1)
            zn = self.predict(z_rep, c_last)[:, 0].float()
            leaf_costs[:] = leaf_cost_fn(zn).to(dtype=cost_dtype)
            return leaf_costs

        n_parents = kv_caches[0][0].size(0)
        step_parents = max(1, int(chunk_size) // k)
        for i0 in range(0, n_parents, step_parents):
            m = min(step_parents, n_parents - i0)
            cur = tok_last_k.repeat(m, 1, 1)
            for layer_idx, block in enumerate(tm.layers):
                kp, vp = kv_caches[layer_idx]
                parent_kv = (
                    kp[i0 : i0 + m].repeat_interleave(k, dim=0),
                    vp[i0 : i0 + m].repeat_interleave(k, dim=0),
                )
                cur, _ = block.forward_step(cur, kv_cache=parent_kv)
            c_last = ae.out_norm(tm.output_proj(tm.norm(cur)))
            z_rep = z_anchor.expand(m * k, 1, -1)
            zn = self.predict(z_rep, c_last)[:, 0].float()
            leaf_costs[i0 * k : (i0 + m) * k] = leaf_cost_fn(zn).to(
                dtype=cost_dtype
            )

        return leaf_costs

    def rollout(self, info: dict, action_sequence: torch.Tensor) -> dict:
        """Roll out candidate plans for ShootingCostEvaluator (`Dynamics`)."""
        assert 'pixels' in info, 'pixels not in info_dict'
        return_intermediate = bool(
            info.get('return_intermediate_latents', False)
        )
        b, s, rollout_steps, packed_action_dim = action_sequence.shape
        encoder_action_dim = self._action_encoder_input_dim()
        if (
            encoder_action_dim <= 0
            or packed_action_dim % encoder_action_dim != 0
        ):
            raise ValueError(
                'Action candidate dim must be divisible by '
                f'action_encoder.input_dim: packed={packed_action_dim}, '
                f'encoder={encoder_action_dim}.'
            )

        if 'emb' not in info:
            _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
            _init.pop('action', None)
            _init.pop('action_history', None)
            _init = self.encode(_init)
            info['emb'] = (
                _init['emb'].detach().unsqueeze(1).expand(b, s, -1, -1)
            )

        emb = rearrange(info['emb'], 'b s ... -> (b s) ...').clone()
        initial_emb = emb
        blocks_per_step = packed_action_dim // encoder_action_dim

        # Parallel multi-block path when PlanConfig supplies (B, S, H, 10)
        if blocks_per_step == 1:
            act_seq = rearrange(action_sequence, 'b s t a -> (b s) t a')
            act_emb = self.action_encoder(
                act_seq,
                return_last_only=False,
                latent=emb[:, -1:],
            )
            preds = self.predict(emb[:, -1:], act_emb)
            full = torch.cat([emb, preds], dim=1)
            info['predicted_emb'] = rearrange(
                full, '(b s) ... -> b s ...', b=b, s=s
            )
            if return_intermediate:
                info['predicted_emb_trajectory'] = info['predicted_emb']
            return info

        # Packed macro-step path when PlanConfig supplies (B, S, 1, 50)
        action_blocks = rearrange(
            action_sequence,
            'b s t (f a) -> (b s) t f a',
            f=blocks_per_step,
            a=encoder_action_dim,
        )
        intermediate_segments = [] if return_intermediate else None
        for t in range(rollout_steps):
            act_emb = self.action_encoder(
                action_blocks[:, t],
                return_last_only=not return_intermediate,
                latent=emb[:, -1:],
            )
            pred_all = self.predict(emb[:, -1:], act_emb)
            if intermediate_segments is not None:
                intermediate_segments.append(pred_all)
            emb = torch.cat([emb, pred_all[:, -1:]], dim=1)

        info['predicted_emb'] = rearrange(
            emb, '(b s) ... -> b s ...', b=b, s=s
        )
        if intermediate_segments is not None:
            dense = torch.cat([initial_emb, *intermediate_segments], dim=1)
            info['predicted_emb_trajectory'] = rearrange(
                dense, '(b s) ... -> b s ...', b=b, s=s
            )
        return info


__all__ = ['FastLeWM']
