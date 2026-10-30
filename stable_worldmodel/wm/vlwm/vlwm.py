"""VLWM with variable-length action conditioning and fixed-k rollout."""

import torch
from torch import nn


class VLWM(nn.Module):
    """Shared visual encoder and causal action-token dynamics predictor.

    ``predict`` forecasts one endpoint conditioned on k future action blocks.
    ``rollout`` partitions the candidate horizon into fixed-size chunks and
    clips the last chunk. All causal prefix readouts are retained so the SWM
    dense trajectory contract and consecutive-frame history remain valid.
    There is no recursion *within* a chunk. This history convention is an
    explicit implementation choice: the paper does not specify how to retain
    an L-frame context after a multi-step jump.
    """

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
        chunk_size=5,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector if projector is not None else nn.Identity()
        self.pred_proj = pred_proj if pred_proj is not None else nn.Identity()
        if not 1 <= chunk_size <= predictor.max_actions:
            raise ValueError('chunk_size must be in 1..predictor.max_actions')
        self.chunk_size = chunk_size

    def encode(self, info):
        """Encode pixels (B,T,C,H,W), and optional blocked actions (B,T,A)."""
        pixels = info['pixels']
        batch, time = pixels.shape[:2]
        parameter = next(self.encoder.parameters(), None)
        if parameter is not None:
            pixels = pixels.to(parameter.dtype)
        output = self.encoder(
            pixels.flatten(0, 1), interpolate_pos_encoding=True
        )
        emb = self.projector(output.last_hidden_state[:, 0])
        info['emb'] = emb.reshape(batch, time, -1)
        if 'action' in info:
            info['act_emb'] = self.action_encoder(info['action'])
        return info

    def predict(self, emb, act_emb, num_states=None, all_actions=False):
        """Return (B,D), or all k causal future readouts as (B,k,D).

        For ``blocked`` layout act_emb holds only future actions. For
        ``interleaved`` it also includes the L-1 executed history blocks.
        """
        preds = self.predictor(
            emb, act_emb, num_states=num_states, all_actions=all_actions
        )
        shape = preds.shape
        return self.pred_proj(preds.reshape(-1, shape[-1])).reshape(shape)

    def training_predictions(
        self, emb, act_emb, horizon, detach_target=True, all_actions=False
    ):
        """Endpoint loss pairs for contexts of length 1..L, as in SWM LeWM.

        One k is shared across the minibatch. Context n uses actions leaving
        frames n-1..n+k-2 and target frame n+k-1; later frames/actions are
        excluded. By default only the endpoint is returned, (B,L,D).
        With all_actions=True all causal prefixes are returned as (B,L*k,D),
        so the caller can match LeWM cell C's loss on every future state.
        All readouts share one pred_proj call and BatchNorm batch.
        """
        batch, time, dim = emb.shape
        history = self.predictor.num_frames
        if not 1 <= horizon <= self.predictor.max_actions:
            raise ValueError('horizon must be in 1..predictor.max_actions')
        if time < history + horizon:
            raise ValueError('clip must contain history_size + horizon frames')
        if act_emb.size(1) < history - 1 + horizon:
            raise ValueError(
                'not enough action blocks for the requested target'
            )
        lengths = torch.arange(1, history + 1, device=emb.device)
        states = (
            emb[:, None, :history]
            .expand(batch, history, history, dim)
            .reshape(batch * history, history, dim)
        )
        if self.predictor.layout == 'blocked':
            indices = (
                lengths[:, None]
                - 1
                + torch.arange(horizon, device=emb.device)[None]
            )
            acts = act_emb[:, indices].reshape(batch * history, horizon, -1)
        else:
            acts = (
                act_emb[:, None, : history - 1 + horizon]
                .expand(
                    batch, history, history - 1 + horizon, act_emb.size(-1)
                )
                .reshape(batch * history, history - 1 + horizon, -1)
            )
        preds = self.predict(
            states,
            acts,
            num_states=lengths.repeat(batch),
            all_actions=all_actions,
        )
        if all_actions:
            indices = (
                lengths[:, None]
                + torch.arange(horizon, device=emb.device)[None]
            )
            targets = emb[:, indices].reshape(batch, history * horizon, dim)
        else:
            targets = emb[:, lengths + horizon - 1]
        if detach_target:
            targets = targets.detach()
        return preds.reshape(batch, -1, dim), targets

    def rollout(self, info, action_sequence, history_size=None):
        """Populate dense ``predicted_emb`` (B,S,H+T,D) for SWM planning.

        Inputs follow the Dynamics protocol: pixels (B,S,H,C,h,w), future
        actions (B,S,T,A), and action_history (B,S,H-1,A) when H > 1.
        Cached context embeddings in info['emb'] are supported. Gradients
        through the candidate actions are preserved for gradient solvers.
        """
        batch, samples, horizon, action_dim = action_sequence.shape
        history = info['pixels'].size(2)
        if history < 1:
            raise ValueError('at least one context frame is required')
        context_limit = (
            self.predictor.num_frames if history_size is None else history_size
        )
        if not 1 <= context_limit <= self.predictor.num_frames:
            raise ValueError('history_size exceeds the predictor context')
        if not 1 <= self.chunk_size <= self.predictor.max_actions:
            raise ValueError('chunk_size must be in 1..predictor.max_actions')
        past = info.get('action_history')
        if past is None:
            if history > 1:
                raise ValueError('action_history is required when H > 1')
            past = action_sequence.new_empty(batch, samples, 0, action_dim)
        if past.shape != (batch, samples, history - 1, action_dim):
            raise ValueError('action_history must have shape (B,S,H-1,A)')
        if 'emb' not in info:
            initial = self.encode({'pixels': info['pixels'][:, 0]})['emb']
            info['emb'] = initial.detach()[:, None].expand(
                batch, samples, history, -1
            )
        initial = info['emb'].reshape(batch * samples, history, -1)
        actions = self.action_encoder(
            torch.cat([past, action_sequence], dim=2).reshape(
                batch * samples, history - 1 + horizon, action_dim
            )
        )
        frames = list(initial.unbind(dim=1))
        for start in range(0, horizon, self.chunk_size):
            size = min(self.chunk_size, horizon - start)
            current = history - 1 + start
            length = min(len(frames), context_limit)
            context = torch.stack(frames[-length:], dim=1)
            first = (
                current
                if self.predictor.layout == 'blocked'
                else current - length + 1
            )
            acts = actions[:, first : current + size]
            preds = self.predict(context, acts, all_actions=True)
            frames.extend(preds.unbind(dim=1))
        info['predicted_emb'] = torch.stack(frames, dim=1).reshape(
            batch, samples, history + horizon, -1
        )
        return info


__all__ = ['VLWM']
