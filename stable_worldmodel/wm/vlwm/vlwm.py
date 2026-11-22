"""VLWM with variable-length action conditioning and chunked planning."""

import math

import torch
from torch import nn


class VLWM(nn.Module):
    """Shared visual encoder and causal action-token dynamics predictor.

    ``predict`` forecasts one endpoint conditioned on k future action blocks.
    ``rollout`` partitions the candidate horizon using P1, P2 or P3 and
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
        planner='p1',
        max_chunk_size=5,
        planner_bias=1.0,
        planner_seed=3072,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector if projector is not None else nn.Identity()
        self.pred_proj = pred_proj if pred_proj is not None else nn.Identity()
        self.planner = planner.lower()
        if self.planner not in ('p1', 'p2', 'p3'):
            raise ValueError('planner must be p1, p2 or p3')
        learned_limit = min(5, predictor.max_actions)
        if (
            not isinstance(max_chunk_size, int)
            or not 1 <= max_chunk_size <= learned_limit
        ):
            raise ValueError(
                'max_chunk_size must be in 1..min(5, predictor.max_actions)'
            )
        if self.planner == 'p1' and (
            not isinstance(chunk_size, int)
            or not 1 <= chunk_size <= learned_limit
        ):
            raise ValueError(
                'chunk_size must be in 1..min(5, predictor.max_actions) for p1'
            )
        if not math.isfinite(planner_bias) or planner_bias < 0:
            raise ValueError('planner_bias must be finite and nonnegative')
        self.chunk_size = chunk_size
        self.max_chunk_size = max_chunk_size
        self.planner_bias = planner_bias
        self.planner_seed = planner_seed
        self._planner_generator = torch.Generator().manual_seed(planner_seed)

    def _chunk_sizes(self, horizon):
        """Choose one schedule per rollout, shared by all candidate plans.

        P3's position-dependent softmax and per-call sampling are our
        implementation choices; the paper does not specify these details.
        """
        if horizon < 0:
            raise ValueError('planning horizon must be nonnegative')
        sizes = []
        done = 0
        while done < horizon:
            if self.planner == 'p1':
                size = self.chunk_size
            elif self.planner == 'p2':
                size = int(
                    torch.randint(
                        1,
                        self.max_chunk_size + 1,
                        (),
                        generator=self._planner_generator,
                    )
                )
            else:
                candidates = torch.arange(
                    1, self.max_chunk_size + 1, dtype=torch.float64
                )
                logits = (
                    self.planner_bias
                    * (1 - 2 * done / horizon)
                    * (candidates - (self.max_chunk_size + 1) / 2)
                )
                size = (
                    int(
                        torch.multinomial(
                            logits.softmax(dim=0),
                            1,
                            generator=self._planner_generator,
                        )
                    )
                    + 1
                )
            size = min(size, horizon - done)
            sizes.append(size)
            done += size
        return sizes

    def encode(self, info):
        """Encode pixels (B,T,C,H,W), and optional action blocks (B,T,A)."""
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
        """Read an endpoint or all prefixes, including executed history actions."""
        preds = self.predictor(
            emb, act_emb, num_states=num_states, all_actions=all_actions
        )
        shape = preds.shape
        return self.pred_proj(preds.reshape(-1, shape[-1])).reshape(shape)

    def training_predictions(
        self, emb, act_emb, horizons, history_lengths=None
    ):
        """One endpoint per example, with attached targets and variable history.

        History uses the first n frames, as in SWM's prefix training. Row i
        reads the output after k_i future actions and targets frame n_i+k_i-1.
        Selection precedes pred_proj so unused readouts do not enter BatchNorm.
        """
        batch, time, _ = emb.shape
        history = self.predictor.num_frames
        horizons = torch.as_tensor(
            horizons, device=emb.device, dtype=torch.long
        ).expand(batch)
        if history_lengths is None:
            history_lengths = torch.full_like(horizons, history)
        else:
            history_lengths = torch.as_tensor(
                history_lengths, device=emb.device, dtype=torch.long
            ).expand(batch)
        if not (
            (horizons >= 1) & (horizons <= self.predictor.max_actions)
        ).all():
            raise ValueError('horizons must be in 1..max_actions')
        if not ((history_lengths >= 1) & (history_lengths <= history)).all():
            raise ValueError('history lengths must be in 1..num_frames')
        horizon = int(horizons.max())
        if time < history + horizon or act_emb.size(1) < history - 1 + horizon:
            raise ValueError(
                'clip must contain history_size + horizon frames and their actions'
            )
        outputs = self.predictor(
            emb[:, :history],
            act_emb[:, : history - 1 + horizon],
            num_states=history_lengths,
            all_actions=True,
        )
        rows = torch.arange(batch, device=emb.device)
        preds = self.pred_proj(outputs[rows, horizons - 1])
        targets = emb[rows, history_lengths + horizons - 1]
        return preds, targets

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
        start = 0
        for size in self._chunk_sizes(horizon):
            current = history - 1 + start
            length = min(len(frames), context_limit)
            context = torch.stack(frames[-length:], dim=1)
            first = current - length + 1
            acts = actions[:, first : current + size]
            preds = self.predict(context, acts, all_actions=True)
            frames.extend(preds.unbind(dim=1))
            start += size
        info['predicted_emb'] = torch.stack(frames, dim=1).reshape(
            batch, samples, history + horizon, -1
        )
        return info


__all__ = ['VLWM']
