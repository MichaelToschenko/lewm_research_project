"""VLWM with interleaved states and executed actions, then future actions.

This follows the paper's introduction rather than the blocked layout in Eq. (4).
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


class FeedForward(nn.Module):
    """FeedForward network used in Transformers"""

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    """Scaled dot-product attention with causal masking"""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x, causal=True):
        """
        x : (B, T, D)
        """
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(
            3, dim=-1
        )  # q, k, v: (B, heads, T, dim_head)
        q, k, v = (
            rearrange(t, 'b t (h d) -> b h t d', h=self.heads) for t in qkv
        )
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=drop, is_causal=causal
        )
        out = rearrange(out, 'b h t d -> b t (h d)')
        return self.to_out(out)


class Block(nn.Module):
    """Standard Transformer block"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(
            dim, heads=heads, dim_head=dim_head, dropout=dropout
        )
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(nn.Module):
    """Causal transformer with the standard SWM residual blocks."""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])

        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.output_proj = (
            nn.Linear(hidden_dim, output_dim)
            if hidden_dim != output_dim
            else nn.Identity()
        )

        for _ in range(depth):
            self.layers.append(
                Block(hidden_dim, heads, dim_head, mlp_dim, dropout)
            )

    def forward(self, x):
        x = self.input_proj(x)

        for block in self.layers:
            x = block(x)
        x = self.norm(x)
        x = self.output_proj(x)
        return x


class Predictor(nn.Module):
    """Interleaved action-token predictor with no dependencies on LeWM."""

    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        output_dim=None,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
        max_actions=1,
    ):
        super().__init__()
        self.num_frames = num_frames  # L: maximum number of history states
        self.max_actions = max_actions  # K: maximum number of future actions
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or input_dim
        self.depth = depth
        self.heads = heads
        self.dim_head = dim_head
        self.mlp_dim = mlp_dim
        self.emb_dropout = emb_dropout
        seq_len = 2 * num_frames - 1 + max_actions
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, input_dim))
        # Token types: 0 = state, 1 = action
        self.type_embedding = nn.Parameter(torch.randn(2, input_dim) * 0.02)
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            input_dim,
            hidden_dim,
            output_dim or input_dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
        )

    def _interleaved(self, x, c, n, L, K, d, B):
        """Build [s_0, e_0, ..., s_{n-1}, e_{n-1}, e_n, ..., e_{n+K-2}].

        c contains L - 1 + K actions starting at e_0. A row with n states
        has 2n - 1 + K live tokens. Before position 2n, even positions
        select state p // 2 and odd positions select action (p - 1) // 2;
        later positions select action p - n. Both action rules select
        e_{n-1} at position 2n - 1. Future action positions range from
        2n - 1 through 2n + K - 2.
        """
        S = 2 * L - 1 + K
        pos = torch.arange(S, device=x.device)[None]  # (1, S)
        live = pos < 2 * n - 1 + K
        is_state = live & (pos < 2 * n) & (pos % 2 == 0)
        is_action = live & ~is_state
        state_idx = (pos // 2).clamp(max=L - 1).expand(B, S)
        action_idx = torch.where(pos < 2 * n, (pos - 1) // 2, pos - n)
        action_idx = action_idx.clamp(0, c.size(1) - 1)
        future = 2 * n - 1 + torch.arange(K, device=x.device)[None]  # (B, K)
        return S, is_state, is_action, state_idx, action_idx, future

    def forward(self, x, c, num_states=None, all_actions=False):
        """Read future states from action positions in a causal sequence.

        x: (B,L,D), c: (B,L-1+K,D). num_states gives the live history
        length per row; unused states and tail tokens cannot affect readouts.
        Return (B,K,D) when all_actions is true, otherwise the K endpoint.
        """
        B, L, d = x.shape
        assert c.size(-1) == d, (
            f'action embedding dimension ({c.size(-1)}) must match '
            f'state embedding dimension ({d})'
        )
        assert L <= self.num_frames, (
            f'history length {L} exceeds positional embedding capacity '
            f'{self.num_frames}'
        )
        K = c.size(1) - (L - 1)
        if not 1 <= K <= self.max_actions:
            raise ValueError(
                'actions must contain L - 1 history and 1..K future blocks'
            )
        if num_states is None:
            num_states = x.new_full((B,), L, dtype=torch.long)
        if (
            num_states.shape != (B,)
            or not ((num_states >= 1) & (num_states <= L)).all()
        ):
            raise ValueError(
                'num_states must contain one length in 1..L per example'
            )
        n = num_states[:, None]  # (B, 1)

        S, is_state, is_action, state_idx, action_idx, future = (
            self._interleaved(x, c, n, L, K, d, B)
        )

        state_tok = x.gather(1, state_idx[..., None].expand(B, S, d))
        action_tok = c.gather(1, action_idx[..., None].expand(B, S, d))

        tokens = torch.where(
            is_state[..., None],
            state_tok + self.type_embedding[0],
            torch.where(
                is_action[..., None],
                action_tok + self.type_embedding[1],
                torch.zeros_like(state_tok),
            ),
        )
        tokens = tokens + self.pos_embedding[:, :S]
        tokens = self.dropout(tokens)
        out = self.transformer(tokens)  # Causal attention; see Attention.
        # Right padding cannot affect live tokens under causal attention,
        # so any of the K future action positions can be read independently.
        if all_actions:
            return out.gather(1, future[..., None].expand(B, K, out.size(-1)))
        return out[torch.arange(B, device=x.device), future[:, -1]]


@dataclass(frozen=True)
class HorizonCurriculum:
    """Cumulative-uniform horizon sampling, saturated after duration_steps."""

    max_horizon: int
    duration_steps: int
    seed: int = 3072

    def __post_init__(self):
        if self.max_horizon < 1 or self.duration_steps < 1:
            raise ValueError('max_horizon and duration_steps must be positive')

    def stage(self, step: int) -> int:
        if step < 0:
            raise ValueError('step must be nonnegative')
        return min(
            self.max_horizon,
            math.ceil(self.max_horizon * (step + 1) / self.duration_steps),
        )

    def sample(
        self, step: int, batch_size: int, draw_index: int = 0
    ) -> torch.Tensor:
        # Different validation batches draw independently at the same train step.
        generator = torch.Generator().manual_seed(
            self.seed + step + draw_index
        )
        return torch.randint(
            1, self.stage(step) + 1, (batch_size,), generator=generator
        )


def sample_history_lengths(batch_size, weights, device):
    """Allocate fixed batch proportions for histories 1..L, then shuffle rows."""
    weights = torch.as_tensor(weights, dtype=torch.float64)
    if (
        weights.ndim != 1
        or not len(weights)
        or (weights < 0).any()
        or not torch.isfinite(weights).all()
        or not torch.isclose(weights.sum(), weights.new_tensor(1.0))
    ):
        raise ValueError('history weights must be nonnegative and sum to one')
    exact = batch_size * weights
    counts = exact.floor().long()
    remaining = batch_size - int(counts.sum())
    counts[torch.argsort(exact - counts, descending=True)[:remaining]] += 1
    lengths = torch.repeat_interleave(
        torch.arange(1, len(weights) + 1), counts
    ).to(device)
    return lengths[torch.randperm(batch_size, device=device)]


__all__ = ['HorizonCurriculum', 'Predictor', 'sample_history_lengths']
