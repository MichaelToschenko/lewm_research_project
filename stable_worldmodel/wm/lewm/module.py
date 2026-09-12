import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v


def modulate(x, shift, scale):
    """AdaLN-zero modulation"""
    return x * (1 + scale) + shift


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


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(
            dim, heads=heads, dim_head=dim_head, dropout=dropout
        )
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa)
        )
        x = x + gate_mlp * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return x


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
    """Standard Transformer with support for AdaLN-zero blocks"""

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
        block_class=Block,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])

        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.cond_proj = (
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
                block_class(hidden_dim, heads, dim_head, mlp_dim, dropout)
            )

    def forward(self, x, c=None):
        x = self.input_proj(x)

        if c is not None:
            c = self.cond_proj(c)

        for block in self.layers:
            x = block(x) if isinstance(block, Block) else block(x, c)
        x = self.norm(x)
        x = self.output_proj(x)
        return x


class Embedder(nn.Module):
    def __init__(
        self,
        input_dim=10,
        smoothed_dim=10,
        emb_dim=10,
        mlp_scale=4,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.smoothed_dim = smoothed_dim
        self.emb_dim = emb_dim
        self.mlp_scale = mlp_scale
        self.patch_embed = nn.Conv1d(
            input_dim, smoothed_dim, kernel_size=1, stride=1
        )
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x):
        """
        x: (B, T, D)
        """
        x = x.float()
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        x = self.embed(x)
        return x


class MLP(nn.Module):
    """Simple MLP with optional normalization and activation"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim=None,
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or input_dim
        norm_fn = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x):
        """
        x: (B*T, D)
        """
        return self.net(x)


class Predictor(nn.Module):
    """Autoregressive predictor for next-step embedding prediction."""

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
    ):
        super().__init__()
        self.num_frames = num_frames
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or input_dim
        self.depth = depth
        self.heads = heads
        self.dim_head = dim_head
        self.mlp_dim = mlp_dim
        self.emb_dropout = emb_dropout
        self.pos_embedding = nn.Parameter(
            torch.randn(1, num_frames, input_dim)
        )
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
            block_class=ConditionalBlock,
        )

    def forward(self, x, c):
        """
        x: (B, T, d)
        c: (B, T, act_dim)
        """
        T = x.size(1)
        x = x + self.pos_embedding[:, :T]
        x = self.dropout(x)
        x = self.transformer(x, c)
        return x


class ActionTokenPredictor(nn.Module):
    """Предиктор с действиями-токенами (VLWM, arXiv 2606.21775).

    В LeWM действие входит в каждый блок через AdaLN-модуляцию. Здесь оно
    становится обычным токеном последовательности. Статья описывает раскладку
    двумя несовместимыми способами, и поддержаны обе:

    ``layout='blocked'`` — буквально формула (4) со стр. 5::

        X = [s_{t-L+1}, ..., s_t, e_t, ..., e_{t+k-1}]

    Сначала L состояний, потом k действий, ведущих из t в t + k. Действия,
    приведшие к переходам внутри истории, в последовательность не входят,
    поэтому при k = 1 модель обусловлена ровно на одно действие — против трёх
    у LeWM, где AdaLN модулирует каждую позицию своим действием. Сравнение при
    такой раскладке меряет не механизм подачи, а объём поданной информации.

    ``layout='interleaved'`` — прочтение по введению (стр. 2), где сказано
    «interleaves action and state tokens within a single sequence»::

        X = [s_{t-L+1}, e_{t-L+1}, ..., s_{t-1}, e_{t-1}, s_t, e_t]

    Каждому состоянию сопоставлено выходящее из него действие, так что модель
    видит ту же историю действий, что и LeWM, и разница остаётся ровно в
    механизме подачи. Поддержан только k = 1: при k > 1 это уже не абляция
    обуславливания, а полный метод статьи.

    Общее для обеих раскладок: трансформер causal, без AdaLN; предсказание
    читается с выхода последнего токена; состояния и действия различаются
    обучаемыми аддитивными эмбеддингами типа; позиционный эмбеддинг один на
    всю последовательность.

    Число состояний в строке батча может быть меньше L: последовательности
    выравниваются по правому краю нулями, и при causal-внимании хвост на
    выход последнего настоящего токена не влияет.
    """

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
        layout='blocked',
    ):
        super().__init__()
        if layout not in ('blocked', 'interleaved'):
            raise ValueError(f'неизвестная раскладка: {layout}')
        if layout == 'interleaved' and max_actions != 1:
            raise ValueError(
                'чередующаяся раскладка поддержана только при k = 1, '
                f'а max_actions={max_actions}'
            )
        self.layout = layout
        self.num_frames = num_frames  # L — верхняя граница числа состояний
        self.max_actions = max_actions  # K_max — верхняя граница числа действий
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or input_dim
        self.depth = depth
        self.heads = heads
        self.dim_head = dim_head
        self.mlp_dim = mlp_dim
        self.emb_dropout = emb_dropout
        seq_len = (
            num_frames + max_actions
            if layout == 'blocked'
            else 2 * num_frames
        )
        self.pos_embedding = nn.Parameter(
            torch.randn(1, seq_len, input_dim)
        )
        # эмбеддинги типа токена: 0 — состояние, 1 — действие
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
            block_class=Block,
        )

    def _blocked(self, x, c, n, L, K, d, B):
        """Раскладка формулы (4): [состояния..., действия...]."""
        S = L + K
        pos = torch.arange(S, device=x.device)[None]  # (1, S)
        is_state = pos < n
        is_action = (pos >= n) & (pos < n + K)
        # состояние на позиции p — x[p], действие — c[p - n]; индексы вне
        # диапазона обрезаются, эти позиции всё равно затираются
        state_idx = pos.clamp(max=L - 1).expand(B, S)
        action_idx = (pos - n).clamp(0, K - 1)
        last = (n[:, 0] + K - 1).long()
        return S, is_state, is_action, state_idx, action_idx, last

    def _interleaved(self, x, c, n, L, K, d, B):
        """Чередование: [s_0, e_0, s_1, e_1, ...], k = 1."""
        S = 2 * L
        pos = torch.arange(S, device=x.device)[None]  # (1, S)
        live = pos < 2 * n
        is_state = live & (pos % 2 == 0)
        is_action = live & (pos % 2 == 1)
        # пара (состояние, действие) с индексом p // 2
        idx = (pos // 2).clamp(max=L - 1).expand(B, S)
        last = (2 * n[:, 0] - 1).long()
        return S, is_state, is_action, idx, idx.clamp(max=K - 1), last

    def forward(self, x, c, num_states=None):
        """
        x: (B, L, d) — состояния, в строке настоящие первые num_states
        c: (B, K, d) — эмбеддинги действий той же размерности, что состояния.
            При ``layout='interleaved'`` это по действию на состояние, K = L;
            при ``'blocked'`` — k будущих действий.
        num_states: (B,) — сколько состояний в строке настоящие; None = все L
        Возвращает (B, d) — предсказание с выхода последнего токена.
        """
        B, L, d = x.shape
        K = c.size(1)
        assert c.size(-1) == d, (
            f'эмбеддинг действия ({c.size(-1)}) должен совпадать по размерности '
            f'с эмбеддингом состояния ({d})'
        )
        assert L <= self.num_frames, (
            f'состояний {L} > {self.num_frames}: позиционных эмбеддингов не хватит'
        )
        if self.layout == 'blocked':
            assert K <= self.max_actions, (
                f'действий {K} > {self.max_actions}: '
                'позиционных эмбеддингов не хватит'
            )
        else:
            assert K == L, (
                f'при чередовании нужно по действию на состояние: '
                f'состояний {L}, действий {K}'
            )
        if num_states is None:
            num_states = x.new_full((B,), L, dtype=torch.long)
        n = num_states[:, None]  # (B, 1)

        build = self._blocked if self.layout == 'blocked' else self._interleaved
        S, is_state, is_action, state_idx, action_idx, last = build(
            x, c, n, L, K, d, B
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
        out = self.transformer(tokens)  # causal, см. Attention
        return out[torch.arange(B, device=x.device), last]
