"""Two-Room benchmark oracles: GPU frame renderer, dataset reader, and 1-NN."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from scripts.research.tworoom import geometry as G
from stable_worldmodel.envs.two_room.env import TwoRoomEnv

EXACT_READ_BYTES = 256 << 20


@contextlib.contextmanager
def exact_conv(enabled: bool = True):
    """Disable cuDNN TF32 so Conv1d action encoding is batch-invariant."""
    old = torch.backends.cudnn.allow_tf32
    if enabled:
        torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = old


@contextlib.contextmanager
def tf32_matmul(enabled: bool = False):
    """Control CUDA matmul TF32 precision inside distance and tree kernels."""
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = bool(enabled)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


@contextlib.contextmanager
def fast_attention_t1(enabled: bool = True):
    """Bypass SDPA kernel overhead when query and key sequence length is 1."""
    if not enabled:
        yield
        return
    orig = F.scaled_dot_product_attention

    def _sdpa(
        q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, *a, **kw
    ):
        if (
            q.shape[-2] == 1
            and k.shape[-2] == 1
            and attn_mask is None
            and dropout_p == 0.0
            and not a
            and not kw
        ):
            return v
        return orig(q, k, v, attn_mask, dropout_p, is_causal, *a, **kw)

    F.scaled_dot_product_attention = _sdpa
    try:
        yield
    finally:
        F.scaled_dot_product_attention = orig


class GpuRenderer:
    """Bit-exact batch renderer matching TwoRoomEnv._render_frame."""

    WIN = 48

    def __init__(self, device: torch.device | str = 'cuda', chunk: int = 256):
        env = TwoRoomEnv()
        env.reset(seed=0)
        vs = env.variation_space
        h = w = env.IMG_SIZE
        bg = vs['background']['color'].value
        img = torch.empty((3, h, w), dtype=torch.uint8)
        for c in range(3):
            img[c].fill_(int(bg[c]))
        wall_mask, door_mask = env._wall_and_door_masks()
        door = vs['door']['color'].value
        wall = vs['wall']['color'].value
        if door_mask.any():
            for c in range(3):
                img[c, door_mask] = int(door[c])
        if wall_mask.any():
            for c in range(3):
                img[c, wall_mask] = int(wall[c])
        self.device = torch.device(device)
        self.chunk = int(chunk)
        self.h, self.w = h, w
        self.base_f = img.to(dtype=torch.float32, device=self.device)
        self.color = [float(int(x)) for x in vs['agent']['color'].value]
        self.color_t = torch.tensor(
            self.color, dtype=torch.float32, device=self.device
        )
        std = max(1e-6, float(vs['agent']['radius'].value.item()))
        self.den = torch.tensor(
            2.0 * std * std, dtype=torch.float32, device=self.device
        )
        self.gy = env.grid_y.to(self.device)
        self.gx = env.grid_x.to(self.device)

    @torch.no_grad()
    def render_chw(self, xy: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Render N positions (N, 2) into (N, 3, 224, 224) uint8 tensor."""
        if isinstance(xy, torch.Tensor):
            p = (
                xy.detach()
                .to(device=self.device, dtype=torch.float32)
                .reshape(-1, 2)
            )
        else:
            p = torch.as_tensor(
                np.asarray(xy, dtype=np.float32).reshape(-1, 2),
                device=self.device,
            )
        if len(p) and (p.min() < 0 or p.max() > self.w - 1):
            raise ValueError('Agent position outside [0, 223] frame bounds.')
        out = torch.empty(
            (len(p), 3, self.h, self.w), dtype=torch.uint8, device=self.device
        )
        for i in range(0, len(p), self.chunk):
            q = p[i : i + self.chunk]
            n = len(q)
            dx = self.gx - q[:, 0].view(n, 1, 1)
            dy = self.gy - q[:, 1].view(n, 1, 1)
            arg = (-(dx * dx + dy * dy)) / self.den
            win = (dx.abs() <= self.WIN) & (dy.abs() <= self.WIN)
            e = torch.zeros_like(arg)
            # Run exp on CPU in +/-48 px window to match CPU MKL rounding.
            e[win] = torch.exp(arg[win].cpu()).to(self.device)
            m = e.amax(dim=(1, 2), keepdim=True)
            a = torch.where(m > 0, e / m, e).clamp(0, 1)
            one_m_a = 1.0 - a
            for c in range(3):
                out[i : i + n, c] = (
                    self.base_f[c] * one_m_a + self.color[c] * a
                ).to(torch.uint8)
        return out

    def render_chw_ste(self, xy: torch.Tensor) -> torch.Tensor:
        """Render (N, 2) positions with uint8 forward and smooth STE backward."""
        xy_c = (
            xy.reshape(-1, 2)
            .to(device=self.device, dtype=torch.float32)
            .clamp(0.0, float(self.w - 1))
        )
        with torch.no_grad():
            img_u8 = self.render_chw(xy_c.detach())
        n_tot = xy_c.shape[0]
        if n_tot == 0:
            return img_u8.to(torch.float32)
        color_v = self.color_t.view(1, 3, 1, 1)
        base_v = self.base_f.unsqueeze(0)
        chunks = []
        for i in range(0, n_tot, self.chunk):
            q = xy_c[i : i + self.chunk]
            n = q.shape[0]
            dx = self.gx.unsqueeze(0) - q[:, 0].view(n, 1, 1)
            dy = self.gy.unsqueeze(0) - q[:, 1].view(n, 1, 1)
            e = torch.exp(-(dx * dx + dy * dy) / self.den)
            m = e.amax(dim=(1, 2), keepdim=True).clamp(min=1e-12)
            a = (e / m).clamp(0.0, 1.0).unsqueeze(1)
            chunks.append(base_v * (1.0 - a) + color_v * a)
        img_f32 = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        return img_u8.to(torch.float32) + (img_f32 - img_f32.detach())


class ActionScaler:
    """StandardScaler mapping env actions [-1, 1] <-> model normalized blocks."""

    def __init__(
        self, mean: np.ndarray | None = None, scale: np.ndarray | None = None
    ):
        self.mean = (
            np.zeros(2, dtype=np.float64)
            if mean is None
            else np.asarray(mean, dtype=np.float64)
        )
        self.scale = (
            np.ones(2, dtype=np.float64)
            if scale is None
            else np.asarray(scale, dtype=np.float64)
        )
        sc = StandardScaler()
        sc.mean_ = self.mean
        sc.scale_ = self.scale
        sc.var_ = self.scale**2
        sc.n_features_in_ = len(self.mean)
        sc.n_samples_seen_ = 1
        self._scaler = sc

    @classmethod
    def from_sources(
        cls,
        dataset_path: Path | None = None,
        ckpt_path: Path | None = None,
        mean: list[float] | None = None,
        scale: list[float] | None = None,
        cache_path: Path | None = None,
        require_stats: bool = False,
    ) -> ActionScaler:
        if mean is not None and scale is not None:
            return cls(mean, scale)
        if cache_path is not None and cache_path.exists():
            d = json.loads(cache_path.read_text())
            return cls(d['mean'], d['scale'])
        if ckpt_path is not None:
            stats_path = ckpt_path.parent / 'action_stats.json'
            if stats_path.exists():
                d = json.loads(stats_path.read_text())
                return cls(d['mean'], d['scale'])
        if dataset_path is not None:
            try:
                import hdf5plugin  # noqa: F401
            except ImportError:
                pass
            import h5py

            with h5py.File(dataset_path, 'r') as f:
                act = np.asarray(f['action'][:]).reshape(-1, 2)
            # Filter terminal-step NaN action rows before fitting statistics.
            valid = act[~np.isnan(act).any(axis=1)]
            sc = StandardScaler().fit(valid)
            inst = cls(sc.mean_, sc.scale_)
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(
                    json.dumps(
                        {
                            'mean': inst.mean.tolist(),
                            'scale': inst.scale.tolist(),
                        }
                    )
                    + '\n'
                )
            return inst
        if require_stats:
            raise ValueError(
                'Action statistics required: pass --dataset, --action-mean/--action-scale, or a cached stats file.'
            )
        return cls()

    def bounds_tensors(
        self,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        n_steps_per_block: int = 5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized [-1, 1] box bounds tiled to (2 * n_steps_per_block,)."""
        low2 = (-1.0 - self.mean) / self.scale
        high2 = (1.0 - self.mean) / self.scale
        low_block = np.tile(low2, int(n_steps_per_block))
        high_block = np.tile(high2, int(n_steps_per_block))
        return (
            torch.as_tensor(low_block, device=device, dtype=dtype),
            torch.as_tensor(high_block, device=device, dtype=dtype),
        )

    def zero_norm_block(
        self,
        device: torch.device | str,
        n_blocks: int = 5,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return env_to_norm(0) tiled to shape (n_blocks, 10)."""
        return torch.as_tensor(
            self.env_to_norm(
                np.zeros((1, n_blocks * 5, 2), dtype=np.float32),
                n_blocks=n_blocks,
            )[0],
            device=device,
            dtype=dtype,
        )

    def norm_to_env_tensor(self, plans_norm: torch.Tensor) -> torch.Tensor:
        """Differentiable norm -> env map preserving autograd."""
        n_steps_per_block = plans_norm.shape[-1] // 2
        out_shape = (
            *plans_norm.shape[:-2],
            plans_norm.shape[-2] * n_steps_per_block,
            2,
        )
        flat = plans_norm.float().reshape(*plans_norm.shape[:-2], -1, 2)
        mean_t = torch.as_tensor(
            self.mean, device=plans_norm.device, dtype=torch.float32
        )
        scale_t = torch.as_tensor(
            self.scale, device=plans_norm.device, dtype=torch.float32
        )
        return (flat * scale_t + mean_t).reshape(out_shape)

    def env_to_norm(
        self, plans_env: np.ndarray, n_blocks: int = 5
    ) -> np.ndarray:
        arr = np.asarray(plans_env, dtype=np.float64)
        single = arr.ndim == 2
        steps = n_blocks * 5
        arr = arr.reshape(-1, steps, 2)
        out = ((arr - self.mean) / self.scale).astype(np.float32)
        shaped = out.reshape(len(arr), n_blocks, 10)
        return shaped[0] if single else shaped

    def norm_to_env(self, plans_norm: torch.Tensor | np.ndarray) -> np.ndarray:
        arr = (
            plans_norm.detach().float().cpu().numpy()
            if isinstance(plans_norm, torch.Tensor)
            else np.asarray(plans_norm, dtype=np.float32)
        )
        single = arr.ndim == 2
        steps = arr.shape[-2] * (arr.shape[-1] // 2)
        flat = arr.reshape(-1, 2).astype(np.float32)
        out = self._scaler.inverse_transform(flat).astype(np.float32)
        shaped = out.reshape(-1, steps, 2)
        return shaped[0] if single else shaped

    def clip_norm(self, plans_norm: torch.Tensor) -> torch.Tensor:
        env_act = np.clip(self.norm_to_env(plans_norm), -1.0, 1.0)
        clipped = self.env_to_norm(env_act, n_blocks=plans_norm.shape[-2])
        return torch.as_tensor(clipped, device=plans_norm.device)


class TwoRoomFrames:
    """Lazy HDF5 frame reader for recorded start_row and goal_row observations."""

    def __init__(self, dataset_path: Path):
        try:
            import hdf5plugin  # noqa: F401
        except ImportError:
            pass
        import h5py

        self._file = h5py.File(dataset_path, 'r')
        self._pixels = self._file['pixels']

    def frame_chw(self, row_idx: int) -> np.ndarray:
        hwc = np.asarray(self._pixels[int(row_idx)], dtype=np.uint8)
        return np.ascontiguousarray(hwc.transpose(2, 0, 1))

    def close(self) -> None:
        self._file.close()


class Reference:
    """2 px free-space lattice 1-NN reader mapping latents (B, D) -> 2D coords."""

    def __init__(
        self,
        nodes: np.ndarray,
        latents: np.ndarray,
        device: torch.device,
        chunk_size: int = 4096,
        shortlist: int = 8,
        ckpt: str | None = None,
    ):
        self.nodes = np.asarray(nodes, dtype=np.float64)
        if len(self.nodes) == 0:
            raise ValueError('Reference lattice cannot be empty')
        lat = np.asarray(latents, dtype=np.float32)
        if len(lat) != len(self.nodes):
            raise ValueError(
                f'Reference length mismatch: {len(self.nodes)} vs {len(lat)}'
            )
        self.latents = torch.as_tensor(lat, device=device)
        self.norms = (self.latents * self.latents).sum(dim=1)
        self.chunk_size = int(chunk_size)
        self.exact_chunk = max(
            1,
            EXACT_READ_BYTES
            // max(1, len(self.nodes) * self.latents.shape[1] * 4),
        )
        self.shortlist = min(int(shortlist), len(self.nodes))
        self.ckpt = ckpt

    @classmethod
    def build(
        cls,
        lm,
        renderer: GpuRenderer,
        grid_step: float = 2.0,
        render_chunk: int = 2048,
    ) -> Reference:
        nodes = G.lattice_2px(grid_step)
        parts = []
        for i0 in range(0, len(nodes), render_chunk):
            chw = renderer.render_chw(nodes[i0 : i0 + render_chunk])
            parts.append(lm.encode_chw(chw).float().cpu().numpy())
        ckpt = str(lm.ckpt_path) if getattr(lm, 'ckpt_path', None) else None
        return cls(
            nodes, np.concatenate(parts, axis=0), device=lm.device, ckpt=ckpt
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + '.tmp.npz')
        payload = {'nodes': self.nodes, 'latents': self.latents.cpu().numpy()}
        if self.ckpt is not None:
            payload['ckpt'] = np.array(self.ckpt)
        np.savez(tmp, **payload)
        os.replace(tmp, path)

    @classmethod
    def load(
        cls,
        path: Path,
        device: torch.device,
        chunk_size: int = 4096,
        expect_ckpt: Path | None = None,
    ) -> Reference:
        z = np.load(path, allow_pickle=False)
        saved = None
        if 'ckpt' in z.files:
            saved = str(z['ckpt'])
        elif 'meta' in z.files:
            saved = json.loads(str(z['meta'])).get('ckpt')
        if (
            expect_ckpt is not None
            and saved is not None
            and Path(saved).resolve() != Path(expect_ckpt).resolve()
        ):
            raise ValueError(
                f'Reference {path} was built for {saved}, expected {expect_ckpt}'
            )
        return cls(
            z['nodes'],
            z['latents'],
            device=device,
            chunk_size=chunk_size,
            ckpt=saved,
        )

    @torch.no_grad()
    def nearest_idx_tensor(
        self, z: torch.Tensor, exact: bool = False
    ) -> torch.Tensor:
        z_f = (
            z.float()
            .to(self.latents.device)
            .reshape(-1, self.latents.shape[1])
        )
        out = torch.empty(
            len(z_f), dtype=torch.long, device=self.latents.device
        )
        if len(z_f) == 0:
            return out
        if exact or len(self.nodes) <= 64:
            step = self.exact_chunk
            for i0 in range(0, len(z_f), step):
                zi = z_f[i0 : i0 + step]
                de = (zi[:, None, :] - self.latents[None]).pow(2).sum(-1)
                out[i0 : i0 + len(zi)] = de.argmin(dim=1)
            return out

        with tf32_matmul(False):
            for i0 in range(0, len(z_f), self.chunk_size):
                zi = z_f[i0 : i0 + self.chunk_size]
                d = (
                    (zi * zi).sum(1, keepdim=True)
                    + self.norms[None]
                    - 2.0 * (zi @ self.latents.T)
                )
                cand = (
                    torch.topk(d, self.shortlist, dim=1, largest=False)
                    .indices.sort(dim=1)
                    .values
                )
                de = (zi[:, None, :] - self.latents[cand]).pow(2).sum(-1)
                out[i0 : i0 + len(zi)] = cand.gather(
                    1, de.argmin(1, keepdim=True)
                ).squeeze(1)
        return out

    def nearest_idx(self, z: torch.Tensor, exact: bool = True) -> np.ndarray:
        return self.nearest_idx_tensor(z, exact=exact).cpu().numpy()

    def predict_xy(self, z: torch.Tensor) -> np.ndarray:
        return self.nodes[self.nearest_idx(z, exact=True)]


def diff_step_pushout(
    pos: torch.Tensor,
    act: torch.Tensor,
    speed: float = G.SPEED,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Differentiable single-step Two-Room kinematics with wall pushout."""
    nxt = pos + act.clamp(-1.0, 1.0) * float(speed)
    x = nxt[..., 0].clamp(G.GEOM.lo, G.GEOM.hi)
    y = nxt[..., 1].clamp(G.GEOM.lo, G.GEOM.hi)
    r = float(G.GEOM.r)
    rr = float(G.GEOM.rr)
    for x0, x1, y0, y1 in G.GEOM.rects:
        qx = x.clamp(x0, x1)
        qy = y.clamp(y0, y1)
        dx = x - qx
        dy = y - qy
        d2 = dx * dx + dy * dy
        d = torch.sqrt(d2.clamp(min=eps))
        rx = qx + dx * (r / d)
        ry = qy + dy * (r / d)

        face_dists = torch.stack([x - x0, x1 - x, y - y0, y1 - y], dim=-1)
        face_idx = torch.argmin(face_dists, dim=-1)
        fx = torch.where(
            face_idx == 0,
            torch.full_like(x, x0 - r),
            torch.where(face_idx == 1, torch.full_like(x, x1 + r), x),
        )
        fy = torch.where(
            face_idx == 2,
            torch.full_like(y, y0 - r),
            torch.where(face_idx == 3, torch.full_like(y, y1 + r), y),
        )

        in_wall = d2 < rr
        outside_rect = d2 > eps
        x = torch.where(in_wall, torch.where(outside_rect, rx, fx), x)
        y = torch.where(in_wall, torch.where(outside_rect, ry, fy), y)

    x = x.clamp(G.GEOM.lo, G.GEOM.hi)
    y = y.clamp(G.GEOM.lo, G.GEOM.hi)
    return torch.stack([x, y], dim=-1)


def diff_rollout_pushout(
    pos0: torch.Tensor,
    actions: torch.Tensor,
    speed: float = G.SPEED,
) -> torch.Tensor:
    """Roll out actions (..., T, 2) from pos0 (..., 2) via diff_step_pushout."""
    cur = pos0.float()
    traj = [cur]
    for t in range(actions.shape[-2]):
        cur = diff_step_pushout(cur, actions[..., t, :], speed=speed)
        traj.append(cur)
    return torch.stack(traj, dim=-2)


def nn_dist2_fp32(
    z: torch.Tensor,
    ref_latents: torch.Tensor,
    ref_norms: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute clamped fp32 squared Euclidean distances to reference latents."""
    with tf32_matmul(False):
        z_f = z.float()
        ref_f = ref_latents.float()
        z_norm2 = (z_f * z_f).sum(dim=-1, keepdim=True)
        r_norm2 = (
            (ref_f * ref_f).sum(dim=-1)
            if ref_norms is None
            else ref_norms.float()
        )
        dist2 = (z_norm2 + r_norm2 - 2.0 * (z_f @ ref_f.T)).clamp(min=0.0)
    return dist2


def soft_knn_cost(
    z: torch.Tensor,
    ref_latents: torch.Tensor,
    ref_values: torch.Tensor,
    tau: float = 8.0,
    ref_norms: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable soft-kNN value cost and min squared distance."""
    dist2 = nn_dist2_fp32(z, ref_latents, ref_norms=ref_norms)
    weights = torch.softmax(-dist2 / float(tau), dim=-1)
    cost = (weights * ref_values.float()).sum(dim=-1)
    min_dist2 = dist2.min(dim=-1).values
    return cost, min_dist2


def build_steps_grid_2px(
    goal_eff: np.ndarray,
    device: torch.device | str,
    speed: float = G.SPEED,
    step: float = 2.0,
) -> torch.Tensor:
    """Precompute exact geodesic step counts on the full 92x92 2px lattice."""
    xs = np.arange(G.GEOM.lo, G.GEOM.hi + 1e-9, float(step))
    xx, yy = np.meshgrid(xs, xs, indexing='ij')
    pts = np.c_[xx.ravel(), yy.ravel()]
    vals = G.exact_steps_to_goal(pts, goal_eff, speed=speed)
    grid = torch.as_tensor(
        vals.reshape(len(xs), len(xs)), dtype=torch.float32, device=device
    )
    assert torch.isfinite(grid).all(), 'Non-finite entry in 2px steps grid.'
    return grid


def bilinear_2px_lookup(
    grid_2d: torch.Tensor,
    xy: torch.Tensor,
    lo: float = G.GEOM.lo,
    step: float = 2.0,
) -> torch.Tensor:
    """Pure-PyTorch 4-corner bilinear interpolation on a 2px lattice grid."""
    nx, ny = grid_2d.shape
    u = ((xy[..., 0].float() - lo) / float(step)).clamp(0.0, float(nx - 1))
    v = ((xy[..., 1].float() - lo) / float(step)).clamp(0.0, float(ny - 1))
    ix0 = torch.floor(u).long().clamp(0, nx - 2)
    iy0 = torch.floor(v).long().clamp(0, ny - 2)
    ix1 = ix0 + 1
    iy1 = iy0 + 1
    fx = u - ix0.to(u.dtype)
    fy = v - iy0.to(v.dtype)
    wx0 = 1.0 - fx
    wy0 = 1.0 - fy
    return (
        wx0 * wy0 * grid_2d[ix0, iy0]
        + fx * wy0 * grid_2d[ix1, iy0]
        + wx0 * fy * grid_2d[ix0, iy1]
        + fx * fy * grid_2d[ix1, iy1]
    )
