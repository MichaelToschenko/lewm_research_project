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
        std = max(1e-6, float(vs['agent']['radius'].value.item()))
        self.den = torch.tensor(
            2.0 * std * std, dtype=torch.float32, device=self.device
        )
        self.gy = env.grid_y.to(self.device)
        self.gx = env.grid_x.to(self.device)

    @torch.inference_mode()
    def render_chw(self, xy: np.ndarray) -> torch.Tensor:
        """Render N positions (N, 2) into (N, 3, 224, 224) uint8 tensor."""
        p = torch.as_tensor(
            np.asarray(xy, dtype=np.float32).reshape(-1, 2), device=self.device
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
        return cls()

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

    @torch.inference_mode()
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
