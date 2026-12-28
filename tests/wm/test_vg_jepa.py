"""Unit and integration tests for Value-Guided JEPA (VGJEPA and IQEMaxMean)."""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from scripts.train.vg_jepa import (
    EpisodeGoalClipDataset,
    compute_vg_jepa_vf_loss,
    expectile_bellman_loss,
    load_vg_jepa_splits,
    run_vg_jepa_training,
)
from stable_worldmodel.data.dataset import Dataset
from stable_worldmodel.protocols import Dynamics
from stable_worldmodel.wm.lewm.lewm import LeWM
from stable_worldmodel.wm.lewm.module import MLP, Embedder, Predictor
from stable_worldmodel.wm.utils import load_pretrained, save_pretrained
from stable_worldmodel.wm.vg_jepa import VGJEPA, IQEMaxMean, iqe_components

REPO_ROOT = Path(__file__).resolve().parents[2]


class _TinyEncoder(nn.Module):
    """Lightweight deterministic image encoder matching HF ViT output shape."""

    def __init__(self, dim: int = 32):
        super().__init__()
        self.conv = nn.Conv2d(3, dim, kernel_size=4, stride=4)

    def forward(
        self, pixels: torch.Tensor, interpolate_pos_encoding: bool = True
    ):
        del interpolate_pos_encoding
        pooled = self.conv(pixels).flatten(2).mean(dim=-1, keepdim=True)
        out = pooled.transpose(1, 2)
        return type('_ViTOut', (), {'last_hidden_state': out})()


def _build_tiny_vg_jepa(
    dim: int = 32,
    iqe_dim_per_component: int = 8,
    distance_type: str = 'iqe',
    action_dim: int = 10,
) -> VGJEPA:
    return VGJEPA(
        encoder=_TinyEncoder(dim=dim),
        predictor=Predictor(
            num_frames=1,
            input_dim=dim,
            hidden_dim=dim,
            output_dim=dim,
            depth=2,
            heads=4,
            dim_head=8,
            mlp_dim=64,
            dropout=0.0,
            emb_dropout=0.0,
        ),
        action_encoder=Embedder(
            input_dim=action_dim,
            smoothed_dim=16,
            emb_dim=dim,
        ),
        projector=MLP(
            input_dim=dim,
            output_dim=dim,
            hidden_dim=64,
            norm_fn=nn.BatchNorm1d,
        ),
        pred_proj=MLP(
            input_dim=dim,
            output_dim=dim,
            hidden_dim=64,
            norm_fn=nn.BatchNorm1d,
        ),
        distance_type=distance_type,
        iqe_dim_per_component=iqe_dim_per_component,
        embed_dim=dim,
    )


class _SyntheticEpisodeDataset(Dataset):
    """In-memory Dataset with unique per-row pixel patterns for leak checks."""

    def __init__(
        self,
        lengths: np.ndarray,
        frameskip: int = 5,
        num_steps: int = 2,
        img_hw: int = 16,
    ):
        offsets = np.concatenate([[0], np.cumsum(lengths[:-1])])
        total = int(lengths.sum())
        rng = np.random.default_rng(2026)
        self._pixels = rng.integers(
            0, 256, size=(total, img_hw, img_hw, 3), dtype=np.uint8
        )
        # Stamp unique global row ID into top-left 3 pixels for exact provenance
        row_ids = np.arange(total, dtype=np.int64)
        self._pixels[:, 0, 0, 0] = (row_ids % 251).astype(np.uint8)
        self._pixels[:, 0, 0, 1] = ((row_ids // 251) % 251).astype(np.uint8)
        self._pixels[:, 0, 0, 2] = ((row_ids // (251 * 251)) % 251).astype(
            np.uint8
        )
        self._action = rng.normal(size=(total, 2)).astype(np.float32)
        self._proprio = rng.normal(size=(total, 4)).astype(np.float32)
        super().__init__(
            lengths=lengths,
            offsets=offsets,
            frameskip=frameskip,
            num_steps=num_steps,
        )

    @property
    def column_names(self) -> list[str]:
        return ['pixels', 'action', 'proprio']

    def _load_slice(self, ep_idx: int, start: int, end: int) -> dict:
        g0 = int(self.offsets[ep_idx]) + int(start)
        g1 = int(self.offsets[ep_idx]) + int(end)
        steps = {
            'pixels': torch.from_numpy(
                self._pixels[g0 : g1 : self.frameskip]
            ).permute(0, 3, 1, 2),
            'action': torch.from_numpy(self._action[g0:g1]),
            'proprio': torch.from_numpy(
                self._proprio[g0 : g1 : self.frameskip]
            ),
        }
        return self.transform(steps) if self.transform else steps

    def get_col_data(self, col: str) -> np.ndarray:
        if col == 'action':
            return self._action
        if col == 'proprio':
            return self._proprio
        return self._pixels

    def get_dim(self, col: str) -> int:
        if col == 'action':
            return 2
        if col == 'proprio':
            return 4
        return 3


def test_iqe_components_exact_interval_union_measure():
    """Verify exact Lebesgue measure on overlapping, disjoint, nested, and reversed intervals."""
    # Component 0: [1, 4] U [2, 5] = [1, 5] -> 4.0
    # Component 1: [1, 2] U [4, 5] -> 2.0
    # Component 2: [1, 6] U [2, 4] = [1, 6] -> 5.0
    # Component 3: reversed [5, 2] and [3, 1] -> empty -> 0.0
    # Component 4: tied boundary [2, 5] U [1, 2] = [1, 5] -> 4.0
    x = torch.tensor(
        [[1.0, 2.0], [1.0, 4.0], [1.0, 2.0], [5.0, 3.0], [2.0, 1.0]],
        dtype=torch.float32,
    )
    y = torch.tensor(
        [[4.0, 5.0], [2.0, 5.0], [6.0, 4.0], [2.0, 1.0], [5.0, 2.0]],
        dtype=torch.float32,
    )
    comps = iqe_components(x, y)
    expected = torch.tensor([4.0, 2.0, 5.0, 0.0, 4.0], dtype=torch.float32)
    torch.testing.assert_close(comps, expected, rtol=0.0, atol=1e-6)


def test_iqe_maxmean_quasimetric_axioms_and_triangle_inequality():
    """IQEMaxMean satisfies d>=0, d(x,x)==0, asymmetry, and triangle inequality."""
    qmet = IQEMaxMean(input_size=192, dim_per_component=16)
    assert qmet.num_components == 12
    assert sum(p.numel() for p in qmet.parameters()) == 1
    assert torch.isclose(qmet.raw_alpha.detach(), torch.tensor(-1.0))

    with pytest.raises(ValueError, match='divisible'):
        IQEMaxMean(input_size=192, dim_per_component=10)

    gen = torch.Generator().manual_seed(42)
    x = torch.randn(1000, 192, generator=gen)
    y = torch.randn(1000, 192, generator=gen)
    z = torch.randn(1000, 192, generator=gen)

    for raw_alpha_val in (-5.0, -1.0, 0.0, 5.0):
        with torch.no_grad():
            qmet.raw_alpha.fill_(raw_alpha_val)

        d_xx = qmet(x, x)
        assert torch.all(d_xx == 0.0)

        d_xy = qmet(x, y)
        d_yx = qmet(y, x)
        d_yz = qmet(y, z)
        d_xz = qmet(x, z)

        assert torch.all(d_xy >= 0.0)
        assert not torch.allclose(d_xy, d_yx)
        violation = (d_xz - (d_xy + d_yz)).max().item()
        assert violation <= 1e-5, (
            f'Triangle inequality violated by {violation} at raw_alpha={raw_alpha_val}'
        )


@pytest.mark.parametrize('distance_type', ['iqe', 'l2'])
def test_vg_jepa_nan_free_gradients_at_zero_and_bf16_autocast_fp32(
    distance_type: str,
):
    """Both iqe and l2 produce finite gradients at x==y and fp32 outputs under bf16 autocast."""
    model = _build_tiny_vg_jepa(
        dim=32, iqe_dim_per_component=8, distance_type=distance_type
    )

    # Identical points x == y (critical zero-distance boundary)
    x_eq = torch.randn(16, 32, requires_grad=True)
    y_eq = x_eq.detach().clone().requires_grad_(True)
    cost_eq = model.latent_cost(x_eq, y_eq)
    assert cost_eq.dtype == torch.float32
    assert torch.all(cost_eq == 0.0)
    cost_eq.sum().backward()
    assert x_eq.grad is not None and torch.isfinite(x_eq.grad).all()
    assert y_eq.grad is not None and torch.isfinite(y_eq.grad).all()
    if (
        model.quasimetric is not None
        and model.quasimetric.raw_alpha.grad is not None
    ):
        assert torch.isfinite(model.quasimetric.raw_alpha.grad).all()

    model.zero_grad(set_to_none=True)

    # Distinct points under bf16 autocast + broadcasting (N, D) vs (D,)
    x_bf16 = torch.randn(25, 32, dtype=torch.bfloat16, requires_grad=True)
    y_1d_bf16 = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast(
        device_type='cpu', dtype=torch.bfloat16, enabled=True
    ):
        costs = model.latent_cost(x_bf16, y_1d_bf16)
        vals = model.value(x_bf16, y_1d_bf16)

    assert costs.dtype == torch.float32
    assert vals.dtype == torch.float32
    assert costs.shape == (25,)
    torch.testing.assert_close(vals, -costs)
    costs.mean().backward()
    assert x_bf16.grad is not None and torch.isfinite(x_bf16.grad).all()
    assert y_1d_bf16.grad is not None and torch.isfinite(y_1d_bf16.grad).all()


def test_canonical_config_parameter_count_and_vit_key_remapping():
    """Canonical tworoom_vg_jepa.yaml instantiates VGJEPA with exact LeWM+1 params and ViT remap."""
    cfg = OmegaConf.load(
        REPO_ROOT / 'scripts/train/config/tworoom_vg_jepa.yaml'
    )
    assert cfg.vg_jepa.training_mode == 'sep'
    assert float(cfg.vg_jepa.discount) == pytest.approx(0.93)
    assert float(cfg.vg_jepa.expectile) == pytest.approx(0.60)
    assert int(cfg.vg_jepa.segment_blocks) == 16
    assert int(cfg.vg_jepa.num_random_goals) == 1
    assert float(cfg.loss.sigreg.weight) == 0.0

    cfg.model.action_encoder.input_dim = 10
    model: VGJEPA = hydra.utils.instantiate(cfg.model)
    assert isinstance(model, VGJEPA)
    assert isinstance(model, LeWM)
    assert isinstance(model, Dynamics)

    lewm_cfg = OmegaConf.load(
        REPO_ROOT / 'scripts/train/config/tworoom_lewm.yaml'
    )
    lewm_cfg.model.action_encoder.input_dim = 10
    base_lewm = hydra.utils.instantiate(lewm_cfg.model)

    vg_params = sum(p.numel() for p in model.parameters())
    base_params = sum(p.numel() for p in base_lewm.parameters())
    assert vg_params == base_params + 1

    # Test legacy HF ViT key remapping with strict=True
    orig_sd = {k: v.clone() for k, v in model.state_dict().items()}
    rev_pairs = (
        ('.attention.q_proj.', '.attention.attention.query.'),
        ('.attention.k_proj.', '.attention.attention.key.'),
        ('.attention.v_proj.', '.attention.v_proj_UNUSED.'),
    )
    del rev_pairs
    modern_to_legacy = (
        ('.attention.q_proj.', '.attention.attention.query.'),
        ('.attention.k_proj.', '.attention.attention.key.'),
        ('.attention.v_proj.', '.attention.attention.value.'),
        ('.attention.o_proj.', '.attention.output.dense.'),
        ('.mlp.fc1.', '.intermediate.dense.'),
        ('.mlp.fc2.', '.output.dense.'),
    )
    legacy_sd = {}
    for k, v in orig_sd.items():
        bumped = v + 0.01 if v.is_floating_point() else v + 1
        if k.startswith('encoder.layers.'):
            tail = k[len('encoder.layers.') :]
            for mod_s, leg_s in modern_to_legacy:
                tail = tail.replace(mod_s, leg_s)
            legacy_sd[f'encoder.encoder.layer.{tail}'] = bumped
        else:
            legacy_sd[k] = bumped

    model.load_state_dict(legacy_sd, strict=True)
    for k, v in model.state_dict().items():
        expected = (
            orig_sd[k] + 0.01
            if orig_sd[k].is_floating_point()
            else orig_sd[k] + 1
        )
        torch.testing.assert_close(v, expected)


def test_expectile_bellman_loss_exact_masks_and_stop_gradient():
    """Verify target=0 at curr==g, v_next=0 at next==g, asymmetric tau, and stop-grad on z_next."""
    model = _build_tiny_vg_jepa(dim=16, iqe_dim_per_component=8)
    z_curr = torch.tensor(
        [
            [0.0] * 16,  # item 0: curr_eq=True -> target = 0.0
            [0.0] * 16,  # item 1: next_eq=True -> v_next = 0.0, target = -1.0
            [-1.0] * 16,  # item 2: general transition
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    z_next = torch.tensor(
        [
            [0.2] * 16,
            [0.5] * 16,
            [-0.4] * 16,
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    z_goal = torch.tensor(
        [
            [0.0] * 16,
            [0.5] * 16,
            [0.5] * 16,
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    curr_eq = torch.tensor([True, False, False])
    next_eq = torch.tensor([False, True, False])

    loss, stats = expectile_bellman_loss(
        model,
        z_curr,
        z_next,
        z_goal,
        curr_eq,
        next_eq,
        discount=0.93,
        expectile=0.60,
    )
    assert loss.dtype == torch.float32
    assert stats['target'][0].item() == pytest.approx(0.0, abs=1e-7)
    assert stats['v_next'][1].item() == pytest.approx(0.0, abs=1e-7)
    assert stats['target'][1].item() == pytest.approx(-1.0, abs=1e-7)

    with torch.no_grad():
        v_next_2 = model.value(z_next[2], z_goal[2]).item()
    assert stats['target'][2].item() == pytest.approx(
        -1.0 + 0.93 * v_next_2, rel=1e-6
    )

    # Hand-check asymmetric expectile loss mean
    with torch.no_grad():
        vc = model.value(z_curr, z_goal)
        td = stats['target'] - vc
        w = torch.where(td >= 0.0, 0.60, 0.40)
        manual_loss = (w * td.pow(2)).mean()
    torch.testing.assert_close(loss.detach(), manual_loss)

    loss.backward()
    assert z_curr.grad is not None and z_curr.grad.abs().sum().item() > 0.0
    assert z_next.grad is None or z_next.grad.abs().sum().item() == 0.0

    # Also verify 0.5 * (loss_traj + loss_rand) wrapper with uint8 frames
    raw_px = torch.zeros((4, 3, 3, 8, 8), dtype=torch.uint8)
    for i in range(4):
        raw_px[i, 0].fill_(i * 10 + 1)
        raw_px[i, 1].fill_(i * 10 + 2)
        raw_px[i, 2].fill_(i * 10 + 2 if i == 0 else i * 10 + 3)
    zc4 = torch.randn(4, 16, requires_grad=True)
    zn4 = torch.randn(4, 16, requires_grad=True)
    zg4 = torch.randn(4, 16, requires_grad=True)
    vf_loss, vf_metrics = compute_vg_jepa_vf_loss(
        model,
        zc4,
        zn4,
        zg4,
        raw_px,
        discount=0.93,
        expectile=0.60,
        num_random_goals=1,
        deterministic_perm=True,
        perm_seed=7,
    )
    torch.testing.assert_close(
        vf_loss.detach(),
        0.5 * (vf_metrics['vf_loss_traj'] + vf_metrics['vf_loss_rand']),
    )


def test_episode_goal_clip_dataset_zero_leakage_parity_and_5step_grid(
    tmp_path: Path,
):
    """Verify 0% train/val/test leakage, exact clip parity, 5-step lattice, and m=1 boundary."""
    lengths = np.array([10 + 5 * (i % 20) for i in range(30)], dtype=np.int64)
    base_ds = _SyntheticEpisodeDataset(
        lengths=lengths, frameskip=5, num_steps=2
    )

    splits_dir = tmp_path / 'splits'
    splits_dir.mkdir()
    train_list = list(range(20))
    val_list = list(range(20, 25))
    test_list = list(range(25, 30))
    np.savetxt(splits_dir / 'train_episodes.txt', train_list, fmt='%d')
    np.savetxt(splits_dir / 'val_episodes.txt', val_list, fmt='%d')
    np.savetxt(splits_dir / 'test_episodes.txt', test_list, fmt='%d')

    cfg = OmegaConf.create(
        {'splits_dir': str(splits_dir), 'seed': 0, 'split_seed': 3072}
    )
    train_idx, val_idx, train_eps, val_eps, test_eps = load_vg_jepa_splits(
        cfg, base_ds, tmp_path / 'ckpt'
    )
    assert train_eps == set(train_list)
    assert val_eps == set(val_list)
    assert test_eps == set(test_list)

    expected_train_clips = sum(
        1 for ep, _ in base_ds.clip_indices if int(ep) in train_eps
    )
    expected_val_clips = sum(
        1 for ep, _ in base_ds.clip_indices if int(ep) in val_eps
    )
    assert len(train_idx) == expected_train_clips
    assert len(val_idx) == expected_val_clips

    train_goal_ds = EpisodeGoalClipDataset(
        base_ds,
        train_idx,
        allowed_episodes=train_eps,
        forbidden_episodes=(val_eps | test_eps),
        segment_blocks=16,
        seed=123,
        deterministic_eval=False,
    )
    assert len(train_goal_ds) == expected_train_clips

    # Build row -> episode lookup across the entire dataset to audit every returned pixel frame
    row_to_ep = np.empty(int(lengths.sum()), dtype=np.int64)
    for ep_i, (off, ln) in enumerate(zip(base_ds.offsets, base_ds.lengths)):
        row_to_ep[int(off) : int(off) + int(ln)] = ep_i

    saw_m_eq_1 = False
    saw_m_gt_1 = False
    for local_i in range(len(train_goal_ds)):
        sample = train_goal_ds[local_i]
        ep_id = int(sample['episode_id'].item())
        m = int(sample['goal_offset_blocks'].item())
        rows = sample['frame_rows'].tolist()
        px = sample['pixels']

        assert px.shape == (3, 3, 16, 16)
        assert px.dtype == torch.uint8
        assert ep_id in train_eps
        assert ep_id not in val_eps and ep_id not in test_eps

        for r in rows:
            assert int(row_to_ep[r]) == ep_id

        # Verify 5-step lattice spacing
        assert rows[1] - rows[0] == 5
        assert rows[2] - rows[0] == 5 * m
        ep_idx, start = train_goal_ds.clip_indices[local_i]
        m_max = (int(lengths[ep_idx]) - 1 - start) // 5
        assert 1 <= m <= min(16, m_max)

        # Boundary clip where start == ep_len - 10 has m_max == 1 -> must give m == 1 and s_{t+5} == g
        if m_max == 1:
            assert m == 1
            assert rows[1] == rows[2]
            assert torch.equal(px[1], px[2])
            saw_m_eq_1 = True
        if m > 1:
            saw_m_gt_1 = True

    assert saw_m_eq_1 and saw_m_gt_1

    # Verify split leak detection raises ValueError when test overlaps train
    bad_splits = tmp_path / 'bad_splits'
    bad_splits.mkdir()
    np.savetxt(bad_splits / 'train_episodes.txt', [0, 1, 2], fmt='%d')
    np.savetxt(bad_splits / 'val_episodes.txt', [3, 4], fmt='%d')
    np.savetxt(bad_splits / 'test_episodes.txt', [2, 5], fmt='%d')
    bad_cfg = OmegaConf.create({'splits_dir': str(bad_splits), 'seed': 0})
    with pytest.raises(ValueError, match='overlap'):
        load_vg_jepa_splits(bad_cfg, base_ds, tmp_path / 'ckpt_bad')


def test_two_stage_sep_freezes_encoder_projector_bn_stats_and_autoresumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end Sep mini-run: Stage 2 keeps encoder/projector/BN stats bit-identical + round-trip."""
    swm_home = tmp_path / 'swm_home'
    spt_cache = tmp_path / 'spt_cache'
    monkeypatch.setenv('STABLEWM_HOME', str(swm_home))
    monkeypatch.setenv('SPT_CACHE_DIR', str(spt_cache))

    lengths = np.array(
        [45, 50, 55, 60, 45, 50, 55, 60, 45, 50], dtype=np.int64
    )
    synth_ds = _SyntheticEpisodeDataset(
        lengths=lengths, frameskip=5, num_steps=2, img_hw=32
    )

    splits_dir = tmp_path / 'splits'
    splits_dir.mkdir()
    np.savetxt(splits_dir / 'train_episodes.txt', [0, 1, 2, 3, 4, 5], fmt='%d')
    np.savetxt(splits_dir / 'val_episodes.txt', [6, 7], fmt='%d')
    np.savetxt(splits_dir / 'test_episodes.txt', [8, 9], fmt='%d')

    cfg = OmegaConf.create(
        {
            'output_model_name': 'unit_vg_jepa_sep_s0',
            'overwrite': False,
            'num_workers': 0,
            'splits_dir': str(splits_dir),
            'split_seed': 3072,
            'seed': 0,
            'nominal_epochs': 2,
            'lr_max_steps': None,
            'img_size': 32,
            'embed_dim': 192,
            'trainer': {
                'max_epochs': 2,
                'devices': 1,
                'accelerator': 'cpu',
                'precision': '32-true',
                'gradient_clip_val': 1.0,
                'default_root_dir': str(tmp_path / 'pl_root'),
                'limit_val_batches': 2,
                'log_every_n_steps': 1,
                'enable_progress_bar': False,
                'enable_model_summary': False,
            },
            'loader': {
                'batch_size': 4,
                'num_workers': 0,
                'drop_last': True,
                'shuffle': True,
            },
            'optimizer': {
                'type': 'AdamW',
                'lr': 1.0e-3,
                'weight_decay': 0.01,
            },
            'wm': {
                'history_size': 1,
                'num_preds': 1,
            },
            'vg_jepa': {
                'training_mode': 'sep',
                'discount': 0.93,
                'expectile': 0.60,
                'segment_blocks': 8,
                'num_random_goals': 1,
                'stage1_steps': 4,
                'stage2_steps': 4,
            },
            'model': {
                '_target_': 'stable_worldmodel.wm.vg_jepa.VGJEPA',
                'distance_type': 'iqe',
                'iqe_dim_per_component': 16,
                'embed_dim': 192,
                'encoder': {
                    '_target_': 'stable_pretraining.backbone.utils.vit_hf',
                    'size': 'tiny',
                    'patch_size': 16,
                    'image_size': 32,
                    'pretrained': False,
                    'use_mask_token': False,
                },
                'predictor': {
                    '_target_': 'stable_worldmodel.wm.lewm.module.Predictor',
                    'num_frames': 1,
                    'input_dim': 192,
                    'hidden_dim': 192,
                    'output_dim': 192,
                    'depth': 1,
                    'heads': 4,
                    'mlp_dim': 64,
                    'dim_head': 16,
                    'dropout': 0.0,
                    'emb_dropout': 0.0,
                },
                'action_encoder': {
                    '_target_': 'stable_worldmodel.wm.lewm.module.Embedder',
                    'input_dim': 10,
                    'smoothed_dim': 8,
                    'emb_dim': 192,
                },
                'projector': {
                    '_target_': 'stable_worldmodel.wm.lewm.module.MLP',
                    'input_dim': 192,
                    'output_dim': 192,
                    'hidden_dim': 64,
                    'norm_fn': {
                        '_target_': 'torch.nn.BatchNorm1d',
                        '_partial_': True,
                    },
                },
                'pred_proj': {
                    '_target_': 'stable_worldmodel.wm.lewm.module.MLP',
                    'input_dim': 192,
                    'output_dim': 192,
                    'hidden_dim': 64,
                    'norm_fn': {
                        '_target_': 'torch.nn.BatchNorm1d',
                        '_partial_': True,
                    },
                },
            },
            'loss': {
                'sigreg': {
                    'weight': 0.0,
                    'kwargs': {'knots': 17, 'num_proj': 64},
                }
            },
            'wandb': {'enabled': False, 'config': {}},
            'trackio': {'enabled': False, 'config': {}},
            'data': {
                'dataset': {
                    'num_steps': 2,
                    'frameskip': 5,
                    'name': 'synthetic',
                    'keys_to_load': ['pixels', 'action', 'proprio'],
                }
            },
        }
    )

    ckpt_dir = run_vg_jepa_training(cfg, dataset=synth_ds)
    assert (ckpt_dir / 'stage1_weights.pt').is_file()
    assert (ckpt_dir / 'stage1_result.json').is_file()
    assert (ckpt_dir / 'weights_epoch_2.pt').is_file()
    assert (ckpt_dir / 'config.json').is_file()
    assert (ckpt_dir / 'config.yaml').is_file()
    assert (
        ckpt_dir / 'csv_logs_stage1' / 'version_0' / 'metrics.csv'
    ).is_file()
    assert (ckpt_dir / 'csv_logs' / 'version_0' / 'metrics.csv').is_file()
    assert (ckpt_dir / 'train_result.json').is_file()

    tr_res = json.loads((ckpt_dir / 'train_result.json').read_text())
    assert tr_res['stage1_global_step'] == 4
    assert tr_res['global_step'] == 4
    assert tr_res['training_mode'] == 'sep'

    s1_sd = torch.load(ckpt_dir / 'stage1_weights.pt', map_location='cpu')
    s2_sd = torch.load(ckpt_dir / 'weights_epoch_2.pt', map_location='cpu')

    # 1. Encoder, projector (including BatchNorm1d running_mean/running_var!), and quasimetric
    # MUST be bit-for-bit identical between end of Stage 1 and end of Stage 2.
    frozen_prefixes = ('encoder.', 'projector.', 'quasimetric.')
    saw_bn_running_mean = False
    saw_bn_running_var = False
    for key in s1_sd:
        if key.startswith(frozen_prefixes):
            assert torch.equal(s1_sd[key], s2_sd[key]), (
                f'Frozen state representation key {key} drifted during Stage 2!'
            )
            if key.startswith('projector.') and key.endswith('running_mean'):
                saw_bn_running_mean = True
            if key.startswith('projector.') and key.endswith('running_var'):
                saw_bn_running_var = True
    assert saw_bn_running_mean and saw_bn_running_var

    # 2. Dynamics modules MUST have updated during Stage 2.
    dynamics_changed = any(
        not torch.equal(s1_sd[k], s2_sd[k])
        for k in s1_sd
        if k.startswith(('predictor.', 'action_encoder.', 'pred_proj.'))
        and s1_sd[k].is_floating_point()
    )
    assert dynamics_changed, (
        'Predictor / action_encoder did not update in Stage 2!'
    )

    # 3. Verify save_pretrained / load_pretrained round-trip
    loaded = load_pretrained(
        'unit_vg_jepa_sep_s0/weights_epoch_2.pt', cache_dir=str(swm_home)
    ).eval()
    assert isinstance(loaded, VGJEPA)
    z_a = torch.randn(5, 192)
    z_b = torch.randn(192)
    c_loaded = loaded.latent_cost(z_a, z_b)
    assert c_loaded.shape == (5,)
    assert c_loaded.dtype == torch.float32

    # Also test manual save_pretrained -> load_pretrained exact equality
    save_pretrained(
        loaded,
        run_name='unit_vg_jepa_roundtrip',
        config=OmegaConf.load(ckpt_dir / 'config.yaml').model,
        filename='weights.pt',
        cache_dir=str(swm_home),
    )
    reloaded = load_pretrained(
        'unit_vg_jepa_roundtrip/weights.pt', cache_dir=str(swm_home)
    ).eval()
    torch.testing.assert_close(
        loaded.latent_cost(z_a, z_b), reloaded.latent_cost(z_a, z_b)
    )

    # 4. Verify Stage 1 auto-skip resume when Stage 2 artifacts are cleared
    for f in list(ckpt_dir.glob('weights_epoch_*.pt')) + list(
        ckpt_dir.glob('weights_step_*.pt')
    ):
        f.unlink()
    (ckpt_dir / 'train_result.json').unlink()
    s1_mtime_before = (ckpt_dir / 'stage1_weights.pt').stat().st_mtime_ns

    resumed_dir = run_vg_jepa_training(cfg, dataset=synth_ds)
    assert (resumed_dir / 'train_result.json').is_file()
    assert (
        resumed_dir / 'stage1_weights.pt'
    ).stat().st_mtime_ns == s1_mtime_before

    # 5. Verify joint training_mode flag runs cleanly end-to-end
    joint_cfg = OmegaConf.merge(
        cfg,
        {
            'output_model_name': 'unit_vg_jepa_joint_s0',
            'vg_jepa': {'training_mode': 'joint', 'stage2_steps': 3},
        },
    )
    joint_ds = _SyntheticEpisodeDataset(
        lengths=lengths, frameskip=5, num_steps=2, img_hw=32
    )
    joint_dir = run_vg_jepa_training(joint_cfg, dataset=joint_ds)
    joint_res = json.loads((joint_dir / 'train_result.json').read_text())
    assert joint_res['training_mode'] == 'joint'
    assert joint_res['global_step'] == 3
