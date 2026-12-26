"""Unit tests for Fast-LeWorldModel architecture, grid tree, and training."""

from __future__ import annotations

import itertools
from pathlib import Path

import hydra
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from scripts.research.tworoom.eval import LeWMEvaluator, _plan_lewm_grid
from scripts.train.fast_lewm import (
    FixedCoverageMaxTransitionsBatchSampler,
    FixedStartVariableTransitionsDataset,
    resolve_disjoint_episodes,
)
from stable_worldmodel.data.dataset import Dataset
from stable_worldmodel.planning import GoalMSE, ShootingCostEvaluator
from stable_worldmodel.protocols import Dynamics
from stable_worldmodel.wm.fast_lewm import FastLeWM
from stable_worldmodel.wm.fast_lewm.module import (
    MLP,
    ARPredictor,
    Embedder,
)
from stable_worldmodel.wm.utils import load_pretrained, save_pretrained

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_canonical_fast_lewm() -> FastLeWM:
    cfg = OmegaConf.load(
        REPO_ROOT / 'scripts/train/config/tworoom_fast_lewm.yaml'
    )
    cfg.model.action_encoder.input_dim = 10
    return hydra.utils.instantiate(cfg.model)


def _build_tiny_fast_lewm(dim: int = 32, action_dim: int = 10) -> FastLeWM:
    class _TinyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, dim, kernel_size=4, stride=4)

        def forward(self, pixels, interpolate_pos_encoding: bool = True):
            del interpolate_pos_encoding
            pooled = self.conv(pixels).flatten(2).mean(-1, keepdim=True)
            out = pooled.transpose(1, 2)
            return type('_Out', (), {'last_hidden_state': out})()

    return FastLeWM(
        encoder=_TinyEncoder(),
        predictor=ARPredictor(
            input_dim=dim,
            hidden_dim=dim,
            output_dim=dim,
            depth=2,
            value_heads=4,
            value_dim_head=8,
            mlp_dim=64,
            dropout=0.1,
            emb_dropout=0.0,
            action_fusion_hidden_dim=64,
            action_fusion_zero_init=False,
        ),
        action_encoder=Embedder(
            input_dim=action_dim,
            smoothed_dim=16,
            emb_dim=dim,
            use_positional_encoding=True,
            temporal_mixer_type='transformer',
            transformer_depth=3,
            transformer_heads=4,
            transformer_dim_head=8,
            transformer_mlp_dim=64,
            use_latent_condition=True,
            latent_dim=dim,
            action_base_dim=2,
            action_frame_skip=5,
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
    )


def test_fast_lewm_exact_parameter_counts_and_protocol():
    """Canonical Fast-LeWM matches official 17,913,184 parameter breakdown."""
    model = _build_canonical_fast_lewm()
    assert isinstance(model, Dynamics)
    assert not hasattr(model, 'get_cost')
    assert model.history_size == 1
    assert model.consistency_loss_weight == 0.0
    assert model.action_frame_skip == 5

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total == 17_913_184
    assert trainable == 17_913_184

    by_child = {
        name: sum(p.numel() for p in child.parameters())
        for name, child in model.named_children()
    }
    assert by_child == {
        'encoder': 5_501_376,
        'predictor': 9_023_424,
        'action_encoder': 1_802_848,
        'projector': 792_768,
        'pred_proj': 792_768,
    }


def test_fast_lewm_rejects_noncanonical_history_or_consistency():
    tiny = _build_tiny_fast_lewm()
    with pytest.raises(ValueError, match='history_size'):
        FastLeWM(
            tiny.encoder,
            tiny.predictor,
            tiny.action_encoder,
            history_size=3,
        )
    with pytest.raises(ValueError, match='consistency_loss_weight'):
        FastLeWM(
            tiny.encoder,
            tiny.predictor,
            tiny.action_encoder,
            consistency_loss_weight=1.0,
        )


def test_legacy_hf_vit_state_dict_remaps_strict_true():
    """Legacy transformers<=5.3 ViT keys remap 1:1 with strict=True."""
    model = _build_canonical_fast_lewm()
    orig_sd = {k: v.clone() for k, v in model.state_dict().items()}

    legacy_sd = {}
    rev_pairs = (
        ('.attention.q_proj.', '.attention.attention.query.'),
        ('.attention.k_proj.', '.attention.attention.key.'),
        ('.attention.v_proj.', '.attention.attention.value.'),
        ('.attention.o_proj.', '.attention.output.dense.'),
        ('.mlp.fc1.', '.intermediate.dense.'),
        ('.mlp.fc2.', '.output.dense.'),
    )

    def _bump(t: torch.Tensor) -> torch.Tensor:
        return t + 0.01 if t.is_floating_point() else t + 1

    for k, v in orig_sd.items():
        if k.startswith('encoder.layers.'):
            tail = k[len('encoder.layers.') :]
            for modern_s, legacy_s in rev_pairs:
                tail = tail.replace(modern_s, legacy_s)
            legacy_sd[f'encoder.encoder.layer.{tail}'] = _bump(v)
        else:
            legacy_sd[k] = _bump(v)

    model.load_state_dict(legacy_sd, strict=True)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, _bump(orig_sd[k]))


def test_rollout_terminal_matches_rollout_all_and_shooting_cost():
    """rollout_terminal matches rollout_all[:, -1] (<1e-6) and ShootingCost."""
    torch.manual_seed(7)
    model = _build_tiny_fast_lewm(dim=32, action_dim=10).eval()
    for p in model.parameters():
        if p.ndim >= 1 and p.numel() > 0:
            p.data.normal_(0.0, 0.05)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.running_mean.normal_(0.0, 0.1)
            m.running_var.uniform_(0.5, 1.5)

    z0 = torch.randn(32)
    plans = torch.randn(19, 5, 10)
    all_lat = model.rollout_all(z0, plans)
    term_lat = model.rollout_terminal(z0, plans)
    assert all_lat.shape == (19, 5, 32)
    assert term_lat.shape == (19, 32)
    assert (all_lat[:, -1] - term_lat).abs().max().item() < 1e-6

    # ShootingCostEvaluator parity between (B, S, 5, 10) and packed (B, S, 1, 50)
    b, s = 2, 6
    cand_5x10 = torch.randn(b, s, 5, 10)
    cand_1x50 = cand_5x10.reshape(b, s, 1, 50)
    px = torch.randn(b, 1, 3, 16, 16).unsqueeze(1).expand(b, s, 1, 3, 16, 16)
    gl = torch.randn(b, 1, 3, 16, 16).unsqueeze(1).expand(b, s, 1, 3, 16, 16)

    sce = ShootingCostEvaluator(model, GoalMSE())
    c1 = sce.get_cost(
        {
            'pixels': px.clone(),
            'goal': gl.clone(),
            'action': torch.zeros(b, s, 1, 10),
        },
        cand_5x10,
    )
    c2 = sce.get_cost(
        {
            'pixels': px.clone(),
            'goal': gl.clone(),
            'action': torch.zeros(b, s, 1, 10),
        },
        cand_1x50,
    )
    assert (c1 - c2).abs().max().item() < 1e-5


def test_predict_grid_leaves_matches_unrolled_rollout_all_243_leaves():
    """KV-tree predict_grid_leaves (k=3, n_blocks=5 -> 243 leaves) < 1e-5."""
    torch.manual_seed(11)
    model = _build_tiny_fast_lewm(dim=32, action_dim=10).eval()
    for p in model.parameters():
        p.data.normal_(0.0, 0.08)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.running_mean.normal_(0.0, 0.1)
            m.running_var.uniform_(0.5, 1.5)

    k, n_blocks = 3, 5
    z0 = torch.randn(32)
    z_goal = torch.randn(32)
    blocks_k = torch.randn(k, 10)

    def leaf_cost_fn(zn: torch.Tensor) -> torch.Tensor:
        return (zn - z_goal[None]).pow(2).sum(dim=-1)

    # Test with small chunk_size=14 to exercise multi-chunk boundary slicing
    tree_costs = model.predict_grid_leaves(
        z0=z0,
        blocks_norm_17=blocks_k,
        leaf_cost_fn=leaf_cost_fn,
        chunk_size=14,
        n_blocks=n_blocks,
        cost_dtype=torch.float32,
    )
    assert tree_costs.shape == (k**n_blocks,)

    combos = list(itertools.product(range(k), repeat=n_blocks))
    full_plans = torch.stack(
        [blocks_k[list(idx_tuple)] for idx_tuple in combos], dim=0
    )
    direct_zn = model.rollout_terminal(z0, full_plans)
    direct_costs = leaf_cost_fn(direct_zn)
    max_diff = (tree_costs - direct_costs).abs().max().item()
    assert max_diff < 1e-5, f'Expected max_diff < 1e-5, got {max_diff}'


class _SyntheticDataset(Dataset):
    """In-memory SWM Dataset for testing max_adaptive splits and samplers."""

    def __init__(self, lengths: np.ndarray, frameskip: int, num_steps: int):
        offsets = np.concatenate([[0], np.cumsum(lengths[:-1])])
        total = int(lengths.sum())
        rng = np.random.default_rng(123)
        self._pixels = rng.integers(
            0, 256, size=(total, 16, 16, 3), dtype=np.uint8
        )
        self._action = rng.normal(size=(total, 2)).astype(np.float32)
        super().__init__(
            lengths=lengths,
            offsets=offsets,
            frameskip=frameskip,
            num_steps=num_steps,
        )

    @property
    def column_names(self) -> list[str]:
        return ['pixels', 'action']

    def _load_slice(self, ep_idx: int, start: int, end: int) -> dict:
        g0 = int(self.offsets[ep_idx]) + start
        g1 = int(self.offsets[ep_idx]) + end
        px = torch.from_numpy(self._pixels[g0 : g1 : self.frameskip]).permute(
            0, 3, 1, 2
        )
        act = torch.from_numpy(self._action[g0:g1])
        return {'pixels': px, 'action': act}

    def get_col_data(self, col: str) -> np.ndarray:
        return self._action if col == 'action' else self._pixels

    def get_dim(self, col: str) -> int:
        return 2 if col == 'action' else 3


def test_max_adaptive_episode_disjointness_and_exact_step_budget(tmp_path):
    """Verify 0% episode leakage, bucket resolution, and exact step limit."""
    lengths = np.array([35 + (i % 10) for i in range(40)], dtype=np.int64)
    datasets_by_t = {
        t: _SyntheticDataset(lengths, frameskip=5, num_steps=t + 1)
        for t in range(1, 6)
    }
    cfg = OmegaConf.create(
        {
            'splits_dir': None,
            'shared_episode_split': True,
            'train_split': 0.8,
            'val_split': 0.1,
            'test_split': 0.1,
            'split_seed': 3072,
        }
    )
    train_eps, val_eps = resolve_disjoint_episodes(
        cfg, datasets_by_t[1], tmp_path
    )
    assert len(train_eps) == 32 and len(val_eps) == 4
    assert not (train_eps & val_eps)
    assert (tmp_path / 'split.json').exists()

    base_keys = [
        (int(ep), int(st))
        for ep, st in datasets_by_t[1].clip_indices
        if int(ep) in train_eps
    ]
    train_ds = FixedStartVariableTransitionsDataset(
        datasets_by_transitions=datasets_by_t,
        base_keys=base_keys,
        fallback_transitions=1,
    )
    resolved = [
        train_ds.resolve_local_transitions(i, 5) for i in range(len(train_ds))
    ]
    assert set(resolved) == {1, 2, 3, 4, 5}
    for ep, _ in train_ds.base_keys:
        assert ep in train_eps and ep not in val_eps

    sampler = FixedCoverageMaxTransitionsBatchSampler(
        num_samples=len(train_ds),
        batch_size=8,
        resolved_transitions_by_local=resolved,
        drop_last=True,
        seed=42,
    )
    loader = torch.utils.data.DataLoader(train_ds, batch_sampler=sampler)
    assert len(loader) > 0

    # Simulate exact step-budget stop spanning across epoch boundary
    target_steps = len(loader) + 3
    seen_steps = 0
    while seen_steps < target_steps:
        for batch in loader:
            uniq_t = torch.unique(batch['dense_transitions'])
            assert uniq_t.numel() == 1
            t_val = int(uniq_t.item())
            assert batch['pixels'].shape == (8, t_val + 1, 3, 16, 16)
            assert batch['action'].shape == (8, t_val + 1, 10)
            seen_steps += 1
            if seen_steps == target_steps:
                break
    assert seen_steps == target_steps


def test_save_load_pretrained_eval_roundtrip_and_tworoom_grid(tmp_path):
    """save_pretrained -> load_pretrained -> LeWMEvaluator (.eval()) + grid."""
    cfg = OmegaConf.create(
        {
            '_target_': 'stable_worldmodel.wm.fast_lewm.FastLeWM',
            'history_size': 1,
            'action_frame_skip': 5,
            'consistency_loss_weight': 0.0,
            'encoder': {
                '_target_': 'stable_pretraining.backbone.utils.vit_hf',
                'size': 'tiny',
                'patch_size': 14,
                'image_size': 224,
                'pretrained': False,
                'use_mask_token': False,
            },
            'predictor': {
                '_target_': 'stable_worldmodel.wm.fast_lewm.module.ARPredictor',
                'input_dim': 192,
                'hidden_dim': 192,
                'output_dim': 192,
                'depth': 1,
                'value_heads': 4,
                'value_dim_head': 16,
                'mlp_dim': 128,
                'dropout': 0.1,
                'emb_dropout': 0.0,
                'action_fusion_hidden_dim': 128,
                'action_fusion_zero_init': False,
                'token_processing': 'batch',
            },
            'action_encoder': {
                '_target_': 'stable_worldmodel.wm.fast_lewm.module.Embedder',
                'input_dim': 10,
                'emb_dim': 192,
                'use_positional_encoding': True,
                'temporal_mixer_type': 'transformer',
                'transformer_depth': 1,
                'transformer_heads': 3,
                'transformer_dim_head': 16,
                'transformer_mlp_dim': 128,
                'use_latent_condition': True,
                'latent_dim': 192,
                'action_base_dim': 2,
                'action_frame_skip': 5,
            },
            'projector': {
                '_target_': 'stable_worldmodel.wm.fast_lewm.module.MLP',
                'input_dim': 192,
                'output_dim': 192,
                'hidden_dim': 128,
                'norm_fn': {
                    '_target_': 'torch.nn.BatchNorm1d',
                    '_partial_': True,
                },
            },
            'pred_proj': {
                '_target_': 'stable_worldmodel.wm.fast_lewm.module.MLP',
                'input_dim': 192,
                'output_dim': 192,
                'hidden_dim': 128,
                'norm_fn': {
                    '_target_': 'torch.nn.BatchNorm1d',
                    '_partial_': True,
                },
            },
        }
    )
    torch.manual_seed(0)
    model = hydra.utils.instantiate(cfg)
    model.train()  # Intentionally save while in .train() mode
    save_pretrained(
        model,
        run_name='unit_fast_lewm',
        config=cfg,
        filename='weights_epoch_10.pt',
        cache_dir=str(tmp_path),
    )
    ckpt_file = (
        tmp_path / 'checkpoints' / 'unit_fast_lewm' / 'weights_epoch_10.pt'
    )
    assert ckpt_file.exists()

    loaded = load_pretrained(
        'unit_fast_lewm/weights_epoch_10.pt', cache_dir=str(tmp_path)
    ).eval()
    model.eval()
    z0 = torch.randn(192)
    plans = torch.randn(4, 5, 10)
    torch.testing.assert_close(
        model.rollout_terminal(z0, plans), loaded.rollout_terminal(z0, plans)
    )

    lm = LeWMEvaluator(ckpt_file, device='cpu')
    assert lm.is_fast_lewm
    assert not lm.model.training
    z_goal = torch.randn(192)

    def cost_fn(pn: torch.Tensor) -> torch.Tensor:
        clipped = lm.scaler.clip_norm(pn)
        ze = lm.rollout_latents(z0, clipped)[:, None, :]
        return lm.goal_mse_exact(z0, ze, z_goal)

    cem_plan = np.zeros((25, 2), dtype=np.float32)
    cem_cost = float(cost_fn(torch.zeros(1, 5, 10))[0].item())
    plan_env, best_cost, used_fb = _plan_lewm_grid(
        lm,
        z0,
        leaf_cost_fn=lambda zl: (zl - z_goal[None]).pow(2).sum(-1),
        exact_cost_fn=lambda pn: cost_fn(pn).double(),
        cem_plan_env=cem_plan,
        cem_cost=cem_cost,
        use_exact_cost=False,
        chunk_size=128,
        n_blocks=2,
        top_m=16,
    )
    assert plan_env.shape == (10, 2)
    assert np.abs(plan_env).max() <= 1.0 + 1e-6
    assert best_cost <= cem_cost + 1e-6
    assert isinstance(used_fb, bool)


def test_eval_wm_filters_to_heldout_test_episodes_from_split_json(tmp_path):
    """eval_wm.filter_heldout_split_mask excludes train/val episodes."""
    import json

    from scripts.plan.eval_wm import filter_heldout_split_mask

    class _DummyColDataset:
        def __init__(self, ep_col: np.ndarray):
            self._ep = ep_col

        def get_col_data(self, col: str) -> np.ndarray:
            assert col == 'episode_idx'
            return self._ep

    ep_col = np.repeat(np.arange(10, dtype=np.int64), 5)
    ds = _DummyColDataset(ep_col)
    init_mask = np.ones(len(ep_col), dtype=bool)

    # Without split.json, mask stays unchanged
    unfiltered = filter_heldout_split_mask(
        init_mask.copy(), ds, 'episode_idx', tmp_path
    )
    assert int(unfiltered.sum()) == len(ep_col)

    # With split.json, only rows belonging to test episodes remain
    (tmp_path / 'split.json').write_text(
        json.dumps(
            {'train': [0, 1, 2, 3, 4, 5], 'val': [6, 7], 'test': [8, 9]}
        )
    )
    filtered = filter_heldout_split_mask(
        init_mask.copy(), ds, 'episode_idx', tmp_path
    )
    kept_eps = set(ep_col[filtered].tolist())
    assert kept_eps == {8, 9}
    assert int(filtered.sum()) == 10
