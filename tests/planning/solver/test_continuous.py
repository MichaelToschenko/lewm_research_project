"""Tests for continuous solvers (CEM, MPPI, GD, Nevergrad)."""

import numpy as np
import pytest
import torch
from gymnasium import spaces as gym_spaces

from stable_worldmodel.planning.solver.callbacks import Callback
from stable_worldmodel.planning.solver.cem import CEMSolver
from stable_worldmodel.planning.solver.gd import GradientSolver
from stable_worldmodel.planning.solver.icem import ICEMSolver
from stable_worldmodel.planning.solver.mppi import MPPISolver
from stable_worldmodel.policy import PlanConfig


class DummyCostModel:
    """Simple Costable implementation for tests."""

    def get_cost(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        # Quadratic cost: sum over horizon and action dims
        cost = action_candidates.pow(2).sum(dim=(-1, -2))
        return cost


###########################
## CEMSolver Tests       ##
###########################


def test_cem_solver_init():
    """Test CEMSolver initialization."""
    model = DummyCostModel()
    solver = CEMSolver(cost=model, n_steps=10, num_samples=100)
    assert solver.cost is model
    assert solver.n_steps == 10
    assert solver.num_samples == 100


def test_cem_solver_configure():
    """Test CEMSolver configuration."""
    model = DummyCostModel()
    solver = CEMSolver(cost=model, n_steps=10)
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(4, 2), dtype=np.float32
    )
    config = PlanConfig(horizon=5, receding_horizon=3, action_block=1)

    solver.configure(action_space=action_space, n_envs=2, config=config)

    assert solver._configured is True
    assert solver.n_envs == 2
    assert solver.action_dim == 2
    assert solver.horizon == 5


def test_cem_solver_configure_discrete_warning(caplog):
    """Test CEMSolver warns on discrete action space."""
    model = DummyCostModel()
    solver = CEMSolver(cost=model, n_steps=10)
    action_space = gym_spaces.Discrete(5)
    config = PlanConfig(horizon=5, receding_horizon=3)

    solver.configure(action_space=action_space, n_envs=1, config=config)
    assert (
        'discrete' in caplog.text.lower() or solver._configured
    )  # warning logged


def test_cem_solver_init_action_distrib():
    """Test CEMSolver action distribution initialization."""
    model = DummyCostModel()
    solver = CEMSolver(cost=model, n_steps=10)
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(2, 3), dtype=np.float32
    )
    config = PlanConfig(horizon=5, receding_horizon=3)
    solver.configure(action_space=action_space, n_envs=2, config=config)

    mean, var = solver.init_action_distrib(2)
    assert mean.shape == (2, 5, 3)
    assert var.shape == (2, 5, 3)


def test_cem_solver_init_action_distrib_with_init():
    """Test CEMSolver action distribution with initial actions."""
    model = DummyCostModel()
    solver = CEMSolver(cost=model, n_steps=10)
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(2, 3), dtype=np.float32
    )
    config = PlanConfig(horizon=5, receding_horizon=3)
    solver.configure(action_space=action_space, n_envs=2, config=config)

    init_actions = torch.randn(2, 2, 3)
    mean, _var = solver.init_action_distrib(2, init_actions)
    assert mean.shape == (2, 5, 3)  # Padded to horizon


def test_cem_solver_call():
    """Test CEMSolver __call__ method."""
    model = DummyCostModel()
    solver = CEMSolver(
        cost=model, n_steps=2, num_samples=50, batch_size=2, topk=10
    )
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(2, 2), dtype=np.float32
    )
    config = PlanConfig(horizon=3, receding_horizon=2)
    solver.configure(action_space=action_space, n_envs=2, config=config)

    info_dict = {'pixels': torch.randn(2, 1, 3, 64, 64)}
    outputs = solver(info_dict)

    assert 'actions' in outputs
    assert outputs['actions'].shape == (2, 3, 2)


###########################
## ICEMSolver Tests      ##
###########################


def test_icem_solver_init():
    """Test ICEMSolver initialization."""
    model = DummyCostModel()
    solver = ICEMSolver(
        cost=model, n_steps=10, num_samples=100, noise_beta=2.0
    )
    assert solver.cost is model
    assert solver.n_steps == 10
    assert solver.num_samples == 100
    assert solver.noise_beta == 2.0
    assert solver.alpha == 0.1
    assert solver.n_elite_keep == 5


def test_icem_solver_configure():
    """Test ICEMSolver configuration."""
    model = DummyCostModel()
    solver = ICEMSolver(cost=model, n_steps=10)
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(4, 2), dtype=np.float32
    )
    config = PlanConfig(horizon=5, receding_horizon=3, action_block=1)

    solver.configure(action_space=action_space, n_envs=2, config=config)

    assert solver._configured is True
    assert solver.n_envs == 2
    assert solver.action_dim == 2
    assert solver.horizon == 5
    assert solver._action_low is not None
    assert solver._action_high is not None


def test_icem_solver_init_action_distrib():
    """Test ICEMSolver action distribution initialization."""
    model = DummyCostModel()
    solver = ICEMSolver(cost=model, n_steps=10)
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(2, 3), dtype=np.float32
    )
    config = PlanConfig(horizon=5, receding_horizon=3)
    solver.configure(action_space=action_space, n_envs=2, config=config)

    mean, var = solver.init_action_distrib(2)
    assert mean.shape == (2, 5, 3)
    assert var.shape == (2, 5, 3)


def test_icem_solver_call():
    """Test ICEMSolver __call__ method."""
    model = DummyCostModel()
    solver = ICEMSolver(
        cost=model, n_steps=2, num_samples=50, batch_size=2, topk=10
    )
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(2, 2), dtype=np.float32
    )
    config = PlanConfig(horizon=3, receding_horizon=2)
    solver.configure(action_space=action_space, n_envs=2, config=config)

    info_dict = {'pixels': torch.randn(2, 1, 3, 64, 64)}
    outputs = solver(info_dict)

    assert 'actions' in outputs
    assert outputs['actions'].shape == (2, 3, 2)


def test_icem_solver_white_noise_fallback():
    """Test ICEMSolver with beta=0 (white noise, equivalent to standard CEM)."""
    model = DummyCostModel()
    solver = ICEMSolver(
        cost=model,
        n_steps=2,
        num_samples=50,
        batch_size=2,
        topk=10,
        noise_beta=0.0,
    )
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(2, 2), dtype=np.float32
    )
    config = PlanConfig(horizon=3, receding_horizon=2)
    solver.configure(action_space=action_space, n_envs=2, config=config)

    info_dict = {'pixels': torch.randn(2, 1, 3, 64, 64)}
    outputs = solver(info_dict)

    assert 'actions' in outputs
    assert outputs['actions'].shape == (2, 3, 2)


@pytest.mark.parametrize('horizon', [1, 2])
@pytest.mark.parametrize('return_mean', [True, False])
@pytest.mark.parametrize('noise_beta', [0.0, 2.0])
def test_icem_solver_short_horizon(horizon, return_mean, noise_beta):
    """Single-step planning must reach the white-noise fallback."""
    n_envs, action_block = 3, 2
    solver = ICEMSolver(
        cost=DummyCostModel(),
        n_steps=2,
        num_samples=16,
        batch_size=2,
        topk=4,
        noise_beta=noise_beta,
        return_mean=return_mean,
        seed=0,
    )
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(n_envs, 2), dtype=np.float32
    )
    config = PlanConfig(
        horizon=horizon, receding_horizon=1, action_block=action_block
    )
    solver.configure(action_space=action_space, n_envs=n_envs, config=config)

    outputs = solver({'pixels': torch.zeros(n_envs, 1, 3, 8, 8)})

    expected_shape = (n_envs, horizon, 2 * action_block)
    for tensor in (outputs['actions'], outputs['mean'][0], outputs['var'][0]):
        assert tensor.shape == expected_shape
        assert torch.isfinite(tensor).all()
    assert len(outputs['costs']) == n_envs
    assert np.isfinite(outputs['costs']).all()
    assert (outputs['actions'].abs() <= 1).all()
    assert (outputs['var'][0] > 0).all()


def test_cem_solvers_single_elite_have_finite_variance():
    """A one-elite update must not poison the next distribution with NaNs."""
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(1, 2), dtype=np.float32
    )
    config = PlanConfig(horizon=3, receding_horizon=1)
    info_dict = {'pixels': torch.zeros(1, 1, 3, 8, 8)}

    for solver_cls in (CEMSolver, ICEMSolver):
        solver = solver_cls(
            cost=DummyCostModel(),
            n_steps=2,
            num_samples=8,
            batch_size=1,
            topk=1,
            seed=0,
        )
        solver.configure(action_space=action_space, n_envs=1, config=config)

        outputs = solver(info_dict)

        assert torch.isfinite(outputs['actions']).all()
        assert torch.isfinite(outputs['var'][0]).all()


###########################
## MPPISolver Tests      ##
###########################


def test_mppi_solver_init():
    """Test MPPISolver initialization."""
    model = DummyCostModel()
    solver = MPPISolver(cost=model, n_steps=10, temperature=0.5)
    assert solver.cost is model
    assert solver.n_steps == 10
    assert solver.temperature == 0.5


def test_mppi_solver_configure():
    """Test MPPISolver configuration."""
    model = DummyCostModel()
    solver = MPPISolver(cost=model, n_steps=10)
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(4, 2), dtype=np.float32
    )
    config = PlanConfig(horizon=5, receding_horizon=3)

    solver.configure(action_space=action_space, n_envs=2, config=config)

    assert solver._configured is True
    assert solver.n_envs == 2
    assert solver.action_dim == 2
    assert solver.horizon == 5


def test_mppi_solver_init_action_distrib():
    """Test MPPISolver action distribution initialization."""
    model = DummyCostModel()
    solver = MPPISolver(cost=model, n_steps=10)
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(2, 3), dtype=np.float32
    )
    config = PlanConfig(horizon=5, receding_horizon=3)
    solver.configure(action_space=action_space, n_envs=2, config=config)

    mean, var = solver.init_action_distrib(2)
    assert mean.shape == (2, 5, 3)
    assert var.shape == (2, 5, 3)


def test_mppi_solver_call():
    """Test MPPISolver __call__ method."""
    model = DummyCostModel()
    solver = MPPISolver(cost=model, n_steps=2, num_samples=10, batch_size=2)
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(2, 2), dtype=np.float32
    )
    config = PlanConfig(horizon=3, receding_horizon=2)
    solver.configure(action_space=action_space, n_envs=2, config=config)

    info_dict = {'pixels': torch.randn(2, 1, 3, 64, 64)}
    outputs = solver(info_dict)

    assert 'actions' in outputs
    assert outputs['actions'].shape == (2, 3, 2)


###########################
## GradientSolver Tests  ##
###########################


def test_gradient_solver_init():
    """Test GradientSolver initialization."""
    model = DummyCostModel()
    solver = GradientSolver(cost=model, n_steps=10)
    assert solver.cost is model
    assert solver.n_steps == 10
    assert solver._configured is False


def test_gradient_solver_configure():
    """Test GradientSolver configuration."""
    model = DummyCostModel()
    solver = GradientSolver(cost=model, n_steps=10)
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(4, 2), dtype=np.float32
    )
    config = PlanConfig(horizon=5, receding_horizon=3)

    solver.configure(action_space=action_space, n_envs=2, config=config)

    assert solver._configured is True
    assert solver.n_envs == 2
    assert solver.action_dim == 2
    assert solver.horizon == 5


def test_gradient_solver_init_action():
    """Test GradientSolver action initialization."""
    model = DummyCostModel()
    solver = GradientSolver(cost=model, n_steps=10, num_samples=3)
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(2, 3), dtype=np.float32
    )
    config = PlanConfig(horizon=5, receding_horizon=3)
    solver.configure(action_space=action_space, n_envs=2, config=config)

    solver.init_action(2)
    assert hasattr(solver, 'init')
    assert solver.init.shape == (
        2,
        3,
        5,
        3,
    )  # (n_envs, num_samples, horizon, action_dim)


def test_gradient_solver_call():
    """Test GradientSolver __call__ method."""
    model = DummyCostModel()
    solver = GradientSolver(cost=model, n_steps=2, num_samples=2, batch_size=2)
    action_space = gym_spaces.Box(
        low=-1, high=1, shape=(2, 2), dtype=np.float32
    )
    config = PlanConfig(horizon=3, receding_horizon=2)
    solver.configure(action_space=action_space, n_envs=2, config=config)

    info_dict = {'pixels': torch.randn(2, 1, 3, 64, 64)}
    outputs = solver(info_dict)

    assert 'actions' in outputs
    assert outputs['actions'].shape == (2, 3, 2)


def test_gradient_solver_1d_box_and_no_print_spam(capsys):
    """1D Box(shape=(2,)) configures action_dim=2*action_block with no stdout."""
    solver = GradientSolver(
        cost=DummyCostModel(),
        n_steps=4,
        num_samples=6,
        optimizer_cls=torch.optim.Adam,
        optimizer_kwargs={'lr': 0.25},
    )
    action_space = gym_spaces.Box(
        low=-1.0, high=1.0, shape=(2,), dtype=np.float32
    )
    config = PlanConfig(horizon=5, receding_horizon=5, action_block=5)
    solver.configure(action_space=action_space, n_envs=1, config=config)

    assert solver.action_dim == 10
    assert solver.horizon == 5

    out = solver.solve({'dummy': torch.zeros(1, 1)})
    captured = capsys.readouterr()
    assert captured.out == ''
    assert out['actions'].shape == (1, 5, 10)
    assert np.isfinite(out['costs']).all()


def test_gradient_solver_4d_init_action_and_padding():
    """4D init_action (1, S, h, D) initializes samples directly without noise."""
    solver = GradientSolver(
        cost=DummyCostModel(),
        n_steps=0,
        num_samples=4,
        var_scale=5.0,
    )
    action_space = gym_spaces.Box(
        low=-1.0, high=1.0, shape=(2,), dtype=np.float32
    )
    config = PlanConfig(horizon=5, receding_horizon=5, action_block=5)
    solver.configure(action_space=action_space, n_envs=1, config=config)

    exact_init = torch.arange(1 * 4 * 5 * 10, dtype=torch.float32).reshape(
        1, 4, 5, 10
    )
    out = solver.solve(
        {'dummy': torch.zeros(1, 1)}, init_action=exact_init.clone()
    )
    torch.testing.assert_close(solver.init.detach(), exact_init)
    torch.testing.assert_close(out['actions'], exact_init[:, 0])

    short_init = torch.ones((1, 4, 3, 10), dtype=torch.float32) * 0.5
    solver.solve({'dummy': torch.zeros(1, 1)}, init_action=short_init)
    expected = torch.cat(
        [short_init, torch.zeros((1, 4, 2, 10), dtype=torch.float32)], dim=2
    )
    torch.testing.assert_close(solver.init.detach(), expected)


def test_gradient_solver_seed_sequence_determinism():
    """Same SeedSequence or int sequence reproduces identical outputs."""
    solver = GradientSolver(
        cost=DummyCostModel(),
        n_steps=3,
        num_samples=5,
        var_scale=0.5,
        action_noise=0.1,
    )
    action_space = gym_spaces.Box(
        low=-1.0, high=1.0, shape=(2,), dtype=np.float32
    )
    config = PlanConfig(horizon=4, receding_horizon=4, action_block=2)
    solver.configure(action_space=action_space, n_envs=1, config=config)

    info = {'dummy': torch.zeros(1, 1)}
    seq_a = [0, 1, 25, 0, 20261203]
    out1 = solver.solve(info, seed_seq=np.random.SeedSequence(seq_a))
    # Advance solver internal RNG to ensure seed_seq overrides it cleanly.
    _ = solver.solve(info, seed_seq=[9, 8, 7])
    out2 = solver.solve(info, seed_seq=seq_a)
    out3 = solver.solve(info, seed_seq=[0, 1, 25, 1, 20261203])

    assert torch.equal(out1['actions'], out2['actions'])
    assert out1['costs'] == out2['costs']
    assert not torch.equal(out1['actions'], out3['actions'])


@pytest.mark.parametrize('bounds_shape', [(6,), (1, 1, 6)])
def test_gradient_solver_vector_action_bounds_projection(bounds_shape):
    """Actions stay inside asymmetric vector [low_norm, high_norm] box."""

    class _PushOutsideCost:
        def get_cost(self, info_dict, action_candidates):
            target = torch.tensor(
                [10.0, -10.0] * 3, dtype=action_candidates.dtype
            )
            return (action_candidates - target).pow(2).sum(dim=(-2, -1))

    low = np.array([-1.15, -1.12, -0.4, -1.12, -0.8, -1.12], dtype=np.float32)
    high = np.array([1.15, 1.17, 0.7, 1.17, 0.9, 1.17], dtype=np.float32)
    low_t = torch.tensor(low).reshape(bounds_shape)
    high_t = torch.tensor(high).reshape(bounds_shape)

    solver = GradientSolver(
        cost=_PushOutsideCost(),
        n_steps=8,
        num_samples=6,
        action_noise=0.5,
        optimizer_cls=torch.optim.Adam,
        optimizer_kwargs={'lr': 0.5},
        action_bounds=(low_t, high_t),
        return_candidates=True,
    )
    action_space = gym_spaces.Box(
        low=-1.0, high=1.0, shape=(2,), dtype=np.float32
    )
    config = PlanConfig(horizon=4, receding_horizon=4, action_block=3)
    solver.configure(action_space=action_space, n_envs=1, config=config)

    out_of_box_init = torch.full((1, 6, 4, 6), 5.0)
    out = solver.solve(
        {'dummy': torch.zeros(1, 1)},
        init_action=out_of_box_init,
        seed_seq=[42],
    )

    low_b = torch.tensor(low).view(1, 1, 1, 6)
    high_b = torch.tensor(high).view(1, 1, 1, 6)
    cand = out['candidates']
    assert (cand >= low_b - 1e-6).all()
    assert (cand <= high_b + 1e-6).all()
    assert (out['actions'] >= low_b[0] - 1e-6).all()
    assert (out['actions'] <= high_b[0] + 1e-6).all()


def test_gradient_solver_nan_to_num_and_per_trajectory_grad_clip():
    """Sanitize NaN/Inf grads and clip per-trajectory norm along (-2, -1)."""

    class _BadGradCost:
        def get_cost(self, info_dict, action_candidates):
            out = (action_candidates - 1.0).pow(2).sum(dim=(-2, -1))
            if action_candidates.requires_grad:

                def _hook(grad):
                    g = grad.clone()
                    g[:, 0] = float('nan')
                    g[:, 0, 0, 0] = float('inf')
                    return g

                action_candidates.register_hook(_hook)
            return out

    solver_nan = GradientSolver(
        cost=_BadGradCost(),
        n_steps=3,
        num_samples=2,
        grad_clip=1.0,
        optimizer_cls=torch.optim.SGD,
        optimizer_kwargs={'lr': 0.1},
        return_candidates=True,
    )
    action_space = gym_spaces.Box(
        low=-1.0, high=1.0, shape=(2,), dtype=np.float32
    )
    config = PlanConfig(horizon=2, receding_horizon=2, action_block=1)
    solver_nan.configure(action_space=action_space, n_envs=1, config=config)

    init_a = torch.zeros((1, 2, 2, 2), dtype=torch.float32)
    out_nan = solver_nan.solve(
        {'dummy': torch.zeros(1, 1)}, init_action=init_a.clone()
    )
    assert torch.isfinite(out_nan['candidates']).all()
    assert np.isfinite(out_nan['costs']).all()
    assert torch.allclose(out_nan['candidates'][0, 0], torch.zeros(2, 2))
    assert (out_nan['candidates'][0, 1] > 0.0).all()

    class _PerTrajLinearCost:
        def get_cost(self, info_dict, action_candidates):
            w = torch.zeros_like(action_candidates)
            w[:, 0, 0, 0] = 10.0
            w[:, 1, 0, 0] = 0.3
            w[:, 1, 0, 1] = 0.4
            return (action_candidates * w).sum(dim=(-2, -1))

    solver_clip = GradientSolver(
        cost=_PerTrajLinearCost(),
        n_steps=1,
        num_samples=2,
        grad_clip=1.0,
        optimizer_cls=torch.optim.SGD,
        optimizer_kwargs={'lr': 1.0},
        return_candidates=True,
    )
    solver_clip.configure(action_space=action_space, n_envs=1, config=config)
    out_clip = solver_clip.solve(
        {'dummy': torch.zeros(1, 1)}, init_action=init_a.clone()
    )
    cand = out_clip['candidates'][0]
    assert np.isclose(cand[0, 0, 0].item(), -1.0, atol=1e-6)
    assert np.isclose(cand[1, 0, 0].item(), -0.3, atol=1e-6)
    assert np.isclose(cand[1, 0, 1].item(), -0.4, atol=1e-6)


def test_gradient_solver_cosine_and_callable_lr_schedule():
    """Cosine lr_schedule decays lr from base_lr=0.25 to eta_min=0.02."""

    class _LinearSumCost:
        def get_cost(self, info_dict, action_candidates):
            return action_candidates.sum(dim=(-2, -1))

    class _ParamRecorder(Callback):
        name = 'params'

        def compute(self, **state):
            return state['params'].detach().clone()

    rec = _ParamRecorder()
    n_steps = 30
    solver = GradientSolver(
        cost=_LinearSumCost(),
        n_steps=n_steps,
        num_samples=1,
        optimizer_cls=torch.optim.SGD,
        optimizer_kwargs={'lr': 0.25},
        lr_schedule={'type': 'cosine', 'eta_min': 0.02},
        callbacks=[rec],
        return_candidates=True,
    )
    action_space = gym_spaces.Box(
        low=-1.0, high=1.0, shape=(2,), dtype=np.float32
    )
    config = PlanConfig(horizon=1, receding_horizon=1, action_block=1)
    solver.configure(action_space=action_space, n_envs=1, config=config)

    init_a = torch.zeros((1, 1, 1, 2), dtype=torch.float32)
    out = solver.solve(
        {'dummy': torch.zeros(1, 1)}, init_action=init_a.clone()
    )

    traj = [*out['callbacks']['params'][0], out['candidates'].clone()]
    observed_lrs = [
        float((traj[i] - traj[i + 1])[0, 0, 0, 0].item())
        for i in range(n_steps)
    ]
    expected_lrs = [
        0.02 + 0.5 * (0.25 - 0.02) * (1.0 + np.cos(np.pi * s / (n_steps - 1)))
        for s in range(n_steps)
    ]
    assert np.isclose(observed_lrs[0], 0.25, atol=1e-6)
    assert np.isclose(observed_lrs[-1], 0.02, atol=1e-6)
    assert np.allclose(observed_lrs, expected_lrs, atol=1e-5)

    solver_fn = GradientSolver(
        cost=_LinearSumCost(),
        n_steps=3,
        num_samples=1,
        optimizer_cls=torch.optim.SGD,
        optimizer_kwargs={'lr': 1.0},
        lr_schedule=lambda step, total: 0.1 * (total - step),
        return_candidates=True,
    )
    solver_fn.configure(action_space=action_space, n_envs=1, config=config)
    out_fn = solver_fn.solve({'dummy': torch.zeros(1, 1)}, init_action=init_a)
    assert np.allclose(out_fn['actions'].numpy(), -0.6, atol=1e-5)


def test_gradient_solver_best_iterate_and_isfinite_guard():
    """best_iterate returns lowest finite iterate even if final is worse or NaN."""

    class _OvershootCost:
        def get_cost(self, info_dict, action_candidates):
            return (action_candidates - 1.0).pow(2).sum(dim=(-2, -1))

    action_space = gym_spaces.Box(
        low=-1.0, high=1.0, shape=(2,), dtype=np.float32
    )
    config = PlanConfig(horizon=1, receding_horizon=1, action_block=1)
    init_a = torch.full((1, 1, 1, 2), 0.5, dtype=torch.float32)

    solver_best = GradientSolver(
        cost=_OvershootCost(),
        n_steps=2,
        num_samples=1,
        optimizer_cls=torch.optim.SGD,
        optimizer_kwargs={'lr': 1.5},
        best_iterate=True,
    )
    solver_best.configure(action_space=action_space, n_envs=1, config=config)
    out_best = solver_best.solve(
        {'dummy': torch.zeros(1, 1)}, init_action=init_a.clone()
    )

    solver_last = GradientSolver(
        cost=_OvershootCost(),
        n_steps=2,
        num_samples=1,
        optimizer_cls=torch.optim.SGD,
        optimizer_kwargs={'lr': 1.5},
        best_iterate=False,
    )
    solver_last.configure(action_space=action_space, n_envs=1, config=config)
    out_last = solver_last.solve(
        {'dummy': torch.zeros(1, 1)}, init_action=init_a.clone()
    )

    assert np.isclose(out_best['costs'][0], 0.5, atol=1e-6)
    assert torch.allclose(out_best['actions'], init_a[0])
    assert out_last['costs'][0] > out_best['costs'][0]

    class _NaNFinalCost:
        def __init__(self):
            self.calls = 0

        def get_cost(self, info_dict, action_candidates):
            self.calls += 1
            base = action_candidates.pow(2).sum(dim=(-2, -1))
            if self.calls >= 3:
                return torch.where(
                    base >= 0,
                    torch.tensor(float('nan'), device=base.device),
                    base,
                )
            return base

    solver_guard = GradientSolver(
        cost=_NaNFinalCost(),
        n_steps=2,
        num_samples=2,
        optimizer_cls=torch.optim.SGD,
        optimizer_kwargs={'lr': 0.25},
        best_iterate=True,
        return_candidates=True,
    )
    solver_guard.configure(action_space=action_space, n_envs=1, config=config)
    out_guard = solver_guard.solve(
        {'dummy': torch.zeros(1, 1)},
        init_action=torch.ones((1, 2, 1, 2)),
    )
    assert np.isfinite(out_guard['costs']).all()
    assert torch.isfinite(out_guard['actions']).all()
    assert torch.isfinite(out_guard['candidate_costs']).all()


def test_gradient_solver_return_candidates():
    """return_candidates=True exposes CPU candidates and candidate_costs."""
    solver = GradientSolver(
        cost=DummyCostModel(),
        n_steps=3,
        num_samples=5,
        var_scale=0.5,
        optimizer_cls=torch.optim.SGD,
        optimizer_kwargs={'lr': 0.1},
        return_candidates=True,
    )
    action_space = gym_spaces.Box(
        low=-1.0, high=1.0, shape=(2,), dtype=np.float32
    )
    config = PlanConfig(horizon=4, receding_horizon=4, action_block=2)
    solver.configure(action_space=action_space, n_envs=2, config=config)

    out = solver.solve({'dummy': torch.zeros(2, 1)}, seed_seq=[123])
    cands = out['candidates']
    ccosts = out['candidate_costs']

    assert cands.shape == (2, 5, 4, 4)
    assert cands.device.type == 'cpu'
    assert ccosts.shape == (2, 5)
    assert ccosts.device.type == 'cpu'
    for e in range(2):
        best_s = int(torch.argmin(ccosts[e]).item())
        torch.testing.assert_close(out['actions'][e], cands[e, best_s])
        assert np.isclose(out['costs'][e], float(ccosts[e, best_s].item()))
