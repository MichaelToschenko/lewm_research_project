"""Gradient-based solver for model-based planning."""

import logging
import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium.spaces import Box

from .callbacks import Callback
from .solver import Costable
from .utils import prepare_init_action

logger = logging.getLogger(__name__)


class GradientSolver(torch.nn.Module):
    """Gradient-based solver using backpropagation through the world model.

    Unlike sampling-based solvers, this solver optimizes actions via gradient
    descent and therefore assumes the cost is differentiable with respect to
    the actions (i.e. ``cost.get_cost`` produces a cost that ``requires_grad``
    and supports ``backward()``).

    Args:
        cost: Cost object to plan against (a Costable, e.g. a ShootingCostEvaluator).
            Must be differentiable w.r.t. the actions for gradients to flow.
        n_steps: Number of gradient descent iterations.
        batch_size: Number of environments to process in parallel.
        var_scale: Initial variance scale for action perturbations.
        num_samples: Number of action samples to optimize in parallel.
        action_noise: Noise added to actions during optimization.
        device: Device for tensor computations.
        seed: Random seed for reproducibility.
        optimizer_cls: PyTorch optimizer class to use.
        optimizer_kwargs: Keyword arguments for the optimizer.
    """

    def __init__(
        self,
        cost: Costable,
        n_steps: int,
        batch_size: int | None = None,
        var_scale: float = 1,
        num_samples: int = 1,
        action_noise: float = 0.0,
        device: str | torch.device = 'cpu',
        seed: int = 1234,
        optimizer_cls: type[torch.optim.Optimizer] = torch.optim.SGD,
        optimizer_kwargs: dict | None = None,
        grad_clip: float | None = None,
        callbacks: list[Callback] | None = None,
        action_bounds: tuple[
            torch.Tensor | np.ndarray | list[float],
            torch.Tensor | np.ndarray | list[float],
        ]
        | None = None,
        lr_schedule: Callable[[int, int], float]
        | dict[str, Any]
        | None = None,
        best_iterate: bool = False,
        return_candidates: bool = False,
    ) -> None:
        super().__init__()
        self.cost = cost
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.num_samples = num_samples
        self.var_scale = var_scale
        self.action_noise = action_noise
        self.device = device
        self.torch_gen = torch.Generator(device=device).manual_seed(seed)

        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = (
            optimizer_kwargs if optimizer_kwargs is not None else {'lr': 1.0}
        )
        self.grad_clip = grad_clip
        self.callbacks = list(callbacks) if callbacks else []
        self.action_bounds = action_bounds
        self.lr_schedule = lr_schedule
        self.best_iterate = bool(best_iterate)
        self.return_candidates = bool(return_candidates)

        try:
            self._dtype = next(cost.parameters()).dtype
        except (AttributeError, StopIteration):
            self._dtype = torch.float32

        self._configured = False
        self._n_envs = None
        self._action_dim = None
        self._config = None

    def configure(
        self, *, action_space: gym.Space, n_envs: int, config: Any
    ) -> None:
        """Configure the solver with environment specifications."""
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config
        self._action_dim = (
            int(action_space.shape[0])
            if len(action_space.shape) == 1
            else int(np.prod(action_space.shape[1:]))
        )
        self._configured = True

        if not isinstance(action_space, Box):
            logger.warning(
                f'Action space is discrete, got {type(action_space)}. GradientSolver may not work as expected.'
            )

    @property
    def n_envs(self) -> int:
        """Number of parallel environments."""
        return self._n_envs

    @property
    def action_dim(self) -> int:
        """Flattened action dimension including action_block grouping."""
        return self._action_dim * self._config.action_block

    @property
    def horizon(self) -> int:
        """Planning horizon in timesteps."""
        return self._config.horizon

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        """Make solver callable, forwarding to solve()."""
        return self.solve(*args, **kwargs)

    def _bounds_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.action_bounds is not None
        low, high = self.action_bounds
        low_t = torch.as_tensor(low, device=self.device, dtype=self.dtype)
        high_t = torch.as_tensor(high, device=self.device, dtype=self.dtype)
        return low_t, high_t

    def _resolve_lr(self, step: int, base_lr: float) -> float:
        if self.lr_schedule is None:
            return base_lr
        if isinstance(self.lr_schedule, dict):
            sched_type = self.lr_schedule.get('type')
            if sched_type != 'cosine':
                raise ValueError(
                    f'Unsupported lr_schedule type: {sched_type!r}'
                )
            eta_min = float(self.lr_schedule['eta_min'])
            denom = max(1, self.n_steps - 1)
            return eta_min + 0.5 * (base_lr - eta_min) * (
                1.0 + math.cos(math.pi * step / denom)
            )
        if callable(self.lr_schedule):
            return float(self.lr_schedule(step, self.n_steps))
        raise TypeError(f'Unsupported lr_schedule: {type(self.lr_schedule)}')

    def init_action(
        self,
        n_envs: int,
        actions: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        """Initialize the action tensor for optimization."""
        gen = generator if generator is not None else self.torch_gen

        if actions is not None and actions.ndim == 4:
            assert actions.shape[0] == n_envs, (
                f'actions batch size {actions.shape[0]} != n_envs {n_envs}'
            )
            assert actions.shape[1] == self.num_samples, (
                f'actions num_samples {actions.shape[1]} != {self.num_samples}'
            )
            assert actions.shape[3] == self.action_dim, (
                f'actions action_dim {actions.shape[3]} != {self.action_dim}'
            )
            remaining = self.horizon - actions.shape[2]
            if remaining > 0:
                pad = torch.zeros(
                    n_envs,
                    self.num_samples,
                    remaining,
                    self.action_dim,
                    dtype=actions.dtype,
                    device=actions.device,
                )
                actions = torch.cat([actions, pad], dim=2)
            actions = actions.to(device=self.device, dtype=self.dtype)
        else:
            if actions is None:
                actions = torch.zeros(
                    (n_envs, 0, self.action_dim), dtype=self.dtype
                )

            # fill remaining action
            remaining = self.horizon - actions.shape[1]

            if remaining > 0:
                new_actions = torch.zeros(
                    n_envs,
                    remaining,
                    self.action_dim,
                    dtype=self.dtype,
                    device=actions.device,
                )
                actions = torch.cat([actions, new_actions], dim=1)

            actions = actions.to(self.device)
            actions = actions.unsqueeze(1).repeat_interleave(
                self.num_samples, dim=1
            )  # add sample dim
            actions[:, 1:] += (
                torch.randn(
                    actions[:, 1:].shape,
                    generator=gen,
                    device=self.device,
                    dtype=self.dtype,
                )
                * self.var_scale
            )  # add small noise to all samples except the first one

        if self.action_bounds is not None:
            low_t, high_t = self._bounds_tensors()
            with torch.no_grad():
                actions = actions.clamp(low_t, high_t)

        # reset actions - re-register when shape differs (batch size may vary across calls)
        if hasattr(self, 'init') and self.init.shape == actions.shape:
            with torch.no_grad():
                self.init.copy_(actions)
        else:
            if 'init' in self._parameters:
                del self._parameters['init']
            self.register_parameter('init', torch.nn.Parameter(actions))

    def solve(
        self,
        info_dict: dict,
        init_action: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        seed_seq: np.random.SeedSequence | Sequence[int] | None = None,
    ) -> dict:
        """Solve the planning problem using gradient descent."""
        start_time = time.time()
        outputs: dict[str, Any] = {
            'costs': [],  # Final cost of the selected sequence, per env
            'actions': None,
        }

        if generator is not None:
            gen = generator
        elif seed_seq is not None:
            ss = (
                seed_seq
                if isinstance(seed_seq, np.random.SeedSequence)
                else np.random.SeedSequence(list(seed_seq))
            )
            gen = torch.Generator(device=self.device).manual_seed(
                int(ss.generate_state(1, dtype=np.uint32)[0])
            )
        else:
            gen = self.torch_gen

        # Batch size is taken from info_dict so callers can solve for a subset of envs
        total_envs = len(next(iter(info_dict.values())))

        with torch.no_grad():
            if init_action is not None and init_action.ndim == 4:
                self.init_action(total_envs, init_action, generator=gen)
            else:
                init_action = prepare_init_action(
                    self.cost,
                    info_dict,
                    init_action,
                    self.horizon,
                    n_envs=total_envs,
                    action_dim=self.action_dim,
                    device=self.device,
                )
                self.init_action(total_envs, init_action, generator=gen)

        for cb in self.callbacks:
            cb.reset()

        # Determine batch size (default to all envs if not specified which can cause memory issues)
        batch_size = (
            self.batch_size if self.batch_size is not None else total_envs
        )

        # Lists to hold results from each batch to be concatenated later
        batch_top_actions_list = []
        batch_candidates_list = []
        batch_candidate_costs_list = []

        # --- Outer Loop: Iterate over batches ---
        for start_idx in range(0, total_envs, batch_size):
            end_idx = min(start_idx + batch_size, total_envs)
            current_bs = end_idx - start_idx

            batch_init = self.init[start_idx:end_idx].clone().detach()
            batch_init.requires_grad = True

            # We initialize the optimizer class passed in __init__ with the kwargs
            optim = self.optimizer_cls([batch_init], **self.optimizer_kwargs)
            base_lrs = [float(pg['lr']) for pg in optim.param_groups]

            best_costs = None
            best_actions = None
            if self.best_iterate:
                best_costs = torch.full(
                    (current_bs, self.num_samples),
                    float('inf'),
                    device=self.device,
                    dtype=torch.float32,
                )
                best_actions = batch_init.detach().clone()

            expanded_infos = {}
            for k, v in info_dict.items():
                v_batch = v[start_idx:end_idx]
                if torch.is_tensor(v):
                    target_dtype = (
                        self.dtype if v_batch.is_floating_point() else None
                    )
                    v_batch = (
                        v_batch.to(device=self.device, dtype=target_dtype)
                        .unsqueeze(1)
                        .expand(
                            current_bs,
                            self.num_samples,
                            *v_batch.shape[1:],
                        )
                    )
                elif isinstance(v, np.ndarray):
                    v_batch = np.repeat(
                        v_batch[:, None, ...], self.num_samples, axis=1
                    )
                expanded_infos[k] = v_batch

            # Perform Gradient Descent for this batch
            for cb in self.callbacks:
                cb.start_batch()

            for step in range(self.n_steps):
                costs = self.cost.get_cost(expanded_infos, batch_init)

                assert isinstance(costs, torch.Tensor), (
                    f'Got {type(costs)} cost, expect torch.Tensor'
                )
                assert (
                    costs.ndim == 2
                    and costs.shape[0] == current_bs
                    and costs.shape[1] == self.num_samples
                ), (
                    f'Cost should be of shape ({current_bs}, {self.num_samples}), got {costs.shape}'
                )
                assert costs.requires_grad, (
                    'Cost must requires_grad for GD solver.'
                )

                if self.best_iterate:
                    with torch.no_grad():
                        assert best_costs is not None
                        assert best_actions is not None
                        if best_costs.dtype != costs.dtype:
                            best_costs = best_costs.to(dtype=costs.dtype)
                        improved = torch.isfinite(costs) & (costs < best_costs)
                        best_costs = torch.where(
                            improved, costs.detach(), best_costs
                        )
                        best_actions = torch.where(
                            improved[..., None, None],
                            batch_init.detach(),
                            best_actions,
                        )

                cost = costs.sum()  # Sum cost for this batch
                cost.backward()

                for cb in self.callbacks:
                    cb(
                        step=step,
                        params=batch_init,
                        cost=cost,
                        costs=costs,
                    )

                if batch_init.grad is not None:
                    batch_init.grad.nan_to_num_(
                        nan=0.0, posinf=0.0, neginf=0.0
                    )
                    if self.grad_clip is not None:
                        norms = torch.linalg.vector_norm(
                            batch_init.grad, dim=(-2, -1), keepdim=True
                        )
                        scale = torch.clamp(
                            self.grad_clip / norms.clamp(min=1e-12), max=1.0
                        )
                        batch_init.grad.mul_(scale)

                if self.lr_schedule is not None:
                    for pg, base_lr in zip(optim.param_groups, base_lrs):
                        pg['lr'] = self._resolve_lr(step, base_lr)

                optim.step()
                optim.zero_grad(set_to_none=True)

                # Add noise
                if self.action_noise > 0:
                    with torch.no_grad():
                        batch_init.add_(
                            torch.randn(
                                batch_init.shape,
                                generator=gen,
                                device=self.device,
                                dtype=self.dtype,
                            )
                            * self.action_noise
                        )

                if self.action_bounds is not None:
                    low_t, high_t = self._bounds_tensors()
                    with torch.no_grad():
                        batch_init.clamp_(low_t, high_t)

            # Update the global self.init with the optimized batch values
            # and evaluate the final candidates (the in-loop costs predate
            # the last optimizer step)
            with torch.no_grad():
                self.init[start_idx:end_idx] = batch_init
                final_costs = self.cost.get_cost(expanded_infos, batch_init)
                if self.best_iterate:
                    assert best_costs is not None
                    assert best_actions is not None
                    if best_costs.dtype != final_costs.dtype:
                        best_costs = best_costs.to(dtype=final_costs.dtype)
                    improved = torch.isfinite(final_costs) & (
                        final_costs < best_costs
                    )
                    sel_costs = torch.where(improved, final_costs, best_costs)
                    sel_actions = torch.where(
                        improved[..., None, None], batch_init, best_actions
                    )
                else:
                    sel_costs = final_costs
                    sel_actions = batch_init

            batch_indices = torch.arange(current_bs, device=self.device)
            top_idx = torch.argmin(sel_costs, dim=1)

            top_actions_batch = sel_actions[batch_indices, top_idx]
            batch_top_actions_list.append(top_actions_batch.detach().cpu())

            # Store the cost of the selected sequence for logging
            outputs['costs'].extend(
                sel_costs[batch_indices, top_idx].cpu().tolist()
            )
            if self.return_candidates:
                batch_candidates_list.append(sel_actions.detach().cpu())
                batch_candidate_costs_list.append(sel_costs.detach().cpu())

        # Concatenate all batch results
        outputs['actions'] = torch.cat(batch_top_actions_list, dim=0)
        if self.return_candidates:
            outputs['candidates'] = torch.cat(batch_candidates_list, dim=0)
            outputs['candidate_costs'] = torch.cat(
                batch_candidate_costs_list, dim=0
            )

        if self.callbacks:
            outputs['callbacks'] = {}
            for cb in self.callbacks:
                cb.end_solve()
                outputs['callbacks'][cb.output_key] = cb.history

        end_time = time.time()
        logger.debug(
            f'GradientSolver.solve completed in {end_time - start_time:.4f} seconds.'
        )

        return outputs
