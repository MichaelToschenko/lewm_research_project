# Models and Planned Add-Ons

This document summarizes the base latent world model and the planned add-ons evaluated under the unified Two-Room $2^3$ diagnostic protocol (`Model x Cost x Search`, 8 training seeds `0..7`, horizons $k \in \{25, 50, 100, 200\}$).

## Summary Matrix

| Role / Primary Axis | Method | Reference | Core Mechanism | Status |
| :--- | :--- | :--- | :--- | :--- |
| Base | **Base LeWM** | [Maes et al., 2026](https://arxiv.org/abs/2603.19312) | 1-step AR latent predictor + `SIGReg` ($\lambda = 0.09$), latent L2 cost, CEM | Completed (8 seeds) |
| Model | **VLWM (P1)** | [arXiv:2606.21775](https://arxiv.org/abs/2606.21775) | Multi-step action-chunk predictor ($K_{\max}=5$) with curriculum | Planned |
| Cost | **Value-Guided JEPA** | [Destrade et al., 2026](https://arxiv.org/abs/2601.00844) | Joint encoder/predictor training with IQL value shaping | Planned |
| Search (1st-order) | **GD / PGD** | Bharadhwaj et al., 2020 | Gradient-based action optimization through frozen `Base LeWM` | Planned |
| Search + Action Model | **LeWAM** | [Balestriero, 2026](https://arxiv.org/abs/2610.12818) | Mixture-of-Transformers world + Flow Matching action generator | Planned |
| Hierarchy | **H-JEPA** | [Zhang et al., 2026](https://arxiv.org/abs/2610.06805) | Two-level JEPA hierarchy producing macro latent subgoals | Planned |
| Reserve baseline | **PLDM** | [Sobal et al., 2025](https://arxiv.org/abs/2502.14819) | Multi-regularizer JEPA (`VICReg + temp + IDM`) evaluated with CEM | Reserve |

---

## Base LeWM

[LeWorldModel (LeWM)](https://arxiv.org/abs/2603.19312) trains a visual encoder $E_\theta$ (`ViT-Tiny`) and a 1-step autoregressive latent predictor $P_\theta$ end-to-end from pixels using a single anti-collapse regularizer, `SIGReg` (from [LeJEPA](https://arxiv.org/abs/2511.08544)), which pushes embeddings toward an isotropic Gaussian distribution.

### Training Objective

$$
\mathcal{L}_{\text{LeWM}} = \mathcal{L}_{\text{pred}} + \lambda \, \mathcal{L}_{\text{SIGReg}}, \qquad
\mathcal{L}_{\text{pred}} = \| \hat{z}_{t+1} - z_{t+1} \|_2^2
$$

with $\lambda = 0.09$. At test time, planning minimizes terminal latent squared error against the encoded goal image $z_g$ using the Cross-Entropy Method (CEM):

$$
J_{\text{latent}}(a_{0:H-1}) = \| \hat{z}_H - z_g \|_2^2.
$$

---

## Model Axis: VLWM (P1)

[VLWM](https://arxiv.org/abs/2606.21775) replaces single-step rollouts with multi-step prediction over fixed action chunks (up to $K_{\max} = 5$ steps) trained with a horizon curriculum on top of the `LeWM + SIGReg` backbone. Jumping across multiple steps in one forward pass tests whether multi-step chunk prediction reduces compounding rollout error and out-of-distribution (OOD) hallucinations exposed by exhaustive search (Row 7).

### Training Objective

$$
\mathcal{L}_{\text{VLWM}} = \sum_{k=1}^{K} \| P_\theta(z_t, a_{t:t+k-1}) - z_{t+k} \|_2^2 + \lambda \, \mathcal{L}_{\text{SIGReg}}.
$$

---

## Cost Axis: Value-Guided JEPA

[Value-Guided JEPA](https://arxiv.org/abs/2601.00844) shapes the latent space jointly with a learned goal-conditioned value function $V_\psi(z, z_g)$ trained by expectile Bellman regression (IQL, $\gamma = 0.98$, $\tau = 0.80$). Training the encoder, predictor, and value head jointly aligns latent geometry with reachability around obstacles (such as the Two-Room wall), directly targeting the cost bottleneck.

### Training Objective

$$
\mathcal{L}_{\text{VG-JEPA}} = \mathcal{L}_{\text{pred}} + \lambda \, \mathcal{L}_{\text{SIGReg}} + \beta \, \mathcal{L}_{\text{VF}}, \qquad
\mathcal{L}_{\text{VF}} = \mathbb{E}\left[ L_2^\tau\!\left(r + \gamma \bar{V}(z_{t+1}, z_g) - V_\psi(z_t, z_g)\right) \right]
$$

where $L_2^\tau(u) = |\tau - \mathbb{1}(u < 0)| \, u^2$. Planning minimizes $-V_\psi(\hat{z}_H, z_g)$.

---

## Search Axis: GD / PGD

Gradient Descent / Projected Gradient Descent optimizes the continuous action sequence $a_{0:H-1} \in [-1, 1]^{H \times d}$ directly by backpropagating through the differentiable rollout of a frozen `Base LeWM` checkpoint:

$$
a^{(m+1)} = \Pi_{[-1, 1]}\!\left( a^{(m)} - \eta \, \nabla_{a} J(\hat{z}_H(a^{(m)}), z_g) \right).
$$

Because it requires zero retraining, it directly tests whether continuous gradient search exploits OOD pockets in the learned latent dynamics more or less strongly than CEM and discrete $17^5$ grid enumeration.

---

## Search + Action Model Axis: LeWAM

[LeWAM](https://arxiv.org/abs/2610.12818) combines a latent world model and a goal-conditioned Flow Matching action generator inside a shared Mixture-of-Transformers architecture. At test time, candidate plans are sampled from the flow policy $\pi_\phi(a_{0:H-1} \mid z_t, z_g)$ and refined by gradient steps anchored to the policy proposal:

$$
\min_{a_{0:H-1}} \; J(\hat{z}_H(a), z_g) + \alpha \| a - a_{\text{flow}} \|_2^2.
$$

This keeps search close to the in-distribution action manifold while retaining test-time optimization.

---

## Hierarchy Axis: H-JEPA

[H-JEPA](https://arxiv.org/abs/2610.06805) introduces a two-level temporal JEPA hierarchy. A high-level predictor plans over coarse macro-steps to propose intermediate latent subgoals $\tilde{z}_{t+\Delta}$, and a low-level planner tracks each subgoal over fine steps:

$$
\tilde{z}_{t+\Delta} = \arg\min_{z'} J_{\text{high}}(z', z_g), \qquad
a_{t:t+\Delta-1} = \arg\min_{a} \| \hat{z}_{t+\Delta}(a) - \tilde{z}_{t+\Delta} \|_2^2.
$$

Decomposing long-horizon tasks into shorter subgoals tests whether temporal abstraction overcomes long-range cost traps.

---

## Reserve Baseline: PLDM

[PLDM](https://arxiv.org/abs/2502.14819) is an earlier end-to-end JEPA baseline that prevents collapse with four separate regularizers (variance, covariance, temporal smoothness, and inverse dynamics) instead of `SIGReg`:

$$
\mathcal{L}_{\text{PLDM}} = \mathcal{L}_{\text{pred}} + \alpha \mathcal{L}_{\text{std}} + \beta \mathcal{L}_{\text{cov}} + \delta \mathcal{L}_{\text{temp}} + \omega \mathcal{L}_{\text{idm}}.
$$

When included, it is evaluated with the same CEM planner and 8-row cube as `Base LeWM`.
