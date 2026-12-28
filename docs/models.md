# Models and Add-Ons

This document summarizes the base latent world model and the add-ons evaluated under the unified Two-Room $2^3$ diagnostic protocol (`Model x Cost x Search`, 8 training seeds `0..7`, horizons $k \in \{25, 50, 100, 200\}$).

## Summary Matrix

| Role / Primary Axis | Method | Reference | Core Mechanism | Status |
| :--- | :--- | :--- | :--- | :--- |
| Base | **Base LeWM** | [Maes et al., 2026](https://arxiv.org/abs/2603.19312) | 1-step AR latent predictor + `SIGReg` ($\lambda = 0.09$), latent L2 cost, CEM | Completed (8 seeds) |
| Model | **Fast-LeWM** | [Gao & Xu, 2026](https://arxiv.org/abs/2606.26217) | Parallel Action-Prefix Multi-Horizon Prediction on `LeWM + SIGReg` (ICLR 2027) | In progress (8 seeds) |
| Cost | **Value-Guided JEPA** | [Destrade et al., 2026](https://arxiv.org/abs/2601.00844) | Joint encoder/predictor training with IQL value shaping | Planned |
| Search (1st-order) | **PGD** | [Jyothir et al., 2023](https://arxiv.org/abs/2312.17227); [Zhou et al., 2025](https://arxiv.org/abs/2411.04983); [Bharadhwaj et al., 2020](https://arxiv.org/abs/2004.08763) | Projected gradient action optimization onto dataset-normalized `Box(-1, 1)` bounds through frozen `Base LeWM` | Completed (8 seeds) |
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

## Model Axis: Fast-LeWM

[Fast-LeWM (Gao & Xu, 2026, ICLR 2027)](https://arxiv.org/abs/2606.26217) replaces step-by-step autoregressive rollouts with parallel **Action-Prefix Multi-Horizon Prediction** on top of the `LeWM + SIGReg` backbone ($\lambda = 0.09$). Starting from a shared anchor latent $z_t$, it predicts all future horizon states $h \in \{1, \dots, H\}$ directly from their action prefixes $a_{t:t+h-1}$ in parallel without feeding predicted latents back into the predictor. This tests whether eliminating autoregressive rollout error reduces compounding dynamics drift and OOD hallucinations (Row 7), and whether joint multi-horizon supervision reshapes encoder latent cost geometry (Row 6).

### Training Objective

$$
\mathcal{L}_{\text{Fast-LeWM}} = \frac{1}{H} \sum_{h=1}^{H} \| P_\theta(z_t, a_{t:t+h-1}) - z_{t+h} \|_2^2 + \lambda \, \mathcal{L}_{\text{SIGReg}}.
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

## Search Axis: PGD

Projected Gradient Descent (PGD; [Jyothir et al., 2023](https://arxiv.org/abs/2312.17227); [Zhou et al., 2025](https://arxiv.org/abs/2411.04983); [Bharadhwaj et al., 2020](https://arxiv.org/abs/2004.08763)) optimizes continuous normalized action blocks $A_{0:H-1}$ directly by backpropagating through frozen `Base LeWM` checkpoints (zero retraining), projecting every iterate onto the dataset-normalized image $\mathcal{B}_{\text{norm}}$ of the environment `Box(-1, 1)` bounds:

$$
A^{(m+1)} = \Pi_{\mathcal{B}_{\text{norm}}}\!\left( A^{(m)} - \eta_m \, \Delta_{\text{Adam}}\!\left(\nabla_{A} J(\hat{z}_H(A^{(m)}), z_g)\right) \right).
$$

Evaluated across all 8 seeds and all 8 cube rows (`45` parallel starts x `30` cosine-decayed Adam steps with best-iterate selection), PGD directly measures how first-order optimization compares against CEM and discrete $17^5$ enumeration on both latent-cost planning and OOD dynamics exploitation.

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
