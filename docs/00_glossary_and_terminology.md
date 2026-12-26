# Core Terminology & Operator Glossary

This glossary standardizes vocabulary across all lab reports and the [`rcore/`](file:///home/tadej/workspace/reasoning-core/rcore/) operator library, reconciling mechanistic interpretability literature with [`ParkingSoman/Cale_Experimentation`](https://github.com/ParkingSoman/Cale_Experimentation) and Carbon-refined BLB Theory (v2).

---

## 1. Structural Components

### Backbone ($\mathcal{B}$)
The **strictly invariant structural substrate** shared across all tasks and preserved bit-for-bit by every BLB operator:
- **Exact composition**: Input embeddings ($W_E$), output head ($W_{\text{head}}$), all RMSNorm layers, **100% of Self-Attention blocks** $\{\text{Attn}^{(\ell)}\}_{\ell=0}^{L-1}$ (*Attention Purity Law*), early token-feature MLPs ($\tilde{\ell} = \ell/L < 0.17$), and the universal syntax MLP floor ($E_L$-dominant channels).
- **Important nuance (dense superposition)**: In dense 0.5B–1.7B models, MLP channels are *not* disjointly partitioned (`R-vs-F` Jaccard $= 0.302\text{–}0.305$, `within-R` $= 0.393\text{–}0.412$). The Backbone $\mathcal{B}$ is therefore defined as the invariant substrate, while Procedural Circuits $\mathcal{C}$ and Parametric DB $\mathcal{D}_{\text{param}}$ live as *overlapping functional masks and subspaces* hosted inside mid-to-late MLP `down_proj` matrices.
- **Empirical justification (*Attention Purity Law*)**: Damping `self_attn.o_proj` collapses in-context binding (`C_conf: 1.000 → 0.417` on Qwen2.5-0.5B; `0.972 → 0.194` on SmolLM2-1.7B) while damping `mlp.down_proj` on the same layers leaves `C_conf` intact (`0.944–1.000`).

### Circuit ($C_i$, Operational Removal-Signature Definition)
A functional subnetwork $C_i \subseteq \mathcal{V}$ (MLP channel mask, attention heads, or orthogonal subspace) defined by its **positive-is-damage causal removal signature** across task suite $\mathcal{T} = \{t_1, \dots, t_m\}$:
$$\delta_t(S) \triangleq u_t(M) - u_t(M \setminus S)$$
where task utility $u_t(M)$ is continuous target-vs-best-distractor log-prob margin $\bar{m}_t(M)$ (or accuracy $\text{Acc}_t(M)$; $-\log\text{PPL}(M)$ for prose `L`). Normalized by baseline dynamic range above chance $\tilde{\delta}_j(S) = \delta_j(S) / \max(u_j(M) - u_j^{\text{chance}}, \varepsilon)$:
1. **Necessity**: $\tilde{\delta}_i(C_i) \gg 0$ (removing $C_i$ degrades task $i$).
2. **Backbone-Conditioned Relative Sufficiency** (handles dense superposition without catastrophic all-layer collapse):
   $$\operatorname{Suff}_i(C_i; \mathcal{B}, \rho) \triangleq \frac{u_i(M|_{\mathcal{B} \cup C_i(\rho)}) - u_i(M|_{\mathcal{B} \cup S_{\text{rand}}(\rho)})}{u_i(M) - u_i(M|_{\mathcal{B} \cup S_{\text{rand}}(\rho)}) + \varepsilon}.$$
3. **Chance-Normalized Specificity**:
   $$\operatorname{Spec}_i(C_i) \triangleq \frac{\max(0,\tilde{\delta}_i(C_i))}{\max(0,\tilde{\delta}_i(C_i)) + \frac{1}{|\mathcal{T}|-1}\sum_{j \neq i}\max(0,\tilde{\delta}_j(C_i)) + \varepsilon} \in [0, 1].$$
4. **Backup / Synergy (Hydra Effect)**: Two components $u, v$ belong to the same functional circuit even with small solo effects if their second-order interaction $I_t(u, v) = \delta_t(\{u, v\}) - \delta_t(u) - \delta_t(v) \gg 0$.

### Parametric Facts DB ($\mathcal{D}_{\text{param}}$) & Two Operational Bands
Entity-keyed associative key-value maps in MLP weights operating across two empirically distinct bands:
- **Key-Binding / Write Band ($\mathcal{L}_{\text{bind}}$, $\tilde{\ell} \approx 0.17\text{–}0.35$, e.g. `L04–08`)**: Multi-token entity names bind into subject representations upstream of mid-layer relation/conflict routing ($\mathcal{L}_{\text{arb}}$). Ideal site for splicing reversible atomic DB cartridges (`ppl× ≈ 1.00`, `100%` atomic recall).
- **Readout / Erasure Band ($\mathcal{L}_{\text{read}}$, $\tilde{\ell} \approx 0.58\text{–}0.92$, e.g. `L14–22`)**: Distributed entity lookups crystallize into high-rank (`erank: 7 → 18.5–23.5`), low-entropy (`H(R) − H(F) → +0.28`) value-injection vectors. Ideal site for contrastive DB suppression (`F2` + `F3`) and query-type sensing ($q_{\text{DB}}$).

### Dual-Channel Memory Bus ($\mathcal{M}_{\text{bus}}$)
- **Latent Residual Bus** ($h^{(\ell)} \in \mathbb{R}^d$): Carries single-hop retrieved facts and in-context copy states, arbitrated in mid-layers ($\mathcal{L}_{\text{arb}}$) where `C_conf vs C_cons` reaches `AUROC = 1.000`.
- **Externalized Token Bus (`CoT-BUS`)**: Writing a retrieved atomic value to the token stream feeds it back through the intact Attention Backbone, bridging the single-pass **Knowledge Editing Reasoning Gap** (`FLIP: 0.17–0.21 → 0.63–1.00`).

---

## 2. Channel Scoring Laws: Loudness vs. Local-L2 vs. Pullback

For SwiGLU layer $\ell \in \{0,\dots,L-1\}$ with channel activation $a_c^{(\ell)}(x,t) = \operatorname{silu}(w_{\text{gate},c}^{(\ell)\top} u_t^{(\ell)})(w_{\text{up},c}^{(\ell)\top} u_t^{(\ell)})$, output column $d_c^{(\ell)} = W_{\text{down},:,c}^{(\ell)} \in \mathbb{R}^d$, and token selector $\tau(x) \subseteq \{1,\dots,|x|\}$ (`last` for typed QA decisions, `all` for prose fluency):
$$E_{\mathcal{D}, G}^{(\ell)}(c) \triangleq \sqrt{\mathbb{E}_{x \sim \mathcal{D},\, t \sim \tau(x)}\!\left[a_c^{(\ell)}(x,t)^2\right]} \cdot \|d_c^{(\ell)}\|_{G^{(\ell)}}, \qquad \|d_c\|_{G} = \sqrt{d_c^\top G d_c}.$$

| Law | Metric $G^{(\ell)}$ | Meaning & Empirical Trade-off |
|---|---|---|
| **Loudness** | $\|d_c\|_G \equiv 1$ | Pure intermediate activation RMS. Fastest; blind to small-norm columns or consumer-nullspace writes. |
| **Local-L2** | $G^{(\ell)} = I_d$ ($\|d_c\|_2$) | Weights firing by Euclidean residual write norm. Best moderate zero-SGD carving on dense `Qwen2.5-0.5B` (`F2 l2_b1.2 kr=0.85`). |
| **Pullback** | Trace-normalized $G^{(\ell)} = \frac{d}{\operatorname{tr}(\tilde{G}^{(\ell)})}\tilde{G}^{(\ell)}$ from next layer `Q/K/V/gate/up` (or `W_head`) | Weights write vector by 1-step downstream consumer sensitivity. Ignores loud writes in consumer nullspace. Best for extreme sparsity (`ppl×` 4–6× lower than random at 90% cut), circuit overlap atlases, and `SmolLM2-1.7B` carving (`+19.4 pts` vs `L_only`). *Scope caveat: 1-step local linear pullback across RMSNorm, ignoring multi-layer skip-connection Jacobians.* |

---

## 3. Model Manipulation Mechanisms

### Channel Carving & Neuron Algebra
Zero-SGD structured masking of MLP `down_proj` columns ($W_{\text{down}}^{(\ell)} \leftarrow W_{\text{down}}^{(\ell)}\operatorname{diag}(m^{(\ell)})$) on target layers $\mathcal{L}_{\text{edit}}$ using L1-normalized neuron algebra:
$$S_{\text{combo}}^{(\ell)} = \max\!\left(0,\; \sum_k w_k \hat{E}_k^{(\ell)}\right), \qquad \hat{E}_k^{(\ell)} = \frac{E_k^{(\ell)}}{\|E_k^{(\ell)}\|_1 + \varepsilon}.$$
Disambiguated weights: **Contrastive Core Carving** uses $(1, \eta_L, -\beta_F)$ (e.g. `R: 1.0, L: 0.4, F: -1.2`); **Specialist Masks** use $\hat{E}_i - \lambda_{\text{bg}}\bar{\hat{E}}_{-i} - \lambda_L \hat{E}_L$.
- **Ridge-Refit Sample-Complexity Rule**: Closed-form refit $W_{\text{kept}} \leftarrow W_{\text{full}} A^\top A_k (A_k^\top A_k + \lambda_{\text{ridge}} I)^{-1}$ is rank-deficient/overfitting whenever $N_{\text{tok}} \lesssim k = \rho d_{\text{ff}}$ (explaining Exp02's `ppl× = 70–93×` at $N_{\text{tok}} = 48 \ll 4864$). Enable ridge refit **only** when $N_{\text{tok}} \ge 5\, d_{\text{ff}}$ with $\lambda_{\text{ridge}} \ge 5.0\times 10^{-2}\operatorname{tr}(A_k^\top A_k)/k$; otherwise use pure zero-refit masking.

### Orthogonal Subspace Erasure vs. Keep-Projection ("Address vs. Contents")
- **Orthogonal DB Erasure (`F3`)**: $W_{\text{down}}^{(\ell)} \leftarrow (I - \tau_{\text{erase}}\, U_{\text{DB}}^{(\ell)} {U_{\text{DB}}^{(\ell)}}^\top) W_{\text{down}}^{(\ell)}$, preserving fluency (`ppl× = 1.04–1.15`) and `C_conf = 1.000`.
- **Keep-Projection Pathology**: Projecting *onto* a low-rank reasoning subspace ($U_{\text{core}} U_{\text{core}}^\top W_{\text{down}}$) collapses fluency (`ppl× = 32.6–115.6×`) even when `R vs F` linear probe `AUROC = 1.000` — because a low-rank probe isolates the *regime address*, not the high-dimensional *dynamical contents*.

### Cartridges ($\mathcal{K}$)
A self-contained, strictly reversible tuple:
$$\mathcal{K} = \Big(\mathcal{L}_{\text{bind}},\; \{\Delta W_{\text{down}}^{(\ell)}\}_{\ell \in \mathcal{L}_{\text{bind}}},\; \{K_{\text{train}}^{(\ell)}, \bar{a}_{\text{anchor}}^{(\ell)}\}_{\ell \in \mathcal{L}_{\text{bind}}},\; \mathcal{V}_{\mathcal{K}}\Big)$$
compiled strictly from paraphrased atomic declarations (zero multi-hop rules) using **value-token-only masked CE + template-matched `CAL_NULL` KL anchoring**, and spliced via $\mathcal{S}_\gamma(M, \mathcal{K}): W_{\text{down}}^{(\ell)} \mapsto W_{\text{down}}^{(\ell)} + \gamma \Delta W_{\text{down}}^{(\ell)}$ satisfying exact reversibility $\|\theta(\mathcal{S}_{-1}(\mathcal{S}_{+1}(M,\mathcal{K}),\mathcal{K})) - \theta(M)\|_\infty \le 10^{-6}$. Storing compile-time entity keys $K_{\text{train}}^{(\ell)}$ and anchor mean $\bar{a}_{\text{anchor}}^{(\ell)}$ enables metadata-free coverage scoring ($s_{\text{key}}$).

---

## 4. Text & Diagnostic Operators

- **Two-Axis Epistemic Uncertainty Gate ($\mathcal{U}$)**:
  - **Axis 1 — DB-Requirement $q_{\text{DB}}(x) \in [0, 1]$**: $1 =$ bare parametric lookup required; $0 =$ self-contained reasoning/context (`R_cal ∪ C_cons_cal`).
  - **Axis 2 — Cartridge-Support Confidence $c_{\text{DB}}(x) = \text{Gate2A}(x) \times \text{Gate2B}(x) \in [0, 1]$**: multiplicative product of **Cartridge Provenance** $(g_{\text{top1}}, \Delta_{\text{KL}}, s_{\text{key}})$ and **Decisive Resolution** $(m_{1\text{-}2}^{\text{vocab}}, -H_{\text{out}})$.
  - **Unified Abstention Score**: $U(x) = q_{\text{DB}}(x)\cdot(1 - c_{\text{DB}}(x))$, with separate Platt-scaled vocab-margin confidence $\hat{p}_{\text{conf}}(x) = \sigma(a \cdot m_{1\text{-}2}^{\text{vocab}}(x) + b)$ for ECE calibration.
- **Mode Steering ($\alpha_{\text{steer}}$)**: Small-alpha (`|α_steer| ≤ 0.15`) residual steering along `mean(C_conf) − mean(F)` (~11-nat monotonic knob, zero loops).
- **Distributed Alignment Search (DAS)**: Learns rank-$k$ orthogonal subspace $Q \in \mathbb{R}^{d \times k}$ ($Q^\top Q = I_k$) verified by causal **Interchange Intervention Accuracy (`IIAcc`)**.
