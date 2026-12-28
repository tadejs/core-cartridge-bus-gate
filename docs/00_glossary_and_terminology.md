# Core Terminology & Operator Glossary (Core–Cartridge–Bus–Gate / CCBG)

This glossary standardizes vocabulary across all lab reports and the [`ccbg/`](file:///home/tadej/workspace/reasoning-core-transparent-gate/ccbg/) / [`rcore/`](file:///home/tadej/workspace/reasoning-core-transparent-gate/rcore/) operator library, reconciling mechanistic interpretability literature with [`ParkingSoman/Cale_Experimentation`](https://github.com/ParkingSoman/Cale_Experimentation) and **Track 6 (`exp15`)-promoted Core–Cartridge–Bus–Gate (CCBG)** (1-pass `PreBandIngressGate` + `LocalMidBandEgress` and non-terminating Scoped Memory-Bus). *(Provenance: earlier v1/v2 lab notes used Backbone–Library–Bus (BLB) and Core–Cartridge–Bus (CCB) before red-teaming downgraded Fine-9 MLP "Library" books to a diagnostic Circuit Atlas over macro hybrid regimes and dense superposition and promoted the Gate and Scoped Memory-Bus to first-class blocks; legacy identifiers such as `reasoning-core-blb-v3` and `BLB_DB_*` are preserved for backwards compatibility.)*

---

## 1. Structural Components

### Backbone ($\mathcal{B}$)
The **strictly invariant structural substrate** shared across all tasks and preserved bit-for-bit by every BLB operator:
- **Exact composition**: Input embeddings ($W_E$), output head ($W_{\text{head}}$), all RMSNorm layers, **100% of Self-Attention blocks** $\{\text{Attn}^{(\ell)}\}_{\ell=0}^{L-1}$ (*Attention Purity Law*), early token-feature MLPs ($\tilde{\ell} = \ell/L < 0.17$), and the universal syntax MLP floor ($E_L$-dominant channels).
- **Dense Superposition Regime (CCB v3 Retraction of Fine-9 MLP-Only Modularity)**: In dense 0.5B–1.7B models, MLP channels are *not* cleanly partitioned into 9 disjoint fine-grained task circuits (`R-vs-F` Jaccard $= 0.302\text{–}0.305$, `within-R` $= 0.393\text{–}0.412$; `exp06_v2` Fine-9 DDI $= 0.046\text{–}0.082$ on `0.5B`; `exp08` 4×4 extreme-sparsity specificity $\approx 0$). CCB v3 therefore replaces "Fine-9 MLP-only modularity" with a diagnostic **Circuit Atlas over Hybrid Macro-Regimes**:
  1. The **Backbone $\mathcal{B}$** is strictly invariant and suffices *even with 100% of MLPs deleted* (`bare_0pct`) to linearly separate epistemic DB-requirement (`jev_db_gate` AUROC $= 0.872$ on `Qwen2.5-0.5B`, $0.969$ on `SmolLM2-1.7B`).
  2. **Macro-Regime & Spatial Structure** (Attention vs MLP, early/mid/late bands, `F` vs `R`/`L` depth COM ordering, and `F_capital`/`F_element`/`F_general` relative sufficiency) holds causally, whereas fine-grained sub-task circuits live in dense superposition across MLP+Attention.
- **Empirical justification (*Attention Purity Law*)**: Damping `self_attn.o_proj` collapses in-context binding (`C_conf: 1.000 → 0.417` on Qwen2.5-0.5B; `0.972 → 0.194` on SmolLM2-1.7B) while damping `mlp.down_proj` on the same layers leaves `C_conf` intact (`0.944–1.000`).

### Late-Readout-Damped Core ($M_{\text{core}}$) — CCB v3 Reframing
Earlier v2 drafts informally described $M_{\text{core}} = \mathcal{I}(M)$ as a "world-fact-erased Reasoning Core." Carbon's red-team audit (`OLD_WORLD_COMPLETION` base accuracy $= 0.750$ on `Qwen2.5-0.5B` and $0.958$ on `SmolLM2-1.7B`; `F_acc = 0.861 / 0.944`) established that conservative late-layer carving/erasure does **not** wipe pretrained world facts into amnesia.
- **Exact v3 definition**: $M_{\text{core}}$ is a **late-readout-damped Backbone** that attenuates late-layer parametric fact confidence while preserving `R_acc` and fluency, paired with the **Gate 2A Cartridge-Provenance Firewall** (`g_top1`, `delta_kl`, `s_key`) which enforces `97.2%–100%` abstention on both `OLD_WORLD` QA and low-entropy `OLD_WORLD_COMPLETION` prompts (`The capital of Germany is ...`) regardless of residual pretrained weights.
- **Scale-dependent carving trade-off (`M_base + DB` vs `M_core + DB`)**: On `0.5B`, late-layer carving dampens unseen-template logit gain (`IN_DB_UNSEEN` answer rate `0.896 -> 0.438`, `mean g_top1: 12.73 -> 5.06`) while keeping `100%` MCQ accuracy and `0.113` Global ECE; on `1.7B`, carving imposes zero `IN_DB_UNSEEN` penalty (`0.646 -> 0.646`, Global ECE `0.073`).

### Circuit ($C_i$, Operational Removal-Signature Definition)
A functional subnetwork $C_i \subseteq \mathcal{V}$ (MLP channel mask, attention heads, or orthogonal subspace) defined by its **positive-is-damage causal removal signature** across task suite $\mathcal{T} = \{t_1, \dots, t_m\}$:
$$\delta_t(S) \triangleq u_t(M) - u_t(M \setminus S)$$
where task utility $u_t(M)$ is continuous target-vs-best-distractor log-prob margin $\bar{m}_t(M)$ (or accuracy $\text{Acc}_t(M)$; $-\log\text{PPL}(M)$ for prose `L`). Normalized by baseline dynamic range above chance $\tilde{\delta}_j(S) = \delta_j(S) / \max(u_j(M) - u_j^{\text{chance}}, \varepsilon)$:
1. **Necessity**: $\tilde{\delta}_i(C_i) \gg 0$ (removing $C_i$ degrades task $i$).
2. **Backbone-Conditioned Relative Sufficiency**:
   $$\operatorname{Suff}_i(C_i; \mathcal{B}, \rho) \triangleq \frac{u_i(M|_{\mathcal{B} \cup C_i(\rho)}) - u_i(M|_{\mathcal{B} \cup S_{\text{rand}}(\rho)})}{u_i(M) - u_i(M|_{\mathcal{B} \cup S_{\text{rand}}(\rho)}) + \varepsilon}.$$
3. **Chance-Normalized Specificity**:
   $$\operatorname{Spec}_i(C_i) \triangleq \frac{\max(0,\tilde{\delta}_i(C_i))}{\max(0,\tilde{\delta}_i(C_i)) + \frac{1}{|\mathcal{T}|-1}\sum_{j \neq i}\max(0,\tilde{\delta}_j(C_i)) + \varepsilon} \in [0, 1].$$
4. **Backup / Synergy (Hydra Effect)**: Two components $u, v$ belong to the same functional circuit even with small solo effects if their second-order interaction $I_t(u, v) = \delta_t(\{u, v\}) - \delta_t(u) - \delta_t(v) \gg 0$.
5. **Random Matched-Filter Control (CCB v3)**: Any activation-based attribution score ($A_i^{\text{act}}$) MUST be benchmarked against equal-sparsity random channel masks z-scored on `CAL`. High $A_i^{\text{act}}$ matched by random masks (`0.95–0.99`) measures **prompt-cluster representation geometry**, not causal circuit localization; causal attribution must be verified via knockout KL vs random (`AUROC`) and held-out `EVAL` removal signatures.

### Parametric Facts DB ($\mathcal{D}_{\text{param}}$) & Two Operational Bands
Entity-keyed associative key-value maps in MLP weights operating across two empirically distinct bands:
- **Key-Binding / Write Band ($\mathcal{L}_{\text{bind}}$, $\tilde{\ell} \approx 0.17\text{–}0.35$, e.g. `L04–08`)**: Multi-token entity names bind into subject representations upstream of mid-layer relation/conflict routing ($\mathcal{L}_{\text{arb}}$). Ideal site for splicing reversible atomic DB cartridges (`ppl× ≈ 0.99–1.03`, `100%` unseen-template atomic MCQ recall).
- **Readout / Erasure Band ($\mathcal{L}_{\text{read}}$, $\tilde{\ell} \approx 0.58\text{–}0.92$, e.g. `L14–22`)**: Distributed entity lookups crystallize into high-rank (`erank: 7 → 18.5–23.5`), low-entropy (`H(R) − H(F) → +0.28`) value-injection vectors. Ideal site for contrastive DB damping (`F2` + `F3`) and query-type sensing ($q_{\text{DB}}$).

### Scoped Memory-Bus (`HIT / MISS / BYPASS`) & Dual-Channel Memory Bus ($\mathcal{M}_{\text{bus}}$)
- **Core Ownership Invariant**: The frozen **Core** (`0%` attention modified) **owns the conversation turn** and never hard-aborts a turn on a missing fact.
- **Scoped Memory-Bus (`HIT / MISS / BYPASS`)**: Side-attached memory controller (never terminates a conversation turn). Dispatches scoped memory reads, translates Gate verdicts into non-fatal typed return codes (`HIT(value)` / `MISS(slot)` / `BYPASS`), and feeds verified values or explicit missing-slot records back to the frozen Core (`γ = 0`) for both **multi-hop rule deduction** (2-pass token Bus) and **transparent non-terminating abstention** (validated in `exp15`, Lab Report 07: `option_d_hybrid_trap_1pass` joint accuracy `0.625–0.875` vs. `0.000` legacy hard-abort across 4 models).
- **Latent Residual Bus** ($h^{(\ell)} \in \mathbb{R}^d$): Carries single-hop retrieved facts and in-context copy states, arbitrated in mid-layers ($\mathcal{L}_{\text{arb}}$) where `C_conf vs C_cons` reaches `AUROC = 1.000`.
- **Externalized Token Bus (`CoT-BUS` & Zero-Oracle `cot_bus="auto"`)**: Writing a retrieved atomic value to the token stream feeds it back through the intact Attention Core (`γ = 0`), bridging the single-pass **Knowledge Editing Reasoning Gap**. Zero-Oracle `CoT-BUS` parses compositional prompts from raw text alone, runs the gated atomic cartridge query, and splices the retrieved token (or missing-slot record) back to the frozen Core.

---

## 2. Channel Scoring Laws: Loudness vs. Local-L2 vs. Pullback vs. Attribution Patching

For SwiGLU layer $\ell \in \{0,\dots,L-1\}$ with channel activation $a_c^{(\ell)}(x,t) = \operatorname{silu}(w_{\text{gate},c}^{(\ell)\top} u_t^{(\ell)})(w_{\text{up},c}^{(\ell)\top} u_t^{(\ell)})$, output column $d_c^{(\ell)} = W_{\text{down},:,c}^{(\ell)} \in \mathbb{R}^d$, and token selector $\tau(x) \subseteq \{1,\dots,|x|\}$ (`last` for typed QA decisions, `all` for prose fluency):
$$E_{\mathcal{D}, G}^{(\ell)}(c) \triangleq \sqrt{\mathbb{E}_{x \sim \mathcal{D},\, t \sim \tau(x)}\!\left[a_c^{(\ell)}(x,t)^2\right]} \cdot \|d_c^{(\ell)}\|_{G^{(\ell)}}, \qquad \|d_c\|_{G} = \sqrt{d_c^\top G d_c}.$$

| Law | Metric $G^{(\ell)}$ / Estimator | Meaning & Empirical Trade-off |
|---|---|---|
| **Loudness** | $\|d_c\|_G \equiv 1$ | Pure intermediate activation RMS. Fastest; blind to small-norm columns or consumer-nullspace writes. |
| **Local-L2** | $G^{(\ell)} = I_d$ ($\|d_c\|_2$) | Weights firing by Euclidean residual write norm. Strong moderate zero-SGD carving on dense `Qwen2.5-0.5B` (`F2 l2_b1.2 kr=0.85`). |
| **Pullback** | Trace-normalized $G^{(\ell)} = \frac{d}{\operatorname{tr}(\tilde{G}^{(\ell)})}\tilde{G}^{(\ell)}$ from next layer `Q/K/V/gate/up` (or `W_head`) | Weights write vector by 1-step downstream consumer sensitivity. Ignores loud writes in consumer nullspace. Best for extreme sparsity (`ppl×` 4–6× lower than random at 90% cut), depth COM ordering, and `SmolLM2-1.7B` carving (`+19.4 pts` vs `L_only`). *Scope caveat: 1-step local linear pullback across RMSNorm.* |
| **Attribution Patching (`attr_patch`)** | First-order gradient×activation $|\nabla_{a_c} m_t(x) \cdot a_c(x)|$ (plus Attention-head attribution for `C_conf`) | Directly estimates causal margin effect across all downstream layers (beyond 1-step pullback). Tested in `exp06_v2`: slightly improves `Fine-9` `ddi_norm` on `0.5B` (`0.046 -> 0.082`) while confirming dense superposition remains the fundamental bottleneck at 10% knockout. |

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

### Cartridges ($\mathcal{K}$) & Strict 3-Way Template Split
A self-contained, strictly reversible tuple:
$$\mathcal{K} = \Big(\mathcal{L}_{\text{bind}},\; \{\Delta W_{\text{down}}^{(\ell)}\}_{\ell \in \mathcal{L}_{\text{bind}}},\; \{K_{\text{train}}^{(\ell)}, \bar{a}_{\text{anchor}}^{(\ell)}\}_{\ell \in \mathcal{L}_{\text{bind}}},\; \mathcal{V}_{\mathcal{K}}\Big)$$
compiled strictly from `train_qa_prompts` (6 train phrasings disjoint from 4 `cal_qa_prompts` and 4 `eval_qa_prompts`; zero multi-hop rules) using **value-token-only masked CE + stop-token supervision + `CAL_NULL` KL anchoring + `KNOWN_ENT_CAL_NEG` unstored-relation KL anchors + core-nullspace projection**, and spliced via $\mathcal{S}_\gamma(M, \mathcal{K}): W_{\text{down}}^{(\ell)} \mapsto W_{\text{down}}^{(\ell)} + \gamma \Delta W_{\text{down}}^{(\ell)}$ satisfying exact reversibility $\|\theta(\mathcal{S}_{-1}(\mathcal{S}_{+1}(M,\mathcal{K}),\mathcal{K})) - \theta(M)\|_\infty \le 10^{-6}$.

---

## 4. Text & Diagnostic Operators (CCB v3 Hardened)

- **Gate (1-Pass Default: Pre-Band Ingress + Local Mid-Band Egress; Track 6 / `exp15` Promoted)**:
  - **Stage 1 — Pre-Band Ingress (`PreBandIngressGate`, `g_rel_pre`)**: Strictly causal linear chip-select reading `h_{L_pre}` (`L_pre = min(L_bind) - 1`, `1.8–8.2 KB` fp16) *before* `L_bind` fires. Suppresses off-schema prompts pre-write (`ΔKL = 0`, returning `BYPASS` immediately).
  - **Stage 2 — Local Mid-Band Egress (`LocalMidBandEgress`, `c_local`)**: **1-pass default** parallel-branch verifier reading local `L_bind` signals (`s_key`, `rel_write_last`, `rel_write_max`, EOS-masked `vocab_margin`, `H_out`) in the **same forward pass** (`1.35×–1.62×` faster than 2-pass across 6/6 dense models; fixes `exp13`'s `SmolLM2-1.7B` collapse). Returns `HIT` (`c_local >= τ_c`) or `MISS` (`c_local < τ_c`).
  - **Verified Baseline / Optional High-Assurance Verifier — Two-Pass Counterfactual Egress (`q_DB × c_DB`)**:
    - **Axis 1 — Format-Invariant DB-Requirement $q_{\text{DB}}(x) \in [0, 1]$**: Trained on `M_core`/`M_base` (`L06, L10, L14, L18`, `attn + mlp_out`) with PCA($64$) + regularized logistic regression ($\alpha = 16.0$) over format-balanced positive/negative pairs.
    - **Axis 2 — Cartridge-Provenance Firewall $c_{\text{DB}}(x) = \text{Gate2A}(x) \times \text{Gate2B}(x) \in [0, 1]$**: Gate 2A (`g_top1`, `delta_kl`, `s_key`, `g_top1_floor_cal`) × Gate 2B (`vocab_margin`, `-H_out`).
    - **Unified Abstention Score**: $U(x) = q_{\text{DB}}(x)\cdot(1 - c_{\text{DB}}(x))$, with **Global Selective ECE** evaluated across *all* answered items from *all 6 pools* (penalizing every false answer on OOD/OLD/unstored-relation/verbose-Y/N as `correct = 0`).
- **Forward-Only Spatial Gain-Drop Localizer ($\rho_{\text{mod}}^{(\ell)}$)**:
  Input-normalized sublayer gain drop $\rho_{\text{mod}}^{(\ell)} = 1 - g_{\text{mod,lesion}}^{(\ell)} / g_{\text{mod},0}^{(\ell)}$ with `CAL`-calibrated thresholds (`tau_gain_drop`, `tau_behav_drop`; zero `EVAL` oracle). Cleanly separates `mlp`, `attn`, and simultaneous `both` lesions (`IoU = 0.990` on `0.5B`) where naive residual-stream drift cascades downstream (`IoU = 0.119`).
- **Micro-Jev Extreme-Sparsity System-1 Suite (`exp08`)**: 0-decode-token single-forward-pass probes (`jev_shell`, `jev_router`, `jev_db_gate`, `jev_bug`) testing extreme MLP sparsity (`80%–100%` deleted) under strict Attention Purity (`max_attn_diff = 0.0`).
- **Mode Steering ($\alpha_{\text{steer}}$)** & **Distributed Alignment Search (DAS)**: Small-alpha (`|α_steer| ≤ 0.15`) contextual-vs-parametric steering and orthogonal causal subspace alignment (`IIAcc`).
