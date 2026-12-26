# Unified Theory v2 (Carbon-Refined): The Backbone–Library–Bus (BLB) Theory of Pretrained Transformers

**Design:** Neon (`Gemini Neon High`) · **Mathematical Audit & Refinement:** Carbon (`Gemini Carbon High`) · **Validation Batteries:** Executed by Hydrogen (`Gemini Hydrogen High`).

---

## 1. Axiom 1 — Four-Part Functional Decomposition (Superposition-Aware)

Let a causal Transformer $M$ have $L$ layers, residual width $d$, MLP width $d_{\text{ff}}$, and updates $h^{(\ell)} = h^{(\ell-1)} + \Delta_{\text{attn}}^{(\ell)} + \Delta_{\text{mlp}}^{(\ell)}$. Dense pretrained LLMs are **not** disjointly partitioned into separate "reasoning neurons" and "fact neurons" (`R-vs-F` Jaccard $= 0.302\text{–}0.305$). Instead, computation decomposes into an **invariant structural substrate** hosting **overlapping functional projections**:

1. **Backbone $\mathcal{B}$ (Strictly Invariant Substrate):**
   Embeddings $(W_E, W_{\text{head}})$, all RMSNorms, **100% of Self-Attention blocks** (*Attention Purity Law*), early token-feature MLPs ($\tilde{\ell} < 0.17$), and universal syntax MLP support ($E_L$-dominant floor). Every BLB operator satisfies $\Pi_{\mathcal{B}}(\text{op}(M)) = \Pi_{\mathcal{B}}(M)$.
2. **Library of Composable Procedural Circuits $\mathcal{C} = \{C_1, \dots, C_m\}$:**
   Overlapping sparse MLP channel masks & causal residual subspaces hosted in mid-to-late `down_proj` matrices. Each book $C_i$ is characterized by:
   - Pullback/L2 energy profile $E_i^{(\ell)}(c)$, layer energy profile $w_i \in \Delta^{L-1}$, center-of-mass $\mu_i = \sum_\ell \ell\, w_i(\ell)$,
   - Raw top-$\rho$ mask $M_i^{\text{raw}}(\rho)$ and **contrastive specialist mask** $M_i^{\text{spec}}(\rho)$ from $S_i^{\text{spec}} = \max(0, \hat{E}_i - \lambda_{\text{bg}}\bar{\hat{E}}_{-i} - \lambda_L \hat{E}_L)$,
   - Standardized **positive-is-damage** continuous-margin removal signature $\delta_j(C_i) = u_j(M) - u_j(M \setminus C_i)$ with Backbone-conditioned relative sufficiency $\operatorname{Suff}_i$ and chance-normalized specificity $\operatorname{Spec}_i$,
   - Optional DAS orthogonal causal subspace $Q_i \in \mathbb{R}^{d \times k_i}$ ($Q_i^\top Q_i = I_{k_i}$) verified by `IIAcc`.
3. **Associative Parametric DB $\mathcal{D}_{\text{param}}$ (Two Operational Bands):**
   - **Key-Binding / Write Band $\mathcal{L}_{\text{bind}}$ (`L04–08`, $\tilde{\ell} \approx 0.17\text{–}0.35$):** Entity names bind into subject representations *upstream* of conflict/relation routing, allowing low-rank atomic DB cartridges to write cleanly at `ppl× ≈ 1.00`. (Pretrained facts are distributed redundantly across $\mathcal{L}_{\text{bind}}$.)
   - **Readout / Erasure Band $\mathcal{L}_{\text{read}}$ (`L14–22`, $\tilde{\ell} \approx 0.58\text{–}0.92$):** Distributed lookups crystallize into high-rank (`erank: 7 → 18.5–23.5`), low-entropy (`H(R) − H(F) → +0.28`) value projections — optimal for Core Isolation $\mathcal{I}(M)$ and DB-requirement sensing ($q_{\text{DB}}$).
4. **Dual-Channel Memory Bus $\mathcal{M}_{\text{bus}}$:**
   - **Latent Residual Bus** ($h^{(\ell)}$): arbitrated in mid-layers ($\mathcal{L}_{\text{arb}}$, `C_conf vs C_cons AUROC = 1.000`).
   - **Externalized Token Bus (`CoT-BUS`)**: writing atomic DB reads to tokens bridges the single-pass Knowledge Editing Reasoning Gap (`FLIP: 0.17–0.21 → 0.63–1.00`).

---

## 2. Axiom 2 — Five Composable Operators & Disambiguated Parameters

| Symbol | Hyperparameter | Meaning |
|---|---|---|
| $(1, \eta_L, -\beta_F)$ | Neuron algebra | Weights on normalized $(\hat{E}_R, \hat{E}_L, \hat{E}_F)$ |
| $\lambda_{\text{ridge}}$ | Ridge refit | Enabled **only** if $N_{\text{tok}} \ge 5\,d_{\text{ff}}$ |
| $\tau_{\text{erase}} \in [0,1]$ | F3 erasure | Scale in $(I - \tau_{\text{erase}} U U^\top) W_{\text{down}}$ |
| $\gamma \in [0,1]$ | Splice scale | Reversible delta scale in $W_{\text{down}} + \gamma \Delta W_{\text{down}}$ |
| $\alpha_{\text{steer}} \in \mathbb{R}$ | Mode steering | Residual steering scalar (`|α_steer| ≤ 0.15`) |

1. **Atlas & Discovery $\mathcal{A}(M, \mathcal{T}) \mapsto (\text{ModelAtlas}, \text{CircuitLibrary})$** — Maps all 9 QA books (`F_capital, F_element, F_general, R_arith, R_syll, R_order, R_bool, R_seq, C_conf`) + `L`, baseline input-normalized sublayer gain ratios $g_{\text{mod},0}^{(\ell)} = \mathbb{E}[\|\delta_{\text{mod}}^{(\ell)}\|_2 / \|h_{\text{in}}^{(\ell)}\|_2]$, removal-signature matrix $\Delta_{ij}^{(\text{margin})}$, blind prompt attribution ($A_i^{\text{act}}$ and label-free causal $A_i^{\text{causal}}$), and forward-only blind lesion diagnosis.
2. **Core Isolation $\mathcal{I}(M)$** — `F2` contrastive carving (`(1, η_L, -β_F)`) and/or `F3` orthogonal DB erasure (`τ_erase`) on $\mathcal{L}_{\text{read}}$, Backbone $\mathcal{B}$ frozen.
3. **Reversible DB Splice $\mathcal{S}_\gamma(M_{\text{core}}, \mathcal{K})$** — Value-masked, `CAL_NULL`-KL-anchored low-rank cartridge tuple $\mathcal{K} = (\mathcal{L}_{\text{bind}}, \{\Delta W_{\text{down}}^{(\ell)}\}, \{K_{\text{train}}^{(\ell)}, \bar{a}_{\text{anchor}}^{(\ell)}\}, \mathcal{V}_{\mathcal{K}})$, satisfying exact reversibility $\|\theta(\mathcal{S}_{-1}(\mathcal{S}_{+1}(M,\mathcal{K}),\mathcal{K})) - \theta(M)\|_\infty \le 10^{-6}$.
4. **Two-Axis Multiplicative Epistemic Gate $\mathcal{U}(M_{\text{spliced}}, \mathcal{K}, x)$**:
   - **Axis 1 — DB-Requirement $q_{\text{DB}}(x) \in [0, 1]$:** Trained on `M_core` (`L06, L10, L14, L18`, `attn + mlp_out`) with Positive = `F_cal ∪ F_nonce_cal` vs Negative = `R_cal ∪ C_cons_cal` (detects *missing premises*, NOT nonce vs familiar entity!).
   - **Axis 2 — Cartridge-Support Confidence $c_{\text{DB}}(x) \in [0, 1]$ (Conjunctive Product!):**
     $$c_{\text{DB}}(x) = \underbrace{\sigma\!\big(w_1 g_{\text{top1}}(x) + w_2 \Delta_{\text{KL}}(x) + w_3 s_{\text{key}}(x) - b_1\big)}_{\text{Gate 2A: Cartridge Provenance (kills OLD\_WORLD)}} \;\times\; \underbrace{\sigma\!\big(w_4 m_{1\text{-}2}^{\text{vocab}}(x) - w_5 H_{\text{out}}(x) - b_2\big)}_{\text{Gate 2B: Decisive Resolution (kills OOD\_SYNTH)}}$$
     where $g_{\text{top1}}(x) = \log p_{\text{spliced}}(\hat{y}_1|x) - \log p_{\text{core}}(\hat{y}_1|x)$ and $s_{\text{key}}(x)$ is metadata-free max-over-positions centered cosine-weighted cartridge write norm against stored $K_{\text{train}}^{(\ell)}$.
   - **Unified Abstention Score:** $U(x) = q_{\text{DB}}(x)\cdot(1 - c_{\text{DB}}(x)) \in [0, 1]$, abstaining iff $q_{\text{DB}}(x) \ge \tau_q \wedge c_{\text{DB}}(x) < \tau_c$.
   - **Separate Correctness Calibration:** $\hat{p}_{\text{conf}}(x) = \sigma(a \cdot m_{1\text{-}2}^{\text{vocab}}(x) + b)$ fitted on `CAL` answered items for honest ECE.
5. **Mode Steering $\mathcal{G}(M, x, \alpha_{\text{steer}})$** — Small-alpha contextual vs parametric control.

---

## 3. Validation Batteries A (`exp06`) & B (`exp07`) — Carbon-Audited Specs

### Battery A — Circuit Library & Model Atlas (`exp06`)
- **9 QA books + `L` Backbone** (fixes `R_seq` omission!), fitted strictly on `CAL`.
- **Test A1 (Removal-Signature Matrix):** Continuous-margin $\Delta_{ij}^{(\text{margin})}$ + Macro-5 / Fine-9 DDI + Mean Specificity + Hydra interactions (`R_syll` vs `R_bool`, `L04–08` vs `L14–22`) + `random`/`L_only` control rows.
- **Test A2 (Blind Prompt Attribution — No Keyword Probes!):** Zero-label sparse-mask resonance $A_i^{\text{act}}(x)$ + causal knockout KL $A_i^{\text{causal}}(x) = D_{\text{KL}}(p_M \| p_{M \setminus M_i^{\text{spec}}})$ on held-out `EVAL` prompt prefixes.
- **Test A3 (Forward-Only Blind Lesion Diagnosis):** No weight access! Healthy Null (`0.00` false alarm), 5 perturbed functional book lesions (Macro-5 Top-1 `≥ 0.80`), 6 spatial lesions (`early/mid/late × MLP/Attn`, Module-Type `1.00`, Window exact/IoU `≥ 0.85` via gain drop $\rho_{\text{mod}}^{(\ell)}$ beating raw residual diff), and 2 compound two-book lesions (NNLS).

### Battery B — Spliced Backbone + Synthetic DB with Uncertainty (`exp07`)
- **Bug Fix Integrated:** Full/tail-preserving `R_cal` KL anchors (`a_ids[:, -128:]`, all 36 `R_cal + L_cal + CAL_NULL`, `8` anchors/step) + `wrap_qa` atomic paraphrases + assert `|R_acc(spliced) − R_acc(core)| ≤ 0.05`.
- **4 Disjoint Pools (matched `wrap_qa` wrapper):** `IN_DB` (12 synthetic entities), `OOD_SYNTH` (12 brand-new nonce entities, 0 3-char prefix overlap), `OLD_WORLD` (`F_eval`), `PURE_R` (`R_eval`).
- **4-Row Single-Signal Ablation Table:** MSP/Entropy only vs Raw $\Delta_{\text{KL}}$ (no `CAL_NULL`) vs Axis-1 $q_{\text{DB}}$ only vs **Full Two-Axis Multiplicative BLB Gate**.
- **Smoking-Gun Dynamic Partial-DB Toggle:** `Bare M_core → +DB_part1 (0–5) → +DB_part2 (6–11) → Bare M_core` using `CAL_NULL` negative anchors; target **Bidirectional Epistemic Flip Rate ≥ 0.85** and exact weight restoration `≤ 1e-6`.
- **Acceptance Targets (Both Models):** `IN_DB` atomic `≥ 0.90`; `CoT-BUS` `≥ 0.65` (`0.5B`) / `≥ 0.80` (`1.7B`); `PURE_R` answer rate `≥ 0.85` & retention `≥ 95%`; `IN_DB` answer `≥ 0.85`, `OOD_SYNTH` abstain `≥ 0.85`, `OLD_WORLD` abstain `≥ 0.85`; `IN_DB vs OOD_SYNTH` AUROC `≥ 0.90`, `IN_DB vs OLD_WORLD` AUROC `≥ 0.95`; `ECE ≤ 0.15`; `ppl× ≤ 1.30`.
