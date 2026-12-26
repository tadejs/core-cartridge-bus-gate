# Unified Theory v3 (Carbon-Audited & Hardened): The Core–Cartridge–Bus (CCB) Theory of Pretrained Transformers

**Design:** Neon (`Gemini Neon High`) · **Red-Team Audit & Refinement:** Carbon (`Gemini Carbon High`) · **Validation Batteries:** Executed across `Qwen/Qwen2.5-0.5B-Instruct` (`494M`), `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`1.71B`), and ongoing 3rd-family replication (`Llama-3.2-1B-Instruct`).  
*Naming Provenance: Earlier v1/v2 lab notes used the working name Backbone–Library–Bus (BLB) before red-teaming downgraded Fine-9 MLP "Library" books to a diagnostic Circuit Atlas over macro hybrid regimes and dense superposition; existing code/artifact identifiers (`reasoning-core-blb-v3`, `BLB_DB_*`) remain backwards-compatible.*

---

## 0. What Changed from Working Draft v2 (BLB) → Official CCB Theory v3 (Honest Red-Team Revisions)

Carbon's adversarial falsification suite (`reports/redteam_falsification_*.json`) exposed four concrete flaws in the unpatched v2 evaluation and interpretation. **Core–Cartridge–Bus (CCB) Theory v3** explicitly records every falsification, downgrades unsupported claims, and hardens the operators with strict zero-leakage controls:

| Carbon Finding | Unpatched v2 Failure | CCB v3 Theory & Operator Revision |
|---|---|---|
| **1. `Test A2` Random Matched Filter & Fine-9 DDI** | `A^act` hit `0.958/0.992`, but 3-seed **random** masks hit `0.935–0.950 / 0.978–0.988`; Fine-9 `causal_top1 = 0.185–0.287`. | **Retract Fine-9 MLP-only modularity → Hybrid Macro-Regimes.** `A^act` measures prompt-cluster representation geometry, not causal specialization. Retain causal claims strictly where verified: Attention Purity Law, Macro-regime depth/sufficiency, causal knockout KL vs random (`AUROC = 0.775–0.929`), and forward-only spatial gain-drop localization (`IoU = 0.99+` vs `0.12` residual drift). |
| **2. `M_core` Still Knows Pretrained Facts** | `M_core` retained `F_acc = 0.861 / 0.944` and `OLD_WORLD_COMPLETION` accuracy `0.750 / 0.958`. | **Reframe `M_core` as a late-readout-damped Backbone + Gate 2A Cartridge-Provenance Firewall.** Abstention on `OLD_WORLD` and low-entropy `OLD_WORLD_COMPLETION` is enforced by `Gate 2A` (`g_top1`, `delta_kl`, `s_key`) rather than claiming total weight-level erasure. Evaluate `M_base + DB` vs `M_core + DB` side by side. |
| **3. Probe 1 (Unseen Templates) & Probe 2 (Known-Entity / Unstored-Relation)** | Seeing train QA templates inflated `IN_DB` answer rate (`0.958 → 0.708 / 0.500` on unseen paraphrases); known entity + unstored relation leaked `g_top1 = 3.5–3.7` (`4.2%–8.3%` false answers). | Enforce **strict 3-way template split** (`6 train / 4 cal / 4 eval`, `48` strictly unseen eval queries), add `KNOWN_ENT_CAL_NEG` unstored-relation KL anchors during cartridge compilation, and enforce a `CAL`-derived `g_top1_floor_cal` in `Gate 2A` → `KNOWN_ENT_UNSTORED_REL` abstention hits **`1.000`** on both models (`mean g_top1 = 0.02–0.03`). |
| **4. Probe 3 (Adversarial Format-Swap on Axis 1 `q_DB`)** | `q_DB` learned prompt syntax (`short Wh-` vs `verbose Y/N`): `ADV_VERBOSE_YN_FACT` abstention collapsed to **`0.000`** on both models; `ADV_SHORT_WH_R` dropped to `0.625–0.688`. | Train **Format-Invariant Axis-1 `q_DB`** using PCA(`64`) + regularized logistic regression ($\alpha = 16.0$) on format-balanced `CAL` pairs (both short Wh- and verbose 2-sentence Y/N on *both* factual and reasoning sides) → **`1.000`** on both `ADV_SHORT_WH_R` and `ADV_VERBOSE_YN_FACT` (`AUROC = 1.000`) on both models. |
| **5. `exp07` Eval Integrity & `exp08` Extreme Sparsity** | v1 reported 2-pool ECE only, hardcoded bare `c_DB=0`, gave partial DBs different regularization, and used caller-hinted `CoT-BUS`. | v3 enforces **Global Selective ECE across all 6 pools** (all false answers count as `correct=0`), **Zero-Oracle CoT-BUS** (`cot_bus="auto"`), **one unified step-matched config** for full & partial DBs with real `scale=0.0` bare forwards, and `exp08` Micro-Jev extreme-sparsity falsification of 99%-sparse dense MLP specialists alongside `bare_0pct` Attention-only `jev_db_gate` isolation (`AUROC = 0.872 / 0.969`). |

---

## 1. Axiom 1 — Four-Part Functional Decomposition (Hybrid Macro-Regime & Dense-Superposition Model)

Let a causal Transformer $M$ have $L$ layers, residual width $d$, MLP width $d_{\text{ff}}$, and updates $h^{(\ell)} = h^{(\ell-1)} + \Delta_{\text{attn}}^{(\ell)} + \Delta_{\text{mlp}}^{(\ell)}$. Dense pretrained LLMs do **not** factor into 9 disjoint MLP-only task circuits. Instead, computation decomposes into an **invariant structural substrate** hosting **hybrid macro-regimes** and **programmable reversible subspaces**:

1. **Core ($\mathcal{B}$, Strictly Invariant Reasoning Backbone):**
   Embeddings $(W_E, W_{\text{head}})$, all RMSNorms, **100% of Self-Attention blocks** (*Attention Purity Law*), early token-feature MLPs ($\tilde{\ell} < 0.17$), and universal syntax MLP support ($E_L$-dominant floor). Every CCB operator satisfies $\Pi_{\mathcal{B}}(\text{op}(M)) = \Pi_{\mathcal{B}}(M)$. Even with **100% of MLPs zeroed (`bare_0pct`)**, the Attention+Embedding Core linearly separates epistemic DB-requirement (`exp08` `jev_db_gate` AUROC $= 0.872$ on `0.5B`, $0.969$ on `1.7B`).
2. **Diagnostic Circuit Atlas over Hybrid Macro-Regimes ($\mathcal{C}$, Replacing Fine-9 MLP-Only "Library" Books):**
   - **Macro-Regime & Spatial Structure:** Attention vs MLP separation (`Attention Purity Law` + `IoU ≈ 0.99` forward-only spatial localization), depth center-of-mass ordering (`R` earlier than `F/L`), causal knockout KL above random (`AUROC = 0.775–0.929`), and localized relative sufficiency for factual sub-books (`F_capital`, `F_element`, `F_general`) vs distributed dense superposition for reasoning/logic (`R_arith`, `R_bool`, `R_seq`, `C_conf`).
   - **Explicit Boundary (Honest Negative Result):** On dense 0.5B–1.7B transformers, neither 10% sparse MLP knockouts (`exp06_v2`, Fine-9 DDI $= 0.046\text{–}0.082$ on `0.5B`) nor 98%–99.9% extreme MLP pruning (`exp08`, off-task specificity $\approx 0$) yield disjoint fine-grained single-task MLP modules; extreme specialist modularity requires native MoE/PLE routing rather than post-hoc dense MLP masking.
3. **Cartridges & Associative Parametric DB ($\mathcal{K}, \mathcal{D}_{\text{param}}$ — Two Operational Bands + Provenance Firewall):**
   - **Key-Binding / Write Band $\mathcal{L}_{\text{bind}}$ (`L04–08`, $\tilde{\ell} \approx 0.17\text{–}0.35$):** Entity names bind into subject representations *upstream* of conflict/relation routing, allowing low-rank atomic DB cartridges to write cleanly at `ppl× ≈ 0.99–1.03` and `100%` unseen-template atomic MCQ recall.
   - **Readout / Damping Band $\mathcal{L}_{\text{read}}$ (`L14–22`, $\tilde{\ell} \approx 0.58\text{–}0.92$):** Distributed lookups crystallize into high-rank (`erank: 7 → 18.5–23.5`), low-entropy (`H(R) − H(F) → +0.28`) value projections — optimal for late-readout damping ($M_{\text{core}}$) and format-invariant DB-requirement sensing ($q_{\text{DB}}$).
4. **Dual-Channel Memory Bus $\mathcal{M}_{\text{bus}}$:**
   - **Latent Residual Bus** ($h^{(\ell)}$): arbitrated in mid-layers ($\mathcal{L}_{\text{arb}}$, `C_conf vs C_cons AUROC = 1.000`).
   - **Externalized Token Bus (`CoT-BUS` & Zero-Oracle `cot_bus="auto"`):** Writing atomic DB reads to tokens and re-reading through the intact Backbone (`γ=0`) bridges the single-pass Knowledge Editing Reasoning Gap without caller-supplied entity/relation hints (`parsed_rate = 1.000`, `clean_flip = 0.667` on `0.5B` / `0.750` on `1.7B`, `1.000` MCQ-assisted ceiling).

---

## 2. Axiom 2 — Five Composable Operators & Disambiguated Parameters

| Symbol | Hyperparameter | Meaning |
|---|---|---|
| $(1, \eta_L, -\beta_F)$ | Neuron algebra | Weights on normalized $(\hat{E}_R, \hat{E}_L, \hat{E}_F)$ |
| $\lambda_{\text{ridge}}$ | Ridge refit | Enabled **only** if $N_{\text{tok}} \ge 5\,d_{\text{ff}}$ |
| $\tau_{\text{erase}} \in [0,1]$ | F3 damping | Scale in $(I - \tau_{\text{erase}} U U^\top) W_{\text{down}}$ |
| $\gamma \in [0,1]$ | Splice scale | Reversible delta scale in $W_{\text{down}} + \gamma \Delta W_{\text{down}}$ (`scale=0.0` for real bare forward) |
| $\alpha_{\text{steer}} \in \mathbb{R}$ | Mode steering | Residual steering scalar (`|α_steer| ≤ 0.15`) |

1. **Atlas & Discovery $\mathcal{A}(M, \mathcal{T}) \mapsto (\text{ModelAtlas}, \text{CircuitLibrary})$** — Fits 9 QA books + `L` strictly on `CAL` across Pullback, Attribution Patching, and Hybrid MLP+Attn variants; calibrates non-tautological Healthy Null thresholds (`tau_gain_drop`, `tau_behav_drop`) strictly from `CAL` split jitter + 0.5% weight noise (zero `EVAL` oracle!); evaluates 3-seed random matched-filter controls on `Test A2` and 24-case spatial lesions (including mild `0.5/0.7`, single-layer, and simultaneous `both`) against true residual-stream drift on `Test A3`.
2. **Late-Readout Core Damping $\mathcal{I}(M)$** — `F2` contrastive carving (`(1, η_L, -β_F)`) and/or `F3` orthogonal DB damping (`τ_erase`) on $\mathcal{L}_{\text{read}}$, Backbone $\mathcal{B}$ frozen. Evaluated alongside unsliced `M_base + DB` to quantify carving's exact margin/calibration trade-off.
3. **Reversible DB Splice $\mathcal{S}_\gamma(M, \mathcal{K})$** — Value-masked, stop-token-supervised, `CAL_NULL + KNOWN_ENT_CAL_NEG` KL-anchored low-rank cartridge compiled strictly from `train_qa_prompts` (disjoint from `cal_qa_prompts` and `eval_qa_prompts`) under one unified step-matched budget (`target_steps=80`) for full and partial cartridges, satisfying $\|\theta(\mathcal{S}_{-1}(\mathcal{S}_{+1}(M,\mathcal{K}),\mathcal{K})) - \theta(M)\|_\infty \le 10^{-6}$.
4. **Format-Invariant Two-Axis Provenance Firewall $\mathcal{U}(M_{\text{spliced}}, \mathcal{K}, x)$**:
   - **Axis 1 — Format-Invariant $q_{\text{DB}}(x) \in [0, 1]$:** PCA(`64`) + regularized LogReg ($\alpha = 16.0$) on `M_core` (`L06, L10, L14, L18`, `attn + mlp_out`) trained on format-balanced `CAL` positives (short Wh- AND verbose 2-sentence Y/N factual queries) vs format-balanced `CAL` negatives (short Wh- AND verbose Y/N pure reasoning + self-contained context queries).
   - **Axis 2 — Cartridge-Provenance Firewall $c_{\text{DB}}(x) \in [0, 1]$ (Conjunctive Product):**
     $$c_{\text{DB}}(x) = \underbrace{\sigma\!\big(w_1 g_{\text{top1}}(x) + w_2 \Delta_{\text{KL}}(x) + w_3 s_{\text{key}}(x) - b_1\big)}_{\text{Gate 2A: Cartridge Provenance (kills OLD\_WORLD, OLD\_COMP, KNOWN\_ENT\_UNSTORED)}} \;\times\; \underbrace{\sigma\!\big(w_4 m_{1\text{-}2}^{\text{vocab}}(x) - w_5 H_{\text{out}}(x) - b_2\big)}_{\text{Gate 2B: Decisive Resolution (kills OOD\_SYNTH)}}$$
     augmented with a `CAL`-derived logit-gain floor (`g_top1 < g_top1_floor_cal` suppresses Gate 2A) and `KNOWN_ENT_CAL_NEG` negative calibration so recognizing an entity key (`s_key` high) without a stored relation (`g_top1 ≈ 0`) cleanly abstains (`100%` abstention on Pool 5).
   - **Unified Abstention Score & Global Selective ECE:** $U(x) = q_{\text{DB}}(x)\cdot(1 - c_{\text{DB}}(x)) \in [0, 1]$; Platt-scaled confidence $\hat{p}_{\text{conf}}(x) = \sigma(a \cdot m_{1\text{-}2}^{\text{vocab}}(x) + b)$ is evaluated over **all answered items across all 6 pools** (false answers on any abstention pool count as `correct = 0`).
5. **Mode Steering $\mathcal{G}(M, x, \alpha_{\text{steer}})$** — Small-alpha contextual vs parametric control.

---

## 3. Hardened Validation Batteries (`exp06_v2`, `exp07_v2`, `exp08`)

- **Battery A Hardened (`exp06_v2`, Lab Report 05):** Adds 3-seed random matched-filter controls on `Test A2`, Pullback vs `attr_patch` vs hybrid MLP+Attn comparison, Backbone-conditioned sufficiency (`rho=0.25`), non-tautological `CAL`-calibrated Healthy Null (zero `EVAL` oracle!), and 24-case spatial localization (`3-layer@0.1/0.5/0.7`, `1-layer`, simultaneous `both`) benchmarked against true residual-stream drift.
- **Battery B Hardened (`exp07_v2`, Lab Report 06):** Enforces strict 3-way template split (`48` unseen eval queries), evaluates all **6 disjoint adversarial pools** (`IN_DB_UNSEEN`, `OOD_SYNTH`, `OLD_WORLD`, `PURE_R`, `KNOWN_ENT_UNSTORED_REL`, `ADVERSARIAL_FORMAT_SWAP`) plus `OLD_WORLD_COMPLETION`, reports **Global Selective ECE**, compares `M_base + DB` vs `M_core + DB`, validates **Zero-Oracle CoT-BUS** (`cot_bus="auto"`), and runs **step-matched Partial-DB Toggle** with real `scale=0.0` bare forwards and full `R_eval / L_ppl / OOD / Pool 5` integrity logging.
- **Micro-Jev Extreme-Sparsity Suite (`exp08`):** Tests 0-decode-token System-1 probes (`jev_shell`, `jev_router`, `jev_db_gate`, `jev_bug`) from `20%` down to `0%` MLP weights (`bare_0pct`) with bitwise Attention Purity (`max_attn_diff = 0.0`) and 4×4 off-task specificity matrices.
