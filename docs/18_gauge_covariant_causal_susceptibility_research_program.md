# Gauge-Covariant Causal Susceptibility Theory (GCST)

**A Draft Research Area & PhD-Scale Program for Coordinate-Invariant Representation Physics, Active Interventions, and Universal Model Transfer**

- **Status:** Draft Research Program v0.1 — Theoretical Synthesis & PhD-Scale Roadmap
- **Date:** 2027-01-01
- **Empirical Foundation:** 6-model corpus (`Qwen2.5-0.5B/1.5B/3B`, `Llama-3.2-1B`, `SmolLM2-1.7B`, hybrid `microsoft/Aion-1.0-Instruct-2.3B`) across `exp21`, `exp24`, `exp25`, and `exp28`
- **Relation to CCBG:** Extends [06_unified_theory_and_operators.md](06_unified_theory_and_operators.md) and [12_FUTURE_RESEARCH_DIRECTIONS.md](12_FUTURE_RESEARCH_DIRECTIONS.md) from empirical mechanistic engineering into a coordinate-invariant physical theory
- **Primary Code Anchors:** [tap_gate.py](../ccbg/tap_gate.py), [sidecar.py](../ccbg/sidecar.py), [alignment.py](../ccbg/alignment.py), [sharding.py](../ccbg/sharding.py), [run_exp21_phase1_atlas.py](../scripts/run_exp21_phase1_atlas.py), [run_exp21_phase2_tap_gates.py](../scripts/run_exp21_phase2_tap_gates.py)

> **Core Thesis:** Modern mechanistic interpretability, activation steering, model editing, and adapter transfer are trapped in **coordinate-dependent heuristics**—arbitrary layer ratios \(l/L\), uncentered cosine thresholds, brittle argmax localization rules, and model-specific hyperparameter sweeps. Across six pretrained causal Transformers spanning four families and a hybrid sliding-window/full-attention QK-RMSNorm architecture, CCBG's empirical anomalies force a qualitatively different paradigm: treating a pretrained Transformer as a **physical dynamical medium** governed by four coupled mathematical laws—**gauge-quotient fiber geometry**, **\((1+1)\)-D causal light-cone transport**, **pullback Fisher susceptibility**, and **tropical decision geometry**. Together they define **Gauge-Covariant Causal Susceptibility Theory (GCST)**: a predictive, falsifiable theory of what internal profiling *actually* measures, how models respond to passive read and active write taps, and how to compile interventions that transfer across architectures, tokenizers, context lengths, and precisions with zero ad-hoc tuning.

---

## 1. Why This Is a Distinct Research Area

Current interpretability and knowledge-injection literature typically treats a Transformer layer index \(l\) and residual vector \(h_t^{(l)} \in \mathbb{R}^d\) as fixed, directly comparable Cartesian objects across prompts, depths, and model families. That assumption breaks down empirically on almost every serious cross-model test:

- Uncentered anisotropy jumps backward (`0.88 -> 0.66`) on `Aion-1.0-2.3B` while effective rank contracts (`144.9 -> 81.4`).
- A linear Ridge alignment capturing `R^2 = 0.889–0.935` of early-layer prose variance yields **chance (`0.511–0.561`)** entity-key OOD separation.
- An identical attention-scoping algorithm fails on 4/4 dense models (`0.419–0.705`) and succeeds on hybrid `Aion` (`0.851–0.858`).
- Switching compression modes (`dedup_fp16` vs. `jl64_fp16` vs. `sign_1bit`) flips which gate architecture wins (`Coupled-Best` vs. `CAL-Select-k1` vs. multi-tap routers).
- Raw `r_eff` peaks saturate across all 6 models at `135.8–153.8` regardless of whether \(d = 896\) or \(d = 2048\).

GCST reframes these not as engineering bugs or family quirks, but as **signatures of missing invariants**—the exact analogue of trying to do differential geometry without separating gauge coordinates from curvature, or thermodynamics without separating extensive, intensive, and susceptibility quantities.

```mermaid
flowchart LR
    subgraph P["Four GCST Pillars"]
        G["1. Gauge-Quotient Bundle (G + B_sem + F_lex)"]
        L["2. Causal Light-Cone Transport (T_rel, T_ent, l_attn*)"]
        F["3. Pullback Fisher Susceptibility (G_{l->L}, Var_{p0})"]
        T["4. Tropical Decision Geometry (Min-Margin, Risk, Conformal)"]
    end
    subgraph C["Universal Transfer Compiler"]
        U1["Debiased Invariants (r*(l), d_int, M_loc)"]
        U2["Functional Coords (l_bind, SNR_rel*, tau_move, eta_last)"]
        U3["Risk-Optimal Tap & Mode Selection R_M(k)"]
        U4["Boundary-Anchored Transfer & Portal Routing"]
    end
    G --> U1
    L --> U2
    F --> U2
    T --> U3
    U1 --> U4
    U2 --> U4
    U3 --> U4
```

**Distinction from neighboring areas:**
- *Versus Mechanistic Interpretability (circuits/SAEs):* Rather than cataloging sparse features in one model's coordinates, GCST seeks **dimensionless, cross-architecture conservation laws, phase boundaries, and transfer maps** with quantitative falsifiers.
- *Versus Model Editing (MEMIT/AlphaEdit/LoRA):* Rather than optimizing static parameter deltas for recall alone, GCST characterizes the **full retarded response kernel** \(\chi(x; \Delta^{(l)})\)—including off-target blast radius, output-measure nullspace silencing, zero-work causal valves, and core-attractor damping.
- *Versus Representation Alignment / Platonic Representation Hypothesis:* Rather than asserting global isomorphism across models, GCST predicts **exact partial isomorphism**—transferable universal semantic base \(\mathcal{B}_{\text{sem}}\) versus non-transferable idiosyncratic lexical hash fiber \(\mathcal{F}_{\text{lex},m}\), bridged only at the surface-string and shared-unembedding boundaries.

---

## 2. Empirical Foundation: The 6-Model Corpus & 7 Sharp Anomalies

All theoretical claims below are anchored strictly to verified measurements from [15_lab_report_09_decoupled_causal_tap_depths.md](15_lab_report_09_decoupled_causal_tap_depths.md) (`exp21`), [16_lab_report_10_cross_model_transfer.md](16_lab_report_10_cross_model_transfer.md) (`exp24`), [17_lab_report_10_exp25_transfer_validation.md](17_lab_report_10_exp25_transfer_validation.md) (`exp25`), and [exp28_orthogonal_causal_controls.json](../reports/exp28_orthogonal_causal_controls.json) (`exp28`).

### 2.1 Profiled Model Corpus (All Phase 1 Runs `bad_finite == 0`)

| Model | \(L\) | \(d\) | \(d_{\text{ff}}\) | Attn / Norm | Peak `r_eff` @ `l/(L-1)` | Late `r_eff` (Ratio) | `Aniso` (`L0 -> late -> final`) | Late `gap` | Late `LocAcc` (`ab3`/`em`) | `best_g_mean` / `best_g_last` / `l_attn*` |
|---|---:|---:|---:|---|---:|---:|---|---:|---|---|
| `Qwen2.5-0.5B` | 24 | 896 | 4864 | Full RoPE, GQA 14/2 | 135.8 @ `0.09` | 66.3 (`0.488`) | `0.22 -> 0.64 -> 0.56` | `+0.302` | `0.664 / 0.138` | `0.04` / `0.91` / `0.87` |
| `Qwen2.5-1.5B` | 28 | 1536 | 8960 | Full RoPE, GQA 12/2 | 144.9 @ `0.22` | 74.4 (`0.513`) | `0.16 -> 0.55 -> 0.62` | `+0.349` | `0.557 / 0.109` | `0.04` / `0.70` / `0.78` |
| `Qwen2.5-3B` | 36 | 2048 | — | Full RoPE | 147.1 @ `0.31` | 78.0 (`0.530`) | `0.09 -> 0.53 -> 0.65` | `+0.339` | `0.466 / 0.104` | `0.09` / `0.17` / `0.89` |
| `Llama-3.2-1B` | 16 | 2048 | 8192 | Full RoPE, GQA 32/8 | 153.8 @ `0.13` | 114.6 (`0.745`) | `0.07 -> 0.26 -> 0.34` | `+0.035` | `0.973 / 0.910` | `0.00` / `0.20` / `0.73` |
| `SmolLM2-1.7B` | 24 | 2048 | — | Full RoPE | 151.6 @ `0.09` | 93.2 (`0.615`) | `0.16 -> 0.40 -> 0.79` | `+0.196` | `0.915 / 0.469` | `0.00` / `0.52` / `0.83` |
| `Aion-1.0-2.3B` | 28 | 2048 | 8192 | **QK-RMSNorm, 7 Full (YaRN) + 21 Sliding (`W=2048`)** | 144.9 @ `0.15` | 93.7 (`0.647`) | **`0.88 -> 0.67 -> 0.66`** | `+0.320` | `0.769 / 0.379` | `0.11` / `0.41` / `0.63` |

*(Channel kurtosis \(\kappa \in [3.2, 3.7]\) is nearly constant across all 6 models and all depths. `Aion` full layers sit at `[2, 3, 4, 9, 13, 15, 16]`.)*

### 2.2 The Seven Sharp Anomalies Any Valid Theory Must Explain

1. **Two-component late key degradation, inverted anisotropy & MP saturation:** Raw late `ent_mean/all_tok` collapses (`0.559–0.751`) via both a **reversible wrapper-sink common-mode** (`ABTT-3+cm` rescues to `0.908–0.958`, `ZCA+cm` `0.931–0.964`) and **family-dependent \(r_{\text{eff}}\) contraction** (`Llama` `0.745` vs. `Qwen` `0.488–0.530`). On `Aion`, uncentered `Aniso` moves **backward** (`0.88 -> 0.66`) while \(\rho_1\) rises (`0.036 -> 0.105`) and `LocAcc(abtt_3)` oscillates wildly across adjacent layers (`L20 = 0.983 -> L21 = 0.578 -> L24 = 0.886`). Meanwhile, peak `r_eff` hits `135.8–153.8` across every model regardless of width \(d\).
2. **Depth-ordering asymmetry & the 5-for-5 Level-3 causal horizon:** `best_g_mean` peaks near the input (`0.00–0.11`), `best_k_abtt3_alias_joint` peaks early-mid (`0.22–0.44`), and `l_attn*` peaks late (`0.63–0.89`), yet `best_g_last` (`0.17–0.91`) frequently **precedes** `l_attn*` (`Qwen-3B`: `L6` vs `L31`; `Llama-1B`: `L3` vs `L11`; `Aion`: `L11` vs `L17`). Simultaneously, on `WIKI_MIXED_BUS` Level 3 dual-entity 1-pass disambiguation, attention-scoped pooling fails on all four `exp21` models (`0.419–0.705` vs `all_tok = 0.823–0.932`) and succeeds **only** on `Aion` (`0.8507–0.8576` vs `0.7969`)—matching the exact inequality \(l_0 \ge l_{\text{attn}}^*\) (`18 >= 17` vs. `15<20`, `10<11`, `15<19`, `24<31`).
3. **Hybrid sliding-window vs. full-attention invariance:** On `Aion` at \(T \le 128 \ll W = 2048\), depth-controlled `L1–L17` key geometry is completely flat between full (YaRN) and sliding layers (`p >= 0.417`; nominal `g_last` `dz_tmpl` `p = 0.0431` collapses to `BH-FDR/Holm p = 0.517`, quadratic `L1–L17 p = 0.1088`, neighbor Wilcoxon `p = 0.4688`). What happens when \(T > W\)?
4. **Adversarial subword OOD inversion (`Adv AU < 0.50`):** At early taps (`L0–L4`) on `Aion` `jl64_fp16`, sparse keys invert **below random chance** on suffix-colliding `"New {tail}"` queries (`CAL-k1 = 0.4764`, `Joint-k1 = 0.4492–0.4498`, `Joint-k2 = 0.4437–0.4444`), whereas `Uniform-All-Pre` scores `0.6918 / 0.7065`. (Analogously, `CAL_NULL` self-alias AUC is `0.38–0.44` at `L0–L1` across all 6 models.)
5. **Compression-mode reversals (`dedup` vs. `jl64` vs. `sign_1bit`):** On `Aion` `fp32` rescore, `Coupled-Best-1Pass` (`L4/L4:m`, `740 KB`) wins uncompressed `dedup_fp16` late/deep (`0.9556`, beating every `k=2–4` method while `CAL-k1` drops to `0.8868`); `CAL-Select-k1` (`L4/L18:l`, `42.5 KB`) wins or ties `jl64_fp16` late/deep (`0.9444`, while `Coupled-Best` drops to `0.8742`); and multi-tap `CAL-k2`/`DynRtr-k4` wins `sign_1bit` late/deep and `early_mid` (`5/9` cells overall).
6. **AUROC vs. recall, calibration failure & cartridge-depth trade-off:** On clean stratified `n=72` CPU `fp32` `IN_EM` (`0.514/0.722/0.833`), decoupling incurs a `-1.4` to `-4.2 pp` recall/alias loss (`em90`/`al90`), flipping every `DECOUPLED_WIN` to `MIXED_TRADEOFF`/`TRAINABLE_GAP`. Routed `_cal_taus` leaves `pool5_block_cal = 0.417–0.433` on `early_mid`/`late_mid` (`deep_late = 0.667`). Across write depths on `Aion`, `early_mid` (`l0=5`) gives `dKL = 2.883`, `IN_EM = 0.514`, `OldRet_qs = 0.615`; `late_mid` (`l0=18`) gives `0.597`, `0.722`, `0.154`; `deep_late` (`l0=23`) gives `0.235`, `0.833` (`rel_first=0.972 / ent_first=0.694`), `0.231`.
7. **Cross-model transfer split (`exp24`) & active nullspace silencing (`exp28`):**
   - `exp24` (`9/9` runs, incl. cross-tokenizer `Qwen-1.5B -> Llama-1B / SmolLM2-1.7B`): late `CAL_ALIGN` Ridge transfers `g_rel` zero-shot (`Pool5 AUROC = 0.925–0.962`, `R^2 = 0.85–0.88`), whereas early `l_key=1` Ridge gets **`R^2 = 0.889–0.935` yet chance OOD (`0.511–0.561`)**; pure residual payload transfer fails (`0.038–0.113` MCQ), whereas boundary-anchored `UniversalHybridSidecar` (`[h_sem, phi_lex]`, `mask_pos0=True`) + shared-vocab unembeddings achieves `0.379–0.520` zero-shot MCQ and `0.851–0.936` EM after `K=50` convex `W_down` snap (without `mask_pos0`, pos-0 sink blows up `PPLx = 1.72–1.91`).
   - `exp28` (`3` models, \(M=16\) matched-norm orthogonal controls): 8-D DAS hits `100.5–305.6×` interchange KL ratio; `PreBandIngressGate` flips from unmounted `0.50–2.66×` (ns) to mounted **`81.6–657.7×`**; mounted cartridges drive `IN_DB = 12.6–75.4×`, `OOD = 0.59–1.62×`, `PROSE = 1.92–4.39×`, yet **actively silence `OLD_WORLD` to `0.016–0.206×`** (`5–62×` quieter than random orthogonal writes), with zero prose common-mode carrier (`max align_pc1_sq = 1.18–4.23%`).

---

## 3. Four Competing Theoretical Frameworks (and Why Unification Is Forced)

| Candidate Theory | Core Mathematical Equation | Cleanly Explains | Decisively Broken By |
|---|---|---|---|
| **I. Spiked Random-Matrix & Sphere Diffusion (`RMT-FP`)** | \(u_t^{(l)} = \mu_{\text{bg}}^{(l)} + \sum_{a=1}^{r_{\text{sink}}}\sqrt{\lambda_a^{(l)}} z_{t,a} v_a^{(l)} + \xi_t^{(l)}\), \(\lambda_a \gg \|\Sigma_{\text{phys}}\|_{\text{op}}\) | Wrapper-sink collision & `ABTT-3+cm` rescue (`gap = +0.20..+0.35`); `ZCA` bulk tilt (`+0.03–0.04` on Qwen vs `+0.001` on Llama); Charikar arcsine law under \(\kappa \in [3.2, 3.7]\) giving `sign_1bit` \(d_{\text{eff}} = \frac{4}{\pi^2} d_{\text{int}} > 64\) on Aion late layers (`0.957 > 0.926`). | `Aion` inverted `Aniso` (`0.88 -> 0.66` while \(\rho_1\) rises); adjacent-layer `LocAcc` oscillation (`0.983 -> 0.578 -> 0.886`); `Adv AU < 0.50`; `exp24` `l_key=1` (`R^2 = 0.93` vs chance OOD). |
| **II. \((1+1)\)-D Causal Light-Cone & Real-Space RG (`LC-RG`)** | Dual transport kernels into \(t_{\text{last}}\): \(\mathcal{T}_{\text{rel}}(l)\) and \(\mathcal{T}_{\text{ent}}(l) = \max_h \sum_{t\in\text{ent}} A_{t_{\text{last}},t}^{(l,h)}\), with UV→IR coarse-graining along \(l\). | `g_mean` peaking at `0.00–0.11` (acausal spatial integral); `best_g_last` preceding `l_attn*` (\(\mathcal{T}_{\text{rel}}\) equilibrates before \(\mathcal{T}_{\text{ent}}\) floods \(t_{\text{last}}\) with entity variance); UV suffix-collision `Adv AU = 0.44–0.48` vs `Uniform-All-Pre = 0.69–0.71`; **exact 5/5 Level-3 causal horizon \(l_0 \ge l_{\text{attn}}^*\)**. | Universal RG contraction cannot explain `Llama-1B` retaining `74.5%` peak `r_eff` vs `Qwen` `40–53%`; fails to explain why late residual payload transfer (`ridge_res`) collapses (`0.038–0.113`). |
| **III. Pullback Fisher Susceptibility & Retarded Green's Function (`GF-Fisher`)** | \(G_{l\to L} = \partial z_{t_{\text{last}}}^{(L)} / \partial h_{t_{\text{last}}}^{(l)}\); \(\chi(x;\Delta) = \mathrm{KL}(p_0 \| p_\Delta) \approx \frac{1}{2}\Delta^\top \mathcal{F}_{l\to L}\Delta \approx \frac{1}{2}\operatorname{Var}_{v\sim p_0}(\delta z_v)\). | `exp28` `OLD_WORLD` nullspace silencing (`0.016–0.206×` via confident \(p_0(v_{\text{old}}^*)\approx 0.9\), \(v_{\text{old}}^* \notin V_{\text{cart}}\)) vs diffuse `OOD` (`0.59–1.62×`); `PreBandIngressGate` zero-work valve (`0.50–2.66× -> 82–658×`); cartridge-depth trade-off (\(\eta_{\text{last}}\) `0.29 -> 0.98`, `dKL` `2.88 -> 0.235`, Core Hopfield damping `OldRet` `0.615 -> 0.154–0.231`). | Silent on passive read geometry (`ABTT-3`, `Aniso`, `r_eff`), compression-mode reversals, and cross-tokenizer payload transfer. |
| **IV. Gauge-Quotient Fiber Bundle (`GQ-Bundle`)** | \(\mathcal{H}_m^{(l)} = \mathcal{G}_m^{(l)} \oplus \mathcal{B}_{\text{sem}}^{(l)} \oplus \mathcal{F}_{\text{lex},m}^{(l)}\), anchored across models only at \(\Sigma^*\) and \(\Delta(\mathcal{V}_{\text{shared}})\). | Resolves `Aion` inverted `Aniso` (pure gauge-shift ratio \(\|\mu\|^2/(\|\mu\|^2+\operatorname{Tr}\Sigma)\)); explains `exp24` split (prose spans \(\mathcal{G}\oplus\mathcal{B}_{\text{sem}}\), rare nouns live in \(\mathcal{F}_{\text{lex}}\in\ker T_{\text{prose}}\)); convex `W_down` snap (`0.85–0.94` EM); `mask_pos0=True` (`30^2=900×` quadratic SwiGLU sink blowup). | Static bundle alone lacks \((t,l)\) causal transport / \(T > W\) dynamics, active write susceptibility, and tropical min-gate decision theory. |

**Key implication:** Each framework captures one orthogonal physical sector of the Transformer. Removing any one of them leaves verified empirical anomalies unexplainable. Unifying all four gives **GCST**.

---

## 4. Unified Formalism: Gauge-Covariant Causal Susceptibility Theory (GCST)

### 4.1 Pillar 1 — Three-Sector Fiber Bundle & Sample-Debiased Spectral Flow

Every layer's pre-MLP normalized activation space decomposes into a direct sum of a **gauge/sink fiber**, a **universal semantic base**, and an **idiosyncratic lexical hash fiber**:

$$\mathcal{H}_m^{(l)} \;=\; \mathcal{G}_m^{(l)} \;\oplus\; \mathcal{B}_{\text{sem}}^{(l)} \;\oplus\; \mathcal{F}_{\text{lex},m}^{(l)}.$$

1. **Gauge contamination vs. physical covariance:** Uncentered anisotropy measures only the gauge-offset ratio:
   $$\Gamma_{\text{gauge}}(l) \equiv \mathrm{Aniso}(l) \approx \frac{\|\mu_{\text{ent}}^{(l)}\|^2}{\|\mu_{\text{ent}}^{(l)}\|^2 + \mathrm{Tr}(\Sigma_{\text{ent}}^{(l)})}.$$
   On `Aion` `L0`, \(\|\mu_{\text{ent}}^{(0)}\|^2 / \mathrm{Tr}(\Sigma_{\text{ent}}^{(0)}) = 0.8808 / (1 - 0.8808) = 7.39\), falling to `1.94` at `L27` as residual writes expand tangent variance—even while centered covariance concentrates (\(\rho_1: 0.036 \to 0.105\)).
2. **Marchenko–Pastur finite-\(N\) saturation in Phase 1 `r_eff(l)`:** With \(N = 180\) entities (\(\mathrm{rank}(X_c) \le N - 1 = 179\)), Roy–Vetterli entropy saturates at:
   $$r_{\text{eff}}^{\text{obs}}(l; N) \approx (N - 1)\exp\!\left(-\frac{N - 1}{2\,d_{\text{int}}(l)}\right).$$
   For \(d_{\text{int}} = d\), this predicts `162.0` (`d=896`) and `171.3` (`d=2048`), explaining why all 6 models peak in `135.8–153.8` (corresponding to true early \(d_{\text{int}}^{\text{early}} \approx 450\text{–}590\)).
3. **Pre-LN radial contraction scaling:** Each Pre-LN residual block projects \(h^{(l)} + \Delta_{\text{pred}}^{(l)}\) back onto the RMS sphere, contracting orthogonal lexical directions by \((1 + \|\Delta_{\text{pred}}^{(l)}\|^2 / \|h^{(l)}\|^2)^{-1/2}\) per layer. Cumulative contraction scales with aspect ratio \(L/d\) and MLP expansion \(d_{\text{ff}}/d\), moderated by QK-RMSNorm (`Llama-1B` \(L=16, d=2048\) retains `0.745`; QK-Norm `Aion` retains `0.647`; deep/high-\(d_{\text{ff}}\) `Qwen2.5` drops to `0.488–0.530`).
4. **Massive \(t=0\) attention-sink blowup:** Pre-norm quadratic SwiGLU \(\mathrm{SiLU}(W_g h)\odot(W_u h) = O(\|h\|^2)\) amplifies the \(t=0\) sink spike (\(\sim 30\times \|h_{t \ge 1}\|\)) by \(\sim 30^2 = 900\times\), explaining `exp24`'s `+21–25 nats` token-`1` spike and `PPLx = 1.72–1.91 -> 1.000–1.015` under `mask_pos0=True`.

### 4.2 Pillar 2 — \((1+1)\)-D Causal Light-Cone Transport & Portal Cliff

Information reaches \(t_{\text{last}}\) through **two temporally separated kernels**: relation transport \(\mathcal{T}_{\text{rel}}(l)\) (early-mid) and entity-argument copy/mover transport \(\mathcal{T}_{\text{ent}}(l)\) (peaking at \(l_{\text{attn}}^*\), `0.63–0.89`).

- **Acausal integral vs. boundary readout:** `g_mean` integrates over all content tokens \(C\), bypassing attention transport (`0.00–0.11`). `g_last` reads only \(t_{\text{last}}\), equilibrating under \(\mathcal{T}_{\text{rel}}\) before \(\mathcal{T}_{\text{ent}}\) injects entity/answer nuisance variance.
- **UV-to-bound transition:** For \(l < l_{\text{bind}}\), \(u_{\text{ent\_pos}}^{(l)}(w_{<m}, w_{\text{tail}}) = \alpha_{\text{tail}}^{(l)}\psi_{\text{tail}} + \sqrt{1 - (\alpha_{\text{tail}}^{(l)})^2}\psi_{\text{pfx}}\) with \(\alpha_{\text{tail}} \approx 0.9\). On `"New {tail}"` OOD prompts, the low-norm modifier `"New"` collides more closely with stored tails than diverse multi-word `IN_DB` prefixes, inverting `Adv AU` to `0.44–0.48 < 0.50` until deeper intra-span binding resolves the composition.
- **Causal horizon theorem:** Single-pass attention-scoped dual-entity gating works iff \(l_0 \ge l_{\text{attn}}^*\) (5/5 exact match across `exp21` + `exp25`).
- **Long-context hybrid portal discontinuity (\(T > W\)):** On `Aion` at \(T \le 128 \ll W = 2048\), sliding and full causal masks are identical, QK-RMSNorm bounds YaRN scaling (`1.28`), and entity spans are local (\(\Delta t_{\text{ent}} \le 6\)). When \(\Delta t = t_{\text{last}} - t_{\text{ent}} > W = 2048\), direct attention \(A_{t_{\text{last}}, t_{\text{ent}}}^{(l,h)} \equiv 0\) across all 11 trailing sliding layers (`L17–L27`), forcing \(l_{\text{attn}}^*\) to jump discontinuously back into the full-attention portals `{L13, L15, L16}` while leaving local `ent_pos` key geometry flat.

### 4.3 Pillar 3 — Pullback Fisher Susceptibility & Zero-Work Causal Valves

For an active write \(\Delta^{(l)}(x)\), output KL obeys the pullback Fisher quadratic form:

$$\chi(x; \Delta^{(l)}) = \mathrm{KL}\!\left(p_0(\cdot|x) \,\|\, p_{\Delta^{(l)}}(\cdot|x)\right) = \frac{1}{2}\Delta^{(l)\top}\mathcal{F}_{l\to L}(x)\Delta^{(l)} + O(\|\delta z\|^3) = \frac{1}{2}\operatorname{Var}_{v \sim p_0(\cdot|x)}\!\big(\delta z_v(x)\big) + O(\|\delta z\|^3).$$

- **Softmax Fisher Variance Law (`exp28`):** On low-entropy `OLD_WORLD` facts (\(p_0(v_{\text{old}}^*) \approx 0.8\text{–}0.99\)), canonical cartridges write into \(V_{\text{cart}} \not\ni v_{\text{old}}^*\), collapsing \(\operatorname{Var}_{p_0}(\delta z_{\text{cart}}) \to 0\) (`0.016–0.206×` relative to norm-matched random orthogonal perturbations). On high-entropy `OOD_SYNTH`, \(p_0\) overlaps \(V_{\text{cart}}\), yielding `0.59–1.62×`.
- **Zero-work causal valve bifurcation:** Unmounted `PreBandIngressGate` direction \(w_{\text{rel}}\) lies near \(\ker(\mathcal{F}_{l_{\text{pre}}\to L})\) (`0.50–2.66×` ns, prose `PC1 <= 4.24%`). Mounting the Gate couples \(w_{\text{rel}}^\top u^{(l_{\text{pre}})}\) multiplicatively to \(\Delta_{\text{cart}}\), amplifying causal leverage to `81.6–657.7×`.
- **Write-depth phase trade-off:** Moving `L_write` past \(l_{\text{attn}}^*\) lifts last-token Jacobian share \(\eta_{\text{last}}\) (`0.29 -> 0.98`), raising `IN_EM` (`0.514 -> 0.833`) and cutting downstream routing blast radius `dKL_pool5` `12.3×` (`2.883 -> 0.235`), while bypassing Core Hopfield recall MLPs (`L18–L24`) so ungated `OldRet_qs` falls (`0.615 -> 0.154–0.231`).

### 4.4 Pillar 4 — Tropical Decision Geometry & Recall-Covariance Laws

The 1-pass joint score in [run_exp21_phase2_tap_gates.py](../scripts/run_exp21_phase2_tap_gates.py) is a **tropical min-margin gate**:

$$s(x) = \min\!\big(g(x) - \tau_g,\; k(x) - \tau_k\big), \qquad k(x) = \frac{\text{cos\_max}(x) - \mu_{\text{neg},k}}{\sigma_{\text{neg},k}}.$$

- **Cross-branch clipping explains mode reversals:** Under `dedup_fp16`, `CAL-k1` selects `Key = L0` where tiny \(\sigma_{\text{neg},k}\) creates a heavy lower tail in \(k_{\text{in}} - \tau_k\). Because `Pool5` queries valid `IN_DB` entities (\(k_{\text{p5}} - \tau_k \gg 0\)), the min-gate clips \(s_{\text{in}}\) below \(s_{\text{p5}}\), dragging `L18:last`'s `0.9556` `Pool5` AUROC down to `0.8868`. Under `jl64_fp16`, \(\sigma_{\text{JL}} = 1/\sqrt{64} = 0.125\) shifts `CAL-k1` to `L4`, eliminating clipping (`0.9444`); meanwhile `Coupled-Best` jumps from `L4:mean` (`0.9493`) to `L18:last` (`0.8742`) via finite-sample selection variance on \(N_{\text{cal}} = 16\) entities. Under `sign_1bit` (arcsine attenuation \(2/\pi\)) and high-\(\Delta z_{\text{tmpl}}\) `early_mid`, \(1/k\) multi-tap averaging dominates.
- **Exact Recall-Covariance Identity:** At the `@90` slice (exact `90%` positive fire rate),
  $$\mathrm{em}_{90} = 0.90\,\overline{\mathrm{EM}} + \operatorname{Cov}\!\left(\mathrm{EM}(x),\; \mathbb{1}[s_{\text{in}}(x) \ge Q_{0.10}(s_{\text{in}})]\right).$$
  On `Aion` `late_mid` (\(\overline{\mathrm{EM}} = 0.7222\)), uncorrelated gating gives `0.6500` (matching `CAL-k1 = 0.6528`). `Pin-Up` (`L18`) reaches `0.6806` (`+2.78 pp`) only because **both** `Pin-Up` and the `L18–L22` cartridge fail on the same difficult `ent_first` prompts (\(\operatorname{Cov} = +0.0306 > 0\)).
- **Mixture dilution in `_cal_taus`:** Pooling 64 hard `cal_neg_rels` (\(\pi_{\text{hard}} = 0.552\)) with 52 easy prose/math/world negatives turns unstratified `ng95` into the `90.9th` percentile of hard relation negatives; under template shift `_cal_taus` falls back to `tg = qg` (`95%` recall), exposing raw `Pool5` FPR (`56.7–58.3%`).

### 4.5 Physical Dictionary: What Profiling Observables *Actually* Measure

| Observable | True Physical / Geometric Meaning in GCST | Status |
|---|---|---|
| `Aniso(l)` (uncentered) | Gauge-offset norm ratio \(\|\mu_{\text{ent}}\|^2 / (\|\mu_{\text{ent}}\|^2 + \mathrm{Tr}\,\Sigma_{\text{ent}})\) | **Pure gauge artifact** (retire from regime rules) |
| `gap = ABTT3+cm - ent_m` | Wrapper-sink BBP spike collision energy | **Gauge-contamination diagnostic** |
| `ZCA+cm - ABTT3+cm` | Residual tangent bulk spectral tilt inside \(\mathcal{F}_{\text{lex}}\) | **Physical bulk anisotropy** |
| `r_eff(l)` (\(N=180\)) | MP-saturated tangent entropy \(\approx (N-1)\exp\!\big(-\frac{N-1}{2d_{\text{int}}}\big)\) | **Sample-confounded** (debiase to \(\hat{d}_{\text{int}}\)) |
| `LocAcc(abtt_3)` | Unmasked discontinuous spatial argmax indicator | **Brittle indicator** (replace with smooth \(M_{\text{loc}}\)) |
| `CAL_NULL alias AUC(l)` | UV-subword \(\to\) compositional entity-binding order parameter | **Physical binding floor** \(l_{\text{bind}}\) |
| `g_mean` / `g_last` / \(\Delta z_{\text{tmpl}}\) | Acausal spatial integral vs. local boundary readout at \(t_{\text{last}}\) | **Causal framing transport** (\(\mathrm{SNR}_{\text{rel}}^*\)) |
| \(l_{\text{attn}}^*\) (`cross_attn_layer`) | Peak of entity-argument mover kernel \(\mathcal{T}_{\text{ent}}\) | **Causal horizon** (1-pass scoping iff \(l_0 \ge l_{\text{attn}}^*\)) |
| \(\eta_{\text{last}}(l)\) & `ll_old(l)` | Last-token Jacobian share & Core Hopfield recall condensation | **Active write susceptibility & damping** |

---

## 5. General Transferability Protocol (5-Step Dimensionless Spec)

Replacing ad-hoc regime rules (`LocAcc ∈ [0.75, 0.80)`, `Aniso <= 0.35`, raw \(l/(L-1)\), unstratified `_cal_taus`):

1. **Adaptive Gauge Quotient & Debiased Dimension:** Apply `mask_pos0=True` + `content_mask`. Pick `ABTT-r*(l)` using the Gavish–Donoho BBP spike threshold \(r^*(l) = \#\{\sigma_a^2(X_{\text{bg}}) > \sigma_{\text{bulk}}^2 (1 + \sqrt{d/N_{\text{bg}}})^2\}\). Log uncentered `Aniso(l)` purely as \(\Gamma_{\text{gauge}}(l)\). Replace `r_eff` and `LocAcc` with the U-statistic debiased participation dimension and smooth spatial contrast margin:
   $$\hat{d}_{\text{int}}(l) = \frac{(\mathrm{Tr}\,\hat{\Sigma}_\perp^{(l)})^2 - \frac{1}{N-1}\mathrm{Tr}((\hat{\Sigma}_\perp^{(l)})^2)}{\mathrm{Tr}((\hat{\Sigma}_\perp^{(l)})^2) - \frac{1}{N-1}(\mathrm{Tr}\,\hat{\Sigma}_\perp^{(l)})^2}, \qquad M_{\text{loc}}(l) = \mathbb{E}_{\text{CAL\_IN}}\!\left[\frac{\max_{t\in\text{ent}} s_t^{(l)} - \max_{t\in\text{cm}\setminus\text{ent}} s_t^{(l)}}{\sigma_{\text{neg}}^{(l)}}\right].$$
2. **Four Canonical Functional Coordinates:**
   - **Binding floor:** \(l_{\text{bind}} = \min\{l : d'_{\text{alias, CAL\_NULL}}(l) > 0.5\}\); enforce hard bound \(l_{\text{key}} \ge l_{\text{bind}}\).
   - **Template-equilibrated relation SNR:** \(\mathrm{SNR}_{\text{rel}}^*(l,\text{pm}) = d'_{\text{rel}}(l,\text{pm}) / \sqrt{1 + \Delta z_{\text{tmpl}}(l,\text{pm})^2}\).
   - **Cumulative mover coordinate:** \(\tau_{\text{move}}(l) = \sum_{s\le l}\mathcal{T}_{\text{ent}}(s) / \sum_{s<L}\mathcal{T}_{\text{ent}}(s)\); enable 1-pass `xAttn-top3` iff \(l_0 \ge l_{\text{attn}}^*\) (else `clause_window`).
   - **Write controllability:** place default `L_write` at the earliest 5-layer band with \(\eta_{\text{last}}(l_0) \ge 0.85\) and \(\tau_{\text{move}}(l_0) \ge 0.50\).
3. **Continuous Rate-Distortion Risk Minimizer for \((k, M)\):** Minimize over \(l_{\text{key}} \in [l_{\text{bind}}, l_0]\):
   $$\mathcal{R}_M(k) = \frac{1}{k}\!\left(\frac{1}{\hat{d}_{\text{int}}(l_k)} + \sigma_{\text{comp},M}^2\right) + \frac{1}{k\,\mathrm{SNR}_{\text{rel}}^*(l_r,\text{pm})^2} + \sqrt{\frac{2\ln|\mathcal{C}_k(l_0)|}{N_{\text{cal}}}}, \quad \sigma_{\text{comp},M}^2 = \begin{cases}0 & \text{dedup},\\ 1/m & \text{jl-}m,\\ (\frac{\pi^2}{4}-1)/\hat{d}_{\text{int}} & \text{1-bit}.\end{cases}$$
4. **Scale-Commensurate Min-Gate & Worst-Stratum Conformal Calibration:** Map \(g, k\) to negative survival log-odds \(\tilde{g} = -\ln \hat{\bar{F}}_{\text{neg}}^{\text{hard}}(g)\), \(\tilde{k} = -\ln \hat{\bar{F}}_{\text{neg}}^{\text{ood}}(k)\) (or positive-IQR Studentized margins) before taking \(\min\), and set \(\tau_g = \max\big(Q_{1-\alpha}(g_{\text{cal\_neg\_rels}}),\, Q_{1-\alpha_{\text{pr}}}(g_{\text{prose}})\big)\).
5. **Cross-Model & Long-Context (\(T > W\)) Transfer:** Match layers by \((\tau_{\text{move}}, \eta_{\text{last}})\); transfer `g_rel` via `CAL_ALIGN` Ridge on \(\mathcal{B}_{\text{sem}}^{(l_{\text{pre}})}\); transfer payloads via `UniversalHybridSidecar` (`[h_sem, phi_lex]`, `mask_pos0=True`) + shared-vocab unembedding + `K = 30–50` convex `W_down` snap. At \(T > W\) on hybrid architectures, restrict global mover taps to \(l \in \mathcal{L}_{\text{full}}\) and apply `clause_window` key masking.

---

## 6. PhD-Scale Research Program & Roadmap (36 Months / 5 Papers)

### 6.1 Phase 0 — Immediate Falsification Sprint (Weeks 1–2, <1 Day Local Compute)

Before committing to the multi-year program, run five cheap, decisive experiments designed to **break** GCST immediately if any core pillar is wrong:

| ID | Experiment | Compute | Quantitative Prediction | Hard Falsifier (Kill / Pivot) |
|---|---|---|---|---|
| **`Exp-G0a`** | **Zero-GPU `exp25` Cache Rescore** (IQR-normalized min-gate + \(l_{\text{key}} \ge l_{\text{bind}}=4\) + stratified \(Q_{0.90}(g_{\text{cal\_neg\_rels}})\)) | `<5 s` CPU (existing caches) | `Aion` `dedup_fp16` `late_mid` `CAL-k1` `Pool5 AUROC` jumps `0.8868 -> >= 0.940`; `early_mid`/`late_mid` `pool5_block_cal` jumps `0.417–0.500 -> >= 0.800` at `in_pass_cal >= 0.90`. | Margin rescaling keeps `Pool5 AUROC < 0.91`, or stratified calibration drops `in_pass_cal < 0.85`. |
| **`Exp-G0b`** | **Softmax Fisher Temperature Heating** on cached `exp28` logits (\(z_0 \to z_0 / \mathcal{T}\), \(\mathcal{T} \in [1, 5]\)) | `<1 min` CPU | `OLD_WORLD` KL ratio lifts from `0.016–0.206× -> 0.7–1.3×` at \(\mathcal{T}=5\); at \(\mathcal{T}=1\), \(\ln(\mathrm{KL}_{\text{cart}}/\mathrm{KL}_{\text{orth}})\) correlates with \(H(p_0)\) at Spearman \(\rho > +0.75\). | Ratio stays `< 0.25×` at \(\mathcal{T}=5\). |
| **`Exp-G0c`** | **MP Finite-\(N\) Saturation Sweep** (\(N \in \{60, 180, 540, 1080\}\) entities, frozen pass on `Llama-1B` & `Qwen-1.5B`) | ~30 min local GPU/CPU | Raw `peak r_eff(540)` jumps `~145–154 -> > 320`; `Qwen-1.5B` late `r_eff(N)` plateaus `~90–110`; U-statistic \(\hat{d}_{\text{int}}(l)\) stays invariant within \(\pm 8\%\). | `peak r_eff(540) < 180` or \(\hat{d}_{\text{int}}(l)\) drifts `> 25%` across \(N\). |
| **`Exp-G0d`** | **Causal Horizon Step Test** (Level 3 1-pass `xAttn-top3` moved from `late_mid` \(l_0 < l_{\text{attn}}^*\) to `deep_late` \(l_0 \ge l_{\text{attn}}^*\) on `Qwen-0.5B`, `Llama-1B`, `SmolLM2-1.7B`) | ~45 min local CPU/GPU | Immediate `+0.15` to `+0.25` AUROC jump (to `>= 0.82`, matching `Aion`'s `0.858`). | `xAttn-top3` remains `< 0.72` even when \(l_0 \ge l_{\text{attn}}^*\). |
| **`Exp-G0e`** | **`Aion` \(T = 2560 > W = 2048\) Portal Cliff Test** (2,200 neutral filler tokens between `{ent}` and `{rel}?` vs. full-attn `Qwen2.5-3B`) | ~1–2 h CPU `fp32` / cloud GPU | On `Aion`, `L17–L27` mover mass drops to `0.000`; \(l_{\text{attn}}^*\) jumps discontinuously `L17 -> L15/L16`; full-vs-sliding `g_last` cliff hits `p < 0.01`; local `ent_pos` \(\hat{d}_{\text{int}}\) stays flat. No cliff on `Qwen2.5-3B`. | `l_attn*` fails to jump into `L13–L16`, or local `ent_pos` key geometry collapses. |

**Phase 0 Gate:** If `>= 4/5` pass cleanly (and any miss yields an exact refinement rather than refuting the fiber/horizon structure), proceed to WP1–WP5. If `Exp-G0a` and `Exp-G0b` fail, pivot away from tropical/Fisher formalism before investing in WP3/WP4.

### 6.2 Five Work Packages (5-Paper Dissertation Structure)

| WP / Paper | Timeline | Core Theory & Code Artifact | Scale & Model Diversity | Go / No-Go Gate | Target Venue |
|---|---|---|---|---|---|
| **WP1 / Paper 1:** *Gauge Theory of Transformer Representations & Debiased Spectral Flow* | M1–M6 | Gavish–Donoho `ABTT-r*(l)`, \(\hat{d}_{\text{int}}(l)\), \(M_{\text{loc}}(l)\), Pre-LN contraction law in `ccbg/gcst_gauge.py`. | 12–15 models (0.5B–8B): dense, QK-Norm hybrid, MoE, SSM-hybrid (`Mamba`/`Jamba`-class), `W4A16` quantized. | \(\hat{d}_{\text{int}}\) invariant \(\pm 8\%\) over \(N \in [120, 2000]\); regression predicts late contraction from \((L/d, d_{\text{ff}}/d, \text{QK-Norm})\) with \(R^2 \ge 0.80\). | NeurIPS / ICML (Main) |
| **WP2 / Paper 2:** *Causal Light-Cones, Dual Transport Kernels & Long-Context Portals* | M6–M12 | \(\mathcal{T}_{\text{rel}}\) vs \(\mathcal{T}_{\text{ent}}\), \(l_{\text{bind}}\), Causal Horizon & Portal Routing theorems in `ccbg/gcst_transport.py`. | \(T \in [64, 16384]\); sliding/full hybrids, Ring/YaRN RoPE, cross-document multi-entity prompts. | `>= 90%` accuracy predicting `xAttn` vs `clause_window` winner & portal jump at \(T > W\); `0` false `Adv AU < 0.50` inversions with \(l_{\text{key}} \ge l_{\text{bind}}\). | ICLR / NeurIPS |
| **WP3 / Paper 3:** *Pullback Fisher Susceptibility, Zero-Work Valves & Controlled Write Thermodynamics* | M12–M20 | Full \(\mathcal{F}_{l\to L}\) spectrum, Softmax Fisher Variance theorem, Hopfield damping law, orthogonal \(\Delta_{\text{Attn}} \perp \Delta_{\text{MLP}}\) composition (`ccbg/gcst_susceptibility.py`, overlaps Track 7 [exp30](exp30_orthogonal_attn_mlp_composition_handover.md)). | 6–8 models (0.5B–8B) + multi-cartridge sharding (`N = 360 -> 16K`, overlaps [exp31](exp31_capacity_ceiling_sharded_scale_handover.md)). | Fisher theorem predicts `exp28`-style silencing ratios across 4 datasets within \(1.5\times\); optimal band predictor cuts `dKL` `>= 5×` at matched `IN_EM`. | ICML / COLM |
| **WP4 / Paper 4:** *Tropical Decision Geometry, Rate-Distortion Tap Allocation & Recall-Covariance-Aware Gating* | M18–M26 | Risk law \(\mathcal{R}_M(k)\), survival log-odds min-gate, worst-stratum conformal calibration (`ccbg/gcst_decision.py`); fixes `fit_joint_tap_gate_rel` ([tap_gate.py](../ccbg/tap_gate.py#L1662-L1686)), closes `-1.4` to `-4.2 pp` recall gap. | 8 models × 3–5 seeds × `canonical` 4-frame recipe (`exp22_4f_revkl`) × 4 compression modes (`dedup`, `jl64`, `jl128`, `sign_1bit`). | \(\mathcal{R}_M(k)\) selects optimal \((k, M)\) within `0.005` AUROC of oracle in `>= 85%` of cells; `pool5_block_cal >= 0.85` at `in_pass_cal >= 0.90`; closes recall gap to `<= -0.010`. | NeurIPS / TMLR |
| **WP5 / Paper 5 + Capstone:** *A Universal Boundary-Anchored Transferability Compiler* | M24–M36 | Unified `ccbg profile --gcst` + `ccbg transfer --universal` compiler; blind pre-registered transfer onto 4–6 unseen Q4-2027 architectures + cross-model Lego backplane (overlaps [exp28_v3](exp28_cross_model_transfer_v3_and_lego_handover.md) & [exp29](exp29_precision_portable_quantized_cores_handover.md)). | Cross-family, cross-tokenizer, cross-precision (`fp16`/`bf16`/`W4A16`), long-context \(T > W\), multi-hop Lego (`M=16`). | Blind zero-tuning transfer hits `>= 0.92` `min(OOD, P5)` AUROC, `>= 0.85` `K=50` snap EM, `0.0%` cross-cartridge bleed, `PPLx <= 1.03`. | JMLR / Dissertation Monograph |

---

## 7. Deep Open Mathematical Questions (Dissertation Theory Frontier)

1. **Finite-width vs. \(\mu\)P scaling of \(\hat{d}_{\text{int}}(l)\) contraction:** Under maximal update parameterization (\(\mu\)P), does the per-layer radial contraction factor \((1 + \|\Delta_{\text{pred}}\|^2/\|h\|^2)^{-1/2}\) converge to a deterministic depth-ODE \(\frac{d}{d\tau}\ln d_{\text{int}}(\tau) = -\beta(\tau)\) as \(d, L \to \infty\), or do QK-RMSNorm and SwiGLU gating introduce distinct universality classes?
2. **Riemannian curvature & holonomy of the semantic base \(\mathcal{B}_{\text{sem}}\):** If `CAL_ALIGN` Ridge gives a flat linear connection between \(\mathcal{B}_{\text{sem},A}^{(l)}\) and \(\mathcal{B}_{\text{sem},B}^{(l')}\) (`R^2 = 0.85–0.88`), is the remaining `12–15%` irreducible nonlinear curvature, or **non-zero holonomy** along loops \(A \to B \to C \to A\) across distinct tokenizers?
3. **Exact rate-distortion capacity law for modular cartridges:** Can we derive a closed-form upper bound relating intrinsic dimension \(\hat{d}_{\text{int}}(L_{\text{write}})\), LoRA rank \(r\), number of stored facts \(N_{\text{facts}}\), and `OLD_WORLD` Fisher silencing ratio \(\chi_{\text{old}}/\chi_{\text{orth}}\)—predicting the `exp20` capacity ceiling (`N=3k` `1.000` vs `N=16k` `0.917`) from first principles?
4. **Universality beyond standard Transformers:** How do the three sectors \((\mathcal{G}, \mathcal{B}_{\text{sem}}, \mathcal{F}_{\text{lex}})\) and causal horizon \(l_0 \ge l_{\text{attn}}^*\) generalize to **pure state-space models (Mamba-2/3)** where there is no explicit attention matrix \(A_l\) (replacing \(A_l\) with the state-transition Green's function \(\partial h_t / \partial x_s\)), **looped/recurrent-depth Transformers**, and **vision-language models (VLMs)**?
5. **Precision & quantization phase boundaries:** Where does rounding noise \(\sigma_{\text{quant}}^2\) (`fp32 -> bf16 -> fp16 -> W4A16 -> W3A16`) cross the critical SNR threshold in \(\mathcal{F}_{l\to L}\) (explaining ROCm `gfx1030` `fp16` batched `generate()` collapse alongside intact prefill `ood_auroc_key_only`)?

---

## 8. Risk Register, Falsification Discipline & Compute Strategy

| Risk | Early Detection Signal | Mitigation / Pivot |
|---|---|---|
| **Sample-size bias in new estimators** | \(\hat{d}_{\text{int}}\) shifts `> 15%` with \(N\) in `Exp-G0c` | Switch to TwoNN / Levina–Bickel MLE or exact jackknife bias correction. |
| **Single-seed / legacy-recipe overfitting** | `exp25` conclusions shift under `canonical` 4-frame (`exp22_4f_revkl`) | Re-verify WP4 on 3–5 seeds with `canonical` recipe before generalizing claims. |
| **Buggy optimizer confounding theory** | `JointTapGate` fails even at matched taps | Fix `fit_joint_tap_gate_rel` ([tap_gate.py](../ccbg/tap_gate.py#L1662-L1686): remove `.detach()` on `alpha`, add true L2 weight decay / angular step control) in WP4 before benchmarking learned routing. |
| **ROCm `gfx1030` `fp16` silent collapse** | `bad_finite > 0` or `IN_EM` drop vs `fp32` | Run all generation/PPL evals in CPU/GPU `fp32` (never `bf16` on `gfx1030`) or on native `bf16` cloud GPUs (L4/A100/H100). |
| **Over-fitting theory to 6 sub-4B models** | Blind WP5 transfer drops below `0.88` on 7B–14B / MoE | Maintain strict pre-registration (Phase 1 memo frozen before Phase 2, SHA-256 logged) for every WP5 test model. |
| **Scope sprawl across 5 papers** | Concurrent code churn across `ccbg/` | Keep GCST in dedicated modules (`ccbg/gcst_{gauge,transport,susceptibility,decision}.py`) with backwards-compatible adapters and unit tests. |

### Phased Compute Plan
- **Phase 0 (`Exp-G0a`–`G0e`):** Local only (CPU `fp32` + GPU 1 via Pueue `pq`, `HIP_VISIBLE_DEVICES=1`, `<1` day total wall time).
- **WP1–WP2 (0.5B–8B profiling & \(T > W\) sweeps):** Local GPU 1 / CPU `fp32` for `<= 3B` (`sdpa`); spot L4/A100 (native `bf16`) for `7B–8B` and `T = 16384` runs.
- **WP3–WP5 (multi-seed sweeps, `N=16K` sharding, blind transfer):** Spot cloud GPU/TPU (`ccbg gcp`) with strict spend caps and pre-registered Phase 1 memos.

---

*Next actionable step:* Run **Phase 0 (`Exp-G0a` and `Exp-G0b`, `<2 min` local CPU on existing `exp25`/`exp28` caches)** to immediately test the two sharpest zero-cost predictions of GCST before investing in `Exp-G0c`–`Exp-G0e` or WP1 scaffolding.
