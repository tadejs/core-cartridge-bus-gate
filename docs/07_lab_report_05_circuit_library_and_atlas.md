# Lab Report 05 — Circuit Library & Model Atlas (Battery A: `exp06` → `exp06_v2`)

**Date:** 2026-12-26  
**Models:** `Qwen/Qwen2.5-0.5B-Instruct` (`494M`, `L=24, d=896, d_ff=4864`) & `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`1.71B`, `L=24, d=2048, d_ff=8192`)  
**Code / Artifacts:** [library.py](file:///home/tadej/workspace/reasoning-core/rcore/library.py), [run_exp06_v2_circuit_library_atlas.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp06_v2_circuit_library_atlas.py), [exp06_v2_circuit_library_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/exp06_v2_circuit_library_qwen25_05b.json), [exp06_v2_circuit_library_smollm2_1p7b.json](file:///home/tadej/workspace/reasoning-core/reports/exp06_v2_circuit_library_smollm2_1p7b.json), [redteam_falsification_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/redteam_falsification_qwen25_05b.json), [redteam_falsification_smollm2_1p7b.json](file:///home/tadej/workspace/reasoning-core/reports/redteam_falsification_smollm2_1p7b.json)  
**Figures:** [exp06_v2_circuit_library_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp06_v2_circuit_library_qwen25_05b.png) · [exp06_v2_circuit_library_smollm2_1p7b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp06_v2_circuit_library_smollm2_1p7b.png) · *(v1 baseline: [exp06_circuit_library_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp06_circuit_library_qwen25_05b.png), [exp06_circuit_library_smollm2_1p7b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp06_circuit_library_smollm2_1p7b.png))*

---

## 1. Core–Cartridge–Bus (CCB) v3 Audit: Retracting Fine-9 MLP-Only "Library" Modularity → Diagnostic Circuit Atlas over Hybrid Macro-Regimes

*(Naming provenance: earlier v1/v2 lab notes used the working name Backbone–Library–Bus (BLB) before red-teaming downgraded Fine-9 MLP "Library" books to a diagnostic Circuit Atlas over macro hybrid regimes and dense superposition.)*

Carbon's red-team falsification (`reports/redteam_falsification_*.json`) identified three methodological weaknesses in `exp06` v1:
1. **`Test A2` Activation Resonance ($A^{\text{act}}$) had no random matched-filter control:** 3-seed random 10% channel masks z-scored on `CAL` matched specialist masks (`0.935–0.950` Fine-9/10 vs `0.954–0.958`), proving $A^{\text{act}}$ measures **prompt-cluster representation geometry** rather than causal circuit localization.
2. **`Test A3` Healthy Null used an oracle `EVAL` baseline (`healthy_eval_margins`):** Making `Healthy Null = 0.00` tautological.
3. **`Test A3` Spatial Lesions only tested severe `scale=0.1` single-module 3-layer windows** against raw sublayer diff rather than true residual-stream drift $\|h_{\text{lesion}}^{(\ell)} - h_0^{(\ell)}\|_2 / \|h_0^{(\ell)}\|_2$.

`exp06_v2` resolves all three with strict zero-leakage controls:
- Compares **3 discovery formalisms** strictly fitted on `CAL`: `Pullback` (fixed `L`), `AttrPatch` (gradient×activation MLP), and `AttrPatch + AttnHead(C_conf)` (hybrid MLP+Attention).
- Adds **Backbone-conditioned relative sufficiency** at `keep_frac = 0.25`.
- Runs a **3-seed Random Matched-Filter Control** on `Test A2` alongside length-trimmed `L` prompts and Spearman rank correlation $\rho(A^{\text{act}}, A^{\text{causal}})$.
- Removes the `EVAL` oracle from `Test A3` entirely (`tau_gain_drop`, `tau_behav_drop` calibrated solely on `CAL` split-half jitter + `0.5%` weight noise) and expands spatial lesions to **24 cases** (`3-layer` at scales `0.1, 0.5, 0.7`, `1-layer@0.1`, and simultaneous `MLP+Attn "both"`).

---

## 2. Unpatched Red-Team Falsification vs. `exp06_v2` Hardened Results

| Test / Metric | `Qwen2.5-0.5B` Unpatched / v1 | `Qwen2.5-0.5B` `exp06_v2` | `SmolLM2-1.7B` Unpatched / v1 | `SmolLM2-1.7B` `exp06_v2` | Honest Verdict |
|---|---:|---:|---:|---:|:---|
| **A1 Macro-5 `ddi_norm` (`Pullback` / `AttrPatch` / `Attr+Attn`)** | `0.211` *(v1)* | `0.287 / 0.283 / 0.258` | `0.408` *(v1)* | **`0.649 / 0.649 / 0.562`** *(diag/off = `4.7×`)* | **Macro-Regime Scales** |
| **A1 Fine-9 `ddi_norm` (`Pullback` / `AttrPatch` / `Attr+Attn`)** | `0.122` *(v1)* | `0.046 / 0.082 / 0.075` | `0.281` *(v1)* | `0.209 /` **`0.373`** `/ 0.311` | **Fine-9 Retracted on 0.5B; Partial at 1.7B** |
| **A1 Fine-9 `mean_spec` (`Pullback` / `AttrPatch` / `Attr+Attn`)** | `0.488` *(v1)* | `0.411 / 0.399 / 0.396` | `0.501` *(v1)* | `0.459 / 0.543 /` **`0.580`** | **Hybrid Attn+Attr Improves Spec** |
| **A2 `9-QA` `A^act` vs 3-Seed Random Matched Filter (`Pullback`)** | `0.954 vs 0.935` | **`0.954 vs 0.954`** *(tied!)* | `0.954 vs 0.948` | **`0.954 vs 0.957`** *(tied!)* | **Geometry Only (Downgraded)** |
| **A2 `9-QA` `A^causal` Top-1 / Macro-5 (`Pullback` → `Attr+Attn`)** | `0.185 / —` | `0.213/0.435 →` **`0.343/0.426`** | `0.287 / —` | `0.204/0.444 →` **`0.482/0.574`** | **Genuine Causal Gain (`4.3×` chance on 1.7B)** |
| **A2 Causal Target KL vs Random KL `AUROC` (`Pullback` → `Attr+Attn`)** | `0.770` *(v1)* | `0.775 →` **`0.821`** (`2.4×` KL) | `0.929` *(v1)* | `0.958 →` **`0.988`** (`8.5×` KL) | **Strong Causal Signal** |
| **A2 Spearman `rho(A^act, A^causal)` (`9-QA`, `Pullback`)** | `0.337` | `0.260` | `0.499` | `0.471` | **Weak-to-Moderate Coupling** |
| **A3 Non-Tautological Healthy Null (Clean & `0.5%` Noise, Zero `EVAL` Oracle)** | *(oracle in v1)* | **`0.000` FA** (`0.449 < 0.474`) | *(oracle in v1)* | **`0.000` FA** (`0.329 < 0.338`) | **PASS (Non-Tautological)** |
| **A3 24-Case Spatial Localization: Gain-Drop IoU vs True Res-Drift IoU** | `1.000` *(6 cases)* | **`0.990` vs `0.119`** (`8.3×`!) | `1.000` *(6 cases)* | **`0.928` vs `0.162`** (`5.7×`!) | **PASS (Headline Result)** |
| **A3 24-Case Spatial Module Acc (incl. `3/3` simultaneous `both`)** | `1.000` *(6 cases)* | **`0.875`** (`21/24`, `3/3` `both`) | `1.000` *(6 cases)* | **`0.833`** (`20/24`, `3/3` `both`) | **PASS** |
| **A3 5 Non-Tautological Functional Lesions (Macro-5 / Fine-10)** | `0.600 / 0.400` *(oracle)* | `0.000 / 0.000` *(all `5/5` detected)* | `0.400 / 0.400` *(oracle)* | `0.400 / 0.400` (`F_cap`, `C_conf`) | **Detection 100%; Fine ID Limited by Superposition** |
| **A3 2 Compound Lesions (`NNLS` `recall_2`)** | `0.00, 0.50` | **`1.00`** (`F_cap+R_arith`), `0.00` | `0.50, 0.50` | `0.50` (`F_cap+R_arith`), `0.00` | **Partial (Dense Superposition)** |

---

## 3. Backbone-Conditioned Relative Sufficiency (`keep_frac = 0.25`) & Scale Insights

Evaluating $M|_{\mathcal{B} \cup C_i(0.25)}$ against $M|_{\mathcal{B}}$ cleanly separates **localized factual/binding circuits** from **densely superposed reasoning circuits**:
- **`Qwen2.5-0.5B`:** Factual sub-books recover strongly and specifically (`F_capital`: target recovery `+0.542`, off-target `+0.001`, `suff_rel = 0.998`; `F_element`: `+0.822` vs `+0.273`, `suff_rel = 0.501`; `F_general`: `+0.296` vs `-0.022`, `suff_rel = 1.000`; `R_order`: `+0.466` vs `+0.147`, `suff_rel = 0.520`), whereas `R_arith`, `R_bool`, `R_seq`, and `C_conf` suffer negative MLP-only recovery (`mean_suff_rel = -0.013`).
- **`SmolLM2-1.7B`:** Both factual circuits (`F_capital` `+0.400`, `F_element` `+0.415`), boolean logic (`R_bool` `+0.430`, `suff_rel = 0.220`), and conflict binding (`C_conf` `+0.762` vs `+0.282` off-target, `suff_rel = 0.460`) recover above the bare Backbone, while `R_syll` and `R_order` remain superposed (`mean_target_recovery = +0.274` vs `+0.293` off-target).

---

## 4. What Holds Strictly vs. What Was Downgraded (Scientific Summary)

1. **Validated & Hardened in CCB v3:**
   - **Forward-Only Spatial Gain-Drop Localizer ($\rho_{\text{mod}}^{(\ell)}$):** Achieves **`0.990` IoU on `Qwen2.5-0.5B`** and **`0.928` IoU on `SmolLM2-1.7B`** across 24 diverse lesion severities (`0.1, 0.5, 0.7`), 1-layer faults, and simultaneous `MLP+Attn` (`both`) faults — outperforming naive residual-stream drift (`0.119 / 0.162`) by **`5.7×–8.3×`**, with **`0.000` non-tautological Healthy Null false alarm** (clean & `0.5%` weight noise, zero `EVAL` oracle).
   - **Causal Knockout KL above Random (`Test A2`):** With `AttrPatch + AttnHead(C_conf)`, targeted 10% knockouts induce **`2.4×`** (`0.5B`, `AUROC = 0.821`) to **`8.5×`** (`1.7B`, `AUROC = 0.988`) more KL divergence than equal-size random masks, lifting fine-grained causal argmax to `0.343` (`0.5B`) and `0.482` (`1.7B`, `4.3×` chance).
   - **Scale-Dependent Macro-Regime Emergence:** Moving from `0.5B` to `1.7B` doubles Macro-5 `ddi_norm` (`0.287 → 0.649`, `4.7×` diag/off) and quadruples `AttrPatch` Fine-9 `ddi_norm` (`0.082 → 0.373`).
2. **Honestly Retracted / Downgraded in CCB v3:**
   - **Fine-9 MLP-Only Modularity** is retracted as a universal claim on dense `0.5B–1.7B` models; `A^act` (`0.95–0.99`) is explicitly reclassified as **prompt-cluster representation geometry** (matched by 3-seed random filters), and non-tautological behavioral-only functional lesion ID remains `0.00` on `0.5B` and `0.40` on `1.7B` due to dense collateral fragility (even though lesion *detection* is `100%`).
   - Consistent with **`exp08` Micro-Jev** (`reports/exp08_micro_jev_*.json`), dense MLP pruning to `98%–99.9%` sparsity collapses System-2 prose (`11.6×–10^6×`) with near-zero 4×4 task specificity, whereas **Attention-only `bare_0pct` (100% MLPs deleted)** cleanly isolates epistemic routing `jev_db_gate` (`AUROC = 0.872` on `0.5B`, `0.969` on `1.7B`).
