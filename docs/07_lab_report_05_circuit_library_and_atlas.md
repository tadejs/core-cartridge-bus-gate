# Lab Report 05 — Circuit Library & Model Atlas (Battery A: `exp06`)

**Date:** 2026-12-26  
**Models:** `Qwen/Qwen2.5-0.5B-Instruct` (`494M`, `L=24, d=896, d_ff=4864`) & `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`1.71B`, `L=24, d=2048, d_ff=8192`)  
**Code / Artifacts:** [library.py](file:///home/tadej/workspace/reasoning-core/rcore/library.py), [run_exp06_circuit_library_atlas.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp06_circuit_library_atlas.py), [exp06_circuit_library_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/exp06_circuit_library_qwen25_05b.json), [exp06_circuit_library_smollm2_1p7b.json](file:///home/tadej/workspace/reasoning-core/reports/exp06_circuit_library_smollm2_1p7b.json)  
**Figures:** [exp06_circuit_library_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp06_circuit_library_qwen25_05b.png) · [exp06_circuit_library_smollm2_1p7b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp06_circuit_library_smollm2_1p7b.png)

---

## 1. Explicit Assumptions & Scope
1. **Strict `CAL`-Only Library Fitting:** All 9 QA books (`F_capital, F_element, F_general, R_arith, R_syll, R_order, R_bool, R_seq, C_conf`) + `L` Backbone (`L_cal`), contrastive specialist masks $M_i^{\text{spec}}$ (`edit_layers=4..22`, `knockout_frac=0.10`), continuous-margin removal-signature matrix $\Delta_{ij}^{(\text{margin})}$ (positive-is-damage), and baseline input-normalized sublayer gain ratios $g_{\text{mod},0}^{(\ell)}$ are fitted strictly on `CAL`. `R_seq` is explicitly included (fixing the earlier omission).
2. **Zero Trained Keyword Probes (Test A2):** Blind prompt attribution operates solely via (a) 1-pass `CAL`-z-scored specialist-mask Activation Resonance $A_i^{\text{act}}(x)$ and (b) label-free causal knockout KL $A_i^{\text{causal}}(x) = D_{\text{KL}}(p_M(\cdot|x) \| p_{M \setminus M_i^{\text{spec}}}(\cdot|x))$ on held-out `EVAL` prompt prefixes (`N = 120`).
3. **Forward-Only Diagnosis (Test A3):** `ForwardOnlyModelWrapper` structurally forbids `.parameters()`, `.named_parameters()`, `.state_dict()`, and `.model` access (enforced by unit tests), restricting `diagnose_model_lesion` strictly to forward logits and runtime sublayer norm ratios.

---

## 2. Iteration Log
1. **Iteration 1 (`Qwen2.5-0.5B`):** Built 10-book library (`L04..22`, `knockout_frac=0.10`). Test A2 `A^act` hit `0.958` Fine-10 / `0.992` Macro-5 and Test A3 spatial localization hit `1.000` Gain IoU (`6/6`), but Test A1 `ddi_top1` was `0.20` and Test A3 functional diagnosis hit `0.20` because `dyn = max(baseline, 0.25)` amplified near-chance tasks (`R_syll=-0.165, R_order=0.071`) by `4×` and common-mode `R_seq`/`R_arith` fragility dominated raw cosine matching.
2. **Iteration 2 (`Qwen2.5-0.5B`, `top_frac=0.25` functional lesions + column-max scaling):** Over-perturbed `L` channels (`Macro-5 Top-1 = 0.00`).
3. **Iteration 3 (`Qwen2.5-0.5B` + `SmolLM2-1.7B`, `CAL`-vs-`EVAL` fractional normalization + `random`-orthogonal matching):** Raised `Qwen2.5-0.5B` 5-book functional Macro-5 Top-1 to `0.600` (`3/5`: `R_arith`, `R_bool->R_logic`, `C_conf`), while keeping `Healthy Null = 0.00` false alarm and `Spatial Gain IoU = 1.000`. Replicated on `SmolLM2-1.7B` with stronger Macro-5/Fine-9 DDI (`0.408 / 0.281`) and `Causal TargetKL vs Random AUROC = 0.929`.

---

## 3. Cross-Model Verified Results

| Metric | `Qwen2.5-0.5B` | `SmolLM2-1.7B` | Notes |
|---|---:|---:|---|
| **Test A1: Macro-5 `ddi_top1` / `ddi_norm`** | `0.200 / 0.211` | **`0.400 / 0.408`** | `SmolLM2` diag/off = `0.432 / 0.182` (`2.38×`) |
| **Test A1: Fine-9 `ddi_top1` / `ddi_norm` / `mean_spec`** | `0.111 / 0.122 / 0.488` | **`0.333 / 0.281 / 0.501`** | `SmolLM2` `F_capital=0.806, F_element=0.833, L=0.848` |
| **Test A1: Depth COM Ordering $\mu_i$** | `R (14.2–14.6) < F (14.9–15.6)` | `R (16.2–16.6) < C_conf (16.7) < F (17.5–18.0) < L (18.0)` | Consistent `R` earlier than `F/L` across both pretrains |
| **Test A1: Hydra `L04–08 vs L14–22` (`I_band`)** | `L: +0.356` *(synergistic)* | `C_conf: +1.670` *(synergistic)* | Band backup on `L` (`0.5B`) & `C_conf` (`1.7B`) |
| **Test A2: `A^act` (Fine-10 / Macro-5)** | **`0.958 / 0.992`** | **`0.958 / 0.983`** | 1 forward pass, zero keyword probes |
| **Test A2: `A^causal` (Fine-10 / Macro-5)** | `0.192 / 0.525` | `0.300 / 0.400` | Prompt-prefix KL on `10%` knockout |
| **Test A2: Causal Target KL vs Random KL (`AUROC`)** | `2.244 vs 1.081` (`0.770`) | **`2.125 vs 0.435` (`0.929`)** | `SmolLM2` target KL `4.9×` random baseline |
| **Test A3: Healthy Null False Alarm** | **`0.000`** | **`0.000`** | Calibrated on `CAL` split gain jitter |
| **Test A3: Spatial Module Accuracy (`6/6`)** | **`1.000`** | **`1.000`** | `MLP` vs `Attn` across `early/mid/late` |
| **Test A3: Spatial Window IoU (Gain Drop vs Raw Diff)** | **`1.000` vs `0.917`** | **`1.000` vs `0.850`** | Raw diff leaks downstream (`early_attn`, `mid_mlp/attn`) |
| **Test A3: 5 Functional Lesions (Macro-5 / Fine-10)** | `0.600 / 0.400` | `0.400 / 0.400` | See §4 honest failure analysis |
| **Test A3: 2 Compound Lesions (`NNLS` `recall_2`)** | `0.00, 0.50` | **`0.50, 0.50`** *(M5 hit on `R_bool+C_conf`)* | Exact pair recovery limited by `10%` redundancy |

---

## 4. Honest Failure Analysis on `Test A1` DDI & `Test A3` Functional/Compound Diagnosis
1. **Why `Test A2 A^act` (`0.983–0.992`) and `Test A3` Spatial (`1.000`) succeed cleanly while `Test A1` DDI (`0.21–0.41`) and `Test A3` Functional (`0.40–0.60`) lag the `0.80` target:**
   - **Dense Superposition Redundancy at `knockout_frac = 0.10`:** Because `90%` of MLP channels remain intact, `8–10%` sparse knockout is below the functional collapse threshold for redundant circuits (`F_capital` on `0.5B` shifted `-0.51` nats on `EVAL`), whereas keeping only `30%` specialist channels (`Exp02/Exp04` `F5a`) cleanly exposed the specialist diagonal.
   - **Attention Purity Law for `C_conf`:** `C_conf` relies primarily on `self_attn` rather than `mlp.down_proj` (`00_glossary_and_terminology.md`), giving `macro_C_conf Spec = 0.000–0.198` under MLP-only knockouts.
   - **Fragile Collateral Sensitivity (`R_seq` / `R_arith`):** Even a `random` `10%` MLP knockout degrades `R_seq` (`+5.10` nats on `0.5B`) and `R_arith` (`+2.03` nats), creating a shared collateral signature vector across all MLP knockouts that partially masks weaker diagonal signatures under `EVAL` behavioral-only matching.
