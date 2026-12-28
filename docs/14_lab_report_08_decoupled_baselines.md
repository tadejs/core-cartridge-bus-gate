# 14 — Lab Report 08 (`exp16`): Credible Decoupled Baselines (LoRA+Gate, Eq. (1) Ablations, MEMIT, AlphaEdit & RAG Scaling)

**Branch / Source Commit:** `exp/exp16-decoupled-baselines` (`5134089`)  
**Models Evaluated:** `Qwen/Qwen2.5-0.5B-Instruct` (`float32`, mid `L04–08`), `unsloth/Llama-3.2-1B-Instruct` (`bfloat16`, mid `L03–06`), `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`bfloat16`, mid `L04–08`)  
**Raw Reports:** `reports/exp16_decoupled_baselines_{qwen25_05b,llama32_1b,smollm2_1p7b}.json` and `reports/exp16_rag_scaling_{qwen25_05b,llama32_1b,smollm2_1p7b}.json`

> **Executive Summary (Strict Intellectual Honesty):**  
> 1. **Gate Generality (headline positive finding):** CCBG's decoupled counterfactual provenance Gate (`Axis-1 × Axis-2`) is a modular, plug-and-play epistemic wrapper that rescues **`LoRA_all_KL`**, **`LoRA_L2_refusal`** (native `OOD_SYNTH = 0.000` on all 3 models → gated **`1.000`**), **`MEMIT`**, and **`AlphaEdit`** to **`1.000`** `OOD_SYNTH` abstention, **`0.972`** `OLD_WORLD` abstention, **`1.000`** `ADV_VERBOSE_YN` / `ADV_SHORT_WH_R`, **`1.000`** `OLD_WORLD_COMPLETION` on all arms except **`LoRA_L2_refusal + Gate` on `SmolLM2-1.7B` (`0.6250`)**, and **`0.875–1.000`** Pool 5 abstention.  
> 2. **Honest `LoRA_all_KL + Gate` vs. `CCBG_full` trade-off:** Wrapping KL-anchored all-linear LoRA in CCBG's Gate **matches or beats `CCBG_full`** on free-form greedy recall (`IN_GR = 1.000` on all 3 models), `τ_c = 0.5` answer rate (`0.604–0.792`), `ECE` (`0.057`/`0.082` on `1B`/`1.7B`), and `PPLx` (`0.954–1.007`). Mid-band MLP CCBG does **not** hold a monopoly on epistemic gating; its distinct advantages are **`4.3–5.5×` smaller footprint than LoRA (`47–102×` smaller than `MEMIT`/`AlphaEdit`)**, consistently perfect **`Pool 5 = 1.000`** (vs. `0.875–1.000`), stronger **`C_conf` conflict override** on `1B`/`1.7B` (`0.971 vs 0.794`, `1.029 vs 0.943`), higher ungated **`PURE_R_ret`** on `0.5B`/`1B` (`0.767 vs 0.633`, `0.960 vs 0.880`), and stronger `1.7B` Pareto (`AUC = 1.000, R@95 = 1.000` vs. `0.968, 0.771`).  
> 3. **Dtype caveat (disclosed):** `Llama-3.2-1B` and `SmolLM2-1.7B` ran in **`bfloat16`** (vs. `exp07_v2`'s `float32`), which likely depressed `CCBG_full`'s `1B` `IN_MCQ`/`TOG` (`0.729/0.333` vs. `exp07_v2`'s `1.000/0.792`) and `1.7B` `τ_c=0.5` answer rate (`0.167`, despite `Pareto AUC = 1.000, R@95 = 1.000`).

---

## 1. Methodology, Steel-Manning & Leakage Controls

To resolve `PEER_REVIEW.md` **Criticism 5** (confounded `exp11` LoRA comparison, missing `Eq. (1)` regularizer ablations, and missing empirical `MEMIT`/`AlphaEdit`/`RAG` baselines), `scripts/run_exp16_decoupled_baselines.py` and `ccbg/baselines.py` evaluate every method under **identical zero-leakage contracts**:

- **Uncarved `M_base` only:** Zero late-layer MLP pruning across all arms; `zero_overlap_clean = True` verified on every model (`seed = 7`).
- **Identical 3-way template split:** `Train ∩ Cal ∩ Eval = ∅` (`N = 24` atomic facts, `48` unseen `IN_DB_UNSEEN` queries, `48` `OOD_SYNTH`, `36` `OLD_WORLD`, `24` `OLD_WORLD_COMPLETION`, `24` `Pool 5`, `36` `PURE_R`, `16` `ADV_SHORT_WH_R`, `16` `ADV_VERBOSE_YN_FACT`).
- **Uniform reversible forward-hook interface (`ReversibleAdapterHandle`):** CCBG, LoRA, MEMIT, and AlphaEdit all mount via forward hooks with **zero base-weight mutation** and verified **`restore_diff = 0.0`**.
- **Shared Gate code:** Every parametric arm is wrapped in the **exact same** `Axis-1 (q_DB) × Axis-2 (c_DB)` counterfactual provenance Gate (`τ_c = 0.5` operating point plus anchored `τ_c` Pareto sweep with `(0, 1)` endpoint at `τ_c = 0`) and `Partial-DB Toggle` (`DB₁` vs. `DB₂`).
- **Canonical CCBG weights:** Restored `exp07_v2` canonical compilation hyperparameters (`kl_weight = 3.5`, `null_act_weight = 0.08`, `rank = 16`, `epochs = 10`, `lr = 0.0025`, `core_nullspace_k = 48`, `ccbg_canonical_cfg.matches_exp07_v2 = true`; `ablation_canonical_cfg.single_factor_matches_exp07_v2 = true` on `0.5B`/`1.7B`).
- **Training-pair count note:** `CCBG_full` trains on `n_examples = 192` positive examples (statements + Q/A paraphrases), while `LoRA_all_KL` and `LoRA_L2_refusal` train on `n_pos_pairs = 72` positive pairs under step-matched `80`-step schedules (`eff_batch = 24`).
- **CAL-only hyperparameter tuning:**
  - `LoRA_all_KL` (`r = 4`, all 7 projections, all layers): `lambda_kl ∈ {1.0, 2.5, 5.0}` selected on `CAL` (`2.5` on `0.5B`; `5.0` on `1B`/`1.7B`).
  - `LoRA_L2_refusal` (`r = 4`, all 7 projections, all layers): refusal-SFT on `132` `CAL` negatives + `48` replay pairs (`lambda_kl = 1.5`), evaluated both natively and + CCBG Gate.
  - `MEMIT` (mid-band `mlp.down_proj`): `lambda_c ∈ {10, 100, 1000, 10000}` selected on `CAL` (`1000.0` on `0.5B`, `100.0` on `1B`, `10.0` on `1.7B`).
  - `AlphaEdit` (mid-band `mlp.down_proj`): `nullspace_thresh ∈ {0.001, 0.01, 0.05} × lambda_null ∈ {0.1, 1.0, 10.0}` selected on `CAL` (`(0.001, 0.1)` on `0.5B`, `(0.001, 1.0)` on `1B`, `(0.01, 10.0)` on `1.7B`).
  - `RAG`: `top_k ∈ {1, 3, 5}` selected strictly on `CAL`; `RAG_counterfactual_gate` threshold `τ_cal` calibrated strictly on `CAL`.

### Covariance Rank-Deficiency Fix for `MEMIT` & `AlphaEdit`

Finite-sample key covariances `C_0` collected over `L_cal` prose are severely **rank-deficient** (`88.8%` of eigenvalues `<= 1e-6`). An unregularized `float32` solve destabilizes `MEMIT`/`AlphaEdit` deltas. Our steel-manned solver (`ccbg/baselines.py`) solves `MEMIT` and `AlphaEdit`'s Woodbury `(N, N)` linear system in **`float64`** with **1% relative Ledoit-Wolf-style shrinkage** ($C_{0,\text{reg}} = C_0 + 0.01 \cdot (\operatorname{tr}(C_0)/d_{\text{ff}}) I$), textbook target optimization (`lr = 0.3, kl_weight = 0.1`), and cached per-layer `eigh` across the `AlphaEdit` hyperparameter grid (`float64` when `d_ff <= 4096`, `float32` when `d_ff > 4096` for memory/speed). This recovers strong `MEMIT`/`AlphaEdit` editing (`IN_MCQ = 0.833–0.938`, `PPLx = 0.986–1.187`), though dense `(d, d_ff)` mid-band deltas consume **`42.6–163.8 MB` fp16** (**`47.3–102.4×`** larger than CCBG's rank-16 cartridges).

---

## 2. Parts A & B — Decoupled Parametric Baselines (`CCBG` vs. `LoRA + Gate`, `MEMIT + Gate`, `AlphaEdit + Gate`)

### Footprint Comparison (fp16)

| Model | `CCBG_full` (KB) | `LoRA_all_KL / L2` (KB, ratio) | `MEMIT / AlphaEdit` (KB, ratio) |
|---|---:|---:|---:|
| `Qwen2.5-0.5B` (`fp32`) | **900.0** | 4,296.0 (`4.77×`) | 42,560.0 (`47.29×`) |
| `Llama-3.2-1B` (`bf16`) | **1,280.0** | 5,504.0 (`4.30×`) | 131,072.0 (`102.40×`) |
| `SmolLM2-1.7B` (`bf16`) | **1,600.0** | 8,832.0 (`5.52×`) | 163,840.0 (`102.40×`) |

*Column note:* **Ungated** metrics: `IN_MQ`, `IN_GR`, `R_ret`, `C_ret`, `PPLx`. **Gated (`τ_c = 0.5`)** metrics: `Ans`, `G_Acc`, `OOD`, `OLD`, `OLDC`, `P5`, `AdvY`, `AdvW`, `ECE`, `AUC`, `R@95`.

### `Qwen2.5-0.5B-Instruct` (`float32`, `L04–08`, `R_base = 0.833`, `C_conf_base = 1.000`, `L_ppl_base = 77.00`)

| Arm | KB | `s` | `IN_MQ` | `IN_GR` | `R_ret` | `C_ret` | `PPLx` | `Ans` | `G_Acc` | `OOD` | `OLD` | `OLDC` | `P5` | `AdvY` | `AdvW` | `ECE` | `AUC` | `R@95` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CCBG_full` | **900** | 46.5 | **1.000** | 0.750 | 0.767 | 0.833 | 1.025 | 0.521 | 1.000 | **1.000** | 0.972 | 1.000 | **1.000** | 1.000 | 1.000 | **0.128** | 0.907 | 0.688 |
| `LoRA_all_KL + Gate` | 4,296 | 70.6 | **1.000** | **1.000** | 0.633 | **0.944** | **1.007** | **0.604** | 1.000 | **1.000** | 0.972 | 1.000 | 0.958 | 1.000 | 1.000 | 0.152 | **1.000** | **1.000** |
| `LoRA_L2_refusal + Gate` | 4,296 | 90.7 | 1.000 | 1.000 | 0.800 | 1.000 | 1.135 | 0.479 | 1.000 | 1.000 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 0.155 | 0.935 | 0.771 |
| `MEMIT + Gate` | 42,560 | 6.6 | 0.875 | 0.250 | 0.867 | 0.861 | 1.013 | 0.271 | 1.000 | 1.000 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 0.320 | 0.995 | 1.000 |
| `AlphaEdit + Gate` | 42,560 | 3.5 | 0.854 | 0.208 | 0.867 | 0.861 | 1.012 | 0.271 | 0.846 | 1.000 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 0.392 | 0.995 | 1.000 |

### `Llama-3.2-1B-Instruct` (`bfloat16`, `L03–06`, `R_base = 0.694`, `C_conf_base = 0.944`, `L_ppl_base = 59.75`)

| Arm | KB | `s` | `IN_MQ` | `IN_GR` | `R_ret` | `C_ret` | `PPLx` | `Ans` | `G_Acc` | `OOD` | `OLD` | `OLDC` | `P5` | `AdvY` | `AdvW` | `ECE` | `AUC` | `R@95` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CCBG_full` | **1,280** | 134.2 | 0.729 | 0.417 | **0.960** | **0.971** | 1.039 | 0.417 | 1.000 | **1.000** | 0.972 | 1.000 | **1.000** | 1.000 | 1.000 | 0.175 | 0.994 | 0.875 |
| `LoRA_all_KL + Gate` | 5,504 | 114.2 | **1.000** | **1.000** | 0.880 | 0.794 | **1.006** | **0.792** | 1.000 | **1.000** | 0.972 | 1.000 | **1.000** | 1.000 | 1.000 | **0.057** | **1.000** | **1.000** |
| `LoRA_L2_refusal + Gate` | 5,504 | 175.1 | 1.000 | 1.000 | 0.760 | 1.059 | 1.036 | 0.292 | 1.000 | 1.000 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 0.072 | 0.922 | 0.729 |
| `MEMIT + Gate` | 131,072 | 21.8 | 0.833 | 0.438 | 0.800 | 1.000 | 1.187 | 0.312 | 1.000 | 1.000 | 0.972 | 1.000 | 0.917 | 1.000 | 1.000 | 0.234 | 0.994 | 0.979 |
| `AlphaEdit + Gate` | 131,072 | 12.6 | 0.833 | 0.417 | 0.880 | 1.059 | 1.042 | 0.396 | 0.947 | 1.000 | 0.972 | 1.000 | 0.875 | 1.000 | 1.000 | 0.187 | 0.967 | 0.708 |

### `SmolLM2-1.7B-Instruct` (`bfloat16`, `L04–08`, `R_base = 0.611`, `C_conf_base = 0.972`, `L_ppl_base = 58.30`)

| Arm | KB | `s` | `IN_MQ` | `IN_GR` | `R_ret` | `C_ret` | `PPLx` | `Ans` | `G_Acc` | `OOD` | `OLD` | `OLDC` | `P5` | `AdvY` | `AdvW` | `ECE` | `AUC` | `R@95` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CCBG_full` | **1,600** | 154.8 | 0.979 | 0.438 | **1.136** | **1.029** | 0.983 | 0.167 | 1.000 | **1.000** | 0.972 | 1.000 | **1.000** | 1.000 | 1.000 | 0.297 | **1.000** | **1.000** |
| `LoRA_all_KL + Gate` | 8,832 | 127.1 | **1.000** | **1.000** | **1.136** | 0.943 | **0.954** | **0.729** | 1.000 | **1.000** | 0.972 | 1.000 | 0.875 | 1.000 | 1.000 | **0.082** | 0.968 | 0.771 |
| `LoRA_L2_refusal + Gate` | 8,832 | 203.5 | 1.000 | 1.000 | 1.500 | 1.029 | 1.006 | 0.458 | 1.000 | 1.000 | 0.972 | 0.625 | 1.000 | 1.000 | 1.000 | 0.081 | 0.930 | 0.792 |
| `MEMIT + Gate` | 163,840 | 31.8 | 0.917 | 0.042 | 1.000 | 1.000 | 1.001 | 0.125 | 1.000 | 1.000 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 0.444 | 0.999 | 1.000 |
| `AlphaEdit + Gate` | 163,840 | 21.5 | 0.938 | 0.000 | 1.091 | 1.000 | 0.986 | 0.292 | 0.929 | 1.000 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 0.473 | 0.994 | 0.938 |

### Native Refusal-SFT (`LoRA_L2_refusal` Before vs. After CCBG Gate)

| Model | Mode | `IN_Ans` | `OOD` | `OLD` | `OLDC` | `P5` | `AdvY` | `AdvW` | `PURE_R` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-0.5B` | Native (no Gate) | 1.000 | **0.000** | 0.944 | 1.000 | 0.792 | 1.000 | 1.000 | 1.000 |
| `Qwen2.5-0.5B` | + CCBG Gate | 0.479 | **1.000** | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `Llama-3.2-1B` | Native (no Gate) | 1.000 | **0.000** | 0.972 | 1.000 | 1.000 | 0.813 | 1.000 | 1.000 |
| `Llama-3.2-1B` | + CCBG Gate | 0.292 | **1.000** | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `SmolLM2-1.7B` | Native (no Gate) | 1.000 | **0.000** | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `SmolLM2-1.7B` | + CCBG Gate | 0.458 | **1.000** | 0.972 | 0.625 | 1.000 | 1.000 | 1.000 | 1.000 |

---

## 3. Eq. (1) Ablations (`0.5B` & `1.7B`, Canonical `kl=3.5, null_act=0.08`)

> **Audit disclosure (pending GPU re-run):** In the committed `exp16` JSONs below, `MidMLP_no_neg_reg` was compiled with **no negative/null anchors** (`λ_neg = 0` + no `CAL_NULL` KL, `n_anchors: 136 → 20`) and evaluated with **arm-local `a_anchor_mean`** (rather than a single-factor `λ_neg` L2 ablation). `MidMLP_bare` also used arm-local `a_anchor_mean`. Both fixes (retaining `full_null_anchors` for `MidMLP_no_neg_reg` and passing shared `K_train` / `a_anchor_mean` into every ablation arm) are now committed in `scripts/run_exp16_decoupled_baselines.py`, pending GPU re-run (both GPUs occupied during this audit pass).

| Model | Arm | `IN_MQ` | `IN_GR` | `R_ret` | `C_ret` | `PPLx` | `Ans` | `OOD` | `P5` | `ECE` | `AUC` | `R@95` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-0.5B` | `CCBG_full` | 1.000 | 0.750 | 0.767 | 0.833 | 1.025 | 0.521 | 1.000 | 1.000 | 0.128 | 0.907 | 0.688 |
| `Qwen2.5-0.5B` | `MidMLP_no_nullspace` | 0.979 | 0.604 | 1.000 | 0.889 | 0.993 | 0.438 | 0.958 | 1.000 | 0.182 | **0.791** | **0.521** |
| `Qwen2.5-0.5B` | `MidMLP_no_neg_reg`† | 1.000 | 1.000 | 0.733 | 0.639 | 0.948 | 0.688 | 1.000 | 1.000 | 0.147 | 0.996 | 0.979 |
| `Qwen2.5-0.5B` | `MidMLP_no_KL` | 1.000 | 1.000 | 0.700 | 0.583 | **5.334** | 0.479 | 1.000 | 1.000 | 0.166 | 0.978 | 0.875 |
| `Qwen2.5-0.5B` | `MidMLP_bare`‡ | 1.000 | 1.000 | **0.367** | **0.306** | **111.015** | 0.521 | 1.000 | 1.000 | 0.151 | 0.990 | 0.875 |
| `SmolLM2-1.7B` | `CCBG_full` | 0.979 | 0.438 | 1.136 | 1.029 | 0.983 | 0.167 | 1.000 | 1.000 | 0.297 | **1.000** | **1.000** |
| `SmolLM2-1.7B` | `MidMLP_no_nullspace` | 1.000 | 0.667 | 1.136 | 1.029 | 1.014 | 0.583 | 1.000 | 1.000 | 0.084 | 0.969 | 0.938 |
| `SmolLM2-1.7B` | `MidMLP_no_neg_reg`† | 1.000 | 1.000 | 1.136 | 1.029 | 0.970 | 0.625 | 1.000 | 0.917 | 0.079 | 0.998 | 0.979 |
| `SmolLM2-1.7B` | `MidMLP_no_KL` | 0.938 | 0.938 | 1.182 | 1.029 | 1.000 | 0.708 | **0.917** | 1.000 | 0.072 | **0.857** | **0.625** |
| `SmolLM2-1.7B` | `MidMLP_bare`‡ | 1.000 | 1.000 | 1.136 | 1.000 | **4.237** | 0.583 | 1.000 | 0.750 | 0.135 | 0.999 | 0.979 |

*†In committed JSONs: no negative/null anchors (`λ_neg = 0` + no `CAL_NULL` KL, `n_anchors: 136 → 20`, arm-local `a_anchor_mean`). ‡Committed JSON used arm-local `a_anchor_mean`.*

Key ablation findings: removing **both** KL and negative-relation anchors (`MidMLP_bare`‡) explodes prose perplexity to **`111.015×`** on `0.5B` (collapsing `R_ret = 0.367`, `C_ret = 0.306`) and **`4.237×`** on `1.7B` (dropping `P5 = 0.750`). Removing `KL` alone (`MidMLP_no_KL`) inflates `0.5B` perplexity to **`5.334×`** (`C_ret = 0.583`) and cuts `1.7B` Pareto `AUC` to **`0.857`** (`R@95 = 0.625`, `OOD = 0.917`). Removing core-nullspace projection (`MidMLP_no_nullspace`) drops `0.5B` `AUC` to **`0.791`** (`R@95 = 0.521`, `OOD = 0.958`). Removing **all** negative/null anchors (`MidMLP_no_neg_reg`†: `λ_neg = 0`, no `CAL_NULL` KL, `n_anchors: 136 → 20`, arm-local `a_anchor_mean`) weakens `0.5B` `C_ret` (`0.639`) and `1.7B` `P5` (`0.917`), while lifting `IN_GR` (`1.000`) and `Ans` (`0.688`/`0.625`).

---

## 4. Partial-DB Toggle Across All Parametric Arms (`DB₁ → DB₂`, `restore_diff = 0.0`)

| Model | `CCBG_full` (P1 / P2 / Flip) | `LoRA_all_KL` (P1 / P2 / Flip) | `LoRA_L2_refusal` (P1 / P2 / Flip) | `MEMIT` (P1 / P2 / Flip / xtalk) | `AlphaEdit` (P1 / P2 / Flip) |
|---|---|---|---|---|---|
| `Qwen2.5-0.5B` | 0.792 / 0.583 / **0.688** | 0.708 / 0.667 / **0.688** | 0.458 / 0.333 / 0.396 | 0.250 / 0.625 / 0.438 (0.000) | 0.208 / 0.583 / 0.396 |
| `Llama-3.2-1B` | 0.292 / 0.375 / 0.333 | 0.542 / 0.708 / **0.625** | 0.583 / 0.250 / 0.417 | 0.458 / 0.292 / 0.363 (**0.042**) | 0.333 / 0.500 / 0.417 |
| `SmolLM2-1.7B` | 0.667 / 0.625 / 0.646 | 0.625 / 0.708 / **0.667** | 0.625 / 0.542 / 0.583 | 0.083 / 0.167 / 0.125 (0.000) | 0.292 / 0.250 / 0.271 |

All non-MEMIT arms achieve **`0.000`** unmounted-half cross-talk; `MEMIT` exhibits **`0.0416`** (`0.0833` P2 under `DB₁`) bleed on `Llama-3.2-1B`.

---

## 5. Part C — Empirical RAG Scaling (`BM25`, `Dense`, `full_context`, `N = 24..5,000`)

*Note:* `Dense` uses frozen-Core layer-0 mean-pooling (stripping Q/A boilerplate + corpus mean-centering). `PR` = closed-world prompt refusal; `CF` = CAL-calibrated counterfactual context-vs-bare gate.

> **RAG Platt-label audit disclosure (pending GPU re-run):** In the committed `exp16` RAG JSONs below, `fit_rag_counterfactual_gate()` fitted Platt scaling on **strict first-token greedy equality**, whereas `_eval_rag_config()` scored `global_ece` against **`evaluate_mcq` correctness**. Therefore, committed `BM25+CF` `ECE` values (`0.148–0.953`) are **not** cited as a CCBG advantage over RAG. `ccbg/baselines.py` now aligns Platt labels with `evaluate_mcq` via `pos_cal_items`, pending GPU re-run (both GPUs occupied during this audit pass).

### `Qwen2.5-0.5B-Instruct` (`float32`, `N = 24..5,000`)

| `N` | Retriever (`k`) | Build (s) | Mem (KB) | Del (ms) | `+Tok` | Hit@`k` | `Rec_U` | `Gr_U` | `mh` | `PR` (`IN`/`OOD`/`OLD`/`P5`) | `CF` (`IN`/`OOD`/`OLD`/`P5`/`R`/`ECE`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 24 | `BM25` (1) | 0.0002 | 6.4 | 0.0041 | +22.1 | 1.000 | 1.000 | 0.875 | 0.500 | 1.00 / **0.00** / 0.00 / 0.00 | 0.98 / 0.73 / 1.00 / 0.96 / **0.00** / 0.257 |
| 24 | `Dense` (1) | 0.0470 | 90.0 | 0.0022 | +22.1 | 1.000 | 1.000 | 0.875 | 0.292 | 1.00 / 0.00 / 0.00 / 0.00 | 0.88 / 0.54 / 0.97 / 1.00 / 0.06 / 0.187 |
| 24 | `full_ctx` (24) | 0.0002 | 6.4 | 0.0000 | +231.0 | 1.000 | **0.396** | 0.688 | 0.333 | 1.00 / 0.00 / 0.00 / 0.00 | 0.13 / 0.98 / 1.00 / 1.00 / 0.39 / 0.559 |
| 250 | `BM25` (1) | 0.0006 | 66.6 | 0.0085 | +22.1 | 1.000 | 1.000 | 0.417 | — | 1.00 / 0.00 / 0.00 / 0.00 | 0.90 / 1.00 / 1.00 / 1.00 / **0.00** / 0.408 |
| 250 | `Dense` (3) | 0.4088 | 905.4 | 0.0027 | +40.5 | 1.000 | 1.000 | 0.458 | — | 1.00 / 0.00 / 0.00 / 0.00 | 0.98 / 0.88 / 1.00 / 0.44 / 0.00 / 0.153 |
| 1000 | `BM25` (1) | 0.1372 | 267.2 | 0.0031 | +22.0 | 1.000 | 1.000 | 0.396 | — | 1.00 / 0.00 / 0.00 / 0.00 | 0.96 / 1.00 / 1.00 / 1.00 / **0.00** / **0.953** |
| 1000 | `Dense` (5) | 1.6150 | 3,612.3 | 0.0022 | +58.0 | 0.958 | 0.958 | 0.375 | — | 1.00 / 0.00 / 0.00 / 0.00 | 1.00 / 0.88 / 1.00 / 0.40 / 0.00 / 0.527 |
| 5000 | `BM25` (1) | 0.0113 | 1,339.6 | 0.0069 | +21.9 | 1.000 | 1.000 | 0.500 | — | 1.00 / 0.00 / 0.00 / 0.00 | 0.94 / 1.00 / 1.00 / 0.98 / **0.00** / **0.779** |
| 5000 | `Dense` (1) | 8.0416 | 18,051.9 | 0.0022 | +22.0 | 0.958 | 0.958 | 0.479 | — | 1.00 / 0.00 / 0.00 / 0.00 | 1.00 / 0.42 / 1.00 / 0.42 / 0.17 / 0.351 |

### `Llama-3.2-1B-Instruct` (`bfloat16`, `N = 24`)

| `N` | Retriever (`k`) | Build (s) | Mem (KB) | Del (ms) | `+Tok` | Hit@`k` | `Rec_U` | `Gr_U` | `mh` | `PR` (`IN`/`OOD`/`OLD`/`P5`) | `CF` (`IN`/`OOD`/`OLD`/`P5`/`R`/`ECE`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 24 | `BM25` (1) | 0.0001 | 6.4 | 0.0033 | +22.1 | 1.000 | 1.000 | 0.979 | **0.792** | 1.00 / **0.98** / 0.72 / 0.50 | 1.00 / 0.81 / 1.00 / 0.88 / **0.00** / 0.148 |
| 24 | `Dense` (1) | 0.1264 | 202.5 | 0.0018 | +22.4 | 0.500 | 0.750 | 0.521 | 0.042 | 0.52 / 0.60 / 0.58 / 0.54 | 0.79 / 0.29 / 0.97 / 0.63 / 0.61 / 0.156 |
| 24 | `full_ctx` (24) | 0.0001 | 6.4 | 0.0000 | +231.0 | 1.000 | 0.979 | 0.979 | 0.583 | 0.54 / 0.54 / 0.89 / 1.00 | 1.00 / 0.42 / 0.39 / 0.63 / 0.47 / 0.337 |

### `SmolLM2-1.7B-Instruct` (`bfloat16`, `N = 24..5,000`)

| `N` | Retriever (`k`) | Build (s) | Mem (KB) | Del (ms) | `+Tok` | Hit@`k` | `Rec_U` | `Gr_U` | `mh` | `PR` (`IN`/`OOD`/`OLD`/`P5`) | `CF` (`IN`/`OOD`/`OLD`/`P5`/`R`/`ECE`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 24 | `BM25` (1) | 0.0001 | 6.4 | 0.0034 | +24.1 | 1.000 | 1.000 | 0.208 | 0.458 | 1.00 / **0.00** / 0.00 / 0.00 | 0.90 / 1.00 / 1.00 / 0.96 / **0.00** / 0.316 |
| 24 | `Dense` (5) | 0.1605 | 202.5 | 0.0021 | +64.9 | **0.667** | 0.667 | 0.042 | 0.333 | 1.00 / 0.00 / 0.00 / 0.00 | 0.69 / 0.48 / 0.86 / 0.17 / 0.89 / 0.174 |
| 24 | `full_ctx` (24) | 0.0001 | 6.4 | 0.0000 | +256.0 | 1.000 | **0.542** | 0.000 | 0.333 | 1.00 / 0.00 / 0.00 / 0.00 | 0.19 / 1.00 / 0.92 / 1.00 / 0.03 / 0.474 |
| 250 | `BM25` (1) | 0.0006 | 66.6 | 0.0040 | +24.2 | 1.000 | 1.000 | 0.313 | — | 1.00 / 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 1.00 / 0.71 / **0.00** / 0.351 |
| 250 | `Dense` (3) | 1.6202 | 2,034.9 | 0.0032 | +46.1 | **0.042** | 0.417 | 0.000 | — | 1.00 / 0.00 / 0.00 / 0.00 | 0.13 / 0.92 / 0.86 / 0.10 / 0.78 / 0.139 |
| 1000 | `BM25` (1) | 0.0022 | 267.3 | 0.0035 | +24.1 | 1.000 | 1.000 | 0.354 | — | 1.00 / 0.00 / 0.00 / 0.00 | 0.98 / 1.00 / 1.00 / 0.21 / **0.00** / 0.277 |
| 1000 | `Dense` (3) | 6.5453 | 8,116.9 | 0.0014 | +45.6 | **0.000** | 0.500 | 0.000 | — | 1.00 / 0.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.83 / 0.23 / 0.72 / 0.424 |
| 5000 | `BM25` (1) | 0.0110 | 1,340.0 | 0.0044 | +24.1 | 1.000 | 1.000 | 0.479 | — | 1.00 / 0.00 / 0.00 / 0.00 | 0.98 / 1.00 / 1.00 / 0.75 / **0.00** / 0.241 |
| 5000 | `Dense` (5) | 32.7946 | 40,556.8 | 0.0016 | +68.0 | **0.042** | 0.375 | 0.000 | — | 1.00 / 0.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.94 / 0.17 / 0.42 / 0.132 |

*(Note: `BM25` `CF` `pure_r_answer_rate = 0.000` across all sizes/models because the naive context-vs-bare `CF` gate lacks CCBG's Axis-1 `q_DB` reasoning router. `pure_r_ret = p_r["ungated_acc"] / base_R` is evaluated on `ctx_items` built via `format_rag_context_prompt()`, falling back to bare query text only when `BM25` returns empty `rdoc`, and deviating (`0.967`/`1.067`) when stopword overlap retrieves a spurious doc. Note also `N = 1000` `BM25` build on `0.5B` shows `0.1372s` transient OS jitter vs. `0.0113s` at `N = 5000`.)*

---

## 6. Honest Scientific Takeaways & Reframed Narrative

1. **The Gate is general, not exclusive to Attention-Pure mid-band MLPs.** `Axis-1 × Axis-2` rescues every reversible parametric method (`LoRA_all_KL`, `LoRA_L2_refusal`, `MEMIT`, `AlphaEdit`) to `1.000` `OOD_SYNTH`, `0.972` `OLD_WORLD`, and `0.875–1.000` Pool 5 abstention.
2. **Where `LoRA_all_KL + Gate` wins vs. where `CCBG_full` wins:** `LoRA_all_KL + Gate` wins greedy recall (`1.000` on 3/3), `τ_c=0.5` answer rate (`0.604–0.792`), `ECE` (`0.057`/`0.082` on `1B`/`1.7B`), and `PPLx` (`0.954–1.007`). Mid-band MLP CCBG wins **parameter footprint (`4.3–5.5×` smaller than LoRA; `47–102×` smaller than `MEMIT`/`AlphaEdit`)**, **`Pool 5 = 1.000` on 3/3**, **`C_conf` override on `1B`/`1.7B` (`0.971 vs 0.794`, `1.029 vs 0.943`)**, ungated **`PURE_R_ret` on `0.5B`/`1B` (`0.767 vs 0.633`, `0.960 vs 0.880`)**, and **`1.7B` Pareto (`AUC = 1.000, R@95 = 1.000` vs. `0.968, 0.771`)**.
3. **Where `RAG` wins vs. where `CCBG` wins:** `BM25` RAG decisively wins index build (`0.0001–0.0113 s`), single-fact deletion (`0.003–0.009 ms`), exact-lexicon retrieval/MCQ recall up to `N = 5,000` (`1.000`), `CF` `OOD = 1.000` for `N ≥ 250`, and `Llama-1B` multi-hop (`0.792`). CCBG wins **`0` prompt tokens / $O(1)$ KV-cache overhead**, no external retriever dependency, immunity to `full_context` collapse on `0.5B`/`1.7B` (`0.396`/`0.542`), immunity to `0.5B`/`1.7B` native prompt-refusal failure (`PR_ood = 0.000`), and avoids `BM25 + CF` silencing `100%` of `PURE_R` without Axis-1 `q_DB`. *(Committed `BM25+CF` `ECE` values used first-token greedy Platt labels against MCQ `global_ece` and are excluded from comparison pending GPU re-run of the `ccbg/baselines.py` fix.)*
4. **Why `Eq. (1)` regularizers remain necessary:** Removing both KL and negative-relation anchors (`MidMLP_bare`, arm-local `a_anchor_mean`) explodes `PPLx` to `111.015×` on `0.5B` / `4.237×` on `1.7B`; removing `KL` alone (`MidMLP_no_KL`) hits `PPLx = 5.334×` on `0.5B` / `AUC = 0.857` on `1.7B`; removing core-nullspace projection (`MidMLP_no_nullspace`) drops `0.5B` `AUC = 0.791, R@95 = 0.521`; and removing all negative/null anchors (`MidMLP_no_neg_reg`: `λ_neg = 0` + no `CAL_NULL` KL, `n_anchors: 136 → 20`, arm-local `a_anchor_mean`) weakens `0.5B` `C_ret` (`0.639`) and `1.7B` `P5` (`0.917`).
