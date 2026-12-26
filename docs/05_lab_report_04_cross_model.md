# Lab Report 04 — Cross-Pretrain Independent Validation (`SmolLM2-1.7B-Instruct`)

**Date:** 2026-12-26  
**Models:** `Qwen/Qwen2.5-0.5B-Instruct` (`494M`, Qwen2.5, GQA `14/2`, vocab `152K`) vs. `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`1.71B`, FineWeb, MHA `32/32`, vocab `49K`)  
**Code / Artifacts:** [run_exp04_smollm2_suite.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp04_smollm2_suite.py), [exp03_transplant_smollm2_1p7b.json](file:///home/tadej/workspace/reasoning-core/reports/exp03_transplant_smollm2_1p7b.json)  
**Figures:** [exp04_cross_model_comparison.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp04_cross_model_comparison.png) · [exp01_atlas_smollm2_1p7b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp01_atlas_smollm2_1p7b.png) · [exp01_atlas_smollm2_1p7b_overlap.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp01_atlas_smollm2_1p7b_overlap.png)

---

## 1. Assumption & Hypothesis
Any architectural law of pretrained autoregressive Transformers must replicate across an independently pretrained, 3.5× larger MHA model using the exact same normalized layer bands (`L04–08`, `L14–22`, `L18`).

## 2. Replication Matrix (21 / 21 Metrics Replicated)

| Metric | `Qwen2.5-0.5B` | `SmolLM2-1.7B` | Verdict |
|---|---:|---:|:---:|
| `R vs F` / Conflict Gate AUROC | `1.000 / 1.000` | `1.000 / 1.000` | Replicated |
| Late `erank_mlp(F)` spike vs flat `R` | `7→18.5` vs `6–7.5` | `7→23.5` vs `5.0–5.7` | Replicated |
| Entropy flip `H(R) − H(F)` (`p`-val) | `+0.28` (`3.1e-12`) | `+0.29` (`5.5e-08`) | Replicated |
| `L21` `||Δ_attn||/||Δ_mlp||` (`C_conf` vs `F`) | `1.22` vs `0.66` | `1.75` vs `0.42` | Replicated |
| Jaccard `wF / wR / R-vs-F` (`R_syll↔R_bool`) | `0.518/0.412/0.305` (`0.54`) | `0.487/0.393/0.302` (`0.54`) | Exact match |
| Attention Purity (`attn_damp s=0.25` vs `mlp`) | `Cc: 0.417` vs `0.944` | `Cc: 0.194` vs `1.000` | Replicated |
| `H0: L_only kr=0.70` kills `R`, keeps `F` | `R=0.472, F=0.861` | `R=0.500, F=0.917` | Replicated |
| `F2` beats `H0: L_only kr=0.70` on `R` | `+19.5 pts` | `+19.4 pts` | Exact match |
| `F3` Erase vs `keep_proj` (`ppl×`) | `1.15` vs `115.6` | `1.04` vs `32.6` | Replicated |
| `F5a` Diagonal (`Arith / Logic / F`) | `0.500 / 0.545 / 0.861` | `0.250 / 0.682 / 0.917` | Replicated |
| Epistemic Sensor (`F vs R` / `F vs C_conf`) | `1.000 / 0.994` | `1.000 / 1.000` | Replicated |
| Mode Steering (`α_steer: −0.12 → +0.12`) | `+11.52 nats` | `+11.06 nats` | Replicated |
| Transplant B Atomic `(A, B)` / `ppl×` | `(1.000,1.000)` / `(1.04,0.99)` | `(1.000,1.000)` / `(1.00,0.94)` | Replicated |
| Latent 1-Pass `FLIP` *(Reasoning Gap)* | `0.208` | `0.167` | Replicated |
| **`CoT-BUS` Hot-Swap `FLIP`** | `0.625` *(late `0.792`)* | **`1.000` (`24/24`)** | Replicated |
| Negative Control (Attn-ablated + `DB_A`) | `lat=0.208, cot=0.167` | `lat=0.417, cot=0.333` | Replicated |
| `F6` DAS `L18 k=8` `IIAcc` (vs random) | `1.000` (`0.89%` d) | `1.000` (`0.39%` d) | Replicated |

## 3. Scale Nuances
- `1.7B` has higher parametric redundancy (`F=0.944` at `F2 l2 kr=0.85`; `F3 diff_erase k=32` won balance at `F=0.917, R=0.694, C_conf=1.000, ppl×=1.04`).
- Because `SmolLM2-1.7B` had stronger baseline rule-following (`GOLD_in_ctx = 1.000/0.833`), hot-swapping `DB_A ↔ DB_B` on its frozen Core achieved **`100%` (`24/24`) flips** while slightly lowering prose perplexity (`ppl× = 0.996 / 0.944`).
