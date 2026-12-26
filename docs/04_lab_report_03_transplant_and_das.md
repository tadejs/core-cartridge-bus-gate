# Lab Report 03 — Core Isolation, DB Transplant & Hot-Swap, Text Operators, and $F_6$ DAS

**Date:** 2026-12-26  
**Target Model:** `Qwen/Qwen2.5-0.5B-Instruct` (`M_core = F2 l2_b1.2 kr=0.85` on `L14–22`)  
**Code / Artifacts:** [run_exp03_transplant.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp03_transplant.py), [run_exp03b_transplant_fix.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp03b_transplant_fix.py), [run_exp03d_clean_transplant.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp03d_clean_transplant.py), [run_exp05_ontology_das.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp05_ontology_das.py)  
**Figures:** [exp03_transplant_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp03_transplant_qwen25_05b.png) · [exp05_ontology_das_qwen25_05b_L18.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp05_ontology_das_qwen25_05b_L18.png)

---

## 1. Explicit Assumptions
1. **Atomic-Only DB Training:** World A and World B cartridges see *only* paraphrased atomic declarative facts (zero rules, zero coin/metal keywords, `W_synth_rule_leaks = []`).
2. **Frozen Core & Exact Reversibility:** Embeddings, norms, all 24 Attention blocks, and non-target MLPs remain bitwise frozen; detaching a cartridge restores exact pre-transplant weights (`max_abs_diff < 1e-6`).
3. **Gold-in-Context Ceiling Check:** Verify prompt templates do not collapse even when gold facts are pasted into context before attributing failures to DB transfer.

## 2. Hypotheses & Falsification Criteria
- **H3.1 (Transplant A):** Isolating `M_core` reduces parametric override on `C_conf` and unmasks in-context rule-following.
- **H3.2 (Transplant B & Hot-Swap):** Atomic DB cartridges mounted on a frozen Core achieve high atomic recall (`ppl× ≤ 1.3`), compose zero-shot with unseen rules, and flip answers cleanly (`DB_A ↔ DB_B`), while an Attn-ablated negative control collapses.
- **H3.3 (Text Operators):** $U_{\text{DB}}$ separates `F` from `R` and unseen `C_conf`; small-alpha steering flips `"Berlin" ↔ "Kalon"` smoothly.
- **H3.4 ($F_6$ DAS):** A rank-8 orthogonal subspace at `L18` (`<1%` dims) causally flips unseen `isA` concepts (`IIAcc ≥ 0.85` vs random).

## 3. Iteration & Failure Log
1. **Exp03 (Initial Failure):** `T1 kv_ridge` bound keys at trailing `"is"` (`v/9 × 0.5`) — harmless (`ppl×=1.00`) but stuck at chance (`atom=0.333/0.292`). `T2 mlp_db` trained all template tokens without KL anchor (`ppl×=1484–9617×`, unigram bias `FLIP=0.000`).
2. **Exp03b (Fixes + Bug Caught Later):** Subject-token MEMIT (`T1b`, zero-SGD, `scale=2.0`) lifted atomic recall to `0.542–0.625` (`ppl×=1.00–1.05`). Value-masked KL-anchored `T2b_valKL` hit **`0.958/0.833`** (`L04–08`, `ppl×=1.00`) and **`1.000/0.792`** (`L14–18`). *(Important bug caught by Carbon audit: `a_ids[:, :48]` left-truncated `R_cal` KL anchors, causing `R_eval` to dip `0.833 → 0.556` on `0.5B`; fixed in `rcore/operators.py`!)*
3. **Exp03c → Exp03d (Prompt-Floor Catch):** `\nAnswer:` + lowercase candidate scoring scored only `0.333` even with *gold facts in context* (`silver=-9.59, bronze=-9.14`). Natural completion triggers (`"Therefore, {ent} uses"`) fixed the floor.

## 4. Verified Results
- **Transplant A:** Greedy `C_conf_eval[0]` flipped `"Berlin" → "Kalon"`. `GOLD_in_ctx` jumped from `M_base = (0.292, 0.292)` to **`M_core = (0.667, 0.500)`** (`+37.5 / +20.8 pts`, zero SGD!).
- **Transplant B (`Exp03d`, 100% Frozen `M_core`):**

| Condition | Atomic `(A, B)` | Latent `(A, B)` | Latent `FLIP` | **CoT-BUS `(A, B)`** | **CoT-BUS `FLIP`** | `NEG_CTRL` | `ppl× (A, B)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bare `M_core` | `0.333` | `0.167` | — | — | — | — | `1.00` |
| `T2b_mid` (`L04–08`) | **`(1.000, 1.000)`** | `(0.458, 0.208)` | `0.208` | **`(0.542, 0.625)`** | **`0.625`** | `lat=0.208, cot=0.167` | **`(1.04, 0.99)`** |
| `T2b_late` (`L14–18`) | **`(1.000, 1.000)`** | `(0.333, 0.333)` | `0.250` | **`(0.667, 0.375)`** | **`0.792`** | `lat=0.333, cot=0.333` | `(1.28, 1.83)` |

- **Epistemic Sensor (`U_DB`, trained only on `F_cal vs R_cal`):** `EVAL AUROC = 1.000` (`F vs R`), **`0.994`** (`F vs C_conf`, unseen).
- **Mode Steering (`L12–21`, `α_steer ∈ [-0.12, +0.12]`):** Smooth `+11.52`-nat knob (`−1.546 → +9.969`), zero loops, `"Berlin" → "Kalon"` at `+0.06`.
- **$F_6$ DAS (`L18`, `k=8` = `0.89%` of 896-D):** Held-out **`IIAcc = 1.000`** vs **`0.000`** random rotation (static whitened tree-distance `ρ = −0.096`).
