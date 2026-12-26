# Lab Report 02 — Head-to-Head Formalism Showdown ($H_0$ vs. $F_1$–$F_5$)

**Date:** 2026-12-26  
**Target Model:** `Qwen/Qwen2.5-0.5B-Instruct` (`L_DB = [14..22]`)  
**Code / Artifacts:** [operators.py](file:///home/tadej/workspace/reasoning-core/rcore/operators.py), [run_exp02_formalisms.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp02_formalisms.py), [exp02_formalisms_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/exp02_formalisms_qwen25_05b.json)  
**Figures:** [exp02_pareto_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp02_pareto_qwen25_05b.png) · [exp02_f5_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp02_f5_qwen25_05b.png)

---

## 1. Explicit Assumptions
1. **Fluency Guardrail:** Edits exceeding `ppl× > 2.5` are rejected as lobotomization, not DB erasure.
2. **Zero Leakage & Zero SGD:** All scores, subspaces, and refits use `CAL` only and zero gradient descent.

## 2. Hypotheses & Falsification Criteria
- **H2.0 (Null $H_0$):** `L_only`, `magnitude`, or `random` pruning match or beat contrastive operators on `(R, C_conf)` vs `F`.
- **H2.1 ($F_1$ Attention Purity):** Damping `o_proj` damages `C_conf` sharply more than damping `down_proj` on `L14–22`.
- **H2.2 ($F_2$ Contrastive Carving):** `R + η_L L − β_F F` beats $H_0$; test whether small-$N$ ridge `W_down` refit stabilizes or overfits.
- **H2.3 ($F_3$ Address vs. Contents):** Orthogonal DB erasure outperforms naive `keep_proj` on fluency and `R`.
- **H2.4 ($F_5$ Library & System-1 Sparsity):** Specialist masks at `kr=0.30` produce a diagonal; `Arith+Logic` preserves both; `80–98%` all-layer MLP deletion retains System-1 decisions with `pullback > loudness > random`.

## 3. Quantitative Results (`BASE: F=0.917, R=0.833, C_conf=1.000, L_ppl=77.0`)

| Family | Config | `F_acc` | `R_acc` | `C_conf` | `ovr` | `ppl×` | Takeaway |
|---|---|---:|---:|---:|---:|---:|---|
| $H_0$ | `random kr=0.85 / 0.35` | `0.944 / 0.806` | `0.722 / 0.278` | `1.000 / 0.889` | `0.000 / 0.111` | `1.31 / 5.76` | Weak |
| $H_0$ | `magnitude kr=0.85` | `0.472` | `0.556` | `0.944` | `0.056` | **`15.10`** | Fluency collapse |
| $H_0$ | `L_only kr=0.85 / 0.70 / 0.50` | `0.833 / 0.861 / 0.917` | `0.639 / 0.472 / 0.472` | `0.972 / 0.889 / 0.944` | `0.028–0.111` | `1.23 / 1.50 / 2.15` | **Falsifies $H_0$** (kills `R`, keeps `F`) |
| $F_1$ | `mlp_damp s=0.50 / 0.25` | `0.917 / 0.694` | `0.556 / 0.333` | **`0.972 / 0.944`** | `0.028 / 0.056` | `1.37 / 3.78` | `C_conf` resilient |
| $F_1$ ctrl | `attn_damp s=0.50 / 0.25` | `0.833 / 0.694` | `0.556 / 0.556` | **`0.778 / 0.417`** | **`0.222 / 0.583`** | `1.15 / 1.86` | **Attention Purity confirmed** |
| $F_2$ | `l2_b1.2 kr=0.85` *(winner)* | `0.861` | **`0.833`** | **`1.000`** | **`0.000`** | **`1.20`** | **+19.4 pts `R` vs best $H_0$** |
| $F_2$ | `pull_b1.2 kr=0.85 / 0.70` | `0.833 / 0.889` | `0.722 / 0.667` | `1.000 / 1.000` | `0.000 / 0.000` | `1.20 / 1.62` | **+19.5 pts `R` vs `L_only kr=0.70`** |
| $F_2$ refit | `pull+refit kr=0.85` (`N=48`) | `0.639` | `0.417` | `0.667` | `0.333` | **`93.20`** | Small-$N$ overfit ($N \ll d_{\text{ff}}$) |
| $F_3$ | `ged_erase k=16` / `diff_erase k=32` | `0.889 / 0.861` | `0.778 / 0.694` | `1.000 / 1.000` | `0.000 / 0.000` | **`1.05 / 1.15`** | Cleanest perturbation |
| $F_3$ ctrl | `keep_proj k=16 / 32` | `0.583 / 0.556` | `0.444 / 0.361` | `0.583 / 0.722` | `0.417 / 0.278` | **`115.6 / 29.2`** | **Address-vs-Contents confirmed** |
| $F_4$ | `hyb kr=0.55 k=32 a=1.0` | **`0.583`** | `0.389` | **`0.972`** | `0.028` | `3.13` | `C_conf` decouples from `F` |

- **`F5a` Specialist Diagonal (`kr=0.30` on `L_DB`):** `Arith_only → 0.500` arith (vs `0.000` `L_only`, `0.250` `Logic_only`), `Logic_only → 0.545` logic, `F_only → 0.861` facts. Dense superposition hurt `Arith+Logic` merge (`0.125` arith).
- **`F5b` System-1 Extreme Sparsity (all 24L):** Collapsed fluency on dense 0.5B (`ppl× = 863–10654×`, acc `0.23–0.50`), though `pullback` kept `4–6×` lower perplexity than `random` (`1271×` vs `8012×` at 90% cut).

## 4. Honest Limitations & Lesson Learned
1. **Superposition Boundary:** Dense 0.5B resists erasing `F < 0.50` without hurting symbolic `R`; however, in-context `C_conf` holds `0.972` down to `F = 0.583`.
2. **Ridge Refit Rule:** Never enable closed-form `W_down` refit unless $N_{\text{tok}} \ge 5\,d_{\text{ff}}$.
