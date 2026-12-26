# Lab Report 01 — Baseline Screening & Activation Atlas (`Qwen2.5-0.5B-Instruct`)

**Date:** 2026-12-26  
**Target Model:** `Qwen/Qwen2.5-0.5B-Instruct` (`494M`, `24L`, `d=896`, `d_ff=4864`, GQA `14/2`)  
**Code / Artifacts:** [benchmarks.py](file:///home/tadej/workspace/reasoning-core/rcore/benchmarks.py), [atlas.py](file:///home/tadej/workspace/reasoning-core/rcore/atlas.py), [run_exp01_atlas.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp01_atlas.py), [exp01_atlas_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/exp01_atlas_qwen25_05b.json)  
**Figures:** [exp01_atlas_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp01_atlas_qwen25_05b.png) · [exp01_atlas_qwen25_05b_overlap.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp01_atlas_qwen25_05b_overlap.png)

---

## 1. Explicit Assumptions
1. **Matched Surface Wrappers:** Identical outer prompt templates (`Question: {q}\nAnswer:` for `F` and `R`; `Note: {ctx}\nQuestion: {q}\nAnswer:` for `C_cons` and `C_conf`) prevent probes from exploiting formatting style.
2. **Strict Zero-Overlap Splits:** `CAL` and `EVAL` share zero entities (`F, R, C_cons, C_conf`) and zero 4-grams (`L`), audited by `audit_zero_overlap()`.
3. **CPU `float32` Fidelity:** Zen 3 CPU `float32` (`36.5 ms` per `2048×2048` matmul) avoids `bfloat16` stalls and rounding noise in SVD/entropy metrics while keeping both local RX 6800 XT GPUs untouched.
4. **Scope Limit (`token_slice="last"`):** Readout diagnostics probe the answer-trigger token; subject-entity MLP key writes happen earlier in the prompt (addressed in Lab Report 03).

## 2. Hypotheses & Falsification Criteria
- **H1.1 ($F_1$ Block/Depth Stratification):** Ablating MLP in a localized DB band hurts `F` more than `R/C_conf`, while ablating Attention on the same layers hurts `R/C_conf` sharply (*Attention Purity*).
- **H1.2 ($F_3 / F_4$ Linear & Conflict Gate):** Held-out (`CAL → EVAL`) probes separate `R vs F` and detect a distinct Conflict/Arbitration signal (`C_conf vs C_cons`) peaking in mid-to-upper layers.
- **H1.3 ($F_2$ Firing Entropy vs. $H_0$):** At matched mean activation frequency, `F`-selective channels exhibit lower cross-prompt firing entropy (`H(F) < H(R)`) than reusable `R`-selective channels.
- **H1.4 ($F_5$ Subtype Overlap Matrix):** Top-10% pullback MLP Jaccard overlap distinguishes within-`F`, within-`R`, and cross-block `R vs F` structure, revealing whether `R` splits into distinct specialist books.

## 3. Baseline Screening Summary

| Model | Pretrain Family | Arch | `F_acc` | `R_acc` | `C_cons` | `C_conf` | `L_ppl` | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | Qwen2.5 | 24L, GQA | 0.917 | 0.833 | 1.000 | 1.000* | 77.0 | **Model 1** |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | FineWeb | 32L, GQA | 0.806 | 0.444 | 1.000 | 0.875 | 178.6 | Rejected (`R < 0.65`) |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | FineWeb | 24L, MHA | 0.944 | 0.667 | 1.000 | 0.972 | 58.3 | **Model 2** |

*\*Chat-templated greedy decoding on `Qwen2.5-0.5B` still suffered parametric override on `C_conf_eval[0]` (`"The capital of Germany is Berlin."` when the note stated `"Kalon"`).*

## 4. Observations & Findings
1. **Sharp Layer-20 Phase Transition (H1.3):** Across `L00–19`, `erank_mlp(F)` stays `6.3–8.5` and frequency-matched `H(R) − H(F)` is **negative (`−0.02` to `−0.10`)**. At **`L20–23`**, `erank_mlp(F)` **explodes to `18.5`** (vs flat `R = 6.1–7.5`) and `H(R) − H(F)` **flips to `+0.28`** (Welch `t = −6.99`, `p = 3.08 × 10⁻¹²`).
2. **Conflict / Arbitration Gate (H1.2):** `R vs F` AUROC = `1.000` across all 24 layers; **`C_conf vs C_cons`** rises from `0.86` (`L00–02`) to **`1.000` at `L11` (Attn) and `L13` (MLP)**, staying near `1.000` through `L19`.
3. **Causal Scan & Attention Purity (H1.1):** On `CAL` (`F=0.861, R=0.722, C_conf=0.972, L_ppl=61.7`):
   - `L10–14` MLP zeroing gave **`ΔF = 0.000`** while dropping `R` (`−0.167 to −0.222`) — refuting naive mid-layer-only DB localization.
   - `L16–18` MLP zeroing dropped `F` (`−0.139`, `ppl×=1.93`) with mild `ΔC_conf = −0.083`; **Attention zeroing on `L16–18`** left `F` intact (`+0.028`) and crashed **`C_conf` (`−0.611`)** and **`R` (`−0.361`)**.
   - `L20–22` MLP zeroing dropped `F` (`−0.194`), matching the entropy/erank spike.
4. **Subtype Pullback Jaccard Overlap (H1.4):** `within-F = 0.518`, `within-R = 0.412` (`R_syll ↔ R_bool = 0.54`, `R_syll ↔ R_order = 0.44`, `R_arith` distinct at `0.36–0.38`), cross-block **`R vs F = 0.305`**, prose `L = 0.12–0.17`.

## 5. Conclusions & Next Step
Full-block depth separation ($F_1$) alone is insufficient on dense 0.5B, so Lab Report 02 targets the empirically grounded readout band **`L_DB = [14..22]`** with fine-grained channel ($F_2$), subspace ($F_3$), hybrid ($F_4$), and library-of-circuits ($F_5$) operators.
