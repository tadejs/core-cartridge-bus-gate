# Final Synthesis Report: The Shared-Backbone, Composable-Circuit & Associative-DB Theory of LLMs

## 1. Executive Summary

We formalized, tested, falsified, and cross-validated the **"Reasoning Core + Facts DB"** hypothesis across **six competing formalisms ($H_0, F_1$–$F_6$)** on **two independent pretrained model families**:
- **Model 1:** `Qwen/Qwen2.5-0.5B-Instruct` (`494M`, `24L`, GQA `14/2`, vocab `152K`, Qwen2.5 pretrain)
- **Model 2:** `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`1.71B`, `24L`, MHA `32/32`, vocab `49K`, FineWeb/SmolLM2 pretrain)

**Headline Verdict:** A monolithic "single Reasoning Core wrapped in static trivia" is **too coarse** for dense pretrained LLMs, and the pure "Squeezed Orange" frequency-tail null ($H_0$) is **falsified**. Instead, the evidence across **21/21 replicated cross-model metrics** supports a unified synthesis of **$F_4 + F_5 + F_6$**:

> **Pretrained LLMs behave as a *Shared Attention-Routing Backbone + Library of Overlapping Procedural Circuits + Associative Parametric DB Bus* — with a sharp late-layer factual-readout phase transition (`ℓ/L ≈ 0.75–0.92`), a mid-layer conflict/arbitration gate (`ℓ/L ≈ 0.45–0.75`), tiny causal ontology subspaces (`≤ 0.9%` of residual dimensions), and modular, hot-swappable Facts DB cartridges that require an externalized token/CoT Memory Bus to bridge single-pass latent multi-hop reasoning gaps.**

---

## 2. Empirical Verdicts on Every Formalism

| Formalism | Core Claim | Verdict | Primary Quantitative Evidence (Qwen2.5-0.5B / SmolLM2-1.7B) |
|---|---|---|---|
| **$H_0$** *(Squeezed Orange)* | Pruning facts just drops low-freq tail; no functional separation | **FALSIFIED** | `L_only kr=0.70` drops `R` (`0.472 / 0.500`) while keeping `F` (`0.861 / 0.917`) — opposite direction! Entropy flips at `L18–23` (`p = 3.1e-12 / 5.5e-08`). |
| **$F_1$** *(Depth/Block Stratification)* | Early/mid MLP = DB; Attention = routing Core | **PARTIALLY VALIDATED** *(Attention Purity strongly confirmed; depth-only DB refuted)* | `attn_damp s=0.25` crashes `C_conf` (`0.417 / 0.194`) while `mlp_damp` holds (`0.944 / 1.000`). **However**, parametric `F` does *not* isolate cleanly to a single depth band without also hitting `R`. |
| **$F_2$** *(Sparse Channel-Basis Carving)* | Contrastive `R + αL − βF` MLP carving separates Core from DB | **VALIDATED vs $H_0$** *(dense superposition bounds max F-drop)* | Beats `H0: L_only kr=0.70` by **`+19.5 pts` / `+19.4 pts`** on `R`! Yet zero-SGD pruning cannot drop dense `F < 0.50` while keeping `R > 0.75` and `ppl× < 2.5`. |
| **$F_3$** *(Linear Subspace Geometry)* | Orthogonal DB erasure preserves Core; naive Keep-Proj collapses | **VALIDATED** *(Address-vs-Contents confirmed!)* | `diff_erase k=32`: `ppl× = 1.15 / 1.04`, `C_conf = 1.000 / 1.000`. Naive `keep_proj`: `ppl× = 115.6 / 32.6`! |
| **$F_4$** *(CPU + Associative Memory Bus)* | 4 regimes + Conflict Gate + Core Isolation + DB Hot-Swap | **STRONGLY VALIDATED** | Conflict AUROC `1.000 / 1.000`. Transplant B: **`100%` atomic recall** (`ppl× ≈ 1.00`), **`CoT-BUS FLIP = 0.625–0.792 / 1.000` (`24/24`!)**. Neg ctrl crashes (`0.167 / 0.333`). |
| **$F_5$** *(Library of Circuits / System-1)* | Separable specialist books + extreme System-1 sparsity | **SPLIT VERDICT** *(Specialist structure YES; dense 90–98% cut NO)* | Subtype Jaccard identical across pretrains (`wF=0.518/0.487`, `wR=0.412/0.393`, `R-vs-F=0.305/0.302`, `R_syll↔R_bool=0.54/0.54`). Real `F5a` diagonal. **Dense-vs-MoE boundary:** 80–98% all-layer pruning collapses dense 0.5B (`ppl× = 863–10654`). |
| **$F_6$** *(Ontology Homomorphism / DAS)* | Taxonomy aligns via low-rank orthogonal rotation $R \in O(d)$ | **STRONGLY VALIDATED** *(causal DAS >> static correlation)* | Static tree-dist Spearman `ρ ≈ −0.096 / −0.060` (weak). **Learned `k=8` DAS at `L18`** (`0.89% / 0.39%` of residual stream) hits **`IIAcc = 1.000 / 1.000`** vs **`0.000 / 0.000`** random! |

---

## 3. Core Visual Evidence

- **Model 1 Atlas & Overlap**: [exp01_atlas_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp01_atlas_qwen25_05b.png) | [exp01_atlas_qwen25_05b_overlap.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp01_atlas_qwen25_05b_overlap.png)
- **Model 1 Formalisms Pareto & F5**: [exp02_pareto_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp02_pareto_qwen25_05b.png) | [exp02_f5_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp02_f5_qwen25_05b.png)
- **Model 1 Transplant & F6 DAS**: [exp03_transplant_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp03_transplant_qwen25_05b.png) | [exp05_ontology_das_qwen25_05b_L18.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp05_ontology_das_qwen25_05b_L18.png)
- **Model 2 Atlas & Overlap**: [exp01_atlas_smollm2_1p7b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp01_atlas_smollm2_1p7b.png) | [exp01_atlas_smollm2_1p7b_overlap.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp01_atlas_smollm2_1p7b_overlap.png)
- **Cross-Pretrain Side-by-Side Comparison**: [exp04_cross_model_comparison.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp04_cross_model_comparison.png)

---

## 4. Key Insights & Honest Limitations

1. **The Late-Layer Readout Phase Transition (`ℓ/L ≈ 0.75–0.92`)**: Both models show an abrupt transition where factual effective rank explodes (`7 → 18.5 / 23.5`) while reasoning stays flat (`5–7`), and frequency-matched firing entropy `H(R) − H(F)` flips violently from negative (`−0.05` to `−0.10`) to positive (`+0.28 / +0.29`). Factual DB specificity peaks at *value readout*, not solely early/mid layers.
2. **Dense vs. Sparse MoE Boundary**: `Cale_Experimentation` deletes 87.5–99.5% of routed neurons on a **35B sparse MoE** because MoEs possess huge non-overlapping specialist capacity. Dense 0.5B–1.7B models are superposition-saturated (`R-vs-F` Jaccard `≈ 0.30`): you get clean specialist diagonals (`F5a`) and `+19.5 pt` contrastive wins over $H_0$, but zero-refit extreme pruning (`80–98%`) collapses fluency (`ppl× > 800×`).
3. **The Knowledge Editing Reasoning Gap — and Its Fix**: Transplanting atomic-only Facts DB cartridges (`T2b_valKL`, zero reasoning rules!) hits **`100%` atomic recall at `ppl× ≈ 1.00`** on both models, yet single-pass latent compositional transfer stays low (`FLIP = 0.208 / 0.167`). Externalizing the 1-step DB read onto the token bus (**`CoT-BUS`**) rockets hot-swap `FLIP` to **`0.625–0.792` (Qwen2.5-0.5B)** and **`1.000` (SmolLM2-1.7B, 24/24)**!
4. **Closed-Form `W_down` Refit Requires Large `N`**: Fitting `W_down` on only `N=48` last-token activations exploded `ppl× = 70–93×`, replicating Cale's overfitting warning.
5. **Reconciling `@shonuudle`'s Pivot**: Both views hold at different granularities — `F` vs `R` cleanly separates (`R-vs-F = 0.302–0.305` vs `within-F = 0.487–0.518`), *and* within `R`, arithmetic separates from the logic cluster (`R_syll ↔ R_bool = 0.54`). So the accurate picture is **Shared Attention Backbone + Multiple Overlapping Circuit Books + Associative Parametric DB**.

---

## 5. `rcore` Operator Library Quick-Start

All operators live in [`rcore/`](file:///home/tadej/workspace/reasoning-core/rcore/) and are verified by [`tests/test_rcore.py`](file:///home/tadej/workspace/reasoning-core/tests/test_rcore.py) (`7/7` passing) and [`scripts/demo_operators.py`](file:///home/tadej/workspace/reasoning-core/scripts/demo_operators.py):

| Operator | Kind | Purpose |
|---|---|---|
| `probe_activation_atlas(model, tok, bench)` | Diagnostic | Full Part (1) geometry, probes, entropy $H_0$ test, Jaccard overlap, & causal scan |
| `score_channels` / `combine_profiles` | Model | Pullback / L2 / Loudness channel scoring & linear/subtractive neuron algebra |
| `carve_core(model, profile, keep_ratio, layers)` | Model | Zero-SGD contrastive channel carving (Attention untouched) |
| `compute_contrastive_subspace` / `erase_db_subspace` | Model | Orthogonal DB subspace erasure `(I − α U Uᵀ) W_down` (avoids `keep_proj` collapse) |
| `build_value_masked_kl_mlp_db` / `transplant_db` | Model | Reversible atomic-only Facts DB cartridges with KL preservation & hot-swap context manager |
| `fit_epistemic_sensor` / `abstain_or_answer` | Text | Linear $U_{\text{DB}}(x)$ detector (`AUROC = 0.994–1.000`) & honest abstention wrapper |
| `compute_mode_steering_vectors` / `steer_generate` | Text | Small-alpha (`±0.12`) smooth knob between parametric DB recall and contextual reasoning |

### Reproduce
```bash
.venv/bin/pytest tests/test_rcore.py -v
.venv/bin/python scripts/demo_operators.py --model Qwen/Qwen2.5-0.5B-Instruct
```

### Detailed Reports
- [docs/01_literature_and_theory.md](file:///home/tadej/workspace/reasoning-core/docs/01_literature_and_theory.md)
- [reports/exp01_baseline_and_atlas.md](file:///home/tadej/workspace/reasoning-core/reports/exp01_baseline_and_atlas.md)
- [reports/exp02_formalisms_comparison.md](file:///home/tadej/workspace/reasoning-core/reports/exp02_formalisms_comparison.md)
- [reports/exp03_core_isolation_and_transplant.md](file:///home/tadej/workspace/reasoning-core/reports/exp03_core_isolation_and_transplant.md)
- [reports/exp04_cross_model_validation.md](file:///home/tadej/workspace/reasoning-core/reports/exp04_cross_model_validation.md)
