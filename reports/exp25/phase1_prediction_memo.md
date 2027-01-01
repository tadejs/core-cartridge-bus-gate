# Experiment 25 — Pre-Registered Phase 1 Prediction Memo (`microsoft/Aion-1.0-Instruct-2.3B`)

- **Written (UTC):** `2026-12-31T01:40:00Z`
- **Phase 1 JSON:** `reports/exp25/exp21_phase1_atlas_aion_1p0_instruct_2p3b.json`
- **Phase 1 JSON SHA-256:** `5c157211529184236672035479be4518b32967c226ced17421682f3f54bd76ce`
- **Phase 1 Backend:** `device=cpu`, `dtype=float32`, `attn_impl=sdpa`, `batch_fixed=16`, `seed=7`, `wall_seconds=4168.51`, **`bad_finite=0`**
- **Phase 2 Status at Time of Writing:** **NOT STARTED** (zero Phase 2 runs, zero Phase 2 `--smoke` runs, zero `reports/exp25/*phase2*` files exist)

---

## 1. Architecture & Hybrid Attention Layout

- **Model:** `microsoft/Aion-1.0-Instruct-2.3B` (`AionInstructForCausalLM`, `trust_remote_code=True`, Nov 2026, MIT)
- **Dimensions:** `L = 28` layers, `d = 2048`, `d_ff = 8192` (SiLU), GQA `24Q / 8KV` (`head_dim = 128`, QK-RMSNorm), `vocab = 200,029`, tied embeddings, `bos = pad = 199999`, `eos = 200020`, `sliding_window = 2048`
- **Full-attention layers (7, YaRN RoPE):** `[2, 3, 4, 9, 13, 15, 16]`
- **Sliding-window layers (21, default RoPE):** `[0, 1, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]`
- **Default Phase 2 write bands (`resolve_depth_bands`):**
  - `early_mid`: `[5, 6, 7, 8, 9]` (`l0 = 5`, `C_pre = 0..5`)
  - `late_mid`: `[18, 19, 20, 21, 22]` (`l0 = 18`, `C_pre = 0..18`)
  - `deep_late`: `[23, 24, 25, 26, 27]` (`l0 = 23`, `C_pre = 0..23`)
- **Cross-attention mover layer (peak `ent -> last` max-head):** `L17` (sliding-window layer, immediately after the final full-attention layer `L16`)
- **Disjoint `CAL_NULL` alias pairs:** `48`

---

## 2. Phase 1 Summary Peaks & Late-Region Diagnostics

### 2.1 Global Summary Peaks
- `peak r_eff`: **`144.86`** at `L4` (full attention); final layer `L27` `r_eff = 81.39` (`56.2%` of peak)
- `best_k_ent_mean_all_tok`: `L3` (`0.9980`)
- `best_k_abtt3_cm`: `L6` (`0.9972`)
- `best_k_abtt3_alias_joint`: `L8` (`abtt3 = 0.995`, `cal_null_self_alias_auc = 0.578`)
- `late_ref_layer` (`L20`, `frac_depth = 0.741`): `ent_mean = 0.6260`, `ABTT-3+cm = 0.9687` (`+0.3427` gap), `ZCA+cm = 0.9728`, `jl64 = 0.938`, `sign_1bit = 0.965`, `r_eff = 95.68` (`66.0%`), `Aniso = 0.6713`, `LocAcc(abtt_3) = 0.9833`
- `best_g_last`: `L11` (`pool5_auroc = 0.9852`, `pool5_block = 0.5889`, `prose_block = 0.806`, `dz_tmpl = 3.76`)
- `best_g_mean`: `L3` (`pool5_auroc = 0.9957`, `pool5_block = 0.5778`, `prose_block = 1.000`, `dz_tmpl = 2.39`)
- `causal_gap_layers`: `3` (`best_g_last - best_k_abtt3_alias_joint = 11 - 8`)

### 2.2 Late Write Region (`frac_depth ∈ [0.65, 0.90]`, Layers `L18–L24`)

| Layer | Type | Depth | `ent_m` | `ABTT-3+cm` | `ZCA+cm` | Gap | `jl64` | `bit1` | `r_eff` (`%peak`) | `Aniso` | `LocAcc(em)` | `LocAcc(ab3)` | `g_last` P5 (`dz`) | `g_mean` P5 (`dz`) | `eta_last` | `ll_old` | `ll_cf` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 18 | SLID | 0.667 | 0.701 | 0.981 | 0.984 | +0.280 | 0.959 | 0.981 | 100.14 (69.1%) | 0.710 | 0.515 | 0.757 | 0.969 (1.48) | 0.966 (2.95) | 0.912 | 0.002 | 0.005 |
| 19 | SLID | 0.704 | 0.667 | 0.975 | 0.977 | +0.308 | 0.952 | 0.975 | 98.90 (68.3%) | 0.697 | 0.450 | 0.907 | 0.969 (1.47) | 0.967 (2.70) | 0.924 | 0.006 | 0.016 |
| 20 | SLID | 0.741 | 0.626 | 0.969 | 0.973 | +0.343 | 0.938 | 0.965 | 95.68 (66.0%) | 0.671 | 0.343 | 0.983 | 0.973 (1.35) | 0.952 (2.27) | 0.928 | 0.032 | 0.037 |
| 21 | SLID | 0.778 | 0.616 | 0.958 | 0.967 | +0.342 | 0.904 | 0.960 | 93.08 (64.3%) | 0.648 | 0.343 | 0.578 | 0.958 (1.16) | 0.947 (2.13) | 0.965 | 0.047 | 0.055 |
| 22 | SLID | 0.815 | 0.623 | 0.949 | 0.957 | +0.326 | 0.910 | 0.949 | 90.63 (62.6%) | 0.659 | 0.346 | 0.603 | 0.958 (1.13) | 0.946 (2.05) | 0.968 | 0.057 | 0.083 |
| 23 | SLID | 0.852 | 0.620 | 0.938 | 0.944 | +0.318 | 0.913 | 0.938 | 89.61 (61.9%) | 0.661 | 0.343 | 0.668 | 0.959 (1.05) | 0.949 (2.23) | 0.969 | 0.077 | 0.083 |
| 24 | SLID | 0.889 | 0.615 | 0.934 | 0.944 | +0.319 | 0.904 | 0.933 | 87.90 (60.7%) | 0.659 | 0.314 | 0.886 | 0.966 (1.05) | 0.947 (2.42) | 0.976 | 0.121 | 0.117 |
| **Mean** | — | — | **0.638** | **0.958** | **0.964** | **+0.320** | **0.926** | **0.957** | **93.71 (64.7%)** | **0.672** | **0.379** | **0.769** | **0.965 (1.24)** | **0.953 (2.39)** | **0.949** | — | — |

### 2.3 Cross-Family Phase 1 Comparison (`L` Late Region `0.65–0.90`)

| Model | `L` | Peak `r_eff` | Late `r_eff / peak` | Late `Aniso` | Late `LocAcc(ab3)` | Late `ent_m` | Late `ABTT-3+cm` | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Llama-3.2-1B` | 16 | 153.8 | 0.745 | 0.262 | 0.973 | 0.950 | 0.985 | +0.035 |
| `SmolLM2-1.7B` | 24 | 151.6 | 0.615 | 0.399 | 0.915 | 0.751 | 0.948 | +0.196 |
| **`Aion-1.0-2.3B`** | **28** | **144.9** | **0.647** | **0.672** | **0.769** | **0.638** | **0.958** | **+0.320** |
| `Qwen2.5-0.5B` | 24 | 135.8 | 0.488 | 0.637 | 0.664 | 0.614 | 0.916 | +0.302 |
| `Qwen2.5-1.5B` | 28 | 144.9 | 0.513 | 0.555 | 0.557 | 0.559 | 0.908 | +0.349 |
| `Qwen2.5-3B` | 36 | 147.1 | 0.530 | 0.529 | 0.466 | 0.570 | 0.909 | +0.339 |

*Notable structural difference:* Aion-1.0 starts with **very high early anisotropy** (`0.881` at L0, decreasing to `0.648–0.710` in L18–L27) and low `rho1` (`0.035` early → `0.127` late), while preserving higher late `r_eff` (`64.7%` of peak) and stronger late `ABTT-3+cm` (`0.958`) than all three `Qwen2.5` models (`0.488–0.530`, `0.908–0.916`).

---

## 3. Hybrid Attention Diagnostic: Full-Attention (`7`) vs. Sliding-Window (`21`)

All 7 full-attention layers sit in the first 60% of the network (`[2, 3, 4, 9, 13, 15, 16]`); layers `17–27` are **100% sliding-window**. Therefore, raw Mann-Whitney tests confound attention type with depth. We report (i) raw comparison, (ii) depth-controlled linear OLS residuals across all 28 layers, (iii) depth-controlled residuals restricted to the overlapping span `L1–L17` (avoiding extrapolation), and (iv) local delta vs. the mean of the nearest left/right sliding-window neighbors:

| Metric | Full Mean | Slid Mean | Raw `p` | Resid `L0–27` `p` | Resid `L1–17` `p` | Local Neighbor Δ (mean / med) |
|---|---:|---:|---:|---:|---:|---:|
| `r_eff` | 120.79 | 107.75 | 0.1400 | 0.5329 | 0.8125 | `-1.18 / -1.79` |
| `Aniso` | 0.819 | 0.756 | 0.2721 | 0.7955 | 0.4173 | `-0.006 / +0.002` |
| `LocAcc(abtt_3)` | 0.985 | 0.855 | 0.0928 | 0.2721 | 0.9623 | `+0.014 / +0.002` |
| `LocAcc(ent_mean)` | 0.932 | 0.655 | 0.0434 | 0.2282 | 0.8125 | `+0.018 / +0.004` |
| `ABTT-3+cm` | 0.988 | 0.969 | 0.1553 | 0.7955 | 0.6691 | `+0.000 / +0.001` |
| `ent_mean` | 0.952 | 0.796 | 0.0479 | 0.2282 | 0.9623 | `+0.010 / +0.003` |
| `gap` | 0.035 | 0.173 | 0.0418 | 0.2081 | 0.9623 | `-0.010 / -0.002` |
| **`dz_tmpl` (`g_last`)** | **5.967** | **2.967** | **0.0271** | **0.4664** | **0.0431** | **`+1.46 / +0.15`** |
| `g_last` P5 AUROC | 0.906 | 0.948 | 0.0633 | 0.9175 | 0.2698 | `-0.019 / -0.005` |
| `g_mean` P5 AUROC | 0.974 | 0.962 | 0.1175 | 0.6781 | 0.5362 | `+0.000 / +0.001` |
| `dz_tmpl` (`g_mean`) | 2.544 | 2.510 | 0.7166 | 0.7166 | 1.0000 | `-0.064 / -0.054` |
| `eta_last_scaled` | 0.575 | 0.769 | 0.0846 | 0.1717 | 0.0878 | `-0.018 / -0.014` |

**H1 sub-question verdict:** On key-geometry metrics (`r_eff`, `Aniso`, `LocAcc`, `ABTT-3+cm`, `ent_mean`), **full-attention vs. sliding-window layers show NO significant step change after controlling for depth** (all `L1–17` residual `p >= 0.417`; local neighbor deltas near zero) — the raw differences (`ent_mean p=0.048`, `loc_em p=0.043`, `gap p=0.042`) are driven by depth placement (all full layers sit in `L2–L16`). The **one notable exception** is **`g_last` cross-template drift `dz_tmpl`**, which spikes at full-attention layers `L2` (`12.32`, `+6.14` vs neighbors), `L3` (`8.89`, `+2.71`), and `L9` (`6.42`, `+2.11`), yielding `L1–17` depth-controlled `p = 0.0431` (full resid `+0.922` vs sliding `-0.645`). In practice, because `sliding_window = 2048 >> T` (`T <= 128`), sliding vs. full attention differs primarily by YaRN vs. default RoPE and learned layer roles rather than context truncation on short QA prompts.

---

## 4. Pre-Decision Rule Evaluation (§1.3) & Committed Regime

Evaluating §1.3 criteria on the late region (`L18–L24`, `frac_depth ∈ [0.65, 0.90]`):

| Regime | Rule Criteria | Aion-1.0 Mean `L18–L24` | Exact Pass/Fail |
|---|---|---|---|
| `RANK_PRESERVING` | `r_pct >= 0.70`, `Aniso <= 0.35`, `LocAcc(ab3) >= 0.90`, `ent_m >= 0.90` | `0.647`, `0.672`, `0.769`, `0.638` | `False, False, False, False` (**NO**) |
| `COLLAPSE_WITH_SINKS` | `gap >= 0.15` **AND** (`r_pct < 0.60` **OR** `LocAcc(ab3) < 0.75`) | `gap=+0.320`, `r_pct=0.647`, `LocAcc(ab3)=0.769` | `True AND (False OR False)` (**NO on mean; YES on `L21–L23`**) |
| `MIXED_MODERATE` | `gap >= 0.15`, `0.50 <= r_pct <= 0.70`, `LocAcc(ab3) >= 0.80` | `gap=+0.320`, `r_pct=0.647`, `LocAcc(ab3)=0.769` | `True, True, False` (**NO by `-0.031` on `LocAcc`**) |

**Boundary Disclosure (Important Protocol Finding):** Aion-1.0's mean late `LocAcc(ab3) = 0.769` (median `0.757`) falls directly inside the unspecified `[0.75, 0.80)` gap between `COLLAPSE_WITH_SINKS` (`< 0.75`) and `MIXED_MODERATE` (`>= 0.80`). Per-layer breakdown in `L18–L24`:
- `L19, L20, L24` (3/7 layers) strictly match `MIXED_MODERATE` (`LocAcc = 0.907, 0.983, 0.886`).
- `L21, L22, L23` (3/7 layers) strictly match `COLLAPSE_WITH_SINKS` (`LocAcc = 0.578, 0.603, 0.668`).
- `L18` (1/7 layers) sits in the dead zone (`LocAcc = 0.757`).

### Committed Primary Regime Prediction (Single Unambiguous Assignment)
> **Predicted Regime: `MIXED_MODERATE`** *(borderline with `COLLAPSE_WITH_SINKS` in `deep_late` `L23–L27`, where `l0 = 23` has `LocAcc(ab3) = 0.668 < 0.75` and `L25–L27` drop to `0.588–0.617` and `r_pct = 56.2–60.1%`)*

**Rationale for choosing `MIXED_MODERATE` over `COLLAPSE_WITH_SINKS`:** `r_eff / peak = 0.647` is cleanly inside `[0.50, 0.70]` (far closer to `SmolLM2-1.7B`'s `0.615` than to `Qwen2.5`'s `0.488–0.530`), and late `ABTT-3+cm` (`0.958`) / `jl64` (`0.926`) remain much higher than Qwen (`0.908–0.916`). We will score **H2 strictly against `MIXED_MODERATE`** and transparently note the `deep_late` (`L23`) `COLLAPSE_WITH_SINKS` boundary in Lab Report 10.

---

## 5. Pre-Registered Phase 2 Predictions & Falsifiers

1. **Expected `H2` outcome (strictly for `MIXED_MODERATE`):**
   - `k = 2–4` (`JointTapGate-k2` and `DynamicDepthRouter-Margin`) will **beat BOTH `Pinned-Upgraded-1Pass` AND `k = 1` (`CAL-Select-k1` / `JointTapGate-k1`)** on `min(OOD, Pool5)` AUROC across `late_mid` and `deep_late` (and at least match/exceed at `early_mid`).
   - Discrete `k = 1` (`CAL-Select-k1`) may show brittleness or smaller gains relative to `k = 2–4` (mirroring `SmolLM2-1.7B` in `exp21`), particularly at `early_mid` (`l0 = 5`, where `g_last` `dz_tmpl` is high at `5.76–12.32`) and `deep_late` (`l0 = 23`, where `LocAcc(ab3) = 0.668`).
   - Because `l0 = 18` still has `ABTT-3+cm = 0.981` and `jl64 = 0.959`, **`Pinned-Upgraded-1Pass` at `late_mid` may stay moderately strong** (higher than Qwen's `<0.80` collapse), whereas `deep_late` (`l0 = 23`, `jl64 = 0.913`, `LocAcc = 0.668`) is predicted to show the steepest late `Pinned-Upgraded-1Pass` degradation.
2. **Predicted Tap Placement Ranges (from Phase 1 `C_pre(L_write)`):**
   - **`early_mid` (`l0 = 5`):** `l_key ∈ {3, 4, 5}` (`jl64 = 0.996–0.997`), `l_rel ∈ {1..5}` (favoring `content_mean` pooling at `L1–L3`, `p5 = 0.994–0.996`, `dz = 2.26–2.40`, over `t_last` `dz = 5.76–12.32`).
   - **`late_mid` (`l0 = 18`):** `l_key ∈ {5, 6, 7, 8}` (`jl64 = 0.982–0.996`, `cal_null_alias_auc = 0.526–0.578`), `l_rel ∈ {14..18}` for `t_last` (`p5 = 0.948–0.969`, `dz = 1.48–3.00`) or `{1, 3}` for `content_mean` (`p5 = 0.994–0.996`).
   - **`deep_late` (`l0 = 23`):** `l_key ∈ {5, 6, 7, 8}` (same early peak!), `l_rel ∈ {18..23}` for `t_last` (`p5 = 0.958–0.973`, `dz = 1.05–1.48`) or `{1, 3}` for `content_mean`.
3. **Expected `H3` outcome (single-default robustness):**
   - `DynamicDepthRouter-Margin` (`k = 4`) and `JointTapGate-k2` both achieve `min(OOD, Pool5) >= 0.90` across all healthy write bands (`IN_EM > 0.20`) with **zero** model-specific tuning (`content_mask + ABTT-3 + jl64_fp16`).
4. **Expected `H4` outcome (strict runtime contract):**
   - `max_abs_causal_u_diff == 0.0`, `max_abs_restore_diff == 0.0`, `disjoint_cal_audit.all_clean == True` (`48` pairs), `nan_grad_skips == 0`, live KV-cache parity `1.000` (`24/24`).
5. **Falsifiers (reported honestly if observed):**
   - `DynamicDepthRouter-Margin` (`k = 4`) or `JointTapGate-k2` drops below `0.85` `min(OOD, Pool5)` at any healthy band (`IN_EM > 0.20`).
   - `k = 2–4` fails to beat both `Pinned-Upgraded-1Pass` and `k = 1` on `min(OOD, Pool5)` (`H2` falsified under `MIXED_MODERATE`).
   - Causal parity or KV-cache latch breaks on hybrid sliding-window + full-attention layers.
