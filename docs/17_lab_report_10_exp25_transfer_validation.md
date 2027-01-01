# Lab Report 10 — Reusable Tap Profiling & Transfer Validation (`exp25`: `microsoft/Aion-1.0-Instruct-2.3B`)

**Track:** [12_FUTURE_RESEARCH_DIRECTIONS.md](file:///home/tadej/workspace/reasoning-core/docs/12_FUTURE_RESEARCH_DIRECTIONS.md) §6 (follow-up transfer validation to `exp21`)  
**Pre-Registration Spec:** [16_exp25_profiling_and_transfer_handover.md](file:///home/tadej/workspace/reasoning-core/docs/16_exp25_profiling_and_transfer_handover.md)  
**Date:** 2026-12-31  
**Status:** Complete & independently re-audited (Steps 0, 1, 1.5, 2, 3 + pure CPU `fp32` rescore & stratified `n=72` recall-gate verification; single cartridge seed `s7`, 2-frame `exp21`-parity recipe)  
**Numbering Note:** Lab Report numbering collided with parallel workstream `exp24` ([16_lab_report_10_cross_model_transfer.md](file:///home/tadej/workspace/reasoning-core/docs/16_lab_report_10_cross_model_transfer.md)); this report lives at `docs/17_lab_report_10_exp25_transfer_validation.md` per the `exp25` handover plan.

**Companion Artifacts:**
- Pre-registered Phase 1 prediction memo (**unmodified**, frozen ~9.5 h before Phase 2 launched): [phase1_prediction_memo.md](file:///home/tadej/workspace/reasoning-core/reports/exp25/phase1_prediction_memo.md) (SHA-256: `9003dd738dc68edc3daa86335594b50908ac8a81ca0db5a6a2730ab64ba02263`)
- Phase 1 Atlas JSON (`cpu`, `float32`, `sdpa`, `bad_finite=0`): [exp21_phase1_atlas_aion_1p0_instruct_2p3b.json](file:///home/tadej/workspace/reasoning-core/reports/exp25/exp21_phase1_atlas_aion_1p0_instruct_2p3b.json) (SHA-256: `5c157211529184236672035479be4518b32967c226ced17421682f3f54bd76ce`)
- Original GPU `fp16` Phase 2 JSON (**unmodified**, `cuda` GPU 1 `gfx1030`, `float16`, `sdpa`, `bad_finite=7*`): [exp21_phase2_gates_aion_1p0_instruct_2p3b.json](file:///home/tadej/workspace/reasoning-core/reports/exp25/exp21_phase2_gates_aion_1p0_instruct_2p3b.json) (SHA-256: `8b56eab561303b3585e27b739c4f399749aba9991dea4a8abe16c9aa0744eb3b`)
- **Primary Pure-CPU `fp32` Phase 2 Rescore JSON** (routed `DynamicDepthRouter-Margin` `CAL_THRESH` fix, `n_boot=10,000` CIs on all 5 decoupled methods, stratified `n=72` recall-gate check, **`bad_finite=0`**): [exp25_phase2_fp32_rescore.json](file:///home/tadej/workspace/reasoning-core/reports/exp25/exp25_phase2_fp32_rescore.json) (SHA-256: `0ceea7cc98ef32cbc9aca0fafde0e206cb262ce0e39f346624475c0d340cece8`)
- Stratified CPU `fp32` cartridge-health audit (`n=72` `IN_DB`, `n=24` `alias`, `n=24` `old_world`, `n=12` prose, `n=60` `pool5_dkl`, **`bad_finite=0`**): [fp32_cartridge_health_audit.json](file:///home/tadej/workspace/reasoning-core/reports/exp25/fp32_cartridge_health_audit.json) (SHA-256: `40782466736bf76dbcb087e050bfcff7401f8655f83479ab54f6d9dcd6febffe`)
- Automated analysis summary (all 13 methods + `*_cal` + H2/H3 checks): [exp25_analysis_summary.md](file:///home/tadej/workspace/reasoning-core/reports/exp25/exp25_analysis_summary.md)
- Main figure: [exp25_aion_2p3b_transfer.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp25_aion_2p3b_transfer.png)
- Code & tests: [tap_gate.py](file:///home/tadej/workspace/reasoning-core/ccbg/tap_gate.py), [run_exp21_phase1_atlas.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp21_phase1_atlas.py), [run_exp21_phase2_tap_gates.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp21_phase2_tap_gates.py), [audit_exp25_fp32_health.py](file:///home/tadej/workspace/reasoning-core/scripts/audit_exp25_fp32_health.py), [analyze_exp25_transfer.py](file:///home/tadej/workspace/reasoning-core/scripts/analyze_exp25_transfer.py), [test_tap_gate.py](file:///home/tadej/workspace/reasoning-core/tests/test_tap_gate.py)

![Exp 25 Transfer Validation on microsoft/Aion-1.0-Instruct-2.3B](../reports/figures/exp25_aion_2p3b_transfer.png)

---

## Executive Summary & Pre-Registered Scorecard (H1–H4)

Experiment 25 (`exp25`) tests whether CCBG's reusable Phase 1 profiling protocol and decoupled causal tap gates (`exp21`, [15_lab_report_09_decoupled_causal_tap_depths.md](file:///home/tadej/workspace/reasoning-core/docs/15_lab_report_09_decoupled_causal_tap_depths.md)) transfer **zero-tuning** to an unseen Q4 2026 sub-8B architecture: **`microsoft/Aion-1.0-Instruct-2.3B`** (Nov 18, 2026, MIT, 28 layers, `d=2048`, `d_ff=8192`, GQA 24Q/8KV, QK-RMSNorm, `vocab=200,029`, hybrid **21 sliding-window `W=2048` + 7 full-attention `[2, 3, 4, 9, 13, 15, 16]`** layers).

Before any Phase 2 run existed, [phase1_prediction_memo.md](file:///home/tadej/workspace/reasoning-core/reports/exp25/phase1_prediction_memo.md) committed a single unambiguous primary §1.3 regime prediction: **`MIXED_MODERATE`** (disclosing that mean late `LocAcc(abtt_3) = 0.769` fell in the unspecified `[0.75, 0.80)` gap between `COLLAPSE_WITH_SINKS` `< 0.75` and `MIXED_MODERATE` `>= 0.80`, with `L21–L23` / `deep_late` `l0=23` strictly inside `COLLAPSE_WITH_SINKS`).

An independent **Carbon (`Gemini Carbon (High)`) red-team audit** caught 3 blocking analytical/code defects in our initial report draft (excluded `Coupled-Best-1Pass` in H2, H3 goalpost drift, unrouted `DynamicDepthRouter-Margin` `CAL_THRESH`, short-circuited `DECOUPLED_WIN` `-0.025` recall gate on compressed GPU `fp16` EM, apples-to-oranges `fp16` prefill claim, and overclaimed `p=0.0431` `dz_tmpl` p-value). **All fixes are implemented, re-run in pure CPU `float32` (`bad_finite=0`), and reported strictly below.**

| Hypothesis | Pre-Registered Criterion (Exact) | Result (Pure CPU `fp32` Rescore Primary; Original GPU `fp16` Noted) | Verdict |
|---|---|---|---|
| **H1 (Atlas Diagnostics Generalize)** | Clean Phase 1 profile (`bad_finite=0`) diagnoses late-layer `s_key` collapse vs. rank preservation and answers the hybrid full-vs-sliding question. | `bad_finite=0`; predicted `Pinned-Stock` late collapse (`min AUROC = 0.596–0.649`), rescued by `ABTT-3+cm` (`Pinned-Upgraded-1Pass` late **OOD AUROC** `0.866–0.975`; **`min(OOD, Pool5)` `0.866–0.924`**). Controlling for depth over `L1–L17`, full vs. sliding layers show **no significant key-geometry step change** (`p >= 0.417`). The lone nominal `p < 0.05` (`g_last` `dz_tmpl`, linear `L1–L17` `p = 0.0431`) is **non-significant after multiple-testing (`BH-FDR/Holm p = 0.517`) or nonlinear-depth control (`quadratic L1–L17 p = 0.1088`, `L0–27 p = 0.4664`, neighbor Wilcoxon `p = 0.4688`)**. | **PASS** *(hybrid `dz_tmpl` downgraded to exploratory)* |
| **H2 (Regime Prediction: `MIXED_MODERATE`)** | Strictly against `MIXED_MODERATE`: `k=2–4` (`JointTapGate-k2`, `DynamicDepthRouter-Margin`; also reporting exploratory `CAL-Select-k2`) beats **ALL `k=1` baselines including `Coupled-Best-1Pass`** (`max(Pin-Up, Coupled, CAL-k1, Joint-k1)`) on `min(OOD, Pool5)`. | **Including `Coupled-Best-1Pass` (`0.9556` on `dedup_fp16`!):** `CAL-k2` & `DynRtr-k4` beat all `k=1` baselines in **`5/9` cells** (`early_mid` across all 3 modes + `late_mid`/`deep_late` on `sign_1bit`; **`4/6`** on `dedup_fp16` + `sign_1bit`, **not** `6/6`). On `dedup_fp16` `late_mid`/`deep_late`, **`Coupled-Best-1Pass` (`0.9556`, `740 KB`)** beats every `k=2–4` decoupled method. On `jl64_fp16`, `early_mid` favors `DynRtr-k4` (`+0.0229`, CI `[+0.0033, +0.0377]` vs `CAL-k1`), while `late_mid`/`deep_late` tie/favor `CAL-k1` (`0.9444`). **`JointTapGate-k2` beat all `k=1` in `0/9` cells.** | **PARTIAL / MIXED** *(falsified for `JointTapGate-k2` 0/9, `dedup_fp16` late bands where `Coupled` wins, and `jl64_fp16` late bands where `k=1` wins)* |
| **H3 (Single-Default Transfer `>= 0.90` on `jl64_fp16`)** | **Literal pre-registered pair:** `DynamicDepthRouter-Margin (k=4)` **AND** `JointTapGate-k2` both reach `min(OOD, Pool5) >= 0.90` across all 3 bands (falsifier: `< 0.85`). | **Original GPU `fp16` run:** `DynRtr-k4` `min = 0.9377` (**PASS**), `JointTapGate-k2` `min = 0.8998` (**BORDERLINE MISS `-0.0002`**) → literal conjunction **`1/2` (FALSE)**. **Pure CPU `fp32` rescore:** `DynRtr-k4` `min = 0.9375` (**PASS**), `JointTapGate-k2` `min = 0.9009` (**PASS `+0.0009`**; `0.9009/0.9107/0.9123`) → literal conjunction **`2/2` (TRUE)**, falsifier-safe (`>= 0.85`) in both. *Exploratory:* `CAL-k1` `min = 0.9444`, `CAL-k2` `min = 0.9368` (`fp32`). | **BORDERLINE: `1/2` (orig `fp16`) / `2/2` (`fp32` rescore)** *(zero falsifiers triggered)* |
| **H4 (Runtime & Integrity Contract)** | `bad_finite == 0`, `disjoint_cal_audit.all_clean == True` (`48` pairs), `causal_u == 0.0`, `restore == 0.0`, `nan_grad_skips == 0`, live KV-cache parity `1.000` (`24/24`). | **100% pass** on `causal_u=0.0`, `restore=0.0` (`fp16` & `fp32`), `disjoint_cal_audit={'all_clean': True, 'n_cal_null_alias_pairs': 48}`, `nan_grad_skips=0`, `erank=2.65–3.11 <= 4.0`, `cos_in_fp32=[0.6907, 0.9751]`, live KV-cache parity **`1.000` (`24/24`, `max_g_diff=0.0`)**, and **`bad_finite == 0`** on both CPU `fp32` artifacts (`fp32_cartridge_health_audit.json`, `exp25_phase2_fp32_rescore.json`). Original GPU `fp16` artifact retained intact (`bad_finite=7`, batched `generate()` overflow). | **PASS** *(pure-`fp32` rescore `bad_finite=0`; orig GPU `fp16` caveat preserved)* |

> **Bottom Line:** CCBG's zero-tuning Phase 1 profiling protocol and decoupled causal tap gates transfer cleanly to an unseen Q4 2026 QK-RMSNorm/YaRN hybrid architecture (`Aion-1.0-Instruct-2.3B`), accurately predicting late `Pinned-Stock` collapse and `ABTT-3+cm` rescue while confirming flat key geometry across full vs. sliding layers (`p >= 0.417`). Practically, compact `k=1` **`CAL-Select-k1`** (`42.5 KB`, `min AUROC = 0.9444–0.9493` on `jl64_fp16`) is the strongest default for late/deep bands (with **`DynamicDepthRouter-Margin`** best for a cross-band/cross-mode floor and **`Coupled-Best-1Pass`** still winning uncompressed `dedup_fp16` late bands), while **`JointTapGate`** should not be deployed until `fit_joint_tap_gate_rel` is fixed. However, high AUROC is not zero-cost: clean `fp32` `IN_EM` reveals a `-1.4` to `-4.2 pp` recall/alias trade-off, `_cal_taus` leaves `pool5_block_cal = 0.417–0.433` on `early_mid`/`late_mid`, and ROCm `gfx1030` `fp16` `generate()` silently collapses EM—making `fp32` generation/PPL evaluation and calibration fixes mandatory before production.

---

## 1. Target Model Architecture & Step 0 Preflight

- **Model:** `microsoft/Aion-1.0-Instruct-2.3B` (`AionInstructForCausalLM`, Nov 2026, MIT, `auto_map` custom code requiring `trust_remote_code=True`).
- **Dimensions:** `L = 28`, `d = 2048`, `d_ff = 8192` (SiLU `gate_proj/up_proj/down_proj`), GQA `24Q / 8KV` (`head_dim = 128`, per-head `q_norm` / `k_norm` RMSNorm), `vocab = 200,029` (tied embeddings), `bos = pad = 199999`, `eos = 200020`, `sliding_window = 2048`, native checkpoint dtype `bfloat16`.
- **Hybrid Attention Layout:** Full-attention (7, YaRN RoPE): `[2, 3, 4, 9, 13, 15, 16]`; sliding-window (21, default RoPE): `[0, 1, 5, 6, 7, 8, 10, 11, 12, 14, 17–27]`.
- **Write Bands (`resolve_depth_bands`, `L=28`):** `early_mid=[5..9]` (`l0=5`), `late_mid=[18..22]` (`l0=18`), `deep_late=[23..27]` (`l0=23`).
- **Compatibility & Router Fixes:** Added backwards-compatible `--trust-remote-code` in [run_exp21_phase1_atlas.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp21_phase1_atlas.py) and [run_exp21_phase2_tap_gates.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp21_phase2_tap_gates.py); refactored `DynamicDepthRouterMargin` ([tap_gate.py](file:///home/tadej/workspace/reasoning-core/ccbg/tap_gate.py)) with separable `route_rel` / `route_key` to fix unrouted `CAL_THRESH` calibration (`run_exp21_phase2_tap_gates.py`); expanded paired `n_boot = 10,000` bootstrap CIs to all 5 decoupled methods (`vs Pin-Up`, `vs Coupled`, `k=2–4 vs CAL-k1`); hardened [test_tap_gate.py](file:///home/tadej/workspace/reasoning-core/tests/test_tap_gate.py) with YaRN `attention_scaling=1.28` + `float16` parity and `test_dynamic_depth_router_separable_route_rel_key`. **`17/17` tests pass.**
- **Compute Choice:** GCP had `GPUS_ALL_REGIONS=0` and `PREEMPTIBLE_CPUS=0` and pinned `torch==2.6.0` (incompatible with Aion's `transformers 5.x`). Local `.venv/bin/python` (`torch 2.14.1+rocm7.2`, `transformers 5.27.1`) ran Phase 1 on CPU `fp32` (`4168.51s`), original Phase 2 on GPU 1 (`RX 6800 XT`, `fp16`, `sdpa`, `3069.69s`), and the clean stratified audit + Phase 2 rescore on CPU `fp32` (`5624.38s` + `6625.68s`).

---

## 2. Phase 1 Frozen Atlas, `[0.75, 0.80)` Rule Boundary & Hybrid Diagnostic

All predictions were frozen in [phase1_prediction_memo.md](file:///home/tadej/workspace/reasoning-core/reports/exp25/phase1_prediction_memo.md) **~9.5 h before Phase 2 started**:

- **Global Peaks:** `peak r_eff = 144.86` at `L4` (final `L27`: `81.39`, `56.2%`); cross-attention mover **`L17`** (sliding-window, right after final full layer `L16`); `best_k_ent_mean_all_tok = L3 (0.9980)`; `best_k_abtt3_cm = L6 (0.9972)`; `best_k_abtt3_alias_joint = L8`; `best_g_last = L11 (P5=0.9852, dz=3.76)`; `best_g_mean = L3 (P5=0.9957, dz=2.39)`; `causal_gap_layers = 3`.
- **Late Write Region (`L18–L24`):** mean `ent_mean = 0.638`, `ABTT-3+cm = 0.958`, `ZCA+cm = 0.964`, `gap = +0.320` (`0.31947`), `jl64 = 0.926`, `sign_1bit = 0.957`, `r_eff/peak = 0.647` (`93.71`), `Aniso = 0.672`, `LocAcc(abtt_3) = 0.769` (dead zone `[0.75, 0.80)` between `COLLAPSE_WITH_SINKS` `< 0.75` and `MIXED_MODERATE` `>= 0.80`). Per-layer: `L19/L20/L24` match `MIXED_MODERATE`, `L21/L22/L23` match `COLLAPSE_WITH_SINKS`, `L18 = 0.757`.
- **Hybrid Full-Attention (`7`) vs. Sliding-Window (`21`) Diagnostic (Depth-Controlled `L1–L17`):**
  - **Key geometry is flat:** `r_eff p=0.8125`, `Aniso p=0.4173`, `LocAcc(abtt_3) p=0.9623`, `LocAcc(ent_mean) p=0.8125`, `ABTT-3+cm p=0.6691`, `ent_mean p=0.9623`, `gap p=0.9623`.
  - **Exploratory `g_last` `dz_tmpl` spikes (downgraded per Carbon audit):** Linear OLS residuals on `L1–L17` yielded nominal `p = 0.0431` (driven by early spikes at `L2=12.32`, `L3=8.89`, `L9=6.42`), **but this is the sole nominal `p < 0.05` across 12 tested metrics (`BH-FDR / Holm-Bonferroni adjusted p = 0.517`, non-significant)**, and drops to non-significance under **quadratic `L1–L17` detrending (`p = 0.1088`)**, **`L0–27` linear detrending (`p = 0.4664`)**, and a **1-sample Wilcoxon test on the 7 local neighbor deltas (`+6.14, +2.71, -0.42, +2.11, -0.18, +0.15, -0.30`; `3/7` negative, median `+0.146`, `p = 0.4688`)**.

---

## 3. Phase 2 Transfer Validation Results (Pure CPU `fp32` Rescore Primary, `seed=7`, `bad_finite=0`)

### 3.1 Summary Matrix — ALL Key Methods (`min(OOD, Pool5)` AUROC, Full 720-Prompt Bank)

*(Full 13-method tables including `Pinned-Cos-1Pass`, `Pinned-Upgraded-Mean-1Pass`, `PostWrite-Late-g_rel`, `In@cal`, `OOD@cal`, `P5@cal`, `Pr@cal`, `OOD@90`, `P5@90`, `Pr@90`, `PPLx@90`, and exact taps are in [exp25_analysis_summary.md](file:///home/tadej/workspace/reasoning-core/reports/exp25/exp25_analysis_summary.md).)*

| Band (`l0`) | Mode | `Pin-Stock` | `Pin-Up` | `Coupled` (`k=1`) | `Uniform` | `CAL-k1` | `CAL-k2` | `Joint-k1` | `Joint-k2` | `DynRtr-k4` | `Oracle` | `H2` (`CAL-k2` & `DynRtr` > **ALL `k=1`**) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `early_mid` (`5`) | `dedup_fp16` | 0.9314 | 0.9306 | 0.9556 | 0.7889 | 0.9328 | **0.9575** | 0.9060 | 0.9024 | **0.9758** | 0.9698 | **YES** |
| `late_mid` (`18`) | `dedup_fp16` | 0.6257 | 0.9093 | **0.9556** | 0.9185 | 0.8868 | 0.9414 | 0.8844 | 0.9097 | 0.9452 | 0.9726 | **NO** (`Coupled` wins, `740 KB`) |
| `deep_late` (`23`) | `dedup_fp16` | 0.5960 | 0.9243 | **0.9556** | 0.9298 | 0.8868 | 0.9483 | 0.8863 | 0.9122 | 0.9503 | 0.9726 | **NO** (`Coupled` wins, `740 KB`) |
| `early_mid` (`5`) | **`jl64_fp16`** | 0.9325 | 0.9186 | 0.9493 | 0.7838 | 0.9493 | **0.9590** | 0.9144 | 0.9009 | **0.9721** | 0.9699 | **YES** |
| `late_mid` (`18`) | **`jl64_fp16`** | 0.6491 | 0.8742 | 0.8742 | 0.9025 | **0.9444** | 0.9368 | 0.9140 | 0.9107 | 0.9375 | 0.9759 | **NO** (`CAL-k1` wins) |
| `deep_late` (`23`) | **`jl64_fp16`** | 0.6121 | 0.8662 | 0.8742 | 0.9160 | **0.9444** | **0.9444** | 0.9154 | 0.9123 | 0.9439 | 0.9759 | **NO** (`CAL-k1` ties `CAL-k2`) |
| `early_mid` (`5`) | `sign_1bit` | 0.9276 | 0.9275 | 0.9275 | 0.7914 | 0.9291 | **0.9484** | 0.9037 | 0.8949 | **0.9631** | 0.9680 | **YES** |
| `late_mid` (`18`) | `sign_1bit` | 0.6227 | 0.9059 | 0.9275 | 0.9177 | 0.9245 | **0.9337** | 0.9007 | 0.9004 | **0.9366** | 0.9708 | **YES** |
| `deep_late` (`23`) | `sign_1bit` | 0.5959 | 0.9243 | 0.9275 | 0.9291 | 0.9245 | **0.9433** | 0.9023 | 0.9069 | **0.9455** | 0.9708 | **YES** |

**Key findings from the pure-`fp32` rescore:**
- **H2 count including `Coupled-Best-1Pass` (`k=1`):** `CAL-k2` & `DynRtr-k4` beat ALL `k=1` baselines in **`5/9` cells** (`4/6` on `dedup_fp16` + `sign_1bit`, **not** `6/6`), and **`JointTapGate-k2` = `0/9`**.
- **Tap placement (exact):** On `dedup_fp16` and `jl64_fp16`, all decoupled key taps land in `L0–L8`; on `sign_1bit` `late_mid_s7`, `JointTapGate-k2` keeps a secondary tap at `L18(0.09)` alongside `L0(0.91)` (causal since `18 <= l0=18`). On `jl64_fp16`, `late_mid_s7` `CAL-k2` picks `(L4, L5) / (L18:last, L17:last)` and `DynRtr` picks `(L4, L5, L3, L8) / (L18, L17, L16, L15):last`; `deep_late_s7` `CAL-k2` picks `(L4, L5) / (L18:last, L19:last)` and `DynRtr` picks `(L4, L5, L3, L8) / (L18, L19, L20, L22):last`.
- **Full `n_boot = 10,000` paired bootstrap 95% CIs (`jl64_fp16`, `min(OOD, Pool5)` — replaces scale-confounded `wilcoxon_ood_p`):**
  - `early_mid_s7`: `CAL-k1 vs Pin-Up` `+0.0307 [+0.0008, +0.0650]` (`vs Coupled +0.0000`); **`CAL-k2 vs Pin-Up` `+0.0404 [+0.0145, +0.0706]`** (`vs CAL-k1 +0.0097 [-0.0037, +0.0226]`); **`DynRtr-k4 vs Pin-Up` `+0.0535 [+0.0249, +0.0824]`** (**`vs CAL-k1 +0.0229 [+0.0033, +0.0377]`**); `Joint-k2 vs Pin-Up` `-0.0177 [-0.0550, +0.0191]` (`vs CAL-k1 -0.0484 [-0.0782, -0.0230]`).
  - `late_mid_s7`: **`CAL-k1 vs Pin-Up` `+0.0703 [+0.0438, +0.0969]`** (`vs Coupled +0.0703`); `CAL-k2 vs Pin-Up` `+0.0626 [+0.0386, +0.0882]` (`vs CAL-k1 -0.0077 [-0.0137, -0.0013]`); `Joint-k1 vs Pin-Up` `+0.0398 [+0.0073, +0.0718]`; `Joint-k2 vs Pin-Up` `+0.0366 [+0.0048, +0.0680]` (`vs CAL-k1 -0.0337 [-0.0566, -0.0114]`); `DynRtr-k4 vs Pin-Up` `+0.0633 [+0.0399, +0.0881]` (`vs CAL-k1 -0.0070 [-0.0151, +0.0019]`).
  - `deep_late_s7`: **`CAL-k1 vs Pin-Up` `+0.0783 [+0.0205, +0.1441]`** (`vs Coupled +0.0703 [+0.0438, +0.0969]`); `CAL-k2 vs Pin-Up` `+0.0783 [+0.0214, +0.1435]` (`vs CAL-k1 +0.0000 [-0.0046, +0.0056]`); `Joint-k1 vs Pin-Up` `+0.0492 [-0.0204, +0.1228]`; `Joint-k2 vs Pin-Up` `+0.0461 [-0.0237, +0.1196]` (`vs CAL-k1 -0.0322 [-0.0544, -0.0106]`); `DynRtr-k4 vs Pin-Up` `+0.0777 [+0.0211, +0.1430]` (`vs CAL-k1 -0.0005 [-0.0077, +0.0082]`).
- **Root cause of `JointTapGate` underperformance (optimization bug in `fit_joint_tap_gate_rel`, [tap_gate.py](file:///home/tadej/workspace/reasoning-core/ccbg/tap_gate.py#L1662-L1686)):** Left unmodified for `exp21` parity. Because `wn` RMS-normalizes `w_params[ci]` every step (making logits 0-homogeneous / scale-invariant) and `l21_pen` multiplies by `alpha[ci].detach()`, `l21_pen` sends **zero group-lasso gradient to layer selector `phi`** and **zero L2 regularization to direction `wn`** (inflating Adam's angular step size on 12 `CAL_FIT` entities in `d=2048`). Even when `JointTapGate-k1` selects the **exact same tap** as `CAL-Select-k1` (`L18:last` at `late_mid`/`deep_late`), `pool5_auroc_rel_only` drops **`-2.92 pp` (`0.9556 -> 0.9264`)** and **`-2.76 pp` (`0.9556 -> 0.9280`)** in `fp32` (and `-3.28 pp` / `-6.46 pp` on GPU `fp16`). Meanwhile `JointTapGate-k2` collapses `alpha_jt` to 1-hot (`L18:last(1.00), L0:last(0.00)` by insertion-order tie-break) while charging `2×` memory (`85.0 KB`).
- **Adversarial subword OOD (`Adv AU`) inversion explained by `Uniform-All-Pre`:** On `jl64_fp16` `late_mid`/`deep_late`, sparse early-key taps fall **below random chance (`0.50`)** (`CAL-k1 = 0.4764`, `Joint-k1 = 0.4492–0.4498`, `Joint-k2 = 0.4437–0.4444` vs `Pin-Up = 0.627–0.632`), whereas omitted **`Uniform-All-Pre`** reaches **`Adv AU = 0.6918 / 0.7065`** (`min AU = 0.9025 / 0.9160`), isolating pure early subword taps (`L0–L4`) as the cause of suffix-colliding `"New {tail}"` inversion.

### 3.2 `DynamicDepthRouter-Margin` `CAL_THRESH` Fix Diff (Static Uniform vs. Routed)

Routing `CAL_THRESH` through `router.route_rel` / `router.route_key` shifts `tau_k` up to `-0.0816` (`sign_1bit` `late_mid`/`deep_late`: `1.4286 -> 1.3470`), changes `min AUROC` by at most `-0.0016` (`0.9382 -> 0.9366`), and **reveals that the low calibrated `pool5_block_cal = 0.417–0.433` (`56.7–58.3%` Pool5 FPR!) persists even after fixing routed `CAL_THRESH`** (`deep_late_s7`: `0.667`; `prose_block_cal = 1.000`, `in_pass_cal = 0.972–0.989`). That reflects a real quantile-calibration limitation of `_cal_taus` rather than the static-average bug alone.

### 3.3 Cross-Family `late_mid_s7` Comparison (`jl64_fp16`, `min(OOD, Pool5)`)

| Model | Regime | `Pin-Up` | `CAL-k1` (`Δ`, 95% CI) | `CAL-k2` | `Joint-k1` | `Joint-k2` | `DynRtr-k4` |
|---|---|---:|---|---:|---:|---:|---:|
| `Qwen2.5-0.5B` | `COLLAPSE` | 0.7808 | 0.9135 (`+0.1328`, `[+0.076, +0.188]`) | **0.9680** | 0.8085 | 0.9627 | 0.9591 |
| `Llama-3.2-1B` | `RANK_PRESERVING` | 0.8970 | 0.9615 (`+0.0645`, `[+0.039, +0.093]`) | 0.9472 | 0.9225 | 0.9455 | **0.9798** |
| `SmolLM2-1.7B` | `MIXED_MODERATE` | 0.7703 | 0.7430 (`-0.0274`, `[-0.101, +0.048]`) | 0.8953 | 0.9603 | **0.9827** | 0.9694 |
| `Qwen2.5-3B` | `COLLAPSE` | 0.7229 | 0.9120 (`+0.1891`, `[+0.128, +0.251]`) | **0.9269** | 0.8376 | 0.9132 | 0.9218 |
| **`Aion-1.0-2.3B` (`fp32`)** | **`MIXED_MOD` (borderline)** | **0.8742** | **0.9444** (`+0.0703`, `[+0.044, +0.097]`) | 0.9368 | 0.9140 | 0.9107 | 0.9375 |

### 3.4 Three-Level `WIKI_MIXED_BUS` Stress Suite (`late_mid_s7`, Live GPU Run)

- **Level 1 (24 segmented prompts, single-prompt `bs=1`):** `Decoupled-CAL-Select-k1` **regressed** relative to `Pinned-Upgraded-1Pass`: `in_db_hit = 0.8750` vs `1.0000` (`-12.5 pp`), `in_db_gated_em = 0.6667` vs `0.7917` (`-12.5 pp`), `fixed_hard_abort_joint = 0.7917` vs `0.8750` (`-8.3 pp`), while improving `ood_miss_abstain = 0.9167` vs `0.8750` (`arith_bypass = 1.000`). **Root cause:** `_run_mixed_bus_stress_suite` hardcodes `dedup_fp16` `CAL-Select-k1` (`L0` key tap, which trailed `Pin-Up` on `dedup_fp16`: `0.8868` vs `0.9093`), not `jl64_fp16` (`L4`, `0.9444`).
- **Level 2 (24 unsegmented multi-clause):** `all_tok_mask = 0.2708` → **`clause_window = 1.0000`**, `ent_first_comma_safe = true`.
- **Level 3 (48 dual-entity, `l_attn* = L18`, 1 active head `[6]`, `48 B` fp16):** **3 of 4** attention-scoped variants beat `all_tok`/`clause_window` (`0.7969`): `uniform_mean = 0.7448` (`bal_acc = 0.7292`), `learned_mean = 0.8247` (`bal_acc = 0.7500`), `learned_top3 = 0.8507` (`bal_acc = 0.7292`), `uniform_top3 = 0.8576` (`bal_acc = 0.7083`). Full ranges: AUROC `0.745–0.858`, balanced accuracy `0.708–0.750` (vs `0.500`).

---

## 4. H4 Integrity, Stratified CPU `fp32` Health Audit & Recall Non-Inferiority Gate

### 4.1 Stratified CPU `fp32` Audit (`n=72` `IN_DB`, `n=24` `Alias`, `n=24` `OldWorld`, `n=12` Prose, `n=60` `Pool5`)

Bare reference (`cpu`, `float32`, `bad_finite=0`): `bare_ppl = 79.40826` (`432` tokens), `old_world_exact = 0.0000`, **`old_world_qstrip = 0.5417` (`has_Q = 23/24`)**.

| Band | `PPLx` (`fp16`→`fp32`) | `dKL` (`fp32`) | `IN_72` (`rel`/`ent`) | Matched `gpu72` / `leg24` | `AL_24` (`same`/`diff`, `gpu`) | `OldRet_qs` (`mnt`/`bare`) | `oor` (`in`/`al`/`old`) | `causal_u` / `restore` |
|---|---|---|---|---|---|---|---|---|
| `early_mid_s7` | `0.9976`→**`0.99755`** | `2.8831` | **`0.5139`** (`0.556`/`0.472`) | `0.0000` / `0.0000` | **`0.1250`** (`0.25`/`0.00`, `0.000`) | **`0.6154`** (`0.333`/`0.542`) | `0/0/0` | `0.0` / `0.0` |
| `late_mid_s7` | `1.0051`→**`1.00714`** | `0.5970` | **`0.7222`** (`0.833`/`0.611`) | `0.0972` / `0.0000` | **`0.2083`** (`0.42`/`0.00`, `0.042`) | **`0.1538`** (`0.083`/`0.542`) | `0/0/0` | `0.0` / `0.0` |
| `deep_late_s7` | `nan`*→**`1.00215`** | `0.2347` | **`0.8333`** (`0.972`/`0.694`) | `0.0972` / `0.2917` | **`0.2500`** (`0.25`/`0.25`, `0.000`) | **`0.2308`** (`0.125`/`0.542`) | `0/0/0` | `0.0` / `0.0` |

*\*All `bad_finite=7` leaves in the original GPU `fp16` JSON are `deep_late_s7` `PPLx` (`ungated` + `Pinned-Stock`/`Pinned-Cos-1Pass` × 3 modes). Live GPU 1-pass KV-cache parity on `late_mid_s7`: **`1.000` (`24/24` prefill & decode, `max_g_diff=0.0`)** for both `CAL-k1` and `Joint-k1`. `erank = 2.6502 / 2.8998 / 3.1055`, `nan_grad_skips = 0`, `disjoint_cal_audit = {'all_clean': True, 'n_cal_null_alias_pairs': 48}`. On `old_world`, note how low ungated late/deep `OldRet_qs = 0.154–0.231` underscores why CCBG's Gate is essential (and why `rel_first` > `ent_first`: `0.972` vs `0.694` at `deep_late`).*

- **Apples-to-apples GPU `fp16` vs CPU `fp32` prefill check (`ood_auroc_key_only`):** Across **all 9 band×mode cells**, `fp16` and `fp32` agree within **`[-0.0003, +0.0002]`** (e.g., `deep_late_s7` `jl64_fp16`: `0.9203` vs `0.9202`, `Δ = +0.0001`). The GPU `fp16` failure was strictly **batched `generate()` & `deep_late` `PPLx`**, not prefill hidden states. *(Our earlier draft erroneously compared Phase 1 `key_only` `0.9126` against Phase 2 `joint` `0.8660`.)*

### 4.2 Stratified `n=72` CPU `fp32` `-0.025` Recall Non-Inferiority Gate Check (`jl64_fp16`)

On the original GPU `fp16` run, compressed `IN_EM` (`0.0236` at `deep_late_s7`, `0.1597` at `late_mid_s7`) made `classify_regime_verdict`'s `-0.025` `gated_em_90` recall non-inferiority gate vacuous (`deep_late`) or zero-margin (`late_mid`: `-18/720 = -0.025000`), inflating verdicts to `DECOUPLED_WIN`. **Re-testing on uncorrupted stratified `n=72` CPU `fp32` `IN_EM` (`0.514–0.833`) flips every `DECOUPLED_WIN` verdict:**

| Band (`IN_EM_fp32`) | `Pin-Up` `em90` | `Coupled` `em90` | `CAL-k1` `em90` (`Δ`, `-0.025`) | `CAL-k2` `em90` (`Δ`) | `Joint-k1/k2` `em90` (`Δ`) | `DynRtr-k4` `em90` (`Δ`) | Clean `fp32` Verdicts |
|---|---:|---:|---|---|---|---|---|
| `early_mid_s7` (`0.5139`) | 0.4583 | 0.4306 (`-0.028`) | 0.4306 (`-0.0277`, **FAIL**) | 0.4444 (`-0.0139`, pass) | 0.4306 (`-0.0277`, **FAIL**) | 0.4444 (`-0.0139`, pass) | `CAL-k1/k2, DynRtr`: `MIXED_TRADEOFF`; `Joint-k1/k2`: `TRAINABLE_GAP` |
| `late_mid_s7` (`0.7222`) | 0.6806 | 0.6806 (`+0.000`) | 0.6528 (`-0.0278`, **FAIL**) | 0.6528 (`-0.0278`, **FAIL**) | 0.6389 (`-0.0417`, **FAIL**) | 0.6389 (`-0.0417`, **FAIL**) | `CAL-k1`: `MIXED_TRADEOFF`; `CAL-k2, Joint-k1/k2, DynRtr`: `TRAINABLE_GAP` |
| `deep_late_s7` (`0.8333`) | 0.7500 | 0.7917 (`+0.042`) | 0.7500 (`+0.0000`, pass) | 0.7500 (`+0.0000`, pass) | 0.7500 (`+0.0000`, pass) | 0.7500 (`+0.0000`, pass) | `CAL-k1/k2, DynRtr`: `MIXED_TRADEOFF`; `Joint-k1/k2`: `TRAINABLE_GAP` |

**Takeaway:** With uncorrupted `fp32` `IN_EM`, `exp25` delivers **strong AUROC decoupling gains** (`+0.0703` / `+0.0783` on `jl64_fp16`), **not** strict zero-cost `DECOUPLED_WIN` — every winning band carries a modest `-1.4` to `-4.2 pp` recall trade-off (`em90` on `early_mid`/`late_mid`, or `-4.2 pp` `al90` `0.1250` vs `0.1667` on `deep_late`) or faces a stronger `Coupled-Best-1Pass` control (`0.7917` at `deep_late` `n=72`; `0.9556` on `dedup_fp16`).

---

## 5. Conclusions & Practical Takeaways

1. **Zero-tuning architectural transfer works (including hybrid sliding/full attention):** Phase 1 (`bad_finite=0`) accurately predicted late `Pinned-Stock` collapse (`0.596–0.649`) and `ABTT-3+cm` rescue (`Pinned-Upgraded-1Pass` late OOD `0.866–0.975`; `min(OOD, Pool5)` `0.866–0.924`) on an unseen Q4 2026 QK-RMSNorm/YaRN hybrid model (`microsoft/Aion-1.0-Instruct-2.3B`). Controlling for depth over `L1–L17`, full-attention vs. sliding-window layers show **flat key geometry** (`p >= 0.417`; nominal `g_last` `dz_tmpl` `p = 0.0431` is non-significant after BH-FDR/Holm `p = 0.517`, quadratic `L1–L17` `p = 0.1088`, `L0–27` `p = 0.4664`, and neighbor Wilcoxon `p = 0.4688`), and all H4 causal/KV-cache/reversibility invariants hold (`causal_u = 0.0`, `restore = 0.0`, live parity `1.000` `24/24`).
2. **Practical gate recommendation — simpler `k=1` beats complex multi-tap on compact late bands, while `JointTapGate` should not be deployed yet:** On `jl64_fp16` (`42.5 KB`), **`CAL-Select-k1`** (`min AUROC = 0.9444–0.9493`, `+7.03/+7.83 pp` over `Pin-Up` on late/deep bands) is the best default on Aion—matching or beating `CAL-k2`/`DynRtr-k4` on late bands at `1/4` the memory of `DynRtr`. Use **`DynamicDepthRouter-Margin`** (`0.9375–0.9721`) when a single cross-band/cross-mode floor is needed (wins `early_mid` `+2.29 pp` `[+0.0033, +0.0377]` vs `CAL-k1` and all `sign_1bit` bands), and note **`Coupled-Best-1Pass`** (`0.9556`, `740 KB`) still wins uncompressed `dedup_fp16` late bands. Avoid **`JointTapGate`** (`0/9` H2 wins, borderline `0.8998`/`0.9009` H3) until `fit_joint_tap_gate_rel` is fixed.
3. **High AUROC ≠ free recall or calibrated operating-point parity:** On clean `fp32` `IN_EM` (`0.514/0.722/0.833`), decoupling carries a `-1.4` to `-4.2 pp` recall/alias trade-off (`em90` or `al90`), flipping strict `DECOUPLED_WIN` verdicts to `MIXED_TRADEOFF`/`TRAINABLE_GAP`. Furthermore, `_cal_taus` quantile calibration leaves `pool5_block_cal = 0.417–0.433` on `early_mid`/`late_mid` even after fixing routed `CAL_THRESH`, pure early taps (`L0–L4`) invert below chance (`0.44–0.48`) on suffix-colliding `"New {tail}"` OOD prompts, and ungated late cartridges heavily disrupt `old_world` (`OldRet_qs = 0.154–0.231`), proving gating is mandatory.
4. **Evaluation & ROCm `gfx1030` methodology takeaway:** `fp16` prefill hidden states match `fp32` within `[-0.0003, +0.0002]` AUROC, but batched `fp16` `generate()` silently collapses EM (`0.00–0.10` vs `0.51–0.83`) and produces `nan` `PPLx` on `deep_late`, which can make recall non-inferiority gates vacuous. Future `gfx1030` runs must evaluate generation/PPL in `fp32` (or on native `bf16` hardware), strip model-specific continuation artifacts (`"Question:"`), and stop hardcoding `dedup_fp16` `L0` in `_run_mixed_bus_stress_suite`.

---

## 6. Honest Limitations, Protocol Improvements & Deferred §6 Stretch Items

- **Single seed (`s7`) & 2-frame `exp21`-parity recipe:** `exp25` mirrors `exp21` (2-frame legacy recipe, `seed=7`) rather than `canonical` (`exp22_4f_revkl`, 4-frame). Results stay labeled **`provisional`** in [STATUS.md](file:///home/tadej/workspace/reasoning-core/docs/STATUS.md).
- **Open code fixes outside `exp25` parity scope:** (1) Fix `fit_joint_tap_gate_rel` (`ccbg/tap_gate.py#L1662-L1686`: add true L2 weight decay / un-detached `alpha` / cosine-step regularization and separate `k=2` optimization); (2) improve `_cal_taus` quantile calibration (`pool5_block_cal = 0.417–0.433` on `early_mid`/`late_mid`); (3) fix `_run_mixed_bus_stress_suite` to test `jl64_fp16` `CAL-Select-k1` rather than hardcoding `dedup_fp16` `L0`; (4) strip `"Question:"` in `old_world_popular` evaluation and close the `[0.75, 0.80)` `LocAcc(abtt_3)` gap (documented in [16_exp25_profiling_and_transfer_handover.md](file:///home/tadej/workspace/reasoning-core/docs/16_exp25_profiling_and_transfer_handover.md)).
- **Deferred §6 stretch items:** `Nanbeige/Nanbeige4.3-3B`, `exp21` Track 3B `cal_pos_prompts_for_tau` fix, and non-`gfx1030` reruns of `exp21`'s `Qwen2.5-1.5B` Phase 2 / `Qwen2.5-3B` `deep_late_s7` exclusions.
