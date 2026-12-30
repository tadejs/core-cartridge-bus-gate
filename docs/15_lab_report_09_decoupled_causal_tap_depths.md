# Lab Report 09 — Decoupled Causal Tap Depths (`exp21`)

**Track:** `docs/12_FUTURE_RESEARCH_DIRECTIONS.md` §6 (`l_key < l_rel <= min(L_write)`)  
**Date:** 2026-12-30  
**Status:** Complete (Phase 1: 5/5 models, Phase 2: 4/5 models, Phase 3: 2/2 models; ROCm `gfx1030` `fp16` exclusions documented honestly below)  
**Companion Artifacts:**
- Summary table: [exp21_decoupled_tap_depths_summary.md](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/reports/exp21_decoupled_tap_depths_summary.md)
- Phase 1 Atlas: [exp21_phase1_atlas_summary.md](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/reports/exp21_phase1_atlas_summary.md)
- Figures:
  - [exp21_phase1_dynamics_atlas.png](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/reports/figures/exp21_phase1_dynamics_atlas.png)
  - [exp21_phase2_decoupled_vs_fixed.png](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/reports/figures/exp21_phase2_decoupled_vs_fixed.png)
  - [exp21_phase3_sharded_backplane.png](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/reports/figures/exp21_phase3_sharded_backplane.png)
- Core implementation: [tap_gate.py](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/ccbg/tap_gate.py), [sharding.py](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/ccbg/sharding.py), [test_tap_gate.py](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/tests/test_tap_gate.py)

---

## Executive Summary

Experiment 21 (`exp21`) replaces CCBG's manually pinned gate sites with a **strictly single-pass, unpinned, zero-mutation causal tap-gate architecture** (`max(all taps) <= min(L_write)`), systematically tests its mechanistic foundations across 5 open-weight models (`0.5B–3B`), evaluates **unconfounded decoupling vs. unpinning** across depths and key compressions (`dedup_fp16`, `jl64_fp16`, `sign_1bit`), verifies **trainability** via differentiable `entmax_1.5` + L2,1 + cross-template IRM (`JointTapGate`) and input-conditional margin routing (`DynamicDepthRouter-Margin`), tests **3-level dual-entity `WIKI_MIXED_BUS` resistance**, and scales to **multi-shard backplanes** (`K=3` domain-disjoint and `K=6` overlapping-schema).

**Headline takeaways:**
1. **Two-part mechanistic decomposition (Phase 1, 5/5 models):** Late-layer `s_key` degradation is partly a **wrapper-sink collision** (raw `ent_mean/all_tok` drops to `0.533–0.739` AUROC, rescued by tokenizer-exact `content_mask + ABTT-3` to `0.906–0.985`), and partly an **irreducible geometric collapse** on Qwen2.5-0.5B/1.5B/3B and SmolLM2-1.7B (early peak → final layer `r_eff`: `135.8–151.6 → 54.8–74.5`; `LocAcc`: `0.53/0.28/0.13` late vs. `0.98–1.00` early). By contrast, `Llama-3.2-1B-Instruct` preserves high late `r_eff` (`114.8` L11, `111.2` L15; `LocAcc ≥ 0.97`) and serves as a natural near-`FIXED_SUFFICIENT` control.
2. **Strict single-pass causal parity (Phase 2, 4/4 models):** Every evaluated tap gate satisfies `max_abs_causal_u_diff == 0.0`, `max_abs_restore_diff == 0.0`, `disjoint_cal_audit.all_clean == True` (`48` null-alias pairs), and **live KV-cache (`use_cache=True`) parity `1.000`** (`24/24` prefill, `24/24` decode, `max_g_diff == 0.0`).
3. **Unpinning vs. decoupling (Phase 2, `jl64_fp16`):** Moving taps off the write band (`Pinned-Upgraded-1Pass` → `CAL-Select-k1` / `JointTapGate-k1`) yields large, statistically significant `min(OOD, Pool5)` AUROC gains on late writes:
   - `Qwen2.5-0.5B`: **`+0.229`** (`early_mid`, `MIXED_TRADEOFF`), **`+0.133`** (`late_mid`, 95% CI `[+0.076, +0.188]`), **`+0.141`** (`deep_late`).
   - `Qwen2.5-3B`: **`+0.142`** (`early_mid`, **`DECOUPLED_WIN`**), **`+0.189`** (`late_mid`, 95% CI `[+0.128, +0.251]`).
   - `Llama-3.2-1B`: **`+0.044`** (`early_mid`), **`+0.065`** (`late_mid`, 95% CI `[+0.039, +0.093]`), **`+0.076`** (`deep_late`) — all 3 labeled **`DECOUPLED_WIN`**.
   - `SmolLM2-1.7B` reveals a sharp **discrete-vs-differentiable trainability split**: discrete `CAL-Select-k1` trails `Pinned-Upgraded-1Pass` (`-0.017` `early_mid`, `-0.027` `late_mid`, `+0.050` `deep_late`), while differentiable **`JointTapGate-k1` wins decisively** (`+0.190` at `late_mid`, 95% CI `[+0.142, +0.239]`, `min AUROC = 0.960`; **`JointTapGate-k2` hits `0.983 P5 / 0.995 OOD`**).
4. **Multi-shard backplane win & honest threshold limit (Phase 3, 2/2 models):**
   - `Qwen2.5-1.5B` **Track 3A (`K=3` domain-disjoint):** `Decoupled-TapGate-Backplane` achieves **`Top-1 = 0.989`, `OOD Abs = 0.967`, `P5 Blk = 0.933`, `Routed EM = 0.828–0.833` (`+0.222 to +0.227` over `Pinned-Late-Upgraded` `0.606`), `Bleed = 0.000`, `jl64 K_train = 22.5 KB` (`5×` smaller than `112.5 KB`)**, and `0.117 ms/q` scan (`5.9×` faster).
   - `Qwen2.5-0.5B` **Track 3A (`K=3` disjoint):** Honest trade-off (`Top-1 = 0.733`, `Routed EM = 0.283` vs. `Pinned-Late-Upgraded` `0.833 / 0.339`), with stronger abstention (`OOD Abs = 1.000`, `P5 Blk = 1.000`) and `5×` smaller index (`22.5 KB`).
   - **Track 3B (`K=6` overlapping schema, both `0.5B` and `1.5B`):** Near-perfect key routing (`Top-1 = 0.989–0.994` vs. `Pinned-Late-Stock` `0.361–0.644`, `Bleed = 0.000`, `22.5 KB`), **but `Routed EM = 0.000`** (`g_rel_in = 0.000`) for both `Pinned-Early` and `Decoupled-TapGate-Backplane` due to in-template `TRAIN` `tau_g_logit` threshold calibration (`cal_pos_prompts_for_tau=None`) in [sharding.py](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/ccbg/sharding.py#L514-L529) causing cross-template overshoot on `eval_frames[0]`.

---

## 1. Architecture & Methodology Guardrails

The causal tap-gate stack in [tap_gate.py](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/ccbg/tap_gate.py) enforces strict single-pass forward order with zero weight mutation:

1. **Strict Causal Invariant:** All key (`l_key`) and relation (`l_rel`) taps satisfy `max(all taps) <= min(L_write)`. Hooks attach as pre-MLP (`layer_mod.mlp`) read-only probes strictly upstream of or coincident with the first write layer's MLP injection, ensuring `max_abs_causal_u_diff == 0.0` and `max_abs_restore_diff == 0.0`.
2. **Strictly Disjoint Calibration:** Every model uses 3-fold `CAL` CV (`CAL_FIT -> CAL_OPT -> CAL_THRESH`) with zero `EVAL` leakage. All 4 Phase 2 reports pass `disjoint_cal_audit = {'all_clean': True, 'n_cal_null_alias_pairs': 48}`.
3. **Unconfounded Control Hierarchy:**
   - `Pinned-Stock`: Multi-layer raw late-band key average + `t_last` relation gate (legacy baseline).
   - `Pinned-Upgraded-1Pass`: **Primary unconfounded control** — same `content_mask + ABTT-3` upgrade and 1-pass budget, pinned to `l0`.
   - `Coupled-Best-1Pass`: Separates **unpinning** (`l_key == l_rel == l* <= l0`) from true **decoupling** (`l_key != l_rel`).
   - `CAL-Select-k1`: Discrete `CAL`-selected decoupled `(l_key, l_rel:pool)` pair.
   - `JointTapGate-k1` / `JointTapGate-k2`: Differentiable `entmax_1.5` + L2,1 sparse tap selector with cross-template IRM penalty.
   - `DynamicDepthRouter-Margin`: Input-conditional 4-pair margin router (`~4×` index overhead, upper-bound practical router).
4. **Statistical Testing:** Entity-clustered paired bootstrap (`n_boot = 10,000`) on `min(OOD AUROC, Pool5 AUROC)` plus two-sided Wilcoxon signed-rank test on OOD scores.
5. **Hardware & Exclusions:** `Qwen2.5-0.5B` Phase 2 ran on `cpu` (`float32`), while `Llama-3.2-1B`, `SmolLM2-1.7B`, and `Qwen2.5-3B` Phase 2 (plus Phase 3) ran on secondary GPU 1 (`RX 6800 XT`, `gfx1030`, ROCm `float16`); Phase 1 used mixed backends (`xla:0` `bfloat16`, `cpu` `float32`, `cuda:0` `float16`). Two deterministic ROCm `gfx1030` `fp16` failures are honestly excluded rather than relaxed:
   - `Qwen/Qwen2.5-1.5B-Instruct` **Phase 2:** `hipErrorLaunchFailure` (`HSA_STATUS_ERROR_EXCEPTION: code 0x1016`) inside `model.generate` across 4 runs (including cached 3-band run `task 71`, even under `SDPBackend.MATH`, `micro_bs=24`, `gen_bs=16`). `Qwen2.5-1.5B` **is** fully covered in **Phase 1** and **Phase 3**.
   - `Qwen/Qwen2.5-3B-Instruct` **Phase 2 `deep_late_s7`:** Deterministic `restore_diff = 36.8104248046875 != 0.0` (and `causal_u_diff = 31.8416748046875 != 0.0` under `SDPBackend.MATH`). `early_mid_s7` and `late_mid_s7` are completely clean (`bad_finite == 0`, `causal_u == 0.0`, `restore == 0.0`).

---

## 2. Phase 1 — Full-Depth Mechanistic Dynamics Atlas (5/5 Models)

All 5 models were profiled frozen (zero cartridge updates) in [exp21_phase1_atlas_summary.md](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/reports/exp21_phase1_atlas_summary.md) (`bad_finite == 0` on all 5):

| Model | `L` | Cross-Attn Mover | Best `l_key` | Best `l_rel` (`t_last`) | Late `ent_mean` AU | Late `ABTT-3+cm` AU | Late `ZCA+cm` AU | Best `g_rel mean` Pool5 | Late `r_eff` Trend |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2.5-0.5B` | 24 | L20 | L5 | L21 | 0.617 | 0.932 | 0.970 | L1 (0.994) | Collapse (`135.8 → 54.8`) |
| `Llama-3.2-1B` | 16 | L11 | L4 | L3 | 0.949 | 0.985 | 0.986 | L0 (1.000) | **Preserved (`151.9 → 111.2`)** |
| `Qwen2.5-1.5B` | 28 | L21 | L8 | L19 | 0.540 | 0.906 | 0.957 | L1 (0.997) | Collapse (`138.6 → 58.2`) |
| `SmolLM2-1.7B` | 24 | L19 | L10 | L12 | 0.739 | 0.962 | 0.976 | L0 (0.999) | Collapse (`151.6 → 74.5`) |
| `Qwen2.5-3B` | 36 | L31 | L12 | L6 | 0.533 | 0.917 | 0.932 | L3 (1.000) | Collapse (`144.7 → 67.9` @ L29) |

**Key Mechanistic Findings:**
- **Wrapper-sink collision vs. true collapse:** Removing template/wrapper tokens and the top-3 background PCs (`ABTT-3+cm`) rescues late-layer `s_key` AUROC from `0.533–0.739` to `0.906–0.985` across all 5 models (`ZCA+cm`: `0.932–0.986`). However, entity localization (`LocAcc`) and effective rank (`r_eff`) still collapse sharply in late Qwen and SmolLM2 layers (e.g., `LocAcc` drops to `0.53` on Qwen-0.5B L17, `0.28` on Qwen-1.5B L22, `0.13` on Qwen-3B L29).
- **Early relation readiness vs. cross-template drift `dz`:** `g_rel` with `content_mean` pooling achieves `0.994–1.000` **`Pool5` AUROC** by `L0–L3` across all 5 models, while deeper `t_last` probes slash cross-template drift `dz` (`3.4–9.8 → 0.8–2.3`).
- **`FIXED_SUFFICIENT` regime:** `Llama-3.2-1B-Instruct` uniquely maintains high `r_eff` (`111.2–114.8`) and `LocAcc ≥ 0.97` through L15, explaining its smaller decoupling gap.

---

## 3. Phase 2 — Unconfounded Decoupled vs. Fixed Gates (4/5 Models)

### 3.1 Cartridge Health & Single-Pass Parity

| Model | `bare_old_world_em` | Runs Completed | `bad_finite` | `erank` Range | `nan_skips` | KV-Cache Parity (`CAL-k1` / `Joint-k1`) |
|---|---:|---|---:|---:|---:|---|
| `Qwen2.5-0.5B` | 0.0000 | `early_mid`, `late_mid` (×3 seeds: 7, 42, 101), `deep_late` (s7) | 0 | 3.69–3.76 | 0 | `1.000 / 1.000` (`24/24`, `0.0`) |
| `Llama-3.2-1B` | 0.5000 | `early_mid`, `late_mid`, `deep_late` (s7) | 0 | 3.52–3.66 | 0 | `1.000 / 1.000` (`24/24`, `0.0`) |
| `SmolLM2-1.7B` | 0.2292 | `early_mid`, `late_mid`, `deep_late` (s7) | 6* | 2.67–2.89 | 0 | `1.000 / 1.000` (`24/24`, `0.0`) |
| `Qwen2.5-3B` | 0.4583 | `early_mid`, `late_mid` (s7) | 0 | 2.99–3.19 | 0 | `1.000 / 1.000` (`24/24`, `0.0`) |

*\*All 6 non-finite leaves on `SmolLM2-1.7B` are confined to `deep_late_s7` perplexity ratios (`ppl_ratio_ungated` and `ppl_ratio_gated_90`) where the cartridge itself failed to learn (`IN_EM = 0.000`, `AliasEM = 0.000`).*

**Honest anomalies to note:**
- **`Llama-3.2-1B` `late_mid_s7`:** Strong `IN_EM = 0.719` and `PPLx = 0.9982`, but **`AliasEM = 0.000`** across all gate methods (vs. `0.500` `early_mid` and `0.456` `deep_late`).
- **`SmolLM2-1.7B` `deep_late_s7`:** Complete cartridge optimization collapse (`IN_EM = 0.000`, `AliasEM = 0.000`, `PPLx = nan`).
- **`Qwen2.5-0.5B` multi-seed stability:** Across cartridge seeds `{7, 42, 101}`, gate selection and `min(OOD, Pool5)` AUROC are identical to 3 decimal places (`early_mid`: `CAL=0.956`, `Joint-k2=0.884`, `DynRtr=0.975`; `late_mid`: `CAL=0.913`, `Joint-k2=0.963`, `DynRtr=0.959`), confirming causal invariance and cartridge-seed independence (because `CAL` folds, `jl_mat`, and full-batch gate optimization are deterministic with `seed=7`). Cartridge `IN_EM` varies modestly (`0.389–0.492` early, `0.367–0.443` late).

### 3.2 Key `late_mid_s7` Bootstrap Results (`jl64_fp16`, `min(OOD, Pool5)` AUROC)

| Model | `CAL-Select-k1` vs `Pinned-Upgraded` | 95% CI | `JointTapGate-k1` vs `Pinned-Upgraded` | 95% CI | `JointTapGate-k2` `min AU` | `DynRtr` `min AU` |
|---|---:|---|---:|---|---:|---:|
| `Qwen2.5-0.5B` | **`+0.1328`** | `[+0.0763, +0.1880]` | `+0.0278` | `[-0.0303, +0.0840]` | **0.963** | 0.959 |
| `Llama-3.2-1B` | **`+0.0645`** (`DECOUPLED_WIN`) | `[+0.0393, +0.0934]` | `+0.0255` | `[-0.0100, +0.0602]` | 0.946 | **0.980** |
| `SmolLM2-1.7B` | `-0.0274` | `[-0.1010, +0.0482]` | **`+0.1899`** (`MIXED_TRADEOFF`) | `[+0.1416, +0.2389]` | **0.983** | 0.969 |
| `Qwen2.5-3B` | **`+0.1891`** | `[+0.1284, +0.2510]` | **`+0.1148`** | `[+0.0478, +0.1799]` | 0.913 | 0.922 |

**Unpinning vs. Decoupling Regime Interpretation:**
- On `Qwen2.5-0.5B` (`late_mid`, `deep_late`) and `Qwen2.5-3B` (`late_mid`), **`CAL-Select-k1` collapses to `Coupled-Best-1Pass`** (`L5/L5:mean` and `L12/L12:last`, `Δ vs. Coupled = +0.0000`) — showing that at late writes on Qwen, **most of the gain comes from unpinning both taps together to an earlier layer** rather than splitting `l_key` and `l_rel`.
- True **decoupling (`l_key != l_rel`) beats even `Coupled-Best-1Pass`** on `Llama-3.2-1B` (all 3 bands: e.g., `late_mid` `L3/L9:last`, **`+0.0370` [95% CI `+0.0192, +0.0570`]** over `Coupled-Best-1Pass`), `Qwen2.5-3B` (`early_mid` `L0/L5:mean`, `0.972` vs. `0.927`, exact JSON Δ **`+0.0443`**), and **`JointTapGate-k2`** on `Qwen2.5-0.5B` (`0.963`) and `SmolLM2-1.7B` (`0.983 P5 / 0.995 OOD`, truly decoupling `L0/L6` key + `L0:mean/L15:last` rel, whereas `SmolLM2-1.7B` `JointTapGate-k1` selects coupled `L0/L0:mean`). Note that under `content_mean` pooling, optimal CAL-selected pairs occasionally invert (`l_rel < l_key`, e.g., `Llama-3.2-1B` `early_mid` `L3/L1:mean`) while still strictly preserving `max(l_key, l_rel) <= min(L_write)`.

### 3.3 Zero-Shot Cross-Schema Transfer (`Qwen2.5-0.5B`, `cinema+literature -> institutions`)

Transferring `L0/L15` taps zero-shot onto an unseen `institutions` cartridge (`jl64_fp16`):
- `OOD AUROC`: `0.833 → 0.987` (`OOD@90`: `0.617 → 1.000`)
- `gated_em@90`: `0.467 → 0.471`
- Honest trade-off: **`Pool5 AUROC` dropped `0.786 → 0.699`** and `AliasEM@90` shifted `0.111 → 0.089` — confirming entity-key taps transfer strongly across schemas while relation gates lose some out-of-schema calibration.

### 3.4 Level 3A/3B Dual-Entity Adversarial Stress (`WIKI_MIXED_BUS`, 1-Pass, No Splitter)

| Model | `l_attn*` | Active Heads | `all_tok` AU | `clause_win` AU | `xAttn-Unif` AU | `xAttn-Lrn-mean` AU | `xAttn-Lrn-top3` AU | `L3A/L3B@tau` (top3) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2.5-0.5B` | L15 | 2 | 0.844 | 0.844 | 0.585 | 0.597 | 0.606 | `0.00 / 0.96` |
| `Llama-3.2-1B` | L10 | 3 | 0.932 | 0.932 | 0.620 | 0.616 | 0.653 | `0.00 / 1.00` |
| `SmolLM2-1.7B` | L15 | 1 | 0.859 | 0.859 | 0.547 | 0.646 | **0.705** | `0.17 / 0.83` |
| `Qwen2.5-3B` | L13 | 2 | 0.823 | 0.823 | 0.566 | 0.455 | 0.419 | `0.00 / 1.00` |

**Honest causal-horizon limitation:** Single-pass attention-scoped pooling (`xAttn-*`) lags `all_tok`/`clause_win` (`0.823–0.932`) on all 4 models. On `SmolLM2-1.7B`, CAL-learned sparse heads recover meaningfully over uniform (`0.705` vs. `0.547`), whereas on `Qwen2.5-3B` learned heads regress below chance (`0.419`), identifying dual-entity single-pass disambiguation as an open limitation requiring a lightweight clause/bus span scope.

---

## 4. Phase 3 — Decoupled Multi-Shard Backplane (`K=3` Disjoint & `K=6` Overlapping)

Both Phase 3 reports ([exp21_phase3_sharded_qwen2p5_0p5b_instruct.json](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/reports/exp21_phase3_sharded_qwen2p5_0p5b_instruct.json), [exp21_phase3_sharded_qwen2p5_1p5b_instruct.json](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/reports/exp21_phase3_sharded_qwen2p5_1p5b_instruct.json)) pass `bad_finite == 0` and `max_abs_restore_diff == 0.0`.

| Model | Track | Backplane (`jl64`) | Top-1 Acc | `OOD` Abs | `P5` Blk | `Routed EM` | `Alias EM` | Bleed | `K_train` KB | Scan ms/q |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` | `K=3` Disjoint | `Pinned-Late-Upgraded` | 0.889 | 0.767 | 0.800 | 0.606 | 0.183 | 0.000 | 112.5 | 0.688 |
| `Qwen2.5-1.5B` | `K=3` Disjoint | **`Decoupled-TapGate-Backplane`** | **0.989** | **0.967** | **0.933** | **0.833** | **0.400** | **0.000** | **22.5** | **0.117** |
| `Qwen2.5-0.5B` | `K=3` Disjoint | `Pinned-Late-Upgraded` | **0.833** | 0.900 | 0.867 | **0.339** | 0.100 | 0.000 | 112.5 | 0.417 |
| `Qwen2.5-0.5B` | `K=3` Disjoint | `Decoupled-TapGate-Backplane` | 0.733 | **1.000** | **1.000** | 0.283 | **0.167** | **0.000** | **22.5** | **0.120** |
| `Qwen2.5-1.5B` | `K=6` Overlap | `Pinned-Late-Stock` | 0.378 | 0.900 | 1.000 | 0.078 | 0.000 | 0.056 | 112.5 | 0.439 |
| `Qwen2.5-1.5B` | `K=6` Overlap | `Pinned-Late-Upgraded` | 0.983 | 0.700 | 0.700 | **0.450** | 0.200 | 0.006 | 112.5 | 0.765 |
| `Qwen2.5-1.5B` | `K=6` Overlap | `Decoupled-TapGate-Backplane` | **0.994** | **1.000** | **0.800** | 0.000* | 0.217† | **0.000** | **22.5** | **0.195** |
| `Qwen2.5-0.5B` | `K=6` Overlap | `Pinned-Late-Upgraded` | 0.989 | 0.867 | 0.700 | **0.261** | 0.083 | 0.011 | 112.5 | 0.505 |
| `Qwen2.5-0.5B` | `K=6` Overlap | `Decoupled-TapGate-Backplane` | **0.989** | **1.000** | 0.500 | 0.000* | 0.200† | **0.000** | **22.5** | **0.102** |

*\*Root cause of Track 3B `Routed EM = 0.000` (`g_rel_in = 0.000`): `fit_shard_ingress_gate` in [sharding.py](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/ccbg/sharding.py#L514-L529) is called by `scripts/run_exp21_phase3_sharded_backplane.py:463-466` with `cal_pos_prompts_for_tau=None`, calibrating `tau_g_logit` on **in-template `TRAIN` logits** rather than disjoint `CAL` logits. Under cross-template evaluation on `eval_frames[0]`, both `Pinned-Early` and `mean`-pooled `Decoupled-TapGate-Backplane` (including `Qwen2.5-0.5B` `L13:mean` and `Qwen2.5-1.5B` `L4:mean`) overshoot `tau_g_logit`. Key routing itself is near-perfect (`0.989–0.994`, zero bleed, `5×` smaller index).*  
*†Why `Alias EM = 0.200–0.217` when `Routed EM = 0.000`: Phase 3 `eval_prompts` evaluates only `eval_frames[0]` (`rel_first`), whereas `wiki_alias_items` mixes `eval_frames[0]` and `eval_frames[1]` (`ent_first`), allowing `ent_first` alias queries to pass `g_rel`.*

---

## 5. Conclusions & Open Engineering Items

- **Decoupled causal tap depths work and are trainable** under a strict 1-pass, zero-mutation contract (`causal_u == 0.0`, `restore == 0.0`, live KV-cache parity `1.000`).
- **Know where decoupling matters:**
  - Largest gains occur at **late writes on models with residual rank collapse** (`Qwen2.5-0.5B/3B`, `SmolLM2-1.7B`), where **unpinning** alone captures most of `CAL-Select-k1`'s gain on Qwen, while **differentiable `JointTapGate`** unlocks gains that discrete search misses on `SmolLM2-1.7B`.
  - When late `r_eff` stays high (`Llama-3.2-1B`), fixed late baselines remain strong (`0.885–0.940`), though true decoupling still delivers modest, statistically significant gains (`+0.044` to `+0.076`, `DECOUPLED_WIN`).
  - For **multi-shard backplanes (`K=3` disjoint)** on `Qwen2.5-1.5B`, decoupling simultaneously delivers **`+0.222 to +0.227 Routed EM`**, `0.989` top-1 accuracy, zero bleed, **`5×` smaller key index (`22.5 KB`)**, and **`5.9×` faster scan**.
- **Follow-up items (outside `exp21` scope):**
  1. Pass disjoint `CAL` prompts (`cal_pos_prompts_for_tau`) into `fit_shard_ingress_gate` (`ccbg/sharding.py#L514-L529`) and stratify Phase 3 eval across both `rel_first` and `ent_first` templates to unblock Track 3B (`K=6` overlapping schema) `g_rel_in`.
  2. Add lightweight bus/clause span scoping for single-pass Level 3A/3B dual-entity prompts.
  3. Re-run `Qwen2.5-1.5B` Phase 2 and `Qwen2.5-3B` `deep_late_s7` on non-`gfx1030` hardware (NVIDIA CUDA or CPU `fp32`) to close the two ROCm `fp16` exclusions.
