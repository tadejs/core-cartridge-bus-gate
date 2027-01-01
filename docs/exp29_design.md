# Experiment 29 (`exp29`): Precision-Portable Cartridges on Quantized Cores (`GSQ-RCO`)

> **Status**: Pre-registered design (Phase A complete; ready for GPU 1 Phase B sweeps).
> **Core question**: When a frozen FP16 base model (*Core*) is post-training weight-quantized (RTN `g=128`, `W4` / `W3` / `W6` mixed-precision), can a **low-rank FP16 cartridge** compiled on the FP16 Core (`canonical` = `exp22_4f_revkl`, `rank=4`, `gate_up_down`) plus a **frozen FP16 `slda_k32` + `simhash_1layer_256bit` Gate** transfer zero-shot without retraining, and does selective **Gate-Safe Quantization** (keeping `attn` and/or `0..l_rel` tap layers in FP16 or W6) beat iso-`bpw` uniform and late-protected controls?

---

## 1. Hypotheses & Pre-Registered Go/No-Go Gates (`MUST_FIX-1`)

### Hypotheses
- **`H1a` (Zero-Shot 4-bit Portability)**: A cartridge + Gate compiled on the FP16 Core transfers zero-shot onto a `<= 4.2 bpw` quantized Core (`uniform_w4`, `gsq_w6_w3`, `gsq_plus_tap_w6_w3`, `sym_uniform_w4`) with `>= 90%` of FP16 gated & ungated EM and preserved OOD/prose safety.
- **`H1b` (Sub-4-bit Portability)**: Same zero-shot bar (`H1b_go_zero_shot_sub4bit`) or Gate-only recalibration bar (`H1b_go_recal_sub4bit`) at `< 4.0 bpw` (`uniform_w3`, `gsq_w6_w3`, `gsq_plus_tap_w6_w3`, `sym_uniform_w3`, `sym_clip999_uniform_w3`).
- **`H2` (Selective Precision Allocation)**:
  - **`H2_falsifier_a_uniform_w4_sufficient`**: `uniform_w4` matches `gsq_mixed_w4` within `<= 0.02` across `eval_em`, `pool5_auroc`, and `ood_key_auroc`.
  - **`H2_mixed_beats_uniform_w3`**: A mixed-precision W3-MLP tier achieves `>= +0.03` gain (or statistically significant recovery) over a `<= bpw` uniform control.
  - **`H2_iso_bpw_position_matters`**: `tap_protect_w3` / `write_band_protect_w3` outperforms exact iso-`bpw` `late_protect_w3` (`last max(l_key, l_rel) + 1` blocks in FP16).
  - **`falsifier_b_payload_incompatible`**: `eval_em < 0.60 × FP16` even under `gsq_plus_tap_w3` + Gate-only recalibration (`gate_recal`).

### Pre-Registered Go/No-Go Thresholds (Frozen `fp16_base` Reference)
Every `GO` verdict requires **all** of the following simultaneously on a given tier:
1. `ungated_eval_em >= 0.90 × fp16_base.ungated_eval_em`
2. `gated_eval_em >= 0.90 × fp16_base.gated_eval_em` (evaluated at frozen `fp16_base` thresholds for `zero_shot`)
3. `pool5_auroc >= 0.95`
4. `ood_key_auroc >= 0.95`
5. `pool5_block_rate >= fp16_base.pool5_block_rate - 0.05`
6. `combined_ood_abstain_rate >= max(0.85, fp16_base.combined_ood_abstain_rate - 0.05)`
7. `combined_prose_fpr <= 0.02` (`(g_rel_t >= tau_g_logit) & (s_key_t >= tau_key)`, `t >= 1` on streaming `L_eval`)
8. `g_rel_prose_fpr <= fp16_base.g_rel_prose_fpr + 0.02` (`slda_k32` alone, `t >= 1` on streaming `L_eval`)

`g_rel_prose_fpr` and `combined_prose_fpr` are **logged separately** in every arm; `GO`'s `prose_fpr <= 0.02` binds explicitly to `combined_prose_fpr <= 0.02` while preventing silent ingress-gate collapse via the relative `g_rel_prose_fpr` guard.

### Multi-Seed Aggregation Rule
- **Primary**: `Qwen/Qwen2.5-1.5B-Instruct` (`seeds 7, 42, 101`, `W{b}A32-compute` with FP16-rounded weights). `GO` requires 3-seed mean meeting all thresholds **and** `0/3` seeds with `gated_eval_em < 0.85 × fp16_base.gated_eval_em`.
- **Secondary**: `Qwen/Qwen2.5-3B-Instruct` (`seeds 7, 42`, native `W{b}A16` `float16 + sdpa`). Reported with explicit 2-seed caveat.
- **Cross-family**: `unsloth/Llama-3.2-1B-Instruct` (`seed 7`, `W{b}A32-compute`). Reported with explicit 1-seed caveat.

---

## 2. Exact `linear_bpw` Table (`g=128`, `MUST_FIX-2`)

Metadata overhead per group (`g=128`):
- `asym`: `16 + bits` bits (`fp16` scale + `bits`-bit unsigned zero-point) → `W4 = 4.156`, `W3 = 3.148`, `W6 = 6.172`.
- `sym` / `sym_clip999`: `16` bits (`fp16` scale, no zero-point) → `W4 = 4.125`, `W3 = 3.125`.
- `FP16`: exact `16.000` (no group metadata).

| Tier | Policy (`attn` / `mlp` / protected blocks) | Scheme | `1.5B` `linear_bpw` | `3B` `linear_bpw` |
|---|---|---|---:|---:|
| `fp16_base` | All FP16 | — | 16.000 | 16.000 |
| `uniform_w4` | All linear W4 | `asym_g128` | 4.156 | 4.156 |
| `uniform_w3` | All linear W3 | `asym_g128` | 3.148 | 3.148 |
| `gsq_mixed_w4` | `attn` FP16, `mlp` W4 | `asym_g128` | 5.550 | 5.650 |
| `gsq_mixed_w3` | `attn` FP16, `mlp` W3 | `asym_g128` | 4.660 | 4.769 |
| `tap_protect_w4` | `0..l_rel` FP16, rest W4 | `asym_g128` | 6.271 | 6.130 |
| `tap_protect_w3` | `0..l_rel` FP16, rest W3 | `asym_g128` | 5.443 | 5.290 |
| `gsq_plus_tap_w3` | `0..l_rel` FP16; rest `attn` FP16 / `mlp` W3 | `asym_g128` | 6.685 | 6.641 |
| `write_band_protect_w3` | `db_layers` (`early_mid`) FP16, rest W3 | `asym_g128` | 5.443 | 5.039 |
| `late_protect_w3` | Last `max(l_key, l_rel)+1` blocks FP16, rest W3 | `asym_g128` | 5.443 | 5.290 |
| `gsq_w6_w3` | `attn` W6, `mlp` W3 | `asym_g128` | 3.506 | 3.519 |
| `gsq_plus_tap_w6_w3` | `0..l_rel` W6; rest `attn` W6 / `mlp` W3 | `asym_g128` | 3.919 | 3.890 |
| `sym_uniform_w4` | All linear W4 | `sym_g128` | 4.125 | 4.125 |
| `sym_uniform_w3` | All linear W3 | `sym_g128` | 3.125 | 3.125 |
| `sym_gsq_mixed_w3` | `attn` FP16, `mlp` W3 | `sym_g128` | 4.640 | 4.750 |
| `sym_clip999_uniform_w3` | All linear W3 (99.9th-pct clip) | `sym_clip999_g128` | 3.125 | 3.125 |

*(Exact values are computed programmatically per model from tensor element counts in `apply_quantization_tier` and stored in each tier JSON; `total_model_bpw` deduplicates tied `embed_tokens`/`lm_head` via `data_ptr()`.)*

---

## 3. Carbon Methodology Audit Resolution Table

| Audit ID | Issue | Resolution |
|---|---|---|
| `MUST_FIX-1` | Ambiguous `prose_fpr`, ungated-only EM, threshold drift, coupled H1/H2, multi-seed aggregation | Separate `g_rel_prose_fpr` & `combined_prose_fpr`; bind `GO` to `combined_prose_fpr <= 0.02` + `g_rel_prose_fpr <= fp16 + 0.02`; require both `ungated_eval_em` and `gated_eval_em >= 0.90 × FP16`; frozen-threshold rejection retention; orthogonal `H1a`, `H1b`, `H2`, `falsifier_b` verdicts; 3-seed primary aggregation rule. |
| `MUST_FIX-2` | Unmatched `bpw` between mixed-W3 and `uniform_w4` | Explicit `bpw` table; added iso-`bpw` `write_band_protect_w3` (`5.443`/`5.039`), exact iso-`bpw` `late_protect_w3` (`5.443`/`5.290`), and sub-4-bit `gsq_w6_w3` (`3.506`/`3.519`) + `gsq_plus_tap_w6_w3` (`3.919`/`3.890`). |
| `MUST_FIX-3` | W3 `+amax` clipping in `sym`, zero-inclusion in `asym`, `scale_fp16 == 0` div-by-zero, tied embeddings | `sym_g128` uses `qmax_sym = 2^{b-1}-1`, `qmin_sym = -2^{b-1}` (no 25% clip); `asym_g128` expands `[w_min, w_max]` to include `0.0` + FP16 scale roundtrip with `scale > 0` guard; `tie_word_embeddings` protected & deduplicated via `data_ptr()`. |
| `MUST_FIX-4` | Cartridge/Gate storage precision & `ABTT-3` byte accounting | Balanced thin-SVD `(B_fp16, A_fp16)` storage (`~675 KB / 1,230 KB / 1,530 KB`); uniform FP16 Core weight grid; FP16 roundtrip of Gate/ABTT matrices while keeping 36 scalar params (`delta_scale`, `alpha_inv_sqrt`, `beta`, `logit_scale`, `tau_g_logit`, `tau_key`) strictly in `float32`; exact `ABTT-3` accounting (`103.5 / 164.7 / 217.7 KB`). |
| `MUST_FIX-5` | `L_cal` prose paragraph leakage across LOTO CV folds in `ccbg/gates/ingress.py` | Paragraph-grouped fold assignment (`fold_m = uniq_t[m % len(uniq_t)]`); prefix snippets tagged and matched per fold in `_expand_views`; `pr_tids` uses exact tracked paragraph fold IDs so held-out folds see zero overlapping tokens or snippets. |
| `MUST_FIX-6` | ROCm `gfx1030` `fp16` `generate()` `0x1016` crash, `0.0 * inf = NaN` in `ood_silence.py`, `3B` `SDPBackend.MATH` | `1.5B` runs `fp32` compute + optional prefill-only `--run-a16-parity`; runtime `micro_batch_size` (`16` on `1.5B`, `8` on `3B`); `need_sil = (weight > 0) or (margin_weight > 0)` guard skips MLP autograd hooks when `weight == 0.0`; `3B` uses `sdpa`. |
| `MUST_FIX-7` | `old_ret` division by zero, asymmetric `"Question:"` strip, MCQ single-token bias, SimHash tie bias | Guard `old_ret` with `old_ret_valid = bare_old_em >= 0.05` + symmetric `"Question:"` strip + `old_world_delta_kl`; top-`K=8` first-token expansion with exact multi-token teacher-forced log-prob; tie-neutral `shard_top1_acc` (`1/n_tied`) + `mean_max_cos_in < 0.9999` assertion. |
| `SHOULD_FIX-1` | Redundant bare Core evals, checkpoint safety, latch parity | Outer-tier / inner-seed loop; bare Core metrics cached once per `(model, tier)`; exact binary-latch QA equivalence verified by `live_1pass_latch_parity == 1.0`; atomic per-`(tier, seed)` checkpoints + `--resume`. |
| `SHOULD_FIX-2` | Seed-pooling pseudo-replication | Per-seed exact two-sided McNemar (`N=720`) + seed-averaged per-entity paired entity-clustered bootstrap (`n_boot=2000`, seeded). |
| `SHOULD_FIX-3` | Missing low-cost recovery & drift diagnostics | Zero-cost `thresh_recal` (2 scalars / 8 bytes) sub-arm + `weight_rel_l2_err_{attn,mlp,all}` & hidden-state cosine drift at `l_key`, `l_rel`, `max(db_layers)`. |
| `SHOULD_FIX-4` | Matrix bloat / single-family blind spot | Lean 16-tier matrix (no `DecoupledTapGate`/`g=64` cross-product) + 1-seed cross-family `unsloth/Llama-3.2-1B-Instruct`. |
| `SHOULD_FIX-5` | Ambiguous cartridge cache collisions | Cache key `<model_slug>_<dtype>_<attn>_fp16w_<band>_<recipe>_s<seed>_<sha8>.pt`. |
| `NOTE-1` | RTN scope | RTN `g=128` is a conservative lower bound on quantization error (not GGUF kernel speed or Riemannian codebook optimization). |
| `NOTE-2` | Compute vs storage labeling | `1.5B`/`Llama-1B` labeled `W{b}A32-compute` (FP16-rounded weights, `fp32` matmul); `3B` labeled native `W{b}A16` (`float16 + sdpa`). |
| `NOTE-3` | Scope of QA vs streaming eval | Turn-latched `early_mid` QA equivalence + live per-token causal `L_eval` streaming pass; exact footprint accounting reported alongside `linear_bpw` & `total_model_bpw`. |
| `NOTE-4` | Seed-count caveats | Primary 3-seed (`1.5B`), secondary 2-seed (`3B`), cross-family 1-seed (`Llama-3.2-1B`) explicitly flagged in `verdicts`. |
