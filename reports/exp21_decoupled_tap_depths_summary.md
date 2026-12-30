# CCBG Experiment 21 — Decoupled Causal Tap Depths Summary

- **Phase 1 models:** 5 | **Phase 2 models:** 1 | **Phase 3 models:** 0
- **All comparisons:** Strictly disjoint 3-fold `CAL` CV (`CAL_FIT -> CAL_OPT -> CAL_THRESH`), zero `EVAL` leakage, `bad_finite == 0`, zero-mutation parallel hooks (`max_abs_causal_u_diff == 0.0`, `max_abs_restore_diff == 0.0`).

## Phase 2 — Unconfounded Decoupled vs Fixed Gates (`jl64_fp16`, `22.5–30 KB` index)

| Model | Band | `l0` | Method | Taps (`key` / `rel`) | `OOD` AU | `P5` AU | `OOD@90` | `AdvSub@90` | `P5@90` | `Prose` | `EM@90` | `AliasEM@90` | `KB` | Verdict |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B | `early_mid` | 4 | `Pinned-Stock` | `L4(0.20),L5(0.20),L6(0.20),L7(0.20),L8(0.20) / L4:last(1.00)` | 0.841 | 0.729 | 0.700 | 0.361 | 0.333 | 1.000 | 0.482 | 0.122 | 114.3 | `—` |
| Qwen2.5-0.5B | `early_mid` | 4 | `Pinned-Upgraded-1Pass` | `L4(1.00) / L4:last(1.00)` | 0.990 | 0.727 | 0.983 | 0.389 | 0.333 | 1.000 | 0.479 | 0.122 | 31.3 | `—` |
| Qwen2.5-0.5B | `early_mid` | 4 | `Coupled-Best-1Pass` | `L1(1.00) / L1:mean(1.00)` | 0.991 | 0.966 | 1.000 | 0.347 | 0.933 | 1.000 | 0.444 | 0.122 | 31.3 | `—` |
| Qwen2.5-0.5B | `early_mid` | 4 | `CAL-Select-k1` | `L2(1.00) / L3:mean(1.00)` | 0.995 | 0.956 | 1.000 | 0.292 | 0.867 | 1.000 | 0.447 | 0.122 | 31.3 | `MIXED_TRADEOFF` |
| Qwen2.5-0.5B | `early_mid` | 4 | `JointTapGate-k1` | `L0(1.00) / L0:mean(1.00)` | 0.995 | 0.651 | 1.000 | 0.417 | 0.233 | 1.000 | 0.433 | 0.122 | 31.3 | `TRAINABLE_GAP` |
| Qwen2.5-0.5B | `early_mid` | 4 | `DynamicDepthRouter-Margin` | `L2(0.25),L1(0.25),L4(0.25),L0(0.25) / L3:mean(0.25),L4:mean(0.25),L1:mean(0.25),L0:mean(0.25)` | 0.995 | 0.975 | 1.000 | 0.319 | 0.933 | 1.000 | 0.458 | 0.122 | 125.1 | `—` |
| Qwen2.5-0.5B | `late_mid` | 15 | `Pinned-Stock` | `L15(0.20),L16(0.20),L17(0.20),L18(0.20),L19(0.20) / L15:last(1.00)` | 0.652 | 0.821 | 0.250 | 0.125 | 0.167 | 1.000 | 0.310 | 0.111 | 114.3 | `—` |
| Qwen2.5-0.5B | `late_mid` | 15 | `Pinned-Upgraded-1Pass` | `L15(1.00) / L15:last(1.00)` | 0.827 | 0.781 | 0.433 | 0.264 | 0.100 | 0.917 | 0.308 | 0.078 | 31.3 | `—` |
| Qwen2.5-0.5B | `late_mid` | 15 | `Coupled-Best-1Pass` | `L5(1.00) / L5:mean(1.00)` | 0.981 | 0.913 | 0.950 | 0.264 | 0.717 | 1.000 | 0.335 | 0.133 | 31.3 | `—` |
| Qwen2.5-0.5B | `late_mid` | 15 | `CAL-Select-k1` | `L5(1.00) / L5:mean(1.00)` | 0.981 | 0.913 | 0.950 | 0.264 | 0.717 | 1.000 | 0.335 | 0.133 | 31.3 | `TRAINABLE_GAP` |
| Qwen2.5-0.5B | `late_mid` | 15 | `JointTapGate-k1` | `L0(1.00) / L15:last(1.00)` | 0.995 | 0.808 | 1.000 | 0.417 | 0.533 | 1.000 | 0.332 | 0.111 | 31.3 | `TRAINABLE_GAP` |
| Qwen2.5-0.5B | `late_mid` | 15 | `DynamicDepthRouter-Margin` | `L5(0.25),L6(0.25),L2(0.25),L11(0.25) / L5:mean(0.25),L15:last(0.25),L6:mean(0.25),L3:mean(0.25)` | 0.993 | 0.959 | 0.983 | 0.347 | 0.950 | 1.000 | 0.351 | 0.111 | 125.1 | `—` |
| Qwen2.5-0.5B | `deep_late` | 19 | `Pinned-Stock` | `L19(0.20),L20(0.20),L21(0.20),L22(0.20),L23(0.20) / L19:last(1.00)` | 0.656 | 0.702 | 0.300 | 0.319 | 0.050 | 1.000 | 0.518 | 0.122 | 114.3 | `—` |
| Qwen2.5-0.5B | `deep_late` | 19 | `Pinned-Upgraded-1Pass` | `L19(1.00) / L19:last(1.00)` | 0.857 | 0.772 | 0.617 | 0.333 | 0.133 | 1.000 | 0.517 | 0.078 | 31.3 | `—` |
| Qwen2.5-0.5B | `deep_late` | 19 | `Coupled-Best-1Pass` | `L5(1.00) / L5:mean(1.00)` | 0.981 | 0.913 | 0.950 | 0.264 | 0.717 | 1.000 | 0.542 | 0.144 | 31.3 | `—` |
| Qwen2.5-0.5B | `deep_late` | 19 | `CAL-Select-k1` | `L5(1.00) / L5:mean(1.00)` | 0.981 | 0.913 | 0.950 | 0.264 | 0.717 | 1.000 | 0.542 | 0.144 | 31.3 | `TRAINABLE_GAP` |
| Qwen2.5-0.5B | `deep_late` | 19 | `JointTapGate-k1` | `L0(1.00) / L17:last(1.00)` | 0.995 | 0.786 | 1.000 | 0.417 | 0.500 | 1.000 | 0.540 | 0.133 | 31.3 | `TRAINABLE_GAP` |
| Qwen2.5-0.5B | `deep_late` | 19 | `DynamicDepthRouter-Margin` | `L5(0.25),L6(0.25),L2(0.25),L11(0.25) / L5:mean(0.25),L16:last(0.25),L15:last(0.25),L6:mean(0.25)` | 0.993 | 0.943 | 0.983 | 0.347 | 0.850 | 1.000 | 0.560 | 0.133 | 125.1 | `—` |

## Phase 2 — Entity-Clustered Paired Bootstrap 95% CIs (`late_mid_s7`, `jl64_fp16`)

| Model | Comparison | Mean Δ min-AUROC | 95% CI | Wilcoxon OOD p | Verdict |
|---|---|---:|---|---:|---|
| Qwen2.5-0.5B | `CAL-Select-k1_vs_Pinned-Upgraded-1Pass` | +0.1328 | [+0.0763, +0.1880] | 0.00000 | `TRAINABLE_GAP` |
| Qwen2.5-0.5B | `CAL-Select-k1_vs_Coupled-Best-1Pass` | +0.0000 | [+0.0000, +0.0000] | 1.00000 | `TRAINABLE_GAP` |
| Qwen2.5-0.5B | `JointTapGate-k1_vs_Pinned-Upgraded-1Pass` | +0.0278 | [-0.0303, +0.0840] | 0.73034 | `TRAINABLE_GAP` |
| Qwen2.5-0.5B | `JointTapGate-k1_vs_Coupled-Best-1Pass` | -0.1050 | [-0.1733, -0.0393] | 0.00000 | `TRAINABLE_GAP` |

## Phase 2 — Level 3A/3B Symmetric Dual-Entity Adversarial Stress (1-Pass, No Splitter)

| Model | `l_attn*` | Active Heads | Head Bytes | `all_tok` AU | `clause_win` AU | `xAttn-Unif` AU | `xAttn-Lrn-mean` AU | `xAttn-Lrn-top3` AU | `L3A/L3B@tau` (Lrn-top3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B | L15 | 2 | 28B | 0.844 | 0.844 | 0.585 | 0.597 | 0.606 | 0.00/0.96 |

## Phase 2 — Live 1-Pass KV-Cache Parity Audit (`late_mid_s7`)

| Model | Gate | Decision Match | Prefill OK | Decode OK | `causal_u_diff` | `restore_diff` |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | `CAL-Select-k1` | 1.000 | 24/24 | 24/24 | 0.0e+00 | 0.0e+00 |
| Qwen2.5-0.5B | `JointTapGate-k1` | 1.000 | 24/24 | 24/24 | 0.0e+00 | 0.0e+00 |

## Phase 2 — Zero-Shot Cross-Schema Transfer (`cinema+literature -> institutions`, `jl64_fp16`)

| Model | Transferred Taps | Method | `OOD` AU | `P5` AU | `OOD@90` | `EM@90` | `AliasEM@90` |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | `L0/L15` | `Pinned-Upgraded-1Pass` | 0.833 | 0.786 | 0.617 | 0.467 | 0.111 |
| Qwen2.5-0.5B | `L0/L15` | `ZeroShot-Transferred` | 0.987 | 0.699 | 1.000 | 0.471 | 0.089 |
