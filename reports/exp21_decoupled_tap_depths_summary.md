# CCBG Experiment 21 — Decoupled Causal Tap Depths Summary

- **Phase 1 models:** 5 | **Phase 2 models:** 4 | **Phase 3 models:** 2
- **All comparisons:** Strictly disjoint 3-fold `CAL` CV (`CAL_FIT -> CAL_OPT -> CAL_THRESH`), zero `EVAL` leakage, zero-mutation parallel hooks (`max_abs_causal_u_diff == 0.0`, `max_abs_restore_diff == 0.0`). Note: `bad_finite == 0` on all Phase 1 (5/5), Phase 3 (2/2), and 3/4 Phase 2 models; `SmolLM2-1.7B` `deep_late_s7` has `bad_finite == 6` (confined to perplexity ratio leaves where `IN_EM == 0.0`).

## Phase 2 — Unconfounded Decoupled vs Fixed Gates (`jl64_fp16`, `22.5 KB` `K_train` / `31.3–42.5 KB` total `k=1` overhead)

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
| Llama-3.2-1B | `early_mid` | 3 | `Pinned-Stock` | `L3(0.20),L4(0.20),L5(0.20),L6(0.20),L7(0.20) / L3:last(1.00)` | 0.980 | 0.924 | 0.933 | 0.708 | 0.717 | 1.000 | 0.850 | 0.344 | 116.5 | `—` |
| Llama-3.2-1B | `early_mid` | 3 | `Pinned-Upgraded-1Pass` | `L3(1.00) / L3:last(1.00)` | 0.994 | 0.940 | 1.000 | 0.542 | 0.767 | 1.000 | 0.847 | 0.411 | 42.5 | `—` |
| Llama-3.2-1B | `early_mid` | 3 | `Coupled-Best-1Pass` | `L2(1.00) / L2:mean(1.00)` | 0.993 | 0.961 | 0.983 | 0.236 | 0.917 | 1.000 | 0.849 | 0.467 | 42.5 | `—` |
| Llama-3.2-1B | `early_mid` | 3 | `CAL-Select-k1` | `L3(1.00) / L1:mean(1.00)` | 0.994 | 0.984 | 1.000 | 0.319 | 1.000 | 1.000 | 0.851 | 0.478 | 42.5 | `DECOUPLED_WIN` |
| Llama-3.2-1B | `early_mid` | 3 | `JointTapGate-k1` | `L0(1.00) / L0:mean(1.00)` | 0.997 | 0.919 | 1.000 | 0.417 | 0.800 | 1.000 | 0.851 | 0.389 | 42.5 | `TRAINABLE_GAP` |
| Llama-3.2-1B | `early_mid` | 3 | `DynamicDepthRouter-Margin` | `L3(0.25),L2(0.25),L1(0.25),L0(0.25) / L1:mean(0.25),L0:mean(0.25),L0:last(0.25),L2:mean(0.25)` | 0.997 | 0.968 | 1.000 | 0.278 | 0.917 | 1.000 | 0.846 | 0.456 | 170.1 | `—` |
| Llama-3.2-1B | `late_mid` | 10 | `Pinned-Stock` | `L10(0.20),L11(0.20),L12(0.20),L13(0.20),L14(0.20) / L10:last(1.00)` | 0.906 | 0.889 | 0.800 | 0.514 | 0.683 | 1.000 | 0.660 | 0.000 | 116.5 | `—` |
| Llama-3.2-1B | `late_mid` | 10 | `Pinned-Upgraded-1Pass` | `L10(1.00) / L10:last(1.00)` | 0.982 | 0.897 | 1.000 | 0.458 | 0.717 | 1.000 | 0.668 | 0.000 | 42.5 | `—` |
| Llama-3.2-1B | `late_mid` | 10 | `Coupled-Best-1Pass` | `L9(1.00) / L9:last(1.00)` | 0.974 | 0.924 | 0.983 | 0.458 | 0.883 | 1.000 | 0.671 | 0.000 | 42.5 | `—` |
| Llama-3.2-1B | `late_mid` | 10 | `CAL-Select-k1` | `L3(1.00) / L9:last(1.00)` | 0.993 | 0.962 | 0.983 | 0.319 | 0.883 | 1.000 | 0.669 | 0.000 | 42.5 | `DECOUPLED_WIN` |
| Llama-3.2-1B | `late_mid` | 10 | `JointTapGate-k1` | `L0(1.00) / L9:last(1.00)` | 0.996 | 0.922 | 1.000 | 0.444 | 0.867 | 1.000 | 0.653 | 0.000 | 42.5 | `TRAINABLE_GAP` |
| Llama-3.2-1B | `late_mid` | 10 | `DynamicDepthRouter-Margin` | `L3(0.25),L2(0.25),L4(0.25),L9(0.25) / L9:last(0.25),L10:last(0.25),L1:mean(0.25),L0:mean(0.25)` | 0.997 | 0.980 | 1.000 | 0.403 | 1.000 | 1.000 | 0.672 | 0.000 | 170.1 | `—` |
| Llama-3.2-1B | `deep_late` | 11 | `Pinned-Stock` | `L11(0.20),L12(0.20),L13(0.20),L14(0.20),L15(0.20) / L11:last(1.00)` | 0.909 | 0.884 | 0.767 | 0.514 | 0.783 | 1.000 | 0.857 | 0.344 | 116.5 | `—` |
| Llama-3.2-1B | `deep_late` | 11 | `Pinned-Upgraded-1Pass` | `L11(1.00) / L11:last(1.00)` | 0.975 | 0.885 | 0.950 | 0.361 | 0.800 | 1.000 | 0.850 | 0.433 | 42.5 | `—` |
| Llama-3.2-1B | `deep_late` | 11 | `Coupled-Best-1Pass` | `L9(1.00) / L9:last(1.00)` | 0.974 | 0.924 | 0.983 | 0.458 | 0.883 | 1.000 | 0.860 | 0.422 | 42.5 | `—` |
| Llama-3.2-1B | `deep_late` | 11 | `CAL-Select-k1` | `L3(1.00) / L9:last(1.00)` | 0.993 | 0.962 | 0.983 | 0.319 | 0.883 | 1.000 | 0.854 | 0.422 | 42.5 | `DECOUPLED_WIN` |
| Llama-3.2-1B | `deep_late` | 11 | `JointTapGate-k1` | `L0(1.00) / L11:last(1.00)` | 0.995 | 0.896 | 1.000 | 0.417 | 0.817 | 1.000 | 0.844 | 0.344 | 42.5 | `TRAINABLE_GAP` |
| Llama-3.2-1B | `deep_late` | 11 | `DynamicDepthRouter-Margin` | `L3(0.25),L2(0.25),L4(0.25),L9(0.25) / L9:last(0.25),L11:last(0.25),L10:last(0.25),L1:mean(0.25)` | 0.997 | 0.961 | 1.000 | 0.375 | 0.883 | 1.000 | 0.850 | 0.422 | 170.1 | `—` |
| SmolLM2-1.7B | `early_mid` | 4 | `Pinned-Stock` | `L4(0.20),L5(0.20),L6(0.20),L7(0.20),L8(0.20) / L4:last(1.00)` | 0.994 | 0.766 | 0.983 | 0.347 | 0.350 | 1.000 | 0.519 | 0.167 | 116.5 | `—` |
| SmolLM2-1.7B | `early_mid` | 4 | `Pinned-Upgraded-1Pass` | `L4(1.00) / L4:last(1.00)` | 0.995 | 0.764 | 1.000 | 0.306 | 0.350 | 1.000 | 0.519 | 0.167 | 42.5 | `—` |
| SmolLM2-1.7B | `early_mid` | 4 | `Coupled-Best-1Pass` | `L4(1.00) / L4:mean(1.00)` | 0.996 | 0.971 | 1.000 | 0.278 | 0.917 | 1.000 | 0.481 | 0.167 | 42.5 | `—` |
| SmolLM2-1.7B | `early_mid` | 4 | `CAL-Select-k1` | `L1(1.00) / L3:last(1.00)` | 0.960 | 0.748 | 0.917 | 0.264 | 0.367 | 1.000 | 0.517 | 0.167 | 42.5 | `TRAINABLE_GAP` |
| SmolLM2-1.7B | `early_mid` | 4 | `JointTapGate-k1` | `L0(1.00) / L4:mean(1.00)` | 0.973 | 0.937 | 0.917 | 0.194 | 0.783 | 1.000 | 0.492 | 0.167 | 42.5 | `MIXED_TRADEOFF` |
| SmolLM2-1.7B | `early_mid` | 4 | `DynamicDepthRouter-Margin` | `L1(0.25),L4(0.25),L2(0.25),L0(0.25) / L3:last(0.25),L4:mean(0.25),L0:mean(0.25),L1:mean(0.25)` | 0.995 | 0.968 | 1.000 | 0.264 | 0.917 | 1.000 | 0.508 | 0.167 | 170.1 | `—` |
| SmolLM2-1.7B | `late_mid` | 15 | `Pinned-Stock` | `L15(0.20),L16(0.20),L17(0.20),L18(0.20),L19(0.20) / L15:last(1.00)` | 0.711 | 0.849 | 0.400 | 0.278 | 0.450 | 1.000 | 0.560 | 0.233 | 116.5 | `—` |
| SmolLM2-1.7B | `late_mid` | 15 | `Pinned-Upgraded-1Pass` | `L15(1.00) / L15:last(1.00)` | 0.924 | 0.770 | 0.717 | 0.472 | 0.083 | 1.000 | 0.565 | 0.222 | 42.5 | `—` |
| SmolLM2-1.7B | `late_mid` | 15 | `Coupled-Best-1Pass` | `L6(1.00) / L6:mean(1.00)` | 0.990 | 0.943 | 0.983 | 0.264 | 0.850 | 1.000 | 0.535 | 0.267 | 42.5 | `—` |
| SmolLM2-1.7B | `late_mid` | 15 | `CAL-Select-k1` | `L6(1.00) / L3:last(1.00)` | 0.993 | 0.743 | 0.983 | 0.361 | 0.367 | 1.000 | 0.540 | 0.233 | 42.5 | `TRAINABLE_GAP` |
| SmolLM2-1.7B | `late_mid` | 15 | `JointTapGate-k1` | `L0(1.00) / L0:mean(1.00)` | 0.993 | 0.960 | 1.000 | 0.264 | 0.900 | 1.000 | 0.543 | 0.256 | 42.5 | `MIXED_TRADEOFF` |
| SmolLM2-1.7B | `late_mid` | 15 | `DynamicDepthRouter-Margin` | `L6(0.25),L8(0.25),L7(0.25),L5(0.25) / L3:last(0.25),L5:mean(0.25),L4:mean(0.25),L0:mean(0.25)` | 0.996 | 0.969 | 1.000 | 0.319 | 0.933 | 1.000 | 0.532 | 0.256 | 170.1 | `—` |
| SmolLM2-1.7B | `deep_late` | 19 | `Pinned-Stock` | `L19(0.20),L20(0.20),L21(0.20),L22(0.20),L23(0.20) / L19:last(1.00)` | 0.696 | 0.545 | 0.283 | 0.236 | 0.033 | 0.917 | 0.000 | 0.000 | 116.5 | `—` |
| SmolLM2-1.7B | `deep_late` | 19 | `Pinned-Upgraded-1Pass` | `L19(1.00) / L19:last(1.00)` | 0.878 | 0.880 | 0.583 | 0.347 | 0.717 | 1.000 | 0.000 | 0.000 | 42.5 | `—` |
| SmolLM2-1.7B | `deep_late` | 19 | `Coupled-Best-1Pass` | `L6(1.00) / L6:mean(1.00)` | 0.990 | 0.943 | 0.983 | 0.264 | 0.850 | 1.000 | 0.000 | 0.000 | 42.5 | `—` |
| SmolLM2-1.7B | `deep_late` | 19 | `CAL-Select-k1` | `L6(1.00) / L17:last(1.00)` | 0.995 | 0.928 | 1.000 | 0.333 | 0.867 | 1.000 | 0.000 | 0.000 | 42.5 | `TRAINABLE_GAP` |
| SmolLM2-1.7B | `deep_late` | 19 | `JointTapGate-k1` | `L0(1.00) / L18:last(1.00)` | 0.995 | 0.886 | 1.000 | 0.236 | 0.850 | 1.000 | 0.000 | 0.000 | 42.5 | `TRAINABLE_GAP` |
| SmolLM2-1.7B | `deep_late` | 19 | `DynamicDepthRouter-Margin` | `L6(0.25),L8(0.25),L7(0.25),L5(0.25) / L17:last(0.25),L18:last(0.25),L3:last(0.25),L19:last(0.25)` | 0.997 | 0.954 | 1.000 | 0.292 | 0.883 | 1.000 | 0.000 | 0.000 | 170.1 | `—` |
| Qwen2.5-3B | `early_mid` | 6 | `Pinned-Stock` | `L6(0.20),L7(0.20),L8(0.20),L9(0.20),L10(0.20) / L6:last(1.00)` | 0.992 | 0.830 | 0.967 | 0.444 | 0.533 | 1.000 | 0.629 | 0.133 | 116.5 | `—` |
| Qwen2.5-3B | `early_mid` | 6 | `Pinned-Upgraded-1Pass` | `L6(1.00) / L6:last(1.00)` | 0.997 | 0.830 | 1.000 | 0.306 | 0.517 | 1.000 | 0.624 | 0.133 | 42.5 | `—` |
| Qwen2.5-3B | `early_mid` | 6 | `Coupled-Best-1Pass` | `L0(1.00) / L0:mean(1.00)` | 0.991 | 0.927 | 0.983 | 0.278 | 0.783 | 1.000 | 0.603 | 0.167 | 42.5 | `—` |
| Qwen2.5-3B | `early_mid` | 6 | `CAL-Select-k1` | `L0(1.00) / L5:mean(1.00)` | 0.992 | 0.972 | 1.000 | 0.278 | 0.967 | 1.000 | 0.599 | 0.122 | 42.5 | `DECOUPLED_WIN` |
| Qwen2.5-3B | `early_mid` | 6 | `JointTapGate-k1` | `L0(1.00) / L4:mean(1.00)` | 0.988 | 0.823 | 0.983 | 0.222 | 0.617 | 1.000 | 0.611 | 0.156 | 42.5 | `TRAINABLE_GAP` |
| Qwen2.5-3B | `early_mid` | 6 | `DynamicDepthRouter-Margin` | `L0(0.25),L3(0.25),L2(0.25),L4(0.25) / L5:mean(0.25),L4:mean(0.25),L6:last(0.25),L6:mean(0.25)` | 0.995 | 0.959 | 1.000 | 0.333 | 0.867 | 1.000 | 0.614 | 0.133 | 170.1 | `—` |
| Qwen2.5-3B | `late_mid` | 24 | `Pinned-Stock` | `L24(0.20),L25(0.20),L26(0.20),L27(0.20),L28(0.20) / L24:last(1.00)` | 0.616 | 0.742 | 0.200 | 0.181 | 0.250 | 1.000 | 0.633 | 0.189 | 116.5 | `—` |
| Qwen2.5-3B | `late_mid` | 24 | `Pinned-Upgraded-1Pass` | `L24(1.00) / L24:last(1.00)` | 0.861 | 0.723 | 0.433 | 0.347 | 0.217 | 0.167 | 0.646 | 0.189 | 42.5 | `—` |
| Qwen2.5-3B | `late_mid` | 24 | `Coupled-Best-1Pass` | `L12(1.00) / L12:last(1.00)` | 0.989 | 0.912 | 0.967 | 0.306 | 0.750 | 1.000 | 0.633 | 0.167 | 42.5 | `—` |
| Qwen2.5-3B | `late_mid` | 24 | `CAL-Select-k1` | `L12(1.00) / L12:last(1.00)` | 0.989 | 0.912 | 0.967 | 0.306 | 0.750 | 1.000 | 0.633 | 0.167 | 42.5 | `TRAINABLE_GAP` |
| Qwen2.5-3B | `late_mid` | 24 | `JointTapGate-k1` | `L0(1.00) / L19:last(1.00)` | 0.979 | 0.838 | 0.983 | 0.194 | 0.450 | 1.000 | 0.624 | 0.167 | 42.5 | `TRAINABLE_GAP` |
| Qwen2.5-3B | `late_mid` | 24 | `DynamicDepthRouter-Margin` | `L12(0.25),L9(0.25),L13(0.25),L8(0.25) / L12:last(0.25),L8:last(0.25),L13:last(0.25),L11:last(0.25)` | 0.984 | 0.922 | 0.967 | 0.264 | 0.800 | 1.000 | 0.633 | 0.167 | 170.1 | `—` |

## Phase 2 — Entity-Clustered Paired Bootstrap 95% CIs (`late_mid_s7`, `jl64_fp16`)

| Model | Comparison | Mean Δ min-AUROC | 95% CI | Wilcoxon OOD p | Verdict |
|---|---|---:|---|---:|---|
| Qwen2.5-0.5B | `CAL-Select-k1_vs_Pinned-Upgraded-1Pass` | +0.1328 | [+0.0763, +0.1880] | 0.00000 | `TRAINABLE_GAP` |
| Qwen2.5-0.5B | `CAL-Select-k1_vs_Coupled-Best-1Pass` | +0.0000 | [+0.0000, +0.0000] | 1.00000 | `TRAINABLE_GAP` |
| Qwen2.5-0.5B | `JointTapGate-k1_vs_Pinned-Upgraded-1Pass` | +0.0278 | [-0.0303, +0.0840] | 0.73034 | `TRAINABLE_GAP` |
| Qwen2.5-0.5B | `JointTapGate-k1_vs_Coupled-Best-1Pass` | -0.1050 | [-0.1733, -0.0393] | 0.00000 | `TRAINABLE_GAP` |
| Llama-3.2-1B | `CAL-Select-k1_vs_Pinned-Upgraded-1Pass` | +0.0645 | [+0.0393, +0.0934] | 0.80783 | `DECOUPLED_WIN` |
| Llama-3.2-1B | `CAL-Select-k1_vs_Coupled-Best-1Pass` | +0.0370 | [+0.0192, +0.0570] | 0.00403 | `DECOUPLED_WIN` |
| Llama-3.2-1B | `JointTapGate-k1_vs_Pinned-Upgraded-1Pass` | +0.0255 | [-0.0100, +0.0602] | 0.17060 | `TRAINABLE_GAP` |
| Llama-3.2-1B | `JointTapGate-k1_vs_Coupled-Best-1Pass` | -0.0020 | [-0.0449, +0.0359] | 0.00014 | `TRAINABLE_GAP` |
| SmolLM2-1.7B | `CAL-Select-k1_vs_Pinned-Upgraded-1Pass` | -0.0274 | [-0.1010, +0.0482] | 0.68505 | `TRAINABLE_GAP` |
| SmolLM2-1.7B | `CAL-Select-k1_vs_Coupled-Best-1Pass` | -0.2005 | [-0.2518, -0.1516] | 0.00000 | `TRAINABLE_GAP` |
| SmolLM2-1.7B | `JointTapGate-k1_vs_Pinned-Upgraded-1Pass` | +0.1899 | [+0.1416, +0.2389] | 0.00322 | `MIXED_TRADEOFF` |
| SmolLM2-1.7B | `JointTapGate-k1_vs_Coupled-Best-1Pass` | +0.0168 | [-0.0115, +0.0454] | 0.35988 | `MIXED_TRADEOFF` |
| Qwen2.5-3B | `CAL-Select-k1_vs_Pinned-Upgraded-1Pass` | +0.1891 | [+0.1284, +0.2510] | 0.18397 | `TRAINABLE_GAP` |
| Qwen2.5-3B | `CAL-Select-k1_vs_Coupled-Best-1Pass` | +0.0000 | [+0.0000, +0.0000] | 1.00000 | `TRAINABLE_GAP` |
| Qwen2.5-3B | `JointTapGate-k1_vs_Pinned-Upgraded-1Pass` | +0.1148 | [+0.0478, +0.1799] | 0.06057 | `TRAINABLE_GAP` |
| Qwen2.5-3B | `JointTapGate-k1_vs_Coupled-Best-1Pass` | -0.0743 | [-0.1143, -0.0350] | 0.00007 | `TRAINABLE_GAP` |

## Phase 2 — Level 3A/3B Symmetric Dual-Entity Adversarial Stress (1-Pass, No Splitter)

| Model | `l_attn*` | Active Heads | Head Bytes | `all_tok` AU | `clause_win` AU | `xAttn-Unif` AU | `xAttn-Lrn-mean` AU | `xAttn-Lrn-top3` AU | `L3A/L3B@tau` (Lrn-top3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B | L15 | 2 | 28B | 0.844 | 0.844 | 0.585 | 0.597 | 0.606 | 0.00/0.96 |
| Llama-3.2-1B | L10 | 3 | 64B | 0.932 | 0.932 | 0.620 | 0.616 | 0.653 | 0.00/1.00 |
| SmolLM2-1.7B | L15 | 1 | 64B | 0.859 | 0.859 | 0.547 | 0.646 | 0.705 | 0.17/0.83 |
| Qwen2.5-3B | L13 | 2 | 32B | 0.823 | 0.823 | 0.566 | 0.455 | 0.419 | 0.00/1.00 |

## Phase 2 — Live 1-Pass KV-Cache Parity Audit (`late_mid_s7`)

| Model | Gate | Decision Match | Prefill OK | Decode OK | `causal_u_diff` | `restore_diff` |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | `CAL-Select-k1` | 1.000 | 24/24 | 24/24 | 0.0e+00 | 0.0e+00 |
| Qwen2.5-0.5B | `JointTapGate-k1` | 1.000 | 24/24 | 24/24 | 0.0e+00 | 0.0e+00 |
| Llama-3.2-1B | `CAL-Select-k1` | 1.000 | 24/24 | 24/24 | 0.0e+00 | 0.0e+00 |
| Llama-3.2-1B | `JointTapGate-k1` | 1.000 | 24/24 | 24/24 | 0.0e+00 | 0.0e+00 |
| SmolLM2-1.7B | `CAL-Select-k1` | 1.000 | 24/24 | 24/24 | 0.0e+00 | 0.0e+00 |
| SmolLM2-1.7B | `JointTapGate-k1` | 1.000 | 24/24 | 24/24 | 0.0e+00 | 0.0e+00 |
| Qwen2.5-3B | `CAL-Select-k1` | 1.000 | 24/24 | 24/24 | 0.0e+00 | 0.0e+00 |
| Qwen2.5-3B | `JointTapGate-k1` | 1.000 | 24/24 | 24/24 | 0.0e+00 | 0.0e+00 |

## Phase 2 — Zero-Shot Cross-Schema Transfer (`cinema+literature -> institutions`, `jl64_fp16`)

| Model | Transferred Taps | Method | `OOD` AU | `P5` AU | `OOD@90` | `EM@90` | `AliasEM@90` |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | `L0/L15` | `Pinned-Upgraded-1Pass` | 0.833 | 0.786 | 0.617 | 0.467 | 0.111 |
| Qwen2.5-0.5B | `L0/L15` | `ZeroShot-Transferred` | 0.987 | 0.699 | 1.000 | 0.471 | 0.089 |

## Phase 3 — Decoupled Multi-Shard Backplane (`K=3` Disjoint & `K=6` Overlapping)

| Model | Track | Backplane | Mode | Top-1 Acc | `OOD` Abs | `P5` Blk | `Prose` Blk | `Routed EM` | `Alias EM` | Bleed | `K_train` KB | Scan ms/q |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | K=3 Disjoint | `Pinned-Early` | `fp32` | 0.333 | 1.000 | 0.700 | 1.000 | 0.000 | 0.117 | 0.000 | 3150.0 | 0.431 |
| Qwen2.5-0.5B | K=3 Disjoint | `Pinned-Early` | `jl64` | 0.333 | 1.000 | 0.700 | 1.000 | 0.000 | 0.200 | 0.000 | 112.5 | 0.262 |
| Qwen2.5-0.5B | K=3 Disjoint | `Pinned-Early` | `sign_1bit` | 0.333 | 1.000 | 0.667 | 1.000 | 0.000 | 0.217 | 0.000 | 98.4 | 3.984 |
| Qwen2.5-0.5B | K=3 Disjoint | `Pinned-Late-Stock` | `fp32` | 0.833 | 0.900 | 0.833 | 1.000 | 0.128 | 0.000 | 0.000 | 3150.0 | 0.481 |
| Qwen2.5-0.5B | K=3 Disjoint | `Pinned-Late-Stock` | `jl64` | 0.833 | 0.900 | 0.833 | 1.000 | 0.189 | 0.017 | 0.000 | 112.5 | 0.289 |
| Qwen2.5-0.5B | K=3 Disjoint | `Pinned-Late-Stock` | `sign_1bit` | 0.833 | 0.900 | 0.833 | 1.000 | 0.172 | 0.017 | 0.000 | 98.4 | 3.945 |
| Qwen2.5-0.5B | K=3 Disjoint | `Pinned-Late-Upgraded` | `fp32` | 0.833 | 0.833 | 0.867 | 1.000 | 0.339 | 0.150 | 0.000 | 3150.0 | 0.512 |
| Qwen2.5-0.5B | K=3 Disjoint | `Pinned-Late-Upgraded` | `jl64` | 0.833 | 0.900 | 0.867 | 1.000 | 0.339 | 0.100 | 0.000 | 112.5 | 0.417 |
| Qwen2.5-0.5B | K=3 Disjoint | `Pinned-Late-Upgraded` | `sign_1bit` | 0.833 | 0.833 | 0.867 | 1.000 | 0.339 | 0.117 | 0.000 | 98.4 | 4.568 |
| Qwen2.5-0.5B | K=3 Disjoint | `Decoupled-TapGate-Backplane` | `fp32` | 0.733 | 1.000 | 1.000 | 1.000 | 0.283 | 0.167 | 0.000 | 630.0 | 0.158 |
| Qwen2.5-0.5B | K=3 Disjoint | `Decoupled-TapGate-Backplane` | `jl64` | 0.733 | 1.000 | 1.000 | 1.000 | 0.283 | 0.167 | 0.000 | 22.5 | 0.120 |
| Qwen2.5-0.5B | K=3 Disjoint | `Decoupled-TapGate-Backplane` | `sign_1bit` | 0.733 | 1.000 | 1.000 | 1.000 | 0.283 | 0.150 | 0.000 | 19.7 | 0.952 |
| Qwen2.5-0.5B | K=6 Overlap | `Pinned-Early` | `fp32` | 0.994 | 1.000 | 0.500 | 1.000 | 0.000 | 0.167 | 0.000 | 3150.0 | 0.998 |
| Qwen2.5-0.5B | K=6 Overlap | `Pinned-Early` | `jl64` | 0.989 | 1.000 | 0.533 | 1.000 | 0.000 | 0.200 | 0.000 | 112.5 | 0.358 |
| Qwen2.5-0.5B | K=6 Overlap | `Pinned-Early` | `sign_1bit` | 1.000 | 1.000 | 0.500 | 1.000 | 0.000 | 0.250 | 0.000 | 98.4 | 5.266 |
| Qwen2.5-0.5B | K=6 Overlap | `Pinned-Late-Stock` | `fp32` | 0.383 | 0.733 | 0.600 | 1.000 | 0.094 | 0.000 | 0.183 | 3150.0 | 0.599 |
| Qwen2.5-0.5B | K=6 Overlap | `Pinned-Late-Stock` | `jl64` | 0.578 | 0.700 | 0.500 | 1.000 | 0.156 | 0.000 | 0.206 | 112.5 | 0.390 |
| Qwen2.5-0.5B | K=6 Overlap | `Pinned-Late-Stock` | `sign_1bit` | 0.644 | 0.733 | 0.600 | 1.000 | 0.167 | 0.000 | 0.089 | 98.4 | 5.211 |
| Qwen2.5-0.5B | K=6 Overlap | `Pinned-Late-Upgraded` | `fp32` | 0.983 | 0.767 | 0.633 | 1.000 | 0.261 | 0.117 | 0.011 | 3150.0 | 0.665 |
| Qwen2.5-0.5B | K=6 Overlap | `Pinned-Late-Upgraded` | `jl64` | 0.989 | 0.867 | 0.700 | 1.000 | 0.261 | 0.083 | 0.011 | 112.5 | 0.505 |
| Qwen2.5-0.5B | K=6 Overlap | `Pinned-Late-Upgraded` | `sign_1bit` | 0.989 | 0.867 | 0.633 | 1.000 | 0.261 | 0.100 | 0.011 | 98.4 | 5.894 |
| Qwen2.5-0.5B | K=6 Overlap | `Decoupled-TapGate-Backplane` | `fp32` | 0.994 | 1.000 | 0.500 | 1.000 | 0.000 | 0.200 | 0.000 | 630.0 | 0.182 |
| Qwen2.5-0.5B | K=6 Overlap | `Decoupled-TapGate-Backplane` | `jl64` | 0.989 | 1.000 | 0.500 | 1.000 | 0.000 | 0.200 | 0.000 | 22.5 | 0.102 |
| Qwen2.5-0.5B | K=6 Overlap | `Decoupled-TapGate-Backplane` | `sign_1bit` | 0.994 | 1.000 | 0.500 | 1.000 | 0.000 | 0.183 | 0.000 | 19.7 | 1.260 |
| Qwen2.5-1.5B | K=3 Disjoint | `Pinned-Early` | `fp32` | 0.633 | 1.000 | 0.833 | 1.000 | 0.211 | 0.067 | 0.000 | 5400.0 | 0.493 |
| Qwen2.5-1.5B | K=3 Disjoint | `Pinned-Early` | `jl64` | 0.633 | 1.000 | 0.800 | 1.000 | 0.211 | 0.067 | 0.000 | 112.5 | 0.302 |
| Qwen2.5-1.5B | K=3 Disjoint | `Pinned-Early` | `sign_1bit` | 0.633 | 1.000 | 0.900 | 1.000 | 0.211 | 0.067 | 0.000 | 168.8 | 5.668 |
| Qwen2.5-1.5B | K=3 Disjoint | `Pinned-Late-Stock` | `fp32` | 0.889 | 0.700 | 1.000 | 1.000 | 0.322 | 0.000 | 0.000 | 5400.0 | 0.536 |
| Qwen2.5-1.5B | K=3 Disjoint | `Pinned-Late-Stock` | `jl64` | 0.889 | 1.000 | 1.000 | 1.000 | 0.050 | 0.000 | 0.000 | 112.5 | 0.312 |
| Qwen2.5-1.5B | K=3 Disjoint | `Pinned-Late-Stock` | `sign_1bit` | 0.889 | 0.700 | 1.000 | 1.000 | 0.361 | 0.000 | 0.000 | 168.8 | 5.652 |
| Qwen2.5-1.5B | K=3 Disjoint | `Pinned-Late-Upgraded` | `fp32` | 0.889 | 0.800 | 0.733 | 1.000 | 0.606 | 0.217 | 0.000 | 5400.0 | 0.837 |
| Qwen2.5-1.5B | K=3 Disjoint | `Pinned-Late-Upgraded` | `jl64` | 0.889 | 0.767 | 0.800 | 1.000 | 0.606 | 0.183 | 0.000 | 112.5 | 0.688 |
| Qwen2.5-1.5B | K=3 Disjoint | `Pinned-Late-Upgraded` | `sign_1bit` | 0.889 | 0.800 | 0.767 | 1.000 | 0.606 | 0.217 | 0.000 | 168.8 | 6.530 |
| Qwen2.5-1.5B | K=3 Disjoint | `Decoupled-TapGate-Backplane` | `fp32` | 0.989 | 0.967 | 0.933 | 1.000 | 0.828 | 0.400 | 0.000 | 1080.0 | 0.196 |
| Qwen2.5-1.5B | K=3 Disjoint | `Decoupled-TapGate-Backplane` | `jl64` | 0.989 | 0.967 | 0.933 | 1.000 | 0.833 | 0.400 | 0.000 | 22.5 | 0.117 |
| Qwen2.5-1.5B | K=3 Disjoint | `Decoupled-TapGate-Backplane` | `sign_1bit` | 0.989 | 0.967 | 0.933 | 1.000 | 0.828 | 0.400 | 0.000 | 33.8 | 1.299 |
| Qwen2.5-1.5B | K=6 Overlap | `Pinned-Early` | `fp32` | 1.000 | 1.000 | 0.533 | 1.000 | 0.000 | 0.150 | 0.000 | 5400.0 | 0.636 |
| Qwen2.5-1.5B | K=6 Overlap | `Pinned-Early` | `jl64` | 1.000 | 1.000 | 0.500 | 1.000 | 0.000 | 0.150 | 0.000 | 112.5 | 0.451 |
| Qwen2.5-1.5B | K=6 Overlap | `Pinned-Early` | `sign_1bit` | 0.994 | 1.000 | 0.500 | 1.000 | 0.000 | 0.167 | 0.000 | 168.8 | 6.969 |
| Qwen2.5-1.5B | K=6 Overlap | `Pinned-Late-Stock` | `fp32` | 0.361 | 0.733 | 0.867 | 1.000 | 0.089 | 0.000 | 0.094 | 5400.0 | 0.663 |
| Qwen2.5-1.5B | K=6 Overlap | `Pinned-Late-Stock` | `jl64` | 0.378 | 0.900 | 1.000 | 1.000 | 0.078 | 0.000 | 0.056 | 112.5 | 0.439 |
| Qwen2.5-1.5B | K=6 Overlap | `Pinned-Late-Stock` | `sign_1bit` | 0.489 | 0.800 | 0.867 | 1.000 | 0.178 | 0.000 | 0.067 | 168.8 | 6.979 |
| Qwen2.5-1.5B | K=6 Overlap | `Pinned-Late-Upgraded` | `fp32` | 0.989 | 0.800 | 0.567 | 1.000 | 0.444 | 0.233 | 0.006 | 5400.0 | 1.020 |
| Qwen2.5-1.5B | K=6 Overlap | `Pinned-Late-Upgraded` | `jl64` | 0.983 | 0.700 | 0.700 | 1.000 | 0.450 | 0.200 | 0.006 | 112.5 | 0.765 |
| Qwen2.5-1.5B | K=6 Overlap | `Pinned-Late-Upgraded` | `sign_1bit` | 0.989 | 0.867 | 0.633 | 1.000 | 0.444 | 0.233 | 0.006 | 168.8 | 7.733 |
| Qwen2.5-1.5B | K=6 Overlap | `Decoupled-TapGate-Backplane` | `fp32` | 0.989 | 1.000 | 0.800 | 1.000 | 0.000 | 0.250 | 0.000 | 1080.0 | 0.169 |
| Qwen2.5-1.5B | K=6 Overlap | `Decoupled-TapGate-Backplane` | `jl64` | 0.994 | 1.000 | 0.800 | 1.000 | 0.000 | 0.217 | 0.000 | 22.5 | 0.195 |
| Qwen2.5-1.5B | K=6 Overlap | `Decoupled-TapGate-Backplane` | `sign_1bit` | 0.989 | 1.000 | 0.800 | 1.000 | 0.000 | 0.250 | 0.000 | 33.8 | 1.554 |
