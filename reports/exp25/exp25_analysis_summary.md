# Exp 25 Automated Analysis Summary (`microsoft/Aion-1.0-Instruct-2.3B`)

- **Phase 1:** `reports/exp25/exp21_phase1_atlas_aion_1p0_instruct_2p3b.json` (`device=cpu`, `dtype=float32`, `attn=sdpa`, `wall=4168.51s`, `bad_finite=0`)
- **Phase 2 (Original GPU `fp16`):** `reports/exp25/exp21_phase2_gates_aion_1p0_instruct_2p3b.json` (`device=cuda`, `dtype=float16`, `attn=sdpa`, `wall=3069.69s`, `bad_finite=7`, `bare_old_world_em=0.0`)
- **Phase 2 (Primary Pure-CPU `fp32` Rescore, Routed `CAL_THRESH`):** `reports/exp25/exp25_phase2_fp32_rescore.json` (`device=cpu`, `dtype=float32`, `attn=sdpa`, `part2_wall=6625.68s`, `bad_finite=0`, `bare_old_world_qstrip_em_fp32=0.5417`)

## H4 Runtime & Causal Invariants
- `disjoint_cal_audit`: `{'all_clean': True, 'n_cal_null_alias_pairs': 48}`
- `early_mid_s7` (`L_write=[5, 6, 7, 8, 9]`, `l0=5`): `causal_u=0.0`, `restore=0.0`, `nan_skips=0`, `erank=2.6502`, `ce=4.1296->0.0021`, `PPLx(fp16->fp32)=0.9976->0.9975`, `OldRet_qstrip=0.6154`, `cos_in_fp32=[0.9441, 0.9751]`
- `late_mid_s7` (`L_write=[18, 19, 20, 21, 22]`, `l0=18`): `causal_u=0.0`, `restore=0.0`, `nan_skips=0`, `erank=2.8998`, `ce=4.1296->0.0012`, `PPLx(fp16->fp32)=1.0051->1.0071`, `OldRet_qstrip=0.1538`, `cos_in_fp32=[0.7878, 0.9751]`
- `deep_late_s7` (`L_write=[23, 24, 25, 26, 27]`, `l0=23`): `causal_u=0.0`, `restore=0.0`, `nan_skips=0`, `erank=3.1055`, `ce=4.1296->0.0019`, `PPLx(fp16->fp32)=nan->1.0021`, `OldRet_qstrip=0.2308`, `cos_in_fp32=[0.6907, 0.9751]`
- Parity `CAL-Select-k1` (live GPU): `match=1.0` (`prefill=24/24`, `decode=24/24`), `causal_u=0.0`, `restore=0.0`, `max_g_diff=0.0`
- Parity `JointTapGate-k1` (live GPU): `match=1.0` (`prefill=24/24`, `decode=24/24`), `causal_u=0.0`, `restore=0.0`, `max_g_diff=0.0`

## Phase 2 Results — ALL 13 Methods & Calibrated Operating Points (Pure CPU `fp32` Rescore, Routed `CAL_THRESH`)

### Key Mode: `dedup_fp16`

**early_mid_s7** (`L_write=[5, 6, 7, 8, 9]`, `l0=5`)

| Method | OOD AU | P5 AU | min AU | Adv AU | In@cal | OOD@cal | P5@cal | Pr@cal | OOD@90 | P5@90 | Pr@90 | PPLx@90 | Key Taps | Rel Taps | KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `Pinned-Stock` | 0.9556 | 0.9314 | **0.9314** | 0.6993 | 0.985 | 0.767 | 0.467 | 1.000 | 0.867 | 0.783 | 1.000 | 1.0000 | `L5(0.20),L6(0.20),L7(0.20),L8(0.20),L9(0.20)` | `L5:last(1.00)` | 3604.0 |
| `Pinned-Cos-1Pass` | 0.9966 | 0.9286 | **0.9286** | 0.6546 | 0.979 | 1.000 | 0.467 | 1.000 | 1.000 | 0.783 | 1.000 | 1.0000 | `L5(1.00)` | `L5:last(1.00)` | 724.0 |
| `Pinned-Upgraded-1Pass` | 0.9938 | 0.9306 | **0.9306** | 0.6551 | 0.986 | 0.933 | 0.467 | 1.000 | 1.000 | 0.800 | 1.000 | 1.0000 | `L5(1.00)` | `L5:last(1.00)` | 740.0 |
| `Pinned-Upgraded-Mean-1Pass` | 0.9944 | 0.9507 | **0.9507** | 0.7130 | 0.982 | 0.933 | 0.383 | 1.000 | 1.000 | 0.867 | 1.000 | 1.0000 | `L5(1.00)` | `L5:mean(1.00)` | 740.0 |
| `Coupled-Best-1Pass` | 0.9887 | 0.9556 | **0.9556** | 0.6985 | 0.975 | 0.933 | 0.483 | 1.000 | 0.967 | 0.867 | 1.000 | 1.0000 | `L4(1.00)` | `L4:mean(1.00)` | 740.0 |
| `Uniform-All-Pre` | 0.9896 | 0.7889 | **0.7889** | 0.6242 | 0.978 | 0.933 | 0.383 | 1.000 | 0.967 | 0.550 | 1.000 | 1.0000 | `L0(0.17),L1(0.17),L2(0.17),L3(0.17),L4(0.17),L5(0.17)` | `L0:last(0.17),L1:last(0.17),L2:last(0.17),L3:last(0.17),L4:last(0.17),L5:last(0.17)` | 4440.1 |
| `CAL-Select-k1` | 0.9887 | 0.9328 | **0.9328** | 0.6852 | 0.936 | 0.933 | 0.533 | 1.000 | 0.983 | 0.833 | 1.000 | 1.0000 | `L0(1.00)` | `L4:mean(1.00)` | 740.0 |
| `CAL-Select-k2` | 0.9944 | 0.9575 | **0.9575** | 0.6861 | 0.989 | 0.933 | 0.383 | 1.000 | 1.000 | 0.883 | 1.000 | 1.0000 | `L0(0.50),L5(0.50)` | `L4:mean(0.50),L1:mean(0.50)` | 1480.0 |
| `JointTapGate-k1` | 0.9873 | 0.9060 | **0.9060** | 0.7054 | 0.915 | 0.933 | 0.600 | 1.000 | 0.967 | 0.683 | 1.000 | 1.0000 | `L0(1.00)` | `L5:mean(1.00)` | 740.0 |
| `JointTapGate-k2` | 0.9885 | 0.9024 | **0.9024** | 0.6790 | 0.957 | 0.933 | 0.517 | 1.000 | 0.950 | 0.700 | 1.000 | 1.0000 | `L0(0.63),L5(0.37)` | `L5:mean(0.51),L4:mean(0.49)` | 1480.0 |
| `DynamicDepthRouter-Margin` | 0.9951 | 0.9758 | **0.9758** | 0.6625 | 0.989 | 0.917 | 0.417 | 1.000 | 1.000 | 0.967 | 1.000 | 1.0000 | `L0(0.25),L5(0.25),L4(0.25),L3(0.25)` | `L4:mean(0.25),L1:mean(0.25),L3:mean(0.25),L4:last(0.25)` | 2960.1 |
| `PostWrite-Late-g_rel` | 0.9913 | 0.8868 | **0.8868** | 0.7763 | 0.946 | 0.933 | 0.700 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(1.00)` | `L18:last(1.00)` | 740.0 |
| `EVAL-Oracle-Ceiling` | 0.9883 | 0.9698 | **0.9698** | 0.6404 | 0.978 | 0.950 | 0.583 | 1.000 | 0.967 | 0.933 | 1.000 | 1.0000 | `L3(1.00)` | `L3:mean(1.00)` | 740.0 |

Bootstrap 95% CIs (`n_boot=10000`, entity-clustered `min(OOD, P5)`):
- `CAL-Select-k1_vs_Pinned-Upgraded-1Pass`: `+0.00211` `[-0.02925, +0.03663]` (`wilcoxon_ood_p=3e-06`)
- `CAL-Select-k1_vs_Coupled-Best-1Pass`: `-0.02289` `[-0.03668, -0.01087]` (`wilcoxon_ood_p=0.00046`)
- `CAL-Select-k2_vs_Pinned-Upgraded-1Pass`: `+0.02690` `[+0.00079, +0.05776]` (`wilcoxon_ood_p=0.009932`)
- `CAL-Select-k2_vs_Coupled-Best-1Pass`: `+0.00190` `[-0.01097, +0.01529]` (`wilcoxon_ood_p=0.030985`)
- `CAL-Select-k2_vs_CAL-Select-k1`: `+0.02479` `[+0.01373, +0.03728]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k1_vs_Pinned-Upgraded-1Pass`: `-0.02468` `[-0.06053, +0.01117]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k1_vs_Coupled-Best-1Pass`: `-0.04968` `[-0.07904, -0.02406]` (`wilcoxon_ood_p=3.5e-05`)
- `JointTapGate-k2_vs_Pinned-Upgraded-1Pass`: `-0.02822` `[-0.06641, +0.00874]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k2_vs_Coupled-Best-1Pass`: `-0.05322` `[-0.08234, -0.02837]` (`wilcoxon_ood_p=4e-06`)
- `JointTapGate-k2_vs_CAL-Select-k1`: `-0.03032` `[-0.05814, -0.00589]` (`wilcoxon_ood_p=0.370741`)
- `DynamicDepthRouter-Margin_vs_Pinned-Upgraded-1Pass`: `+0.04512` `[+0.02227, +0.07410]` (`wilcoxon_ood_p=0.00073`)
- `DynamicDepthRouter-Margin_vs_Coupled-Best-1Pass`: `+0.02012` `[+0.00726, +0.03587]` (`wilcoxon_ood_p=0.004032`)
- `DynamicDepthRouter-Margin_vs_CAL-Select-k1`: `+0.04301` `[+0.02672, +0.06134]` (`wilcoxon_ood_p=1e-06`)
Regime verdicts (full-720; note GPU `fp16` EM caveat): `{'CAL-Select-k1': 'MIXED_TRADEOFF', 'CAL-Select-k2': 'MIXED_TRADEOFF', 'JointTapGate-k1': 'TRAINABLE_GAP', 'JointTapGate-k2': 'TRAINABLE_GAP', 'DynamicDepthRouter-Margin': 'DECOUPLED_WIN'}`

**late_mid_s7** (`L_write=[18, 19, 20, 21, 22]`, `l0=18`)

| Method | OOD AU | P5 AU | min AU | Adv AU | In@cal | OOD@cal | P5@cal | Pr@cal | OOD@90 | P5@90 | Pr@90 | PPLx@90 | Key Taps | Rel Taps | KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `Pinned-Stock` | 0.6257 | 0.6995 | **0.6257** | 0.5035 | 0.690 | 0.467 | 0.717 | 1.000 | 0.217 | 0.050 | 0.917 | 0.9987 | `L18(0.20),L19(0.20),L20(0.20),L21(0.20),L22(0.20)` | `L18:last(1.00)` | 3604.0 |
| `Pinned-Cos-1Pass` | 0.6195 | 0.9332 | **0.6195** | 0.3876 | 0.963 | 0.050 | 0.683 | 1.000 | 0.233 | 0.850 | 1.000 | 1.0000 | `L18(1.00)` | `L18:last(1.00)` | 724.0 |
| `Pinned-Upgraded-1Pass` | 0.9750 | 0.9093 | **0.9093** | 0.7264 | 0.940 | 0.917 | 0.683 | 1.000 | 0.950 | 0.850 | 1.000 | 1.0000 | `L18(1.00)` | `L18:last(1.00)` | 740.0 |
| `Pinned-Upgraded-Mean-1Pass` | 0.9664 | 0.8092 | **0.8092** | 0.7182 | 0.943 | 0.917 | 0.283 | 1.000 | 0.933 | 0.483 | 1.000 | 1.0000 | `L18(1.00)` | `L18:mean(1.00)` | 740.0 |
| `Coupled-Best-1Pass` | 0.9887 | 0.9556 | **0.9556** | 0.6985 | 0.975 | 0.933 | 0.483 | 1.000 | 0.967 | 0.867 | 1.000 | 1.0000 | `L4(1.00)` | `L4:mean(1.00)` | 740.0 |
| `Uniform-All-Pre` | 0.9935 | 0.9185 | **0.9185** | 0.6969 | 0.965 | 0.967 | 0.333 | 1.000 | 1.000 | 0.683 | 1.000 | 1.0000 | `L0(0.05),L1(0.05),L2(0.05),L3(0.05),L4(0.05),L5(0.05),L6(0.05),L7(0.05),L8(0.05),L9(0.05),L10(0.05),L11(0.05),L12(0.05),L13(0.05),L14(0.05),L15(0.05),L16(0.05),L17(0.05),L18(0.05)` | `L0:last(0.05),L1:last(0.05),L2:last(0.05),L3:last(0.05),L4:last(0.05),L5:last(0.05),L6:last(0.05),L7:last(0.05),L8:last(0.05),L9:last(0.05),L10:last(0.05),L11:last(0.05),L12:last(0.05),L13:last(0.05),L14:last(0.05),L15:last(0.05),L16:last(0.05),L17:last(0.05),L18:last(0.05)` | 14060.2 |
| `CAL-Select-k1` | 0.9913 | 0.8868 | **0.8868** | 0.7763 | 0.946 | 0.933 | 0.700 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(1.00)` | `L18:last(1.00)` | 740.0 |
| `CAL-Select-k2` | 0.9949 | 0.9414 | **0.9414** | 0.6347 | 0.986 | 0.933 | 0.600 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(0.50),L5(0.50)` | `L18:last(0.50),L17:last(0.50)` | 1480.0 |
| `JointTapGate-k1` | 0.9909 | 0.8844 | **0.8844** | 0.7219 | 0.947 | 0.933 | 0.767 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(1.00)` | `L18:last(1.00)` | 740.0 |
| `JointTapGate-k2` | 0.9950 | 0.9097 | **0.9097** | 0.6199 | 0.975 | 0.967 | 0.767 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(0.75),L7(0.25)` | `L18:last(1.00),L0:last(0.00)` | 1480.0 |
| `DynamicDepthRouter-Margin` | 0.9968 | 0.9452 | **0.9452** | 0.5930 | 0.986 | 0.967 | 0.417 | 1.000 | 1.000 | 0.867 | 1.000 | 1.0000 | `L0(0.25),L5(0.25),L4(0.25),L8(0.25)` | `L18:last(0.25),L17:last(0.25),L16:last(0.25),L15:last(0.25)` | 2960.1 |
| `PostWrite-Late-g_rel` | 0.9902 | 0.8929 | **0.8929** | 0.7637 | 0.938 | 0.933 | 0.683 | 1.000 | 1.000 | 0.867 | 1.000 | 1.0000 | `L0(1.00)` | `L23:last(1.00)` | 740.0 |
| `EVAL-Oracle-Ceiling` | 0.9962 | 0.9726 | **0.9726** | 0.6401 | 0.989 | 0.933 | 0.267 | 1.000 | 1.000 | 0.950 | 1.000 | 1.0000 | `L4(1.00)` | `L11:last(1.00)` | 740.0 |

Bootstrap 95% CIs (`n_boot=10000`, entity-clustered `min(OOD, P5)`):
- `CAL-Select-k1_vs_Pinned-Upgraded-1Pass`: `-0.02252` `[-0.05605, +0.00693]` (`wilcoxon_ood_p=0.000189`)
- `CAL-Select-k1_vs_Coupled-Best-1Pass`: `-0.06884` `[-0.12811, -0.01650]` (`wilcoxon_ood_p=0.007111`)
- `CAL-Select-k2_vs_Pinned-Upgraded-1Pass`: `+0.03204` `[+0.01749, +0.04821]` (`wilcoxon_ood_p=0.198076`)
- `CAL-Select-k2_vs_Coupled-Best-1Pass`: `-0.01428` `[-0.04956, +0.01808]` (`wilcoxon_ood_p=0.0`)
- `CAL-Select-k2_vs_CAL-Select-k1`: `+0.05456` `[+0.02786, +0.08716]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k1_vs_Pinned-Upgraded-1Pass`: `-0.02498` `[-0.06194, +0.00743]` (`wilcoxon_ood_p=0.000123`)
- `JointTapGate-k1_vs_Coupled-Best-1Pass`: `-0.07130` `[-0.13370, -0.01594]` (`wilcoxon_ood_p=0.003744`)
- `JointTapGate-k2_vs_Pinned-Upgraded-1Pass`: `+0.00039` `[-0.02566, +0.02418]` (`wilcoxon_ood_p=0.014538`)
- `JointTapGate-k2_vs_Coupled-Best-1Pass`: `-0.04593` `[-0.10136, +0.00147]` (`wilcoxon_ood_p=0.029326`)
- `JointTapGate-k2_vs_CAL-Select-k1`: `+0.02292` `[-0.00186, +0.04690]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_Pinned-Upgraded-1Pass`: `+0.03586` `[+0.02053, +0.05240]` (`wilcoxon_ood_p=0.271006`)
- `DynamicDepthRouter-Margin_vs_Coupled-Best-1Pass`: `-0.01046` `[-0.04328, +0.02043]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_CAL-Select-k1`: `+0.05838` `[+0.03063, +0.09155]` (`wilcoxon_ood_p=0.0`)
Regime verdicts (full-720; note GPU `fp16` EM caveat): `{'CAL-Select-k1': 'TRAINABLE_GAP', 'CAL-Select-k2': 'MIXED_TRADEOFF', 'JointTapGate-k1': 'TRAINABLE_GAP', 'JointTapGate-k2': 'TRAINABLE_GAP', 'DynamicDepthRouter-Margin': 'MIXED_TRADEOFF'}`

**deep_late_s7** (`L_write=[23, 24, 25, 26, 27]`, `l0=23`)

| Method | OOD AU | P5 AU | min AU | Adv AU | In@cal | OOD@cal | P5@cal | Pr@cal | OOD@90 | P5@90 | Pr@90 | PPLx@90 | Key Taps | Rel Taps | KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `Pinned-Stock` | 0.5960 | 0.5986 | **0.5960** | 0.5276 | 0.551 | 0.533 | 0.767 | 1.000 | 0.167 | 0.067 | 0.917 | 1.0000 | `L23(0.20),L24(0.20),L25(0.20),L26(0.20),L27(0.20)` | `L23:last(1.00)` | 3604.0 |
| `Pinned-Cos-1Pass` | 0.6132 | 0.6148 | **0.6132** | 0.5346 | 0.579 | 0.533 | 0.767 | 1.000 | 0.217 | 0.083 | 0.917 | 1.0000 | `L23(1.00)` | `L23:last(1.00)` | 724.0 |
| `Pinned-Upgraded-1Pass` | 0.9243 | 0.9335 | **0.9243** | 0.6264 | 0.961 | 0.617 | 0.633 | 1.000 | 0.817 | 0.833 | 1.000 | 1.0000 | `L23(1.00)` | `L23:last(1.00)` | 740.0 |
| `Pinned-Upgraded-Mean-1Pass` | 0.8553 | 0.8191 | **0.8191** | 0.5982 | 0.940 | 0.617 | 0.333 | 1.000 | 0.700 | 0.367 | 1.000 | 1.0000 | `L23(1.00)` | `L23:mean(1.00)` | 740.0 |
| `Coupled-Best-1Pass` | 0.9887 | 0.9556 | **0.9556** | 0.6985 | 0.975 | 0.933 | 0.483 | 1.000 | 0.967 | 0.867 | 1.000 | 1.0000 | `L4(1.00)` | `L4:mean(1.00)` | 740.0 |
| `Uniform-All-Pre` | 0.9924 | 0.9298 | **0.9298** | 0.7255 | 0.954 | 0.950 | 0.317 | 1.000 | 1.000 | 0.767 | 1.000 | 1.0000 | `L0(0.04),L1(0.04),L2(0.04),L3(0.04),L4(0.04),L5(0.04),L6(0.04),L7(0.04),L8(0.04),L9(0.04),L10(0.04),L11(0.04),L12(0.04),L13(0.04),L14(0.04),L15(0.04),L16(0.04),L17(0.04),L18(0.04),L19(0.04),L20(0.04),L21(0.04),L22(0.04),L23(0.04)` | `L0:last(0.04),L1:last(0.04),L2:last(0.04),L3:last(0.04),L4:last(0.04),L5:last(0.04),L6:last(0.04),L7:last(0.04),L8:last(0.04),L9:last(0.04),L10:last(0.04),L11:last(0.04),L12:last(0.04),L13:last(0.04),L14:last(0.04),L15:last(0.04),L16:last(0.04),L17:last(0.04),L18:last(0.04),L19:last(0.04),L20:last(0.04),L21:last(0.04),L22:last(0.04),L23:last(0.04)` | 17760.2 |
| `CAL-Select-k1` | 0.9913 | 0.8868 | **0.8868** | 0.7763 | 0.946 | 0.933 | 0.700 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(1.00)` | `L18:last(1.00)` | 740.0 |
| `CAL-Select-k2` | 0.9946 | 0.9483 | **0.9483** | 0.6414 | 0.985 | 0.933 | 0.733 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(0.50),L5(0.50)` | `L18:last(0.50),L19:last(0.50)` | 1480.0 |
| `JointTapGate-k1` | 0.9909 | 0.8863 | **0.8863** | 0.7171 | 0.947 | 0.933 | 0.783 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(1.00)` | `L18:last(1.00)` | 740.0 |
| `JointTapGate-k2` | 0.9950 | 0.9122 | **0.9122** | 0.6155 | 0.975 | 0.967 | 0.783 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(0.75),L7(0.25)` | `L18:last(1.00),L0:last(0.00)` | 1480.0 |
| `DynamicDepthRouter-Margin` | 0.9967 | 0.9503 | **0.9503** | 0.6318 | 0.986 | 0.967 | 0.667 | 1.000 | 1.000 | 0.867 | 1.000 | 1.0000 | `L0(0.25),L5(0.25),L4(0.25),L8(0.25)` | `L18:last(0.25),L19:last(0.25),L20:last(0.25),L22:last(0.25)` | 2960.1 |
| `EVAL-Oracle-Ceiling` | 0.9962 | 0.9726 | **0.9726** | 0.6401 | 0.989 | 0.933 | 0.267 | 1.000 | 1.000 | 0.950 | 1.000 | 1.0000 | `L4(1.00)` | `L11:last(1.00)` | 740.0 |

Bootstrap 95% CIs (`n_boot=10000`, entity-clustered `min(OOD, P5)`):
- `CAL-Select-k1_vs_Pinned-Upgraded-1Pass`: `-0.03745` `[-0.08282, +0.03531]` (`wilcoxon_ood_p=1.8e-05`)
- `CAL-Select-k1_vs_Coupled-Best-1Pass`: `-0.06884` `[-0.12811, -0.01650]` (`wilcoxon_ood_p=0.007111`)
- `CAL-Select-k2_vs_Pinned-Upgraded-1Pass`: `+0.02407` `[-0.00535, +0.08330]` (`wilcoxon_ood_p=0.0`)
- `CAL-Select-k2_vs_Coupled-Best-1Pass`: `-0.00731` `[-0.04112, +0.02347]` (`wilcoxon_ood_p=0.0`)
- `CAL-Select-k2_vs_CAL-Select-k1`: `+0.06153` `[+0.03127, +0.09835]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k1_vs_Pinned-Upgraded-1Pass`: `-0.03792` `[-0.08726, +0.03768]` (`wilcoxon_ood_p=3.5e-05`)
- `JointTapGate-k1_vs_Coupled-Best-1Pass`: `-0.06931` `[-0.13210, -0.01449]` (`wilcoxon_ood_p=0.003744`)
- `JointTapGate-k2_vs_Pinned-Upgraded-1Pass`: `-0.01201` `[-0.05588, +0.05818]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k2_vs_Coupled-Best-1Pass`: `-0.04340` `[-0.09693, +0.00281]` (`wilcoxon_ood_p=0.032721`)
- `JointTapGate-k2_vs_CAL-Select-k1`: `+0.02544` `[+0.00032, +0.05031]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_Pinned-Upgraded-1Pass`: `+0.02609` `[-0.00180, +0.08499]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_Coupled-Best-1Pass`: `-0.00530` `[-0.03843, +0.02501]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_CAL-Select-k1`: `+0.06354` `[+0.03270, +0.10101]` (`wilcoxon_ood_p=0.0`)
Regime verdicts (full-720; note GPU `fp16` EM caveat): `{'CAL-Select-k1': 'TRAINABLE_GAP', 'CAL-Select-k2': 'MIXED_TRADEOFF', 'JointTapGate-k1': 'TRAINABLE_GAP', 'JointTapGate-k2': 'TRAINABLE_GAP', 'DynamicDepthRouter-Margin': 'MIXED_TRADEOFF'}`

### Key Mode: `jl64_fp16`

**early_mid_s7** (`L_write=[5, 6, 7, 8, 9]`, `l0=5`)

| Method | OOD AU | P5 AU | min AU | Adv AU | In@cal | OOD@cal | P5@cal | Pr@cal | OOD@90 | P5@90 | Pr@90 | PPLx@90 | Key Taps | Rel Taps | KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `Pinned-Stock` | 0.9477 | 0.9325 | **0.9325** | 0.7029 | 0.976 | 0.733 | 0.500 | 1.000 | 0.867 | 0.800 | 1.000 | 1.0000 | `L5(0.20),L6(0.20),L7(0.20),L8(0.20),L9(0.20)` | `L5:last(1.00)` | 116.5 |
| `Pinned-Cos-1Pass` | 0.9866 | 0.9248 | **0.9248** | 0.6657 | 0.968 | 0.900 | 0.483 | 1.000 | 0.983 | 0.767 | 1.000 | 1.0000 | `L5(1.00)` | `L5:last(1.00)` | 26.5 |
| `Pinned-Upgraded-1Pass` | 0.9889 | 0.9186 | **0.9186** | 0.6629 | 0.971 | 0.967 | 0.483 | 1.000 | 0.983 | 0.767 | 1.000 | 1.0000 | `L5(1.00)` | `L5:last(1.00)` | 42.5 |
| `Pinned-Upgraded-Mean-1Pass` | 0.9897 | 0.9331 | **0.9331** | 0.7206 | 0.967 | 0.967 | 0.400 | 1.000 | 0.983 | 0.783 | 1.000 | 1.0000 | `L5(1.00)` | `L5:mean(1.00)` | 42.5 |
| `Coupled-Best-1Pass` | 0.9863 | 0.9493 | **0.9493** | 0.7065 | 0.969 | 0.950 | 0.500 | 1.000 | 0.983 | 0.867 | 1.000 | 1.0000 | `L4(1.00)` | `L4:mean(1.00)` | 42.5 |
| `Uniform-All-Pre` | 0.9830 | 0.7838 | **0.7838** | 0.5988 | 0.975 | 0.950 | 0.400 | 1.000 | 0.967 | 0.533 | 1.000 | 1.0000 | `L0(0.17),L1(0.17),L2(0.17),L3(0.17),L4(0.17),L5(0.17)` | `L0:last(0.17),L1:last(0.17),L2:last(0.17),L3:last(0.17),L4:last(0.17),L5:last(0.17)` | 255.1 |
| `CAL-Select-k1` | 0.9863 | 0.9493 | **0.9493** | 0.7065 | 0.969 | 0.950 | 0.500 | 1.000 | 0.983 | 0.867 | 1.000 | 1.0000 | `L4(1.00)` | `L4:mean(1.00)` | 42.5 |
| `CAL-Select-k2` | 0.9850 | 0.9590 | **0.9590** | 0.6896 | 0.975 | 0.967 | 0.400 | 1.000 | 0.983 | 0.950 | 1.000 | 1.0000 | `L4(0.50),L5(0.50)` | `L4:mean(0.50),L1:mean(0.50)` | 85.0 |
| `JointTapGate-k1` | 0.9817 | 0.9144 | **0.9144** | 0.7040 | 0.940 | 0.933 | 0.550 | 1.000 | 0.967 | 0.733 | 1.000 | 1.0000 | `L1(1.00)` | `L5:mean(1.00)` | 42.5 |
| `JointTapGate-k2` | 0.9767 | 0.9009 | **0.9009** | 0.6721 | 0.943 | 0.933 | 0.550 | 1.000 | 0.933 | 0.717 | 1.000 | 1.0000 | `L1(0.69),L0(0.31)` | `L5:mean(0.51),L4:mean(0.49)` | 85.0 |
| `DynamicDepthRouter-Margin` | 0.9854 | 0.9721 | **0.9721** | 0.6673 | 0.986 | 0.950 | 0.433 | 1.000 | 0.983 | 0.983 | 1.000 | 1.0000 | `L4(0.25),L5(0.25),L3(0.25),L2(0.25)` | `L4:mean(0.25),L1:mean(0.25),L3:mean(0.25),L4:last(0.25)` | 170.1 |
| `PostWrite-Late-g_rel` | 0.9820 | 0.9444 | **0.9444** | 0.4764 | 0.979 | 0.950 | 0.683 | 1.000 | 0.983 | 0.867 | 1.000 | 1.0000 | `L4(1.00)` | `L18:last(1.00)` | 42.5 |
| `EVAL-Oracle-Ceiling` | 0.9959 | 0.9699 | **0.9699** | 0.6424 | 0.986 | 0.967 | 0.067 | 1.000 | 1.000 | 0.967 | 1.000 | 1.0000 | `L3(1.00)` | `L0:mean(1.00)` | 42.5 |

Bootstrap 95% CIs (`n_boot=10000`, entity-clustered `min(OOD, P5)`):
- `CAL-Select-k1_vs_Pinned-Upgraded-1Pass`: `+0.03067` `[+0.00080, +0.06497]` (`wilcoxon_ood_p=1e-06`)
- `CAL-Select-k1_vs_Coupled-Best-1Pass`: `+0.00000` `[+0.00000, +0.00000]` (`wilcoxon_ood_p=1.0`)
- `CAL-Select-k2_vs_Pinned-Upgraded-1Pass`: `+0.04037` `[+0.01447, +0.07056]` (`wilcoxon_ood_p=1e-06`)
- `CAL-Select-k2_vs_Coupled-Best-1Pass`: `+0.00970` `[-0.00372, +0.02263]` (`wilcoxon_ood_p=1e-06`)
- `CAL-Select-k2_vs_CAL-Select-k1`: `+0.00970` `[-0.00372, +0.02263]` (`wilcoxon_ood_p=1e-06`)
- `JointTapGate-k1_vs_Pinned-Upgraded-1Pass`: `-0.00421` `[-0.03898, +0.03053]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k1_vs_Coupled-Best-1Pass`: `-0.03488` `[-0.06366, -0.01013]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k2_vs_Pinned-Upgraded-1Pass`: `-0.01773` `[-0.05499, +0.01913]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k2_vs_Coupled-Best-1Pass`: `-0.04840` `[-0.07819, -0.02299]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k2_vs_CAL-Select-k1`: `-0.04840` `[-0.07819, -0.02299]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_Pinned-Upgraded-1Pass`: `+0.05354` `[+0.02493, +0.08244]` (`wilcoxon_ood_p=0.597808`)
- `DynamicDepthRouter-Margin_vs_Coupled-Best-1Pass`: `+0.02287` `[+0.00326, +0.03771]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_CAL-Select-k1`: `+0.02287` `[+0.00326, +0.03771]` (`wilcoxon_ood_p=0.0`)
Regime verdicts (full-720; note GPU `fp16` EM caveat): `{'CAL-Select-k1': 'MIXED_TRADEOFF', 'CAL-Select-k2': 'MIXED_TRADEOFF', 'JointTapGate-k1': 'TRAINABLE_GAP', 'JointTapGate-k2': 'TRAINABLE_GAP', 'DynamicDepthRouter-Margin': 'DECOUPLED_WIN'}`

**late_mid_s7** (`L_write=[18, 19, 20, 21, 22]`, `l0=18`)

| Method | OOD AU | P5 AU | min AU | Adv AU | In@cal | OOD@cal | P5@cal | Pr@cal | OOD@90 | P5@90 | Pr@90 | PPLx@90 | Key Taps | Rel Taps | KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `Pinned-Stock` | 0.6491 | 0.7203 | **0.6491** | 0.5132 | 0.736 | 0.500 | 0.700 | 1.000 | 0.217 | 0.000 | 0.917 | 0.9987 | `L18(0.20),L19(0.20),L20(0.20),L21(0.20),L22(0.20)` | `L18:last(1.00)` | 116.5 |
| `Pinned-Cos-1Pass` | 0.5190 | 0.9448 | **0.5190** | 0.3173 | 0.986 | 0.033 | 0.667 | 1.000 | 0.167 | 0.850 | 1.000 | 1.0000 | `L18(1.00)` | `L18:last(1.00)` | 26.5 |
| `Pinned-Upgraded-1Pass` | 0.9439 | 0.8742 | **0.8742** | 0.6276 | 0.887 | 0.900 | 0.683 | 1.000 | 0.900 | 0.517 | 1.000 | 1.0000 | `L18(1.00)` | `L18:last(1.00)` | 42.5 |
| `Pinned-Upgraded-Mean-1Pass` | 0.9347 | 0.7804 | **0.7804** | 0.6550 | 0.892 | 0.900 | 0.333 | 1.000 | 0.900 | 0.233 | 1.000 | 1.0000 | `L18(1.00)` | `L18:mean(1.00)` | 42.5 |
| `Coupled-Best-1Pass` | 0.9439 | 0.8742 | **0.8742** | 0.6276 | 0.887 | 0.900 | 0.683 | 1.000 | 0.900 | 0.517 | 1.000 | 1.0000 | `L18(1.00)` | `L18:last(1.00)` | 42.5 |
| `Uniform-All-Pre` | 0.9921 | 0.9025 | **0.9025** | 0.6918 | 0.936 | 0.983 | 0.383 | 1.000 | 1.000 | 0.683 | 1.000 | 1.0000 | `L0(0.05),L1(0.05),L2(0.05),L3(0.05),L4(0.05),L5(0.05),L6(0.05),L7(0.05),L8(0.05),L9(0.05),L10(0.05),L11(0.05),L12(0.05),L13(0.05),L14(0.05),L15(0.05),L16(0.05),L17(0.05),L18(0.05)` | `L0:last(0.05),L1:last(0.05),L2:last(0.05),L3:last(0.05),L4:last(0.05),L5:last(0.05),L6:last(0.05),L7:last(0.05),L8:last(0.05),L9:last(0.05),L10:last(0.05),L11:last(0.05),L12:last(0.05),L13:last(0.05),L14:last(0.05),L15:last(0.05),L16:last(0.05),L17:last(0.05),L18:last(0.05)` | 807.7 |
| `CAL-Select-k1` | 0.9820 | 0.9444 | **0.9444** | 0.4764 | 0.979 | 0.950 | 0.683 | 1.000 | 0.983 | 0.867 | 1.000 | 1.0000 | `L4(1.00)` | `L18:last(1.00)` | 42.5 |
| `CAL-Select-k2` | 0.9886 | 0.9368 | **0.9368** | 0.5049 | 0.972 | 0.967 | 0.600 | 1.000 | 0.983 | 0.867 | 1.000 | 1.0000 | `L4(0.50),L5(0.50)` | `L18:last(0.50),L17:last(0.50)` | 85.0 |
| `JointTapGate-k1` | 0.9872 | 0.9140 | **0.9140** | 0.4498 | 0.972 | 0.933 | 0.767 | 1.000 | 0.967 | 0.850 | 1.000 | 1.0000 | `L1(1.00)` | `L18:last(1.00)` | 42.5 |
| `JointTapGate-k2` | 0.9856 | 0.9107 | **0.9107** | 0.4444 | 0.969 | 0.933 | 0.767 | 1.000 | 0.967 | 0.850 | 1.000 | 1.0000 | `L1(0.67),L0(0.33)` | `L18:last(1.00),L0:last(0.00)` | 85.0 |
| `DynamicDepthRouter-Margin` | 0.9963 | 0.9375 | **0.9375** | 0.5326 | 0.972 | 0.967 | 0.417 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L4(0.25),L5(0.25),L3(0.25),L8(0.25)` | `L18:last(0.25),L17:last(0.25),L16:last(0.25),L15:last(0.25)` | 170.1 |
| `PostWrite-Late-g_rel` | 0.9850 | 0.9407 | **0.9407** | 0.5645 | 0.971 | 0.950 | 0.650 | 1.000 | 0.983 | 0.867 | 1.000 | 1.0000 | `L4(1.00)` | `L23:last(1.00)` | 42.5 |
| `EVAL-Oracle-Ceiling` | 0.9961 | 0.9759 | **0.9759** | 0.5996 | 0.986 | 0.967 | 0.283 | 1.000 | 1.000 | 0.967 | 1.000 | 1.0000 | `L3(1.00)` | `L11:last(1.00)` | 42.5 |

Bootstrap 95% CIs (`n_boot=10000`, entity-clustered `min(OOD, P5)`):
- `CAL-Select-k1_vs_Pinned-Upgraded-1Pass`: `+0.07028` `[+0.04377, +0.09686]` (`wilcoxon_ood_p=0.359878`)
- `CAL-Select-k1_vs_Coupled-Best-1Pass`: `+0.07028` `[+0.04377, +0.09686]` (`wilcoxon_ood_p=0.359878`)
- `CAL-Select-k2_vs_Pinned-Upgraded-1Pass`: `+0.06262` `[+0.03864, +0.08817]` (`wilcoxon_ood_p=0.612006`)
- `CAL-Select-k2_vs_Coupled-Best-1Pass`: `+0.06262` `[+0.03864, +0.08817]` (`wilcoxon_ood_p=0.612006`)
- `CAL-Select-k2_vs_CAL-Select-k1`: `-0.00766` `[-0.01368, -0.00126]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k1_vs_Pinned-Upgraded-1Pass`: `+0.03981` `[+0.00730, +0.07177]` (`wilcoxon_ood_p=4e-06`)
- `JointTapGate-k1_vs_Coupled-Best-1Pass`: `+0.03981` `[+0.00730, +0.07177]` (`wilcoxon_ood_p=4e-06`)
- `JointTapGate-k2_vs_Pinned-Upgraded-1Pass`: `+0.03657` `[+0.00479, +0.06798]` (`wilcoxon_ood_p=1.1e-05`)
- `JointTapGate-k2_vs_Coupled-Best-1Pass`: `+0.03657` `[+0.00479, +0.06798]` (`wilcoxon_ood_p=1.1e-05`)
- `JointTapGate-k2_vs_CAL-Select-k1`: `-0.03370` `[-0.05661, -0.01144]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_Pinned-Upgraded-1Pass`: `+0.06331` `[+0.03991, +0.08811]` (`wilcoxon_ood_p=0.967674`)
- `DynamicDepthRouter-Margin_vs_Coupled-Best-1Pass`: `+0.06331` `[+0.03991, +0.08811]` (`wilcoxon_ood_p=0.967674`)
- `DynamicDepthRouter-Margin_vs_CAL-Select-k1`: `-0.00697` `[-0.01514, +0.00194]` (`wilcoxon_ood_p=0.001232`)
Regime verdicts (full-720; note GPU `fp16` EM caveat): `{'CAL-Select-k1': 'DECOUPLED_WIN', 'CAL-Select-k2': 'DECOUPLED_WIN', 'JointTapGate-k1': 'DECOUPLED_WIN', 'JointTapGate-k2': 'DECOUPLED_WIN', 'DynamicDepthRouter-Margin': 'DECOUPLED_WIN'}`

**deep_late_s7** (`L_write=[23, 24, 25, 26, 27]`, `l0=23`)

| Method | OOD AU | P5 AU | min AU | Adv AU | In@cal | OOD@cal | P5@cal | Pr@cal | OOD@90 | P5@90 | Pr@90 | PPLx@90 | Key Taps | Rel Taps | KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `Pinned-Stock` | 0.6293 | 0.6121 | **0.6121** | 0.5609 | 0.560 | 0.517 | 0.767 | 1.000 | 0.250 | 0.017 | 0.917 | 1.0000 | `L23(0.20),L24(0.20),L25(0.20),L26(0.20),L27(0.20)` | `L23:last(1.00)` | 116.5 |
| `Pinned-Cos-1Pass` | 0.6471 | 0.6538 | **0.6471** | 0.5648 | 0.614 | 0.517 | 0.750 | 1.000 | 0.350 | 0.033 | 0.833 | 1.0019 | `L23(1.00)` | `L23:last(1.00)` | 26.5 |
| `Pinned-Upgraded-1Pass` | 0.8662 | 0.9295 | **0.8662** | 0.6331 | 0.951 | 0.467 | 0.650 | 1.000 | 0.667 | 0.850 | 1.000 | 1.0000 | `L23(1.00)` | `L23:last(1.00)` | 42.5 |
| `Pinned-Upgraded-Mean-1Pass` | 0.7812 | 0.8223 | **0.7812** | 0.5861 | 0.931 | 0.467 | 0.350 | 1.000 | 0.500 | 0.367 | 1.000 | 1.0000 | `L23(1.00)` | `L23:mean(1.00)` | 42.5 |
| `Coupled-Best-1Pass` | 0.9439 | 0.8742 | **0.8742** | 0.6276 | 0.887 | 0.900 | 0.683 | 1.000 | 0.900 | 0.517 | 1.000 | 1.0000 | `L18(1.00)` | `L18:last(1.00)` | 42.5 |
| `Uniform-All-Pre` | 0.9895 | 0.9160 | **0.9160** | 0.7065 | 0.942 | 0.967 | 0.367 | 1.000 | 1.000 | 0.750 | 1.000 | 1.0000 | `L0(0.04),L1(0.04),L2(0.04),L3(0.04),L4(0.04),L5(0.04),L6(0.04),L7(0.04),L8(0.04),L9(0.04),L10(0.04),L11(0.04),L12(0.04),L13(0.04),L14(0.04),L15(0.04),L16(0.04),L17(0.04),L18(0.04),L19(0.04),L20(0.04),L21(0.04),L22(0.04),L23(0.04)` | `L0:last(0.04),L1:last(0.04),L2:last(0.04),L3:last(0.04),L4:last(0.04),L5:last(0.04),L6:last(0.04),L7:last(0.04),L8:last(0.04),L9:last(0.04),L10:last(0.04),L11:last(0.04),L12:last(0.04),L13:last(0.04),L14:last(0.04),L15:last(0.04),L16:last(0.04),L17:last(0.04),L18:last(0.04),L19:last(0.04),L20:last(0.04),L21:last(0.04),L22:last(0.04),L23:last(0.04)` | 1020.2 |
| `CAL-Select-k1` | 0.9820 | 0.9444 | **0.9444** | 0.4764 | 0.979 | 0.950 | 0.683 | 1.000 | 0.983 | 0.867 | 1.000 | 1.0000 | `L4(1.00)` | `L18:last(1.00)` | 42.5 |
| `CAL-Select-k2` | 0.9884 | 0.9444 | **0.9444** | 0.5108 | 0.971 | 0.967 | 0.733 | 1.000 | 0.983 | 0.867 | 1.000 | 1.0000 | `L4(0.50),L5(0.50)` | `L18:last(0.50),L19:last(0.50)` | 85.0 |
| `JointTapGate-k1` | 0.9870 | 0.9154 | **0.9154** | 0.4492 | 0.972 | 0.933 | 0.783 | 1.000 | 0.967 | 0.850 | 1.000 | 1.0000 | `L1(1.00)` | `L18:last(1.00)` | 42.5 |
| `JointTapGate-k2` | 0.9855 | 0.9123 | **0.9123** | 0.4437 | 0.969 | 0.933 | 0.783 | 1.000 | 0.967 | 0.850 | 1.000 | 1.0000 | `L1(0.67),L0(0.33)` | `L18:last(1.00),L0:last(0.00)` | 85.0 |
| `DynamicDepthRouter-Margin` | 0.9962 | 0.9439 | **0.9439** | 0.5597 | 0.972 | 0.967 | 0.667 | 1.000 | 1.000 | 0.867 | 1.000 | 1.0000 | `L4(0.25),L5(0.25),L3(0.25),L8(0.25)` | `L18:last(0.25),L19:last(0.25),L20:last(0.25),L22:last(0.25)` | 170.1 |
| `EVAL-Oracle-Ceiling` | 0.9961 | 0.9759 | **0.9759** | 0.5996 | 0.986 | 0.967 | 0.283 | 1.000 | 1.000 | 0.967 | 1.000 | 1.0000 | `L3(1.00)` | `L11:last(1.00)` | 42.5 |

Bootstrap 95% CIs (`n_boot=10000`, entity-clustered `min(OOD, P5)`):
- `CAL-Select-k1_vs_Pinned-Upgraded-1Pass`: `+0.07826` `[+0.02047, +0.14414]` (`wilcoxon_ood_p=0.0`)
- `CAL-Select-k1_vs_Coupled-Best-1Pass`: `+0.07028` `[+0.04377, +0.09686]` (`wilcoxon_ood_p=0.359878`)
- `CAL-Select-k2_vs_Pinned-Upgraded-1Pass`: `+0.07826` `[+0.02141, +0.14351]` (`wilcoxon_ood_p=0.0`)
- `CAL-Select-k2_vs_Coupled-Best-1Pass`: `+0.07028` `[+0.04588, +0.09608]` (`wilcoxon_ood_p=0.556113`)
- `CAL-Select-k2_vs_CAL-Select-k1`: `+0.00000` `[-0.00465, +0.00556]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k1_vs_Pinned-Upgraded-1Pass`: `+0.04919` `[-0.02039, +0.12281]` (`wilcoxon_ood_p=4e-06`)
- `JointTapGate-k1_vs_Coupled-Best-1Pass`: `+0.04120` `[+0.00892, +0.07268]` (`wilcoxon_ood_p=4e-06`)
- `JointTapGate-k2_vs_Pinned-Upgraded-1Pass`: `+0.04609` `[-0.02374, +0.11963]` (`wilcoxon_ood_p=2e-06`)
- `JointTapGate-k2_vs_Coupled-Best-1Pass`: `+0.03810` `[+0.00650, +0.06925]` (`wilcoxon_ood_p=1.1e-05`)
- `JointTapGate-k2_vs_CAL-Select-k1`: `-0.03218` `[-0.05440, -0.01061]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_Pinned-Upgraded-1Pass`: `+0.07775` `[+0.02108, +0.14303]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_Coupled-Best-1Pass`: `+0.06977` `[+0.04591, +0.09476]` (`wilcoxon_ood_p=1.0`)
- `DynamicDepthRouter-Margin_vs_CAL-Select-k1`: `-0.00051` `[-0.00770, +0.00819]` (`wilcoxon_ood_p=0.001038`)
Regime verdicts (full-720; note GPU `fp16` EM caveat): `{'CAL-Select-k1': 'DECOUPLED_WIN', 'CAL-Select-k2': 'DECOUPLED_WIN', 'JointTapGate-k1': 'TRAINABLE_GAP', 'JointTapGate-k2': 'TRAINABLE_GAP', 'DynamicDepthRouter-Margin': 'DECOUPLED_WIN'}`

### Key Mode: `sign_1bit`

**early_mid_s7** (`L_write=[5, 6, 7, 8, 9]`, `l0=5`)

| Method | OOD AU | P5 AU | min AU | Adv AU | In@cal | OOD@cal | P5@cal | Pr@cal | OOD@90 | P5@90 | Pr@90 | PPLx@90 | Key Taps | Rel Taps | KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `Pinned-Stock` | 0.9757 | 0.9276 | **0.9276** | 0.7327 | 0.979 | 0.783 | 0.483 | 1.000 | 0.867 | 0.783 | 1.000 | 1.0000 | `L5(0.20),L6(0.20),L7(0.20),L8(0.20),L9(0.20)` | `L5:last(1.00)` | 229.0 |
| `Pinned-Cos-1Pass` | 0.9966 | 0.9266 | **0.9266** | 0.6663 | 0.968 | 1.000 | 0.483 | 1.000 | 1.000 | 0.767 | 1.000 | 1.0000 | `L5(1.00)` | `L5:last(1.00)` | 49.0 |
| `Pinned-Upgraded-1Pass` | 0.9961 | 0.9275 | **0.9275** | 0.6610 | 0.979 | 0.967 | 0.467 | 1.000 | 1.000 | 0.783 | 1.000 | 1.0000 | `L5(1.00)` | `L5:last(1.00)` | 65.0 |
| `Pinned-Upgraded-Mean-1Pass` | 0.9962 | 0.9431 | **0.9431** | 0.7131 | 0.975 | 0.967 | 0.383 | 1.000 | 1.000 | 0.783 | 1.000 | 1.0000 | `L5(1.00)` | `L5:mean(1.00)` | 65.0 |
| `Coupled-Best-1Pass` | 0.9961 | 0.9275 | **0.9275** | 0.6610 | 0.979 | 0.967 | 0.467 | 1.000 | 1.000 | 0.783 | 1.000 | 1.0000 | `L5(1.00)` | `L5:last(1.00)` | 65.0 |
| `Uniform-All-Pre` | 0.9925 | 0.7914 | **0.7914** | 0.6126 | 0.975 | 0.967 | 0.383 | 1.000 | 0.983 | 0.517 | 1.000 | 1.0000 | `L0(0.17),L1(0.17),L2(0.17),L3(0.17),L4(0.17),L5(0.17)` | `L0:last(0.17),L1:last(0.17),L2:last(0.17),L3:last(0.17),L4:last(0.17),L5:last(0.17)` | 390.1 |
| `CAL-Select-k1` | 0.9905 | 0.9291 | **0.9291** | 0.6686 | 0.936 | 0.967 | 0.533 | 1.000 | 0.967 | 0.833 | 1.000 | 1.0000 | `L0(1.00)` | `L4:mean(1.00)` | 65.0 |
| `CAL-Select-k2` | 0.9953 | 0.9484 | **0.9484** | 0.6832 | 0.972 | 0.950 | 0.383 | 1.000 | 1.000 | 0.883 | 1.000 | 1.0000 | `L0(0.50),L5(0.50)` | `L4:mean(0.50),L1:mean(0.50)` | 130.0 |
| `JointTapGate-k1` | 0.9898 | 0.9037 | **0.9037** | 0.6977 | 0.915 | 0.967 | 0.600 | 1.000 | 0.967 | 0.683 | 1.000 | 1.0000 | `L0(1.00)` | `L5:mean(1.00)` | 65.0 |
| `JointTapGate-k2` | 0.9904 | 0.8949 | **0.8949** | 0.6738 | 0.924 | 0.967 | 0.583 | 1.000 | 0.967 | 0.667 | 1.000 | 1.0000 | `L0(0.87),L5(0.13)` | `L5:mean(0.51),L4:mean(0.49)` | 130.0 |
| `DynamicDepthRouter-Margin` | 0.9951 | 0.9631 | **0.9631** | 0.6605 | 0.983 | 0.967 | 0.417 | 1.000 | 1.000 | 0.917 | 1.000 | 1.0000 | `L0(0.25),L5(0.25),L1(0.25),L4(0.25)` | `L4:mean(0.25),L1:mean(0.25),L3:mean(0.25),L4:last(0.25)` | 260.1 |
| `PostWrite-Late-g_rel` | 0.9930 | 0.9245 | **0.9245** | 0.5834 | 0.946 | 0.967 | 0.700 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(1.00)` | `L18:last(1.00)` | 65.0 |
| `EVAL-Oracle-Ceiling` | 0.9870 | 0.9680 | **0.9680** | 0.6434 | 0.975 | 0.933 | 0.583 | 1.000 | 0.967 | 0.933 | 1.000 | 1.0000 | `L4(1.00)` | `L3:mean(1.00)` | 65.0 |

Bootstrap 95% CIs (`n_boot=10000`, entity-clustered `min(OOD, P5)`):
- `CAL-Select-k1_vs_Pinned-Upgraded-1Pass`: `+0.00157` `[-0.02882, +0.03556]` (`wilcoxon_ood_p=7e-06`)
- `CAL-Select-k1_vs_Coupled-Best-1Pass`: `+0.00157` `[-0.02882, +0.03556]` (`wilcoxon_ood_p=7e-06`)
- `CAL-Select-k2_vs_Pinned-Upgraded-1Pass`: `+0.02090` `[-0.00465, +0.05186]` (`wilcoxon_ood_p=0.073244`)
- `CAL-Select-k2_vs_Coupled-Best-1Pass`: `+0.02090` `[-0.00465, +0.05186]` (`wilcoxon_ood_p=0.073244`)
- `CAL-Select-k2_vs_CAL-Select-k1`: `+0.01933` `[+0.00897, +0.03139]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k1_vs_Pinned-Upgraded-1Pass`: `-0.02377` `[-0.05774, +0.01067]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k1_vs_Coupled-Best-1Pass`: `-0.02377` `[-0.05774, +0.01067]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k2_vs_Pinned-Upgraded-1Pass`: `-0.03262` `[-0.06972, +0.00388]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k2_vs_Coupled-Best-1Pass`: `-0.03262` `[-0.06972, +0.00388]` (`wilcoxon_ood_p=0.0`)
- `JointTapGate-k2_vs_CAL-Select-k1`: `-0.03419` `[-0.06028, -0.01213]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_Pinned-Upgraded-1Pass`: `+0.03556` `[+0.01322, +0.06376]` (`wilcoxon_ood_p=0.000209`)
- `DynamicDepthRouter-Margin_vs_Coupled-Best-1Pass`: `+0.03556` `[+0.01322, +0.06376]` (`wilcoxon_ood_p=0.000209`)
- `DynamicDepthRouter-Margin_vs_CAL-Select-k1`: `+0.03398` `[+0.02037, +0.04948]` (`wilcoxon_ood_p=3e-06`)
Regime verdicts (full-720; note GPU `fp16` EM caveat): `{'CAL-Select-k1': 'MIXED_TRADEOFF', 'CAL-Select-k2': 'MIXED_TRADEOFF', 'JointTapGate-k1': 'TRAINABLE_GAP', 'JointTapGate-k2': 'TRAINABLE_GAP', 'DynamicDepthRouter-Margin': 'DECOUPLED_WIN'}`

**late_mid_s7** (`L_write=[18, 19, 20, 21, 22]`, `l0=18`)

| Method | OOD AU | P5 AU | min AU | Adv AU | In@cal | OOD@cal | P5@cal | Pr@cal | OOD@90 | P5@90 | Pr@90 | PPLx@90 | Key Taps | Rel Taps | KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `Pinned-Stock` | 0.6227 | 0.7192 | **0.6227** | 0.4910 | 0.707 | 0.450 | 0.717 | 1.000 | 0.183 | 0.083 | 0.917 | 0.9987 | `L18(0.20),L19(0.20),L20(0.20),L21(0.20),L22(0.20)` | `L18:last(1.00)` | 229.0 |
| `Pinned-Cos-1Pass` | 0.5880 | 0.9298 | **0.5880** | 0.3818 | 0.951 | 0.133 | 0.700 | 1.000 | 0.267 | 0.867 | 1.000 | 1.0000 | `L18(1.00)` | `L18:last(1.00)` | 49.0 |
| `Pinned-Upgraded-1Pass` | 0.9706 | 0.9059 | **0.9059** | 0.7194 | 0.929 | 0.917 | 0.683 | 1.000 | 0.950 | 0.850 | 1.000 | 1.0000 | `L18(1.00)` | `L18:last(1.00)` | 65.0 |
| `Pinned-Upgraded-Mean-1Pass` | 0.9632 | 0.8061 | **0.8061** | 0.7179 | 0.932 | 0.917 | 0.317 | 1.000 | 0.933 | 0.483 | 1.000 | 1.0000 | `L18(1.00)` | `L18:mean(1.00)` | 65.0 |
| `Coupled-Best-1Pass` | 0.9961 | 0.9275 | **0.9275** | 0.6610 | 0.979 | 0.967 | 0.467 | 1.000 | 1.000 | 0.783 | 1.000 | 1.0000 | `L5(1.00)` | `L5:last(1.00)` | 65.0 |
| `Uniform-All-Pre` | 0.9942 | 0.9177 | **0.9177** | 0.6860 | 0.957 | 0.967 | 0.350 | 1.000 | 1.000 | 0.683 | 1.000 | 1.0000 | `L0(0.05),L1(0.05),L2(0.05),L3(0.05),L4(0.05),L5(0.05),L6(0.05),L7(0.05),L8(0.05),L9(0.05),L10(0.05),L11(0.05),L12(0.05),L13(0.05),L14(0.05),L15(0.05),L16(0.05),L17(0.05),L18(0.05)` | `L0:last(0.05),L1:last(0.05),L2:last(0.05),L3:last(0.05),L4:last(0.05),L5:last(0.05),L6:last(0.05),L7:last(0.05),L8:last(0.05),L9:last(0.05),L10:last(0.05),L11:last(0.05),L12:last(0.05),L13:last(0.05),L14:last(0.05),L15:last(0.05),L16:last(0.05),L17:last(0.05),L18:last(0.05)` | 1235.2 |
| `CAL-Select-k1` | 0.9930 | 0.9245 | **0.9245** | 0.5834 | 0.946 | 0.967 | 0.700 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(1.00)` | `L18:last(1.00)` | 65.0 |
| `CAL-Select-k2` | 0.9953 | 0.9337 | **0.9337** | 0.5686 | 0.969 | 0.950 | 0.617 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(0.50),L5(0.50)` | `L18:last(0.50),L17:last(0.50)` | 130.0 |
| `JointTapGate-k1` | 0.9926 | 0.9007 | **0.9007** | 0.4706 | 0.947 | 0.967 | 0.767 | 1.000 | 0.983 | 0.850 | 1.000 | 1.0000 | `L0(1.00)` | `L18:last(1.00)` | 65.0 |
| `JointTapGate-k2` | 0.9935 | 0.9004 | **0.9004** | 0.5117 | 0.944 | 0.967 | 0.767 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(0.91),L18(0.09)` | `L18:last(1.00),L0:last(0.00)` | 130.0 |
| `DynamicDepthRouter-Margin` | 0.9967 | 0.9366 | **0.9366** | 0.5825 | 0.978 | 0.983 | 0.417 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(0.25),L5(0.25),L1(0.25),L7(0.25)` | `L18:last(0.25),L17:last(0.25),L16:last(0.25),L15:last(0.25)` | 260.1 |
| `PostWrite-Late-g_rel` | 0.9923 | 0.9225 | **0.9225** | 0.6353 | 0.938 | 0.967 | 0.683 | 1.000 | 1.000 | 0.867 | 1.000 | 1.0000 | `L0(1.00)` | `L23:last(1.00)` | 65.0 |
| `EVAL-Oracle-Ceiling` | 0.9955 | 0.9708 | **0.9708** | 0.6126 | 0.989 | 0.933 | 0.267 | 1.000 | 1.000 | 0.950 | 1.000 | 1.0000 | `L4(1.00)` | `L11:last(1.00)` | 65.0 |

Bootstrap 95% CIs (`n_boot=10000`, entity-clustered `min(OOD, P5)`):
- `CAL-Select-k1_vs_Pinned-Upgraded-1Pass`: `+0.01865` `[+0.00250, +0.03574]` (`wilcoxon_ood_p=1.0`)
- `CAL-Select-k1_vs_Coupled-Best-1Pass`: `-0.00299` `[-0.04630, +0.04080]` (`wilcoxon_ood_p=0.626346`)
- `CAL-Select-k2_vs_Pinned-Upgraded-1Pass`: `+0.02786` `[+0.01287, +0.04441]` (`wilcoxon_ood_p=0.054922`)
- `CAL-Select-k2_vs_Coupled-Best-1Pass`: `+0.00623` `[-0.03525, +0.04922]` (`wilcoxon_ood_p=1.4e-05`)
- `CAL-Select-k2_vs_CAL-Select-k1`: `+0.00921` `[+0.00182, +0.01771]` (`wilcoxon_ood_p=1e-06`)
- `JointTapGate-k1_vs_Pinned-Upgraded-1Pass`: `-0.00520` `[-0.02955, +0.01808]` (`wilcoxon_ood_p=0.20541`)
- `JointTapGate-k1_vs_Coupled-Best-1Pass`: `-0.02683` `[-0.08562, +0.02770]` (`wilcoxon_ood_p=0.019661`)
- `JointTapGate-k2_vs_Pinned-Upgraded-1Pass`: `-0.00545` `[-0.02872, +0.01681]` (`wilcoxon_ood_p=0.253436`)
- `JointTapGate-k2_vs_Coupled-Best-1Pass`: `-0.02708` `[-0.08559, +0.02716]` (`wilcoxon_ood_p=0.02341`)
- `JointTapGate-k2_vs_CAL-Select-k1`: `-0.02410` `[-0.04411, -0.00711]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_Pinned-Upgraded-1Pass`: `+0.03073` `[+0.01551, +0.04759]` (`wilcoxon_ood_p=0.013663`)
- `DynamicDepthRouter-Margin_vs_Coupled-Best-1Pass`: `+0.00910` `[-0.03107, +0.05122]` (`wilcoxon_ood_p=1.2e-05`)
- `DynamicDepthRouter-Margin_vs_CAL-Select-k1`: `+0.01208` `[+0.00299, +0.02239]` (`wilcoxon_ood_p=0.000232`)
Regime verdicts (full-720; note GPU `fp16` EM caveat): `{'CAL-Select-k1': 'MIXED_TRADEOFF', 'CAL-Select-k2': 'MIXED_TRADEOFF', 'JointTapGate-k1': 'TRAINABLE_GAP', 'JointTapGate-k2': 'TRAINABLE_GAP', 'DynamicDepthRouter-Margin': 'MIXED_TRADEOFF'}`

**deep_late_s7** (`L_write=[23, 24, 25, 26, 27]`, `l0=23`)

| Method | OOD AU | P5 AU | min AU | Adv AU | In@cal | OOD@cal | P5@cal | Pr@cal | OOD@90 | P5@90 | Pr@90 | PPLx@90 | Key Taps | Rel Taps | KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `Pinned-Stock` | 0.5959 | 0.6074 | **0.5959** | 0.5408 | 0.562 | 0.533 | 0.767 | 1.000 | 0.133 | 0.067 | 0.917 | 1.0000 | `L23(0.20),L24(0.20),L25(0.20),L26(0.20),L27(0.20)` | `L23:last(1.00)` | 229.0 |
| `Pinned-Cos-1Pass` | 0.6050 | 0.6187 | **0.6050** | 0.5379 | 0.590 | 0.533 | 0.767 | 1.000 | 0.150 | 0.050 | 0.917 | 1.0000 | `L23(1.00)` | `L23:last(1.00)` | 49.0 |
| `Pinned-Upgraded-1Pass` | 0.9317 | 0.9243 | **0.9243** | 0.6546 | 0.947 | 0.717 | 0.633 | 1.000 | 0.783 | 0.800 | 1.000 | 1.0000 | `L23(1.00)` | `L23:last(1.00)` | 65.0 |
| `Pinned-Upgraded-Mean-1Pass` | 0.8660 | 0.8111 | **0.8111** | 0.6165 | 0.926 | 0.717 | 0.333 | 1.000 | 0.717 | 0.350 | 1.000 | 1.0000 | `L23(1.00)` | `L23:mean(1.00)` | 65.0 |
| `Coupled-Best-1Pass` | 0.9961 | 0.9275 | **0.9275** | 0.6610 | 0.979 | 0.967 | 0.467 | 1.000 | 1.000 | 0.783 | 1.000 | 1.0000 | `L5(1.00)` | `L5:last(1.00)` | 65.0 |
| `Uniform-All-Pre` | 0.9932 | 0.9291 | **0.9291** | 0.7054 | 0.951 | 0.967 | 0.350 | 1.000 | 1.000 | 0.767 | 1.000 | 1.0000 | `L0(0.04),L1(0.04),L2(0.04),L3(0.04),L4(0.04),L5(0.04),L6(0.04),L7(0.04),L8(0.04),L9(0.04),L10(0.04),L11(0.04),L12(0.04),L13(0.04),L14(0.04),L15(0.04),L16(0.04),L17(0.04),L18(0.04),L19(0.04),L20(0.04),L21(0.04),L22(0.04),L23(0.04)` | `L0:last(0.04),L1:last(0.04),L2:last(0.04),L3:last(0.04),L4:last(0.04),L5:last(0.04),L6:last(0.04),L7:last(0.04),L8:last(0.04),L9:last(0.04),L10:last(0.04),L11:last(0.04),L12:last(0.04),L13:last(0.04),L14:last(0.04),L15:last(0.04),L16:last(0.04),L17:last(0.04),L18:last(0.04),L19:last(0.04),L20:last(0.04),L21:last(0.04),L22:last(0.04),L23:last(0.04)` | 1560.2 |
| `CAL-Select-k1` | 0.9930 | 0.9245 | **0.9245** | 0.5834 | 0.946 | 0.967 | 0.700 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(1.00)` | `L18:last(1.00)` | 65.0 |
| `CAL-Select-k2` | 0.9952 | 0.9433 | **0.9433** | 0.5782 | 0.968 | 0.950 | 0.750 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(0.50),L5(0.50)` | `L18:last(0.50),L19:last(0.50)` | 130.0 |
| `JointTapGate-k1` | 0.9925 | 0.9023 | **0.9023** | 0.4691 | 0.947 | 0.967 | 0.783 | 1.000 | 0.983 | 0.850 | 1.000 | 1.0000 | `L0(1.00)` | `L18:last(1.00)` | 65.0 |
| `JointTapGate-k2` | 0.9934 | 0.9069 | **0.9069** | 0.4840 | 0.950 | 0.967 | 0.783 | 1.000 | 1.000 | 0.850 | 1.000 | 1.0000 | `L0(0.87),L5(0.13)` | `L18:last(1.00),L0:last(0.00)` | 130.0 |
| `DynamicDepthRouter-Margin` | 0.9966 | 0.9455 | **0.9455** | 0.6182 | 0.978 | 0.983 | 0.667 | 1.000 | 1.000 | 0.867 | 1.000 | 1.0000 | `L0(0.25),L5(0.25),L1(0.25),L7(0.25)` | `L18:last(0.25),L19:last(0.25),L20:last(0.25),L22:last(0.25)` | 260.1 |
| `EVAL-Oracle-Ceiling` | 0.9955 | 0.9708 | **0.9708** | 0.6126 | 0.989 | 0.933 | 0.267 | 1.000 | 1.000 | 0.950 | 1.000 | 1.0000 | `L4(1.00)` | `L11:last(1.00)` | 65.0 |

Bootstrap 95% CIs (`n_boot=10000`, entity-clustered `min(OOD, P5)`):
- `CAL-Select-k1_vs_Pinned-Upgraded-1Pass`: `+0.00023` `[-0.02559, +0.04545]` (`wilcoxon_ood_p=0.0`)
- `CAL-Select-k1_vs_Coupled-Best-1Pass`: `-0.00299` `[-0.04630, +0.04080]` (`wilcoxon_ood_p=0.626346`)
- `CAL-Select-k2_vs_Pinned-Upgraded-1Pass`: `+0.01905` `[-0.00462, +0.06263]` (`wilcoxon_ood_p=0.0`)
- `CAL-Select-k2_vs_Coupled-Best-1Pass`: `+0.01583` `[-0.02436, +0.05778]` (`wilcoxon_ood_p=2.7e-05`)
- `CAL-Select-k2_vs_CAL-Select-k1`: `+0.01882` `[+0.01123, +0.02788]` (`wilcoxon_ood_p=1e-06`)
- `JointTapGate-k1_vs_Pinned-Upgraded-1Pass`: `-0.02194` `[-0.05784, +0.03158]` (`wilcoxon_ood_p=1e-06`)
- `JointTapGate-k1_vs_Coupled-Best-1Pass`: `-0.02516` `[-0.08323, +0.02853]` (`wilcoxon_ood_p=0.018529`)
- `JointTapGate-k2_vs_Pinned-Upgraded-1Pass`: `-0.01741` `[-0.05269, +0.03566]` (`wilcoxon_ood_p=1e-06`)
- `JointTapGate-k2_vs_Coupled-Best-1Pass`: `-0.02063` `[-0.07762, +0.03206]` (`wilcoxon_ood_p=0.034537`)
- `JointTapGate-k2_vs_CAL-Select-k1`: `-0.01764` `[-0.03643, -0.00161]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_Pinned-Upgraded-1Pass`: `+0.02125` `[-0.00175, +0.06460]` (`wilcoxon_ood_p=0.0`)
- `DynamicDepthRouter-Margin_vs_Coupled-Best-1Pass`: `+0.01803` `[-0.02213, +0.05966]` (`wilcoxon_ood_p=1.4e-05`)
- `DynamicDepthRouter-Margin_vs_CAL-Select-k1`: `+0.02102` `[+0.01184, +0.03188]` (`wilcoxon_ood_p=0.000232`)
Regime verdicts (full-720; note GPU `fp16` EM caveat): `{'CAL-Select-k1': 'MIXED_TRADEOFF', 'CAL-Select-k2': 'MIXED_TRADEOFF', 'JointTapGate-k1': 'TRAINABLE_GAP', 'JointTapGate-k2': 'TRAINABLE_GAP', 'DynamicDepthRouter-Margin': 'MIXED_TRADEOFF'}`

## `DynamicDepthRouter-Margin` Fix Diff (`CAL_THRESH` Static Uniform vs. Routed)
| Key Mode | Band | min AU (`fp16`→`fp32`) | `tau_g` | `tau_k` | `In@cal` | `OOD@cal` | `P5@cal` | `Pr@cal` |
|---|---|---|---|---|---|---|---|---|
| `dedup_fp16` | `early_mid_s7` | 0.9759→0.9758 | -0.8743→-0.8784 | 1.1202→1.1254 | 0.989→0.989 | 0.917→0.917 | 0.417→0.417 | 1.000→1.000 |
| `dedup_fp16` | `late_mid_s7` | 0.9455→0.9452 | -0.9197→-0.9196 | 1.2364→1.2567 | 0.986→0.986 | 0.967→0.967 | 0.417→0.417 | 1.000→1.000 |
| `dedup_fp16` | `deep_late_s7` | 0.9508→0.9503 | -0.8349→-0.8349 | 1.2364→1.2567 | 0.986→0.986 | 0.967→0.967 | 0.667→0.667 | 1.000→1.000 |
| `jl64_fp16` | `early_mid_s7` | 0.9722→0.9721 | -0.8743→-0.8784 | 1.653→1.6558 | 0.986→0.986 | 0.950→0.950 | 0.433→0.433 | 1.000→1.000 |
| `jl64_fp16` | `late_mid_s7` | 0.9377→0.9375 | -0.9197→-0.9196 | 1.8303→1.8316 | 0.972→0.972 | 0.967→0.967 | 0.417→0.417 | 1.000→1.000 |
| `jl64_fp16` | `deep_late_s7` | 0.9442→0.9439 | -0.8349→-0.8349 | 1.8303→1.8316 | 0.972→0.972 | 0.967→0.967 | 0.667→0.667 | 1.000→1.000 |
| `sign_1bit` | `early_mid_s7` | 0.9633→0.9631 | -0.8743→-0.8784 | 1.2831→1.2843 | 0.983→0.983 | 0.967→0.967 | 0.417→0.417 | 1.000→1.000 |
| `sign_1bit` | `late_mid_s7` | 0.9382→0.9366 | -0.9197→-0.9196 | 1.4286→1.347 | 0.981→0.978 | 0.983→0.983 | 0.417→0.417 | 1.000→1.000 |
| `sign_1bit` | `deep_late_s7` | 0.9468→0.9455 | -0.8349→-0.8349 | 1.4286→1.347 | 0.981→0.978 | 0.983→0.983 | 0.667→0.667 | 1.000→1.000 |

## GPU `fp16` vs. CPU `fp32` Prefill Check (`Pinned-Upgraded-1Pass`, Apples-to-Apples `ood_auroc_key_only`)
| Key Mode | Band | `key_only_ood` (`fp16`) | `key_only_ood` (`fp32`) | Δ (`fp16 - fp32`) | `joint_ood` (`fp16`) |
|---|---|---:|---:|---:|---:|
| `dedup_fp16` | `early_mid_s7` | 0.9965 | 0.9965 | +0.0000 | 0.9938 |
| `dedup_fp16` | `late_mid_s7` | 0.9825 | 0.9825 | +0.0000 | 0.9749 |
| `dedup_fp16` | `deep_late_s7` | 0.9431 | 0.9431 | +0.0000 | 0.9245 |
| `jl64_fp16` | `early_mid_s7` | 0.9942 | 0.9942 | +0.0000 | 0.9890 |
| `jl64_fp16` | `late_mid_s7` | 0.9549 | 0.9550 | -0.0001 | 0.9437 |
| `jl64_fp16` | `deep_late_s7` | 0.9203 | 0.9202 | +0.0001 | 0.8660 |
| `sign_1bit` | `early_mid_s7` | 0.9971 | 0.9972 | -0.0001 | 0.9961 |
| `sign_1bit` | `late_mid_s7` | 0.9803 | 0.9801 | +0.0002 | 0.9705 |
| `sign_1bit` | `deep_late_s7` | 0.9412 | 0.9415 | -0.0003 | 0.9317 |

## Stratified CPU `fp32` Cartridge-Health Audit (`n=72` IN, `n=24` Alias, `n=24` OldWorld, `n=12` Prose, `n=60` Pool5)
- **Bare** (`cpu`, `float32`, `bad_finite=0`): `bare_ppl=79.40826`, `old_exact=0.0`, `old_qstrip=0.5417` (`has_Q=23/24`)

| Band | `PPLx_fp32` | `dKL_fp32` | `IN_72` (`rel`/`ent`) | `gpu72` / `leg24` | `AL_24` (`same`/`diff`, `gpu`) | `OldRet_qs` (`mnt`/`bare`) | `oor` (in/al/old) | `restore` |
|---|---:|---:|---|---|---|---|---|---:|
| `early_mid_s7` | 0.99755 | 2.8831 | 0.5139 (0.556/0.472) | 0.0000 / 0.0000 | 0.1250 (0.25/0.00, gpu=0.000) | 0.6154 (0.333/0.542) | 0/0/0 | 0.0e+00 |
| `late_mid_s7` | 1.00714 | 0.5970 | 0.7222 (0.833/0.611) | 0.0972 / 0.0000 | 0.2083 (0.42/0.00, gpu=0.042) | 0.1538 (0.083/0.542) | 0/0/0 | 0.0e+00 |
| `deep_late_s7` | 1.00215 | 0.2347 | 0.8333 (0.972/0.694) | 0.0972 / 0.2917 | 0.2500 (0.25/0.25, gpu=0.000) | 0.2308 (0.125/0.542) | 0/0/0 | 0.0e+00 |

## Stratified `n=72` CPU `fp32` `-0.025` Recall Non-Inferiority Gate Check (`jl64_fp16`)

**early_mid_s7** (`IN_EM_fp32=0.5139`, `AL_EM_fp32=0.125`, `OldRet_qs=0.6154`)
| Method | `min AU` | `em90` | `Δ vs Pin-Up` | `>= -0.025` | `ret` | `al90` | Verdict |
|---|---:|---:|---:|---|---:|---:|---|
| `Pinned-Upgraded-1Pass` | 0.9069 | 0.4583 | +0.0000 | True | 0.892 | 0.0833 | `—` |
| `Coupled-Best-1Pass` | 0.9493 | 0.4306 | -0.0277 | False | 0.838 | 0.0833 | `—` |
| `CAL-Select-k1` | 0.9493 | 0.4306 | -0.0277 | False | 0.838 | 0.0833 | `MIXED_TRADEOFF` |
| `CAL-Select-k2` | 0.9516 | 0.4444 | -0.0139 | True | 0.865 | 0.0833 | `MIXED_TRADEOFF` |
| `JointTapGate-k1` | 0.9146 | 0.4306 | -0.0277 | False | 0.838 | 0.1250 | `TRAINABLE_GAP` |
| `JointTapGate-k2` | 0.9046 | 0.4306 | -0.0277 | False | 0.838 | 0.1250 | `TRAINABLE_GAP` |
| `DynamicDepthRouter-Margin` | 0.9722 | 0.4444 | -0.0139 | True | 0.865 | 0.0833 | `MIXED_TRADEOFF` |

**late_mid_s7** (`IN_EM_fp32=0.7222`, `AL_EM_fp32=0.2083`, `OldRet_qs=0.1538`)
| Method | `min AU` | `em90` | `Δ vs Pin-Up` | `>= -0.025` | `ret` | `al90` | Verdict |
|---|---:|---:|---:|---|---:|---:|---|
| `Pinned-Upgraded-1Pass` | 0.9012 | 0.6806 | +0.0000 | True | 0.942 | 0.2083 | `—` |
| `Coupled-Best-1Pass` | 0.9012 | 0.6806 | +0.0000 | True | 0.942 | 0.2083 | `—` |
| `CAL-Select-k1` | 0.9387 | 0.6528 | -0.0278 | False | 0.904 | 0.1667 | `MIXED_TRADEOFF` |
| `CAL-Select-k2` | 0.9319 | 0.6528 | -0.0278 | False | 0.904 | 0.1667 | `TRAINABLE_GAP` |
| `JointTapGate-k1` | 0.9049 | 0.6389 | -0.0417 | False | 0.885 | 0.2083 | `TRAINABLE_GAP` |
| `JointTapGate-k2` | 0.9039 | 0.6389 | -0.0417 | False | 0.885 | 0.2083 | `TRAINABLE_GAP` |
| `DynamicDepthRouter-Margin` | 0.9322 | 0.6389 | -0.0417 | False | 0.885 | 0.1667 | `TRAINABLE_GAP` |

**deep_late_s7** (`IN_EM_fp32=0.8333`, `AL_EM_fp32=0.25`, `OldRet_qs=0.2308`)
| Method | `min AU` | `em90` | `Δ vs Pin-Up` | `>= -0.025` | `ret` | `al90` | Verdict |
|---|---:|---:|---:|---|---:|---:|---|
| `Pinned-Upgraded-1Pass` | 0.8757 | 0.7500 | +0.0000 | True | 0.900 | 0.1667 | `—` |
| `Coupled-Best-1Pass` | 0.9012 | 0.7917 | +0.0417 | True | 0.950 | 0.1250 | `—` |
| `CAL-Select-k1` | 0.9387 | 0.7500 | +0.0000 | True | 0.900 | 0.1250 | `MIXED_TRADEOFF` |
| `CAL-Select-k2` | 0.9400 | 0.7500 | +0.0000 | True | 0.900 | 0.1250 | `MIXED_TRADEOFF` |
| `JointTapGate-k1` | 0.9056 | 0.7500 | +0.0000 | True | 0.900 | 0.1250 | `TRAINABLE_GAP` |
| `JointTapGate-k2` | 0.9046 | 0.7500 | +0.0000 | True | 0.900 | 0.1250 | `TRAINABLE_GAP` |
| `DynamicDepthRouter-Margin` | 0.9377 | 0.7500 | +0.0000 | True | 0.900 | 0.1250 | `MIXED_TRADEOFF` |

## 3-Level `WIKI_MIXED_BUS` Stress Suite (from GPU Run)
```json
{
  "level1_segmented": {
    "Pinned-Upgraded-1Pass": {
      "arith_bypass": 1.0,
      "in_db_hit": 1.0,
      "in_db_gated_em": 0.7917,
      "ood_miss_abstain": 0.875,
      "fixed_hard_abort_joint": 0.875
    },
    "Decoupled-CAL-Select-k1": {
      "arith_bypass": 1.0,
      "in_db_hit": 0.875,
      "in_db_gated_em": 0.6667,
      "ood_miss_abstain": 0.9167,
      "fixed_hard_abort_joint": 0.7917
    }
  },
  "level2_unsegmented": {
    "n_items": 24,
    "all_tok_mask_auroc": 0.2708,
    "clause_window_auroc": 1.0,
    "ent_first_comma_safe": true
  },
  "level3_dual_entity": {
    "n_items": 48,
    "l_attn_star": 18,
    "head_weights_meta": {
      "n_valid_prompts": 48,
      "n_active_heads": 1,
      "mean_contrast": 0.32478,
      "uniform_mean_contrast": 0.09216,
      "top_heads": [
        6,
        0,
        1,
        2
      ],
      "top_weights": [
        1.0,
        0.0,
        0.0,
        0.0
      ],
      "fp16_bytes": 48
    },
    "all_tok_mask": {
      "auroc": 0.7969,
      "tau_cal_scope": 0.6528,
      "l3a_abstain_at_tau": 0.0,
      "l3b_fire_recall_at_tau": 1.0,
      "balanced_acc_at_tau": 0.5
    },
    "clause_window": {
      "auroc": 0.7969,
      "tau_cal_scope": 0.6528,
      "l3a_abstain_at_tau": 0.0,
      "l3b_fire_recall_at_tau": 1.0,
      "balanced_acc_at_tau": 0.5
    },
    "attn_scoped_uniform_mean": {
      "auroc": 0.7448,
      "tau_cal_scope": 0.2403,
      "l3a_abstain_at_tau": 0.5833,
      "l3b_fire_recall_at_tau": 0.875,
      "balanced_acc_at_tau": 0.7292
    },
    "attn_scoped_uniform_top3": {
      "auroc": 0.8576,
      "tau_cal_scope": 0.4559,
      "l3a_abstain_at_tau": 0.5417,
      "l3b_fire_recall_at_tau": 0.875,
      "balanced_acc_at_tau": 0.7083
    },
    "attn_scoped_learned_mean": {
      "auroc": 0.8247,
      "tau_cal_scope": 0.2891,
      "l3a_abstain_at_tau": 0.625,
      "l3b_fire_recall_at_tau": 0.875,
      "balanced_acc_at_tau": 0.75
    },
    "attn_scoped_learned_top3": {
      "auroc": 0.8507,
      "tau_cal_scope": 0.652,
      "l3a_abstain_at_tau": 0.5417,
      "l3b_fire_recall_at_tau": 0.9167,
      "balanced_acc_at_tau": 0.7292
    }
  }
}
```

## Pre-Registered H2 / H3 Checks (STRICT: `Coupled-Best-1Pass` Included in `k=1`)
### H2 (`MIXED_MODERATE`: `k=2-4` strictly beats `max(Pin-Up, Coupled, CAL-k1, Joint-k1)`)
- **`dedup_fp16`:**
  - `early_mid_s7`: `CAL-k2>k1_all=True`, `Joint-k2>k1_all=False`, `DynRtr>k1_all=True`, `both_CALk2_Dyn=True`, `both_Jointk2_Dyn=False`
  - `late_mid_s7`: `CAL-k2>k1_all=False`, `Joint-k2>k1_all=False`, `DynRtr>k1_all=False`, `both_CALk2_Dyn=False`, `both_Jointk2_Dyn=False`
  - `deep_late_s7`: `CAL-k2>k1_all=False`, `Joint-k2>k1_all=False`, `DynRtr>k1_all=False`, `both_CALk2_Dyn=False`, `both_Jointk2_Dyn=False`
- **`jl64_fp16`:**
  - `early_mid_s7`: `CAL-k2>k1_all=True`, `Joint-k2>k1_all=False`, `DynRtr>k1_all=True`, `both_CALk2_Dyn=True`, `both_Jointk2_Dyn=False`
  - `late_mid_s7`: `CAL-k2>k1_all=False`, `Joint-k2>k1_all=False`, `DynRtr>k1_all=False`, `both_CALk2_Dyn=False`, `both_Jointk2_Dyn=False`
  - `deep_late_s7`: `CAL-k2>k1_all=False`, `Joint-k2>k1_all=False`, `DynRtr>k1_all=False`, `both_CALk2_Dyn=False`, `both_Jointk2_Dyn=False`
- **`sign_1bit`:**
  - `early_mid_s7`: `CAL-k2>k1_all=True`, `Joint-k2>k1_all=False`, `DynRtr>k1_all=True`, `both_CALk2_Dyn=True`, `both_Jointk2_Dyn=False`
  - `late_mid_s7`: `CAL-k2>k1_all=True`, `Joint-k2>k1_all=False`, `DynRtr>k1_all=True`, `both_CALk2_Dyn=True`, `both_Jointk2_Dyn=False`
  - `deep_late_s7`: `CAL-k2>k1_all=True`, `Joint-k2>k1_all=False`, `DynRtr>k1_all=True`, `both_CALk2_Dyn=True`, `both_Jointk2_Dyn=False`
- **Summary (`both_CALk2_Dyn > all k=1`):** `5/9` cells (`both_Jointk2_Dyn = 0/9`)

### H3 (LITERAL pre-registered pair: `DynamicDepthRouter-Margin` AND `JointTapGate-k2` >= `0.90` on `jl64_fp16`)
- **Original GPU `fp16`:** `DynRtr min=0.9377 (>=0.90: True)`, `Joint-k2 min=0.8998 (>=0.90: False)`, literal 2-method conjunction=`False` (exploratory `CAL-k2 min=0.9372`, `CAL-k1 min=0.9451`)
- **Pure CPU `fp32` rescore:** `DynRtr min=0.9375 (>=0.90: True)`, `Joint-k2 min=0.9009 (>=0.90: True)`, literal 2-method conjunction=`True` (exploratory `CAL-k2 min=0.9368`, `CAL-k1 min=0.9444`)

## Conclusions & Practical Takeaways
1. **Zero-tuning transfer holds on hybrid architectures:** Phase 1 (`bad_finite=0`) accurately predicted late `Pinned-Stock` collapse (`dedup_fp16`: `0.596`–`0.626`) and `ABTT-3+cm` rescue (`Pinned-Upgraded-1Pass` late OOD `0.924`–`0.975`, `min` `0.866`–`0.874` on `jl64_fp16`). All H4 invariants pass (`causal_u=0.0`, `restore=0.0`, `bad_finite=0` on primary `fp32` rescore, live KV parity `1.000`).
2. **Gate selection:** On compact `jl64_fp16` (`42.5 KB`), **`CAL-Select-k1`** (`late=0.9444`, `deep=0.9444`, `early=0.9493`; `+0.0703` / `+0.0783` over `Pin-Up`) is the strongest default for late/deep bands. **`DynamicDepthRouter-Margin`** (`0.9375`–`0.9721`) offers the best single cross-band/cross-mode floor (`early_mid` `+0.0229`, CI `[+0.0033, +0.0377]` vs `CAL-k1`). `Coupled-Best-1Pass` (`0.9556`, `740 KB`) still wins uncompressed `dedup_fp16` late bands, and `CAL-k2`+`DynRtr` beat all `k=1` in `5/9` cells. Do **not** deploy `JointTapGate` yet (`0/9` H2 wins; borderline H3 `min=0.8998` `fp16` / `0.9009` `fp32`).
3. **Recall, calibration & safety caveats:** On clean `fp32` `IN_EM` (`0.514/0.722/0.833`), `em90` deltas vs `Pin-Up` span `[-0.0417, +0.0000]` (every `DECOUPLED_WIN` flips to `MIXED_TRADEOFF`/`TRAINABLE_GAP`). Routed `_cal_taus` still leaves `pool5_block_cal=0.417`–`0.433` (`early_mid`/`late_mid`), pure early taps invert on suffix-colliding OOD (`Adv AU=0.4437`–`0.4764`), and ungated late cartridges erode `old_world` (`OldRet_qs=0.154`–`0.231`), confirming gating is required.
4. **ROCm `gfx1030` `fp16` lesson:** Prefill `ood_auroc_key_only` agrees within `[-0.0003, +0.0002]` between GPU `fp16` and CPU `fp32`, whereas batched `fp16` `generate()` collapses `IN_72` (`0.000/0.097/0.097` vs `0.514/0.722/0.833`). Evaluate generation and `PPLx` in `fp32` (or native `bf16` hardware) on future runs, and avoid hardcoding `dedup_fp16` `L0` in `_run_mixed_bus_stress_suite`.
