# CCBG Experiment 17b — 1-Pass Egress, Fixed Bus, Llama CF & External Baselines

All baselines evaluated on the **exact same frozen snapshot** `data/wikidata_exp17_snapshot.json` (`WIKI_NEW` N=360 / 720 prompts, `WIKI_ALIAS` N=496, `OOD` N=30 entities / 120 prompts, `OLD_WORLD_POPULAR` N=24 entities / 96 prompts, `POOL5` N=60, `L_eval`, `R_eval`). Existing raw `reports/exp17_wikidata_*.json` files were NOT modified.

## Part A.1 — True 1-Pass `LocalMidBandEgressCos` (`first_layer_1pass`) & Fixed `baseline_hard_abort` (`early_mid r=4`)

| Model | Eval EM | PPL× (gated) | AUROC OOD (stock / 1-pass cos) | Pareto90 EM/OOD (cos) | OptA Arith | OptA IN_DB | OptA OOD Abs | OptA Abort | Fixed Base Arith | Fixed Base IN_DB | Fixed Base OOD Abs | Fixed Base Abort |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen2p5_0p5b_instruct | 0.894 | 1.049 | 0.935 / 0.996 | 0.874 / 0.983 | 0.958 | 0.583 | 0.667 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| qwen2p5_1p5b_instruct | 0.829 | 1.027 | 0.767 / 0.950 | 0.796 / 0.767 | 1.000 | 0.833 | 0.708 | 0.000 | 0.292 | 0.083 | 0.708 | 0.708 |
| llama_3p2_1b_instruct | 0.929 | 1.000 | 0.847 / 0.899 | 0.818 / 1.000 | 1.000 | 0.750 | 0.792 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |

## Part A.2 — `Llama-3.2-1B-Instruct` Counterfactual Override (`WIKI_CF`, N=48, `r=4`)

| Band | Params | CF Override EM | Prior Bleed EM | Orig Base | Orig Restored | Exact Restore | `max_abs_restore_diff` | PPL× | `R_ret` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| early_mid | 614,400 | 0.885 | 0.000 | 0.458 | 0.458 | True | 0.0 | 0.994 | 1.000 |
| deep_late | 614,400 | 1.000 | 0.000 | 0.458 | 0.458 | True | 0.0 | 1.023 | 0.920 |

## Part B — External Real-World Baselines vs. CCBG (`exp17`)

> Notes:
> - CCBG total KB uses the smallest working `K_train` method with `s_key_auroc_ood >= 0.95` (weights + working keys + `g_rel` + 0.5 KB metadata). LoRA `weights_kb_fp16` reports **weights only** (excludes gate/key storage).
> - `OOD AUROC`: CCBG rows report **2-stage gated** `auroc_2stage_in_vs_ood` (`g_rel` + `egress_cos`); LoRA rows report **raw 1-stage ungated** `s_key_cos_ood_at_early_min` (`0.990–0.999`). For apples-to-apples comparison, CCBG's own raw 1-stage `s_key_cos_auroc_ood` at `min(early_mid)` (`exp17b_fixed_bus_1pass.json`) is `0.9974` (Llama-1B), `0.9959` (Qwen-0.5B), and `0.9896` (Qwen-1.5B).
> - `CCBG early_mid r=4` splices `1-pass` OOD AUROC/Abs@90 from `exp17b_fixed_bus_1pass.json` into the `exp17_wikidata_*.json` EM/PPLx row (separate training run; see Part A.1 for exact `exp17b_fixed_bus_1pass.json` EM/PPLx).
> - `lora_qv_all` modifies layers `0..(min(early_mid)-1)`, so its pre-band `PreBandIngressGate` is marked `N/A (acausal)`.
> - RAG reports BOTH ungated and gated `Old Ret` and actually evaluates BM25 gating on `L_eval` / `R_eval`. `k3` `prose_ppl_ratio_gated < 1.0` (`0.937 / 0.965 / 0.965`) is a prefix-averaging artifact because `evaluate_perplexity` includes the 3 boilerplate context lines on the 2/12 (`16.67%`) falsely triggered prose passages.
> - `Old Ret = 1.000` on `qwen2p5_0p5b_instruct` is a `0/0` fallback sentinel (base `old_world_popular_em = 0.0`).
> - MEMIT is a minimal single-order `rel_first` (`train_qas[0]`) closed-form baseline (`cov_scale=50.0` from 24 `L_cal` texts, no KL preservation term); `qwen2p5_0p5b_instruct` `early_mid` overflowed `fp16` SDPA logits (`NaN` at step 0, poisoning `Z_star` / `dW`; strict JSON parsers should note 11 bare `NaN` literals in `exp17b_baselines_qwen25_05b.json`).

| Model | Method | Params / KB | Eval EM (rf / ef) | Alias EM | PPL× (ung / gated) | Old Ret (ung / gated) | `R_ret` | OOD AUROC / Abs@90 | `restore_diff` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama_3p2_1b_instruct | CCBG `early_mid r=2` (`jl_proj_64_fp16`) | 307,200 / 717KB | 0.900 (1.000/0.800) | 0.337 | 0.998 / 1.000 | 0.511 / — | 1.000 | 0.883 / 0.833 (unmtd) | 0.0 |
| llama_3p2_1b_instruct | CCBG `late_mid r=2` (`jl_proj_64_fp16`) | 307,200 / 717KB | 0.944 (0.997/0.892) | 0.464 | 1.031 / 1.000 | 0.311 / — | 1.000 | 0.957 / 0.700 (unmtd) | 0.0 |
| llama_3p2_1b_instruct | CCBG `early_mid r=4` (`jl_proj_64_fp16`) | 614,400 / 1317KB | 0.942 (1.000/0.883) | 0.371 | 1.013 / 1.000 | 0.578 / — | 1.000 | 0.899 / 1.000 (1-pass) | 0.0 |
| llama_3p2_1b_instruct | RAG BM25 `k1` | 0 / 76KB | 0.917 (0.997/0.836) | 0.446 | — / 1.042 | 0.644 / 1.000 | 1.000 | 0.979 / 0.967 | 0.0 |
| llama_3p2_1b_instruct | RAG BM25 `k3` | 0 / 76KB | 0.992 (0.997/0.986) | 0.486 | — / 0.937 | 0.644 / 1.000 | 0.960 | 0.979 / 0.967 | 0.0 |
| llama_3p2_1b_instruct | `lora_qv_all` (`r=3`, w-only) | 319,488 / 624KB* | 0.889 (0.994/0.783) | 0.306 | 1.027 / N/A (acausal) | 0.667 / — | 0.880 | 0.998 / — (1-pass) | 0.0 |
| llama_3p2_1b_instruct | `lora_qkvo_band` (`r=5`, w-only) | 332,800 / 650KB* | 0.706 (0.931/0.481) | 0.208 | 1.015 / 1.000 | 0.622 / — | 1.040 | 0.999 / — (unmtd) | 0.0 |
| llama_3p2_1b_instruct | MEMIT `early_mid` | 83,886,080 / 163840KB | 0.004 (0.006/0.003) | 0.006 | 31.241 / 1.000 | 0.000 / — | 0.680 | — / — | 0.0 |
| llama_3p2_1b_instruct | MEMIT `late_mid` | 83,886,080 / 163840KB | 0.022 (0.039/0.006) | 0.012 | 1.898 / 1.000 | 0.000 / — | 0.720 | — / — | 0.0 |
| qwen2p5_0p5b_instruct | CCBG `early_mid r=2` (`sign_1bit`) | 172,800 / 438KB | 0.744 (0.900/0.589) | 0.177 | 1.044 / 1.040 | 1.000 / — | 1.000 | 0.904 / 0.500 (unmtd) | 0.0 |
| qwen2p5_0p5b_instruct | CCBG `late_mid r=2` (`dedup_ent_fp16`) | 172,800 / 1915KB | 0.390 (0.203/0.578) | 0.141 | 1.004 / 1.000 | 1.000 / — | 0.931 | 0.595 / 0.117 (unmtd) | 0.0 |
| qwen2p5_0p5b_instruct | CCBG `early_mid r=4` (`sign_1bit`) | 345,600 / 776KB | 0.886 (0.981/0.792) | 0.254 | 1.062 / 1.057 | 1.000 / — | 0.897 | 0.996 / 0.983 (1-pass) | 0.0 |
| qwen2p5_0p5b_instruct | RAG BM25 `k1` | 0 / 76KB | 0.081 (0.047/0.114) | 0.054 | — / 1.107 | 1.000 / 1.000 | 1.000 | 0.979 / 0.967 | 0.0 |
| qwen2p5_0p5b_instruct | RAG BM25 `k3` | 0 / 76KB | 0.117 (0.181/0.053) | 0.044 | — / 0.965 | 1.000 / 1.000 | 1.000 | 0.979 / 0.967 | 0.0 |
| qwen2p5_0p5b_instruct | `lora_qv_all` (`r=3`, w-only) | 202,752 / 396KB* | 0.517 (0.650/0.383) | 0.137 | 1.067 / N/A (acausal) | 1.000 / — | 0.931 | 0.997 / — (1-pass) | 0.0 |
| qwen2p5_0p5b_instruct | `lora_qkvo_band` (`r=6`, w-only) | 168,960 / 330KB* | 0.212 (0.311/0.114) | 0.048 | 1.053 / 1.049 | 1.000 / — | 1.000 | 0.996 / — (unmtd) | 0.0 |
| qwen2p5_0p5b_instruct | MEMIT `early_mid` | 21,790,720 / 42560KB | 0.000 (0.000/0.000) | 0.000 | nan / nan | 1.000 / — | 0.000 | — / — | 0.0 |
| qwen2p5_0p5b_instruct | MEMIT `late_mid` | 21,790,720 / 42560KB | 0.000 (0.000/0.000) | 0.000 | 689238.922 / 1.000 | 1.000 / — | 0.379 | — / — | 0.0 |
| qwen2p5_1p5b_instruct | CCBG `early_mid r=2` (`jl_proj_64_fp16`) | 314,880 / 731KB | 0.696 (0.692/0.700) | 0.177 | 1.027 / 1.027 | 0.947 / — | 1.032 | 0.919 / 0.550 (unmtd) | 0.0 |
| qwen2p5_1p5b_instruct | CCBG `late_mid r=2` (`dedup_ent_fp16`) | 314,880 / 3318KB | 0.835 (0.856/0.814) | 0.339 | 1.010 / 1.001 | 0.684 / — | 1.032 | 0.591 / 0.017 (unmtd) | 0.0 |
| qwen2p5_1p5b_instruct | CCBG `early_mid r=4` (`jl_proj_64_fp16`) | 629,760 / 1346KB | 0.829 (0.892/0.767) | 0.270 | 1.027 / 1.027 | 1.368 / — | 1.032 | 0.950 / 0.767 (1-pass) | 0.0 |
| qwen2p5_1p5b_instruct | RAG BM25 `k1` | 0 / 76KB | 0.592 (0.819/0.364) | 0.321 | — / 1.094 | 1.105 / 1.000 | 1.032 | 0.979 / 0.967 | 0.0 |
| qwen2p5_1p5b_instruct | RAG BM25 `k3` | 0 / 76KB | 0.540 (0.803/0.278) | 0.335 | — / 0.965 | 1.263 / 1.000 | 1.032 | 0.979 / 0.967 | 0.0 |
| qwen2p5_1p5b_instruct | `lora_qv_all` (`r=2`, w-only) | 272,384 / 532KB* | 0.554 (0.739/0.369) | 0.169 | 1.030 / N/A (acausal) | 0.842 / — | 0.903 | 0.995 / — (1-pass) | 0.0 |
| qwen2p5_1p5b_instruct | `lora_qkvo_band` (`r=6`, w-only) | 291,840 / 570KB* | 0.221 (0.269/0.172) | 0.089 | 1.016 / 1.016 | 0.947 / — | 0.968 | 0.990 / — (unmtd) | 0.0 |
| qwen2p5_1p5b_instruct | MEMIT `early_mid` | 68,812,800 / 134400KB | 0.000 (0.000/0.000) | 0.000 | 718141.432 / 718141.432 | 0.000 / — | 0.387 | — / — | 0.0 |
| qwen2p5_1p5b_instruct | MEMIT `late_mid` | 68,812,800 / 134400KB | 0.000 (0.000/0.000) | 0.000 | 75203.634 / 6063.211 | 0.000 / — | 0.484 | — / — | 0.0 |
