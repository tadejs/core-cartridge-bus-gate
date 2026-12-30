# Experiment 23 (`exp23`) Pilot Report & Handoff — Streaming Multi-Fact Convergence Suite

**Date:** 2026-12-30  
**Repo / Run Commit:** `/home/tadej/workspace/reasoning-core` (`main` @ `91841ca`, uncommitted `exp23` files)  
**Specs:** [docs/REQUIREMENTS.md](../docs/REQUIREMENTS.md), [docs/exp23_streaming_convergence_design.md](../docs/exp23_streaming_convergence_design.md)  
**Primary Result JSON:** [reports/exp23_streaming_qwen05b.json](exp23_streaming_qwen05b.json) (`Qwen/Qwen2.5-0.5B-Instruct`, `float32`, local GPU 1, `seed=7`, all 14 arms `A0`–`A13`, `eval_greedy=True`)  
**Independent Cross-Check JSON:** [reports/gcp_runs/20261230-130029-exp23-q05b-lm-cpu/results/exp23_streaming_qwen05b_late_mid.json](gcp_runs/20261230-130029-exp23-q05b-lm-cpu/results/exp23_streaming_qwen05b_late_mid.json) (GCP CPU `float32`, `late_mid` arms `A0`, `A9`–`A13`)

> [!IMPORTANT]
> **Pilot Status: COMPLETE & NUMERICALLY VALID (all 14 arms, `float32`, zero NaN skips, all hard invariants pass, local-vs-GCP `late_mid` cross-check matches).**
> - **V1 (`g_rel`): PASS (Settled)** — Low-rank S-LDA (`k=64`: `148.9 KB`, 11.0× smaller; `k=32`: `91.5 KB`, 17.9× smaller) matches full S-LDA (`1.64 MB`) to 4 decimals and beats causal linear `PreBandIngressGate` by `+0.0826` (`early_mid`) / `+0.1441` (`late_mid`) `pool5_auroc` and `5.0–7.8×` lower `prose_fpr`.
> - **V2 (Provenance): FAIL for `0 KB`, PASS for `5.76 KB` `simhash_1layer_256bit` (Settled for inline streaming)** — Every `0 KB` arm fails the Fluency Gate (`prose_fpr = 0.0262–0.0638 > 0.02`) and leaves `stream_mixed_ood_delta_kl = 0.2858–0.4310` (`5.7–8.6×` over `0.05`). Every `simhash_1layer_256bit` arm (`32 B/ent`, `pos0_excluded=True`, `ABTT-3`) passes Fluency with `prose_fpr = 0.0000`, `delta_kl_prose = 0.00004`, `ood_auroc = 0.9988–0.9989`, and `stream_mixed_ood_delta_kl = 0.0230–0.0458`.
> - **V3 (`L_write`) & V4 (Inline Multi-Fact Composition): CONFOUNDED / STILL OPEN (`exp23b` required)** — Formal `compute_verdicts` picks `A6` on a `0.0000` tie and marks V4 `FAIL`, **not** because 1-pass inline gating cannot compose facts, but because of **two empirically verified training/gating confounds**: (1) cartridges were trained 100% on `"Question: ...\nAnswer:"` frames (so even ungated `A1` with `eval_em = 0.9819` gets `stream_2stored_joint_first_tok_acc = 0.0000` despite `+28.68 bits` of factual gain), and (2) ungated-trained cartridges suffer a double cliff under per-token soft-sigmoid gating (zeroed early-token writes + cubic SwiGLU soft-`gamma < 1` attenuation).

---

## 1. Hard Invariant Verification & Local-vs-GCP Parity

### 1.1 Cartridge Training & All-14-Arm Hard Invariants (`reports/exp23_streaming_qwen05b.json`)
Independent recursive float-finiteness scan across the entire local JSON and GCP JSON found **`0` NaN/Inf values** in both files. `audit_disjointness.all_clean == True` (`l_cal_4gram_overlap == 0`, `neutral_entity_leaks == 0`, `n_stream_2stored = 48`, `n_stream_mixed = 48`, `n_stream_prose = 44`) and `audit_ood_silence.all_clean == True` (`n_ood_silence_entities = 180`).

| Cartridge | Band & `db_layers` | Recipe | `steps_run` | `nan_grad_skips` | `max_delta_norm` | `adapter_bytes_fp16` | `max_abs_restore_diff` | Local GPU 1 `train_sec` | GCP CPU `max_delta_norm` (`train_sec`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C1` | `early_mid` `[4,5,6,7,8]` | `exp22_4f_revkl` | 720 | `0` | `13.4227` | `691,200` | `0.0` | `657.59s` | — *(GCP EM hit TTL after `A5`)* |
| `C2` | `early_mid` `[4,5,6,7,8]` | `exp22_4f_vanilla` | 720 | `0` | `12.6059` | `691,200` | `0.0` | `583.91s` | — |
| `C3` | `late_mid` `[15,16,17,18,19]` | `exp22_4f_revkl` | 720 | `0` | `11.0163` | `691,200` | `0.0` | `605.06s` | `10.9830` (`3143.83s`, `Δ=0.30%`) |
| `C4` | `late_mid` `[15,16,17,18,19]` | `exp22_4f_vanilla` | 720 | `0` | `9.1402` | `691,200` | `0.0` | `538.86s` | `9.1291` (`2853.21s`, `Δ=0.12%`) |

Across **all 14 arms (`A0_core`–`A13_lm_van_slda_k64_sh256`)**:
- `status == "ok"` (14/14), `bad_finite == 0` (14/14), `nan_grad_skips == 0` (14/14), `pos0_excluded == True` (14/14).
- `max_abs_restore_diff == 0.0` (14/14 — both at `gamma = 0` and after hook unmount).
- `max_abs_causal_diff == 0.0` (14/14 — exact bit-identical `gamma` under suffix token perturbation).
- `max_abs_suffix_gamma_diff <= 5.96e-8` (max on `A12`; fp32 MatMul/accumulation floor).
- `max_abs_suffix_logits_diff <= 7.09e-5` (max on `A13`; well below the `1e-4` spec bound).

### 1.2 Local GPU 1 (`float32`) vs. GCP CPU (`float32`) `late_mid` Parity
Comparing `reports/exp23_streaming_qwen05b.json` against `reports/gcp_runs/20261230-130029-exp23-q05b-lm-cpu/results/exp23_streaming_qwen05b_late_mid.json` (`eval_greedy=True` on both):

| Arm | `delta_kl_prose` (Loc / GCP) | `ppl_ratio` (Loc / GCP) | `prose_fpr` (Loc / GCP) | `pool5_auroc` (Loc / GCP) | `ood_auroc` (Loc / GCP) | `stream_mixed_ood_dKL` (Loc / GCP) | `gamma_st / gamma_od` (Loc / GCP) | `eval_em` (Loc / GCP) |
|---|---|---|---|---|---|---|---|---|
| `A0_core` | `0.00004 / 0.00004` | `1.00000 / 1.00000` | `0.0000 / 0.0000` | `0.5000 / 0.5000` | `0.5000 / 0.5000` | `0.0000 / 0.0000` | `0.0000 / 0.0000` | `0.0000 / 0.0000` |
| `A9_lm_ungated` | `0.0533 / 0.0551` | `1.0619 / 1.0693` | `1.0000 / 1.0000` | `0.5000 / 0.5000` | `0.9128 / 0.9067` | `0.6028 / 0.6144` | `1.0000 / 1.0000` | `0.7014 / 0.6639` |
| `A10_lm_revkl_lin` | `0.0146 / 0.0153` | `1.0157 / 1.0146` | `0.3197 / 0.3197` | `0.7923 / 0.7923` | `0.7151 / 0.7119` | `0.4905 / 0.4880` | `0.9993 / 0.9796` (exact) | `0.2347 / 0.2083` |
| `A11_lm_revkl_slda_full` | `0.0035 / 0.0038` | `1.0043 / 1.0066` | `0.0638 / 0.0638` | `0.9360 / 0.9360` | `0.8112 / 0.8106` | `0.4316 / 0.4356` | `0.9545 / 0.8593` (exact) | `0.2611 / 0.2347` |
| `A12_lm_revkl_slda_k64` | `0.0035 / 0.0038` | `1.0043 / 1.0066` | `0.0638 / 0.0638` | `0.9364 / 0.9364` | `0.8102 / 0.8096` | `0.4310 / 0.4350` | `0.9545 / 0.8586` (exact) | `0.2597 / 0.2347` |
| `A13_lm_van_slda_k64_sh256` | `0.00004 / 0.00004` | `1.00002 / 1.00002` | `0.0000 / 0.0000` | `0.9364 / 0.9364` | `0.9988 / 0.9988` | `0.0230 / 0.0213` | `0.8474 / 0.0301` (exact) | `0.5236 / 0.5486` |

- **Exact closed-form parity (`Δ = 0.0000`):** `prose_fpr`, `pool5_auroc`, `stream_mixed_gamma_stored`, `stream_mixed_gamma_ood`, and `A13` `ood_auroc` match to 4 decimal places across ROCm GPU 1 and GCP CPU.
- **Tight SGD parity:** Learned-cartridge `delta_kl_prose` (`|Δ| <= 0.0018`), `ppl_ratio` (`|Δ| <= 0.0074`), `ood_auroc` (`|Δ| <= 0.0061`), `stream_mixed_ood_delta_kl` (`|Δ| <= 0.0116`), and `eval_em` (`|Δ| <= 0.0375`) agree closely with zero verdict discrepancy. (The parallel GCP `early_mid` CPU run hit its VM TTL after arm `A5`, while local GPU 1 finished all 14 arms cleanly.)

---

## 2. Full 14-Arm Pilot Results (`Qwen/Qwen2.5-0.5B-Instruct`, `float32`, `seed=7`)

### 2.1 Fluency Gate & Streaming Multi-Fact Suites (`STREAM_PROSE`, `STREAM_2STORED`, `STREAM_MIXED`)

| Arm | `dKL_prose` | `ppl_ratio` | `prose_fpr` | Fluency | `2s_f1_1t` | `2s_f2_1t` | `2s_joint_1t` | `2s_j_tf` | `2s_j_em` | `2s_bits` | `mx_st_1t` | `mx_st_tf` | `mx_bits` | `order_gap` | `mx_ood_dKL` | `mx_leak` (tf/gr) | `gam_st` | `gam_ood` | `gam_gap` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_core` | `0.00004` | `1.00000` | `0.0000` | **PASS** | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.00` | `0.0000` | `0.0000` | `0.00` | `0.0000` | `0.00004` | `0.0/0.0` | `0.0000` | `0.0000` | `0.0000` |
| `A1_em_ungated` | `0.08842` | `1.07032` | `1.0000` | FAIL | `0.0833` | `0.2292` | `0.0000` | `0.0000` | `0.0000` | **`28.68`** | `0.0208` | `0.0000` | `13.39` | `0.0417` | `0.6223` | `0.0/0.0` | `1.0000` | `1.0000` | `0.0000` |
| `A2_em_revkl_lin` | `0.02585` | `1.01839` | `0.2048` | FAIL | `0.0000` | `0.1875` | `0.0000` | `0.0000` | `0.0000` | `21.61` | `0.0417` | `0.0208` | `13.44` | `0.0833` | `0.4016` | `0.0/0.0` | `0.9993` | `0.7946` | `0.2047` |
| `A3_em_revkl_slda_full` | `0.00196` | `1.00067` | `0.0262` | FAIL* | `0.0417` | `0.1667` | `0.0000` | `0.0000` | `0.0000` | `19.76` | `0.0417` | `0.0208` | `11.60` | `0.0833` | `0.2857` | `0.0/0.0` | `0.9281` | `0.7729` | `0.1552` |
| `A4_em_revkl_slda_k64` | `0.00196` | `1.00067` | `0.0262` | FAIL* | `0.0417` | `0.1667` | `0.0000` | `0.0000` | `0.0000` | `19.76` | `0.0417` | `0.0208` | `11.61` | `0.0833` | `0.2858` | `0.0/0.0` | `0.9282` | `0.7729` | `0.1553` |
| `A5_em_revkl_slda_k32` | `0.00196` | `1.00068` | `0.0262` | FAIL* | `0.0417` | `0.1667` | `0.0000` | `0.0000` | `0.0000` | `19.77` | `0.0417` | `0.0208` | `11.60` | `0.0833` | `0.2859` | `0.0/0.0` | `0.9286` | `0.7738` | `0.1548` |
| **`A6_em_van_slda_k64_sh256`** | **`0.00004`** | **`1.00000`** | **`0.0000`** | **PASS** | `0.0000` | `0.0625` | `0.0000` | `0.0000` | `0.0000` | `18.34` | `0.0000` | `0.0000` | `9.39` | `0.0000` | **`0.0458`** | `0.0/0.0` | `0.8235` | `0.0322` | `0.7913` |
| **`A7_em_van_slda_k64_jl64`** | **`0.00004`** | **`1.00000`** | **`0.0000`** | **PASS** | `0.0000` | `0.0208` | `0.0000` | `0.0000` | `0.0000` | `14.09` | `0.0000` | `0.0000` | `7.29` | `0.0000` | **`0.0330`** | `0.0/0.0` | `0.6657` | `0.0293` | `0.6364` |
| **`A8_em_revkl_slda_k64_sh256`** | **`0.00004`** | **`1.00000`** | **`0.0000`** | **PASS** | `0.0000` | `0.0417` | `0.0000` | `0.0000` | `0.0000` | `16.07` | `0.0000` | `0.0000` | `9.50` | `0.0000` | **`0.0332`** | `0.0/0.0` | `0.8235` | `0.0322` | `0.7913` |
| `A9_lm_ungated` | `0.05328` | `1.06193` | `1.0000` | FAIL | `0.0000` | `0.0208` | `0.0000` | `0.0000` | `0.0000` | **`28.76`** | `0.0208` | `0.0208` | `13.98` | `0.0417` | `0.6028` | `0.0/0.0` | `1.0000` | `1.0000` | `0.0000` |
| `A10_lm_revkl_lin` | `0.01457` | `1.01567` | `0.3197` | FAIL | `0.0000` | `0.0417` | `0.0000` | `0.0000` | `0.0000` | `26.35` | `0.0208` | `0.0208` | `13.98` | `0.0417` | `0.4905` | `0.0/0.0` | `0.9993` | `0.9796` | `0.0197` |
| `A11_lm_revkl_slda_full` | `0.00348` | `1.00425` | `0.0638` | FAIL* | `0.0000` | `0.0417` | `0.0000` | `0.0000` | `0.0000` | `25.55` | `0.0208` | `0.0208` | `13.59` | `0.0417` | `0.4316` | `0.0/0.0` | `0.9545` | `0.8593` | `0.0952` |
| `A12_lm_revkl_slda_k64` | `0.00349` | `1.00426` | `0.0638` | FAIL* | `0.0000` | `0.0417` | `0.0000` | `0.0000` | `0.0000` | `25.54` | `0.0208` | `0.0208` | `13.59` | `0.0417` | `0.4310` | `0.0/0.0` | `0.9545` | `0.8586` | `0.0958` |
| **`A13_lm_van_slda_k64_sh256`** | **`0.00004`** | **`1.00002`** | **`0.0000`** | **PASS** | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | **`25.83`** | `0.0417` | `0.0417` | **`13.96`** | `0.0833` | **`0.0230`** | `0.0/0.0` | `0.8474` | `0.0301` | **`0.8173`** |

*\*`A3`–`A5` and `A11`–`A12` pass `delta_kl_prose <= 0.020` and `ppl_ratio <= 1.015`, failing only `prose_fpr <= 0.02` (`0.0262` and `0.0638`) due to domain-adjacent prose words firing `g_rel` in the absence of an entity key check. `ppl_core = 159.5565`.*

### 2.2 Isolated QA, Aliases, Relation/Entity Provenance & Footprint

| Arm | `eval_1t` | `eval_tf` | `eval_em` | `alias_1t` | `alias_tf` | `alias_em` | `pool5_au` | `p5_fpr@90` | `ood_au` | `ood_gam` | `ood_wr` | `ood_key` | `cal_key` | `old_dKL` | `gate_B` | `key_B` | `total_B` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_core` | `0.0000` | `0.0000` | `0.0000` | `0.0121` | `0.0000` | `0.0000` | `0.5000` | `1.0000` | `0.5000` | `0.5000` | `0.5000` | — | — | `0.00004` | `0` | `0` | `0` |
| `A1_em_ungated` | **`0.9819`** | **`0.9819`** | **`0.9819`** | **`0.2903`** | **`0.2823`** | **`0.2823`** | `0.5000` | `1.0000` | `0.4839` | `0.5000` | `0.4839` | — | — | `1.0784` | `0` | `0` | `691,200` |
| `A2_em_revkl_lin` | `0.4792` | `0.4417` | `0.4375` | `0.1371` | `0.1210` | `0.1190` | `0.9150` | `0.2667` | `0.4796` | `0.5491` | `0.4796` | — | — | `0.7546` | `1,794` | `0` | `692,994` |
| `A3_em_revkl_slda_full` | `0.4583` | `0.4431` | `0.4389` | `0.1310` | `0.1089` | `0.1069` | **`0.9976`** | **`0.0000`** | `0.4779` | `0.4743` | `0.4779` | — | — | `0.7808` | `1,641,480` | `0` | `2,332,680` |
| `A4_em_revkl_slda_k64` | `0.4583` | `0.4431` | `0.4389` | `0.1310` | `0.1089` | `0.1069` | **`0.9976`** | **`0.0000`** | `0.4779` | `0.4743` | `0.4779` | — | — | `0.7808` | `148,872` | `0` | `840,072` |
| `A5_em_revkl_slda_k32` | `0.4583` | `0.4431` | `0.4389` | `0.1310` | `0.1089` | `0.1069` | **`0.9976`** | **`0.0000`** | `0.4778` | `0.4742` | `0.4778` | — | — | `0.7810` | `91,464` | `0` | `782,664` |
| `A6_em_van_slda_k64_sh256` | `0.2444` | `0.2375` | `0.2375` | `0.1250` | `0.1008` | `0.1008` | **`0.9976`** | **`0.0000`** | **`0.9989`** | **`0.9989`** | `0.9989` | `0.9989` | `0.9990` | `0.1583` | `148,872` | `5,760` | `845,832` |
| `A7_em_van_slda_k64_jl64` | `0.1500` | `0.1292` | `0.1278` | `0.0806` | `0.0484` | `0.0464` | **`0.9976`** | **`0.0000`** | **`0.9988`** | **`0.9988`** | `0.9988` | `0.9988` | `0.9989` | `0.0739` | `148,872` | `23,040` | `863,112` |
| `A8_em_revkl_slda_k64_sh256` | `0.1431` | `0.1417` | `0.1389` | `0.0484` | `0.0282` | `0.0262` | **`0.9976`** | **`0.0000`** | **`0.9989`** | **`0.9989`** | `0.9989` | `0.9989` | `0.9990` | **`0.0273`** | `148,872` | `5,760` | `845,832` |
| `A9_lm_ungated` | `0.7250` | `0.7194` | `0.7014` | `0.1714` | `0.1573` | `0.1492` | `0.5000` | `1.0000` | `0.9128` | `0.5000` | `0.9128` | — | — | `0.7788` | `0` | `0` | `691,200` |
| `A10_lm_revkl_lin` | `0.2583` | `0.2528` | `0.2347` | `0.0605` | `0.0484` | `0.0423` | `0.7923` | `0.5333` | `0.7151` | `0.5557` | `0.7151` | — | — | `0.3931` | `1,794` | `0` | `692,994` |
| `A11_lm_revkl_slda_full` | `0.2819` | `0.2764` | `0.2611` | `0.0685` | `0.0544` | `0.0484` | `0.9360` | `0.2167` | `0.8112` | `0.4601` | `0.8112` | — | — | `0.5134` | `1,641,480` | `0` | `2,332,680` |
| `A12_lm_revkl_slda_k64` | `0.2806` | `0.2750` | `0.2597` | `0.0685` | `0.0544` | `0.0484` | `0.9364` | `0.2000` | `0.8102` | `0.4601` | `0.8102` | — | — | `0.5124` | `148,872` | `0` | `840,072` |
| **`A13_lm_van_slda_k64_sh256`** | **`0.5431`** | **`0.5319`** | **`0.5236`** | **`0.1593`** | **`0.1452`** | **`0.1431`** | `0.9364` | `0.2000` | **`0.9988`** | **`0.9988`** | `0.9987` | `0.9989` | `0.9990` | **`0.0249`** | `148,872` | `5,760` | `845,832` |

---

## 3. Verdicts Against `docs/REQUIREMENTS.md` & `exp23` Decision Rules

| Target | JSON Verdict | Exact Evidence | Architectural Status |
|---|---|---|---|
| **Fluency Gate** (`ppl_ratio <= 1.015`, `dKL <= 0.020`, `prose_fpr <= 0.02`) | **5/14 PASS** (`A0`, `A6`, `A7`, `A8`, `A13`) | All 4 key-backed arms hit `prose_fpr = 0.0000`, `dKL = 0.00004`, `ppl_ratio = 1.00000–1.00002`. Every `0 KB` arm fails `prose_fpr` (`0.0262–0.3197`). | **Settled:** Inline fluent-LLM gating requires `g_rel * p_key` (or an equivalent entity-level suppressor) to reach `prose_fpr = 0.0000`. |
| **V1 (`g_rel`)** | **PASS** | `slda_k32` (`91.5 KB`, 17.9× smaller) and `slda_k64` (`148.9 KB`, 11.0× smaller) match `slda_full` (`1.64 MB`) identically (`pool5_auroc = 0.9976`, `p5_fpr@90 = 0.0000`, `prose_fpr = 0.0262`), crushing `linear` (`0.9150`, `0.2667`, `0.2048` — 7.8× worse FPR, 13.2× worse `dKL`). | **SETTLED:** Adopt low-rank `causal_multiscale` S-LDA (`k=32` or `k=64`), tapped early (`l_rel = 3` beats `l_rel = 14`: `0.9976` vs `0.9364` `pool5_auroc`, `0.0000` vs `0.2000` FPR@90). |
| **V2 (Provenance)** | **FAIL (`0 KB`) → Adopt `simhash_1layer_256bit`** | `A4` (`0 KB` rev-KL) fails `stream_mixed_ood_delta_kl <= 0.05` (`0.2858`, 5.7× over; `A12` `0.4310`), fails `ood_auroc >= 0.85` (`0.4779`; `A12` `0.8102`), and fails Fluency (`prose_fpr = 0.0262`). `simhash_1layer_256bit` (`5.76 KB`, `32 B/ent`, `pos0_excluded=True`) achieves `ood_auroc = 0.9988–0.9989`, `prose_fpr = 0.0000`, `stream_mixed_ood_delta_kl = 0.0230–0.0458`, beating `jl64` (`23.04 KB`, 4× larger, weaker `gamma_stored = 0.6657` and `eval_em = 0.1278`). | **SETTLED for inline streaming:** Adopt `simhash_1layer_256bit` (`l_key=1`, `pos>=1`, `ABTT-3`, `32 B/ent`). Re-test `revkl + simhash` (`A8`) synergy (`old_world_delta_kl = 0.0273`, 5.8× lower than `A6`) once soft-`gamma` attenuation is fixed. |
| **V3 (`L_write`)** | Formal: `A6` (`early_mid`); **Empirical: OPEN** | `compute_verdicts` picks `A6` only via the `early_mid` tie-breaker on `joint_acc = 0.0000`. On every non-zero gated metric, `A13` (`late_mid`) beat `A6` (`early_mid`): `eval_em` `0.5236` vs `0.2375`, `alias_em` `0.1431` vs `0.1008`, `2s_bits` `+25.83` vs `+18.34`, `mx_ood_dKL` `0.0230` vs `0.0458`, `old_dKL` `0.0249` vs `0.1583` — **but** `early_mid` was unfairly handicapped by ungated training (§4.2). | **STILL OPEN:** Must re-compare `early_mid` vs `late_mid` (with decoupled `l_rel = 3`) after gate-aware training & sharp gating (`exp23b`). |
| **V4 (Inline Composition)** | Formal: **FAIL** (`joint_acc = 0.0000 < 0.70`); **Diagnostic: CONFOUNDED** | `stream_mixed_ood_leak_rate = 0.0000` (tf & greedy) and `order_gap = 0.0000` (`A6`–`A8`) / `0.0833` (`A13`) pass or nearly pass, while `stream_2stored_joint_first_tok_acc = 0.0000` fails — **even for ungated `A1` (`eval_em = 0.9819`)**, despite `+28.68 bits` of factual gain! | **STILL OPEN:** Do **not** escalate to `CoreQueryDecomposer` yet; fix QA-wrapper overfitting + soft-`gamma` / ungated-train mismatch in `exp23b` first to get a clean V4 test. |

---

## 4. Deep Root-Cause Diagnosis (Verified Directly on Cached `C1`–`C4` Cartridges)

To explain every surprising number in the JSON, we ran targeted token-level and ablation diagnostics on the exact saved `float32` cartridges (`exp23_cache/qwen_qwen2_5_0_5b_instruct_*.pt`).

### 4.1 Why `STREAM_2STORED` `first_tok_acc = 0.00–0.08` Even Ungated (`A1`, `A9`), While `bits_gain = +28.7 bits`
- **Root cause: 100% QA-wrapper cartridge training (`FOUR_FRAMES`) + Core prose-syntax competition at token 0.**
- All four training frames in `build_atomic_facts_from_records` are wrapped in `"Question: ...\nAnswer:"` (e.g., `'Question: Identify the director of The Secret of Bacchus.\nAnswer:'`). `C1` (`A1_em_ungated`) memorizes 98.2% of facts on held-out `"Question: ...\nAnswer:"` prompts (`eval_em = 0.9819`, `alias_em = 0.2823`, matching `exp22`'s `0.9861` / `0.2944`), because it learned to emit the answer immediately after `"\nAnswer:"`.
- In wrapper-free natural prose (`STREAM_2STORED` / `STREAM_MIXED`), **the cartridge STILL fires strongly on stored facts** — delivering **`+28.68 bits`** (`A1`), **`+28.76 bits`** (`A9`), and **`+25.83 bits`** (`A13`) across the 2 stored spans (`+10` to `+36 bits` per fact). Token-by-token inspection on `A1_em_ungated` confirms exact multi-token factual recall on continuation tokens while token 0 loses to Core's prose syntax prior:
  - `"...recall that the director of The Bewitched Child is"` → gold `[' Mar', 'ikki', ' Hak', 'ola']`, pred `[' a', 'j', ' Hak', 'ola']`, top-3 at tok 0 `[' a', ' now', ' accused']`, `bits_gain = [+4.10, +5.18, +11.81, +10.05]` (**`+31.13 bits`**).
  - `"...analysts noted that Film Workshop has founder"` → gold `[' Ts', 'ui', ' H', 'ark']`, pred `[' and', 'ui', ' H', 'ark']`, `bits_gain = [+8.73, +1.38, +0.03, +0.30]` (`+10.45 bits`).
  - `"...is listed as"` → gold `[' Barbara', ' M', 'ertz']`, pred `[' "', ' M', 'ertz']` (`+16.93 bits`; Core wants an opening quote `"`).
  - `"...headquarters is"` → gold `[' Richmond']`, pred `[' in']`, top-3 `[' in', ' located', ' a']` (`+7.27 bits`).
  - `"...Carl Hanser Verlag"` → pred `["'s", ' Hans', 'er', ' Ver', 'lag']` (**`+36.16 bits`**).
  - Meanwhile, when syntax aligns, `A1` hits exact full spans (`[' Ler', 'oy', ' Shield']` `+31.53 bits`, `[' Georges', ' Sim', 'en', 'on']` `+16.18 bits`, `[' Richmond']` `+10.87 bits`).
- Secondary template confound: `"has {rel}"` (`STREAM_2STORED_TEMPLATES[1],[3]`) produces ungrammatical strings like `"has founder"` / `"has author"` / `"has headquarters"`, causing Core to predict `" and"`, `" named"`, `"ship"`, or `"'s"` on token 0.

### 4.2 Why Per-Token Gating Cut `eval_em` by 55%–86% (`A1: 0.9819 → A4: 0.4389 → A8: 0.1389`; `A9: 0.7014 → A12: 0.2597`, `A13: 0.5236`)
We ran a synthetic gamma-mask ablation on `N=60` `iso_eval` prompts (`30 rel_first / 30 ent_first`) across all 4 cached cartridges (`first_tok_acc`, `rel_first / ent_first` in parens):

| Cartridge | `all_1` (ungated) | `last_1` (`cs-1` only) | `last_3` | `last_6` | `last_9` | `scale_0.85` (all tok) | `scale_0.70` (all tok) | `scale_0.50` (all tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1_em_revkl` | `1.000 (1.00/1.00)` | **`0.000 (0.00/0.00)`** | **`0.000 (0.00/0.00)`** | `0.683 (0.77/0.60)` | `0.983 (0.97/1.00)` | `0.817 (0.70/0.93)` | **`0.117 (0.07/0.17)`** | `0.000 (0.00/0.00)` |
| `C2_em_van` | `1.000 (1.00/1.00)` | `0.017 (0.00/0.03)` | `0.017 (0.00/0.03)` | `0.683 (0.67/0.70)` | `0.983 (0.97/1.00)` | `1.000 (1.00/1.00)` | `0.767 (0.77/0.77)` | `0.183 (0.20/0.17)` |
| `C3_lm_revkl` | `0.667 (0.33/1.00)` | `0.000 (0.00/0.00)` | `0.000 (0.00/0.00)` | `0.400 (0.23/0.57)` | `0.633 (0.33/0.93)` | **`0.233 (0.03/0.43)`** | **`0.017 (0.00/0.03)`** | `0.000 (0.00/0.00)` |
| `C4_lm_van` | `0.917 (0.83/1.00)` | **`0.350 (0.13/0.57)`** | `0.350 (0.13/0.57)` | **`0.800 (0.73/0.87)`** | `0.917 (0.83/1.00)` | `0.767 (0.53/1.00)` | `0.600 (0.27/0.93)` | `0.100 (0.07/0.13)` |

This single table isolates **two distinct, fixable mechanical failures**:
1. **Ungated-training vs. causal per-token gating mismatch (hurts `early_mid` most):** `C1`–`C4` were trained with `gamma = 1` on **every** prompt token (`0..T-1`). Consequently, `early_mid` (`[4..8]`) relies **100%** on adapter writes at early entity/relation tokens (`last_1 = 0.000`, `last_3 = 0.000`, needs `last_9` to recover `0.983`). Under streaming gating, `g_rel(t) ≈ 0` before the relation and `p_key(t) ≈ 0` before the entity, zeroing out those early-token writes. `late_mid` `C4` survives much better (`last_1 = 0.350`, `last_6 = 0.800`, giving `A13` the highest gated `eval_em = 0.5236`) because layers `0..14` have already aggregated entity + relation into the query tail before `L_write = [15..19]`.
2. **Soft-sigmoid `gamma < 1.0` cubic SwiGLU attenuation cliff (hurts `revkl` and `jl64` most):** Scaling all three `gate_up_down` projections by soft `gamma = sigmoid(...)` (`stream_mixed_gamma_stored = 0.8235` on `A6`/`A8`, `0.8474` on `A13`, `0.6657` on `A7`) induces superlinear (~cubic) attenuation of `SiLU(g0 + gamma*dg) * (u0 + gamma*du)` + `gamma*dd`. Because `revkl` (`C1`, `C3`) sits closer to the Core KL margin than vanilla (`C2`, `C4`), uniform `scale_0.70` drops `C1` from `1.000 → 0.117` (vs `C2` `0.767`) and `C3` from `0.667 → 0.017` (vs `C4` `0.600`). This directly explains why `A6` (`0.2375`) beat `A8` (`0.1389`), why `A7` (`jl64`, `gamma_stored = 0.6657`) collapsed to `0.1278`, and why `A13` (`C4`, `0.5236`) doubled `A12` (`C3`, `0.2597`).

### 4.3 Why `ood_write_auroc` Was `0.48` on `early_mid` (`C1`) vs. `0.91` on `late_mid` (`C3`)
Direct check of composed `rel_write` (`IN=60` vs `OOD+OLD=70`, ungated) shows:
- **`C1_em_revkl` (`early_mid [4..8]`):** `max` AUROC = `0.5445` (`in = -0.252 ± 0.309`, `ood+old = -0.264 ± 0.306`), `mean` = `0.4752`, `last` = `0.5445` (full-split `A1 = 0.4839`). Reverse-KL (`ood_kl_weight=0.25, ood_silence_weight=0.0`) suppresses final-logit OOD shift via directional/downstream cancellation without reducing scalar write norm at `[4..8]` (unlike `exp22`'s supervised multi-feature `LocalMidBandEgress` `p_2a = 0.8946`).
- **`C3_lm_revkl` (`late_mid [15..19]`):** `max` AUROC = **`0.9850`** (`in = +0.366 ± 0.253`, `ood+old = -0.466 ± 0.212`), `mean` = **`0.9879`**, `last` = **`0.9798`** (full-split `A9 = 0.9128`, vs vanilla `C4` `max = 0.4181`). At `late_mid`, reverse-KL *does* suppress scalar write norm by 2.3× (`+0.83` log-units) on OOD entities — yet `0 KB` `A12` still incurs `stream_mixed_ood_delta_kl = 0.4310` because `g_rel` alone leaves `gamma_ood = 0.8586`.

---

## 5. Settled vs. Open Design Variables & Concrete Next Step (`exp23b`)

### Converged / Settled by This Pilot
1. **In-stream `g_rel` (V1):** Low-rank `causal_multiscale` S-LDA (`k=32`, `91.5 KB`, or `k=64`, `148.9 KB`), tapped early (`l_rel = 3` on 0.5B). Linear `PreBandIngressGate` and full-rank `1.64 MB` S-LDA are eliminated.
2. **Entity provenance for fluent streaming (V2):** `simhash_1layer_256bit` at `l_key = 1` (`pos0_excluded = True`, `ABTT-3`, `32 B/ent` = `5.76 KB` @ 180 ents). Eliminates `jl64` (`4×` larger, lower recall) and pure `0 KB` (`g_rel`-only) for fluent inline streaming (`prose_fpr` and `stream_mixed_ood_delta_kl` violations).

### Still Open (Resolve in `exp23b` Before Multi-Model Sweep or Bus Escalation)
3. **Write band `L_write` (V3):** `early_mid` `[4..8]` vs. `late_mid` `[15..19]` (with decoupled early `l_rel = 3`, `l_key = 1`) once cartridges are trained gate-aware.
4. **Inline 1-pass multi-fact composition (V4):** True test of `stream_2stored_joint_first_tok_acc >= 0.70` without QA-wrapper overfitting or soft-`gamma` attenuation.

### Concrete Next Experiment: `exp23b` (Targeted 6-Arm Follow-Up on `Qwen/Qwen2.5-0.5B-Instruct`, `float32`, `seed=7`, ~20 min on GPU 1)
Apply three surgical changes before re-running `V3`/`V4`:
1. **Mixed QA + wrapper-free prose-cloze training frames:** Add 4 disjoint declarative prose-cloze frames (e.g., `"{ent}'s {rel} is"`, `"The {rel} of {ent} is"`, `"Records list the {rel} of {ent} as"`, `"For {ent}, the {rel} is"`) alongside `FOUR_FRAMES` (verified zero overlap with `STREAM_2STORED` / `STREAM_MIXED` / `DEFAULT_EVAL_FRAMES`), and tighten `"has {rel}"` templates in `STREAM_*` to grammatical English (`"has the {rel}"` / `"'s {rel} is"`).
2. **Sharp / saturated gating (`gamma ∈ {0, 1}`):** Replace soft-sigmoid `gamma` (currently `0.67–0.85` on stored facts) with a steep/binary step `(g_rel_logit >= tau_g) & (s_key >= tau_key)` (or `temp >= 50` saturated sigmoid) so in-DB tokens get `gamma = 1.000` (eliminating the cubic SwiGLU attenuation cliff).
3. **Gate-aware (tail-masked) cartridge training:** During `build_value_masked_kl_mlp_db`, mask adapter deltas to active query/value tokens (matching the causal `gamma(t)` active window `[t_ent_end .. T]`) so `early_mid` and `late_mid` cartridges learn to read entity + relation via frozen attention instead of relying on ungated early-token writes.
4. **6-arm matrix (all using `slda_k32` @ `l_rel = 3` + `simhash_1layer_256bit` @ `l_key = 1`, `97.2 KB` total gate+key):**
   - `B0_core`
   - `B1_em_van_ungated` / `B2_em_van_sharp` (`early_mid` vanilla, gate-aware + prose-cloze)
   - `B3_em_revkl_sharp` (`early_mid` rev-KL + SimHash synergy check under `gamma ∈ {0, 1}`)
   - `B4_lm_van_ungated` / `B5_lm_van_sharp` (`late_mid` vanilla, decoupled `l_rel = 3`, gate-aware + prose-cloze)
   - `B6_lm_revkl_sharp` (`late_mid` rev-KL + SimHash, decoupled `l_rel = 3`)
- **Pass/Escalation Gate:** If `B2`/`B3`/`B5`/`B6` hits Fluency Gate (`prose_fpr == 0.0000`), `eval_em >= 0.90`, and `stream_2stored_joint_first_tok_acc >= 0.70`, **lock the architecture** and run the 3-model × 3-seed confirmation (`Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `Llama-3.2-1B`). If `stream_2stored_joint_first_tok_acc` remains `< 0.70` even after fixing prose-cloze + gate-aware training + sharp `gamma`, V4 is cleanly falsified and `CoreQueryDecomposer` + Memory-Bus escalation is justified.

---

## 6. Historical Context (Pre-Patch Audit & Hardware Notes)

- **Pre-patch audit (2026-12-29):** An earlier audit of the initial `exp23` draft against a CPU `--smoke` run (`/tmp/exp23_smoke.json`) caught 3 `MUST_FIX` bugs (`ood_write_auroc` single-layer `down_proj` capture, left-pad `attention_mask` omission in `greedy_generate_streaming`, and `compute_verdicts` absent-baseline / zero-FPR tie / V3 filter bugs) plus hardcoded `bad_finite`/`pos0_excluded` literals and `ood_key_auroc` split misnomer. All of these were patched before the completed `float32` pilot (`91841ca`), and `tests/test_exp23_streaming.py` verifies `max_rank` truncation, `pos0` invariance, strict causality, and bucket padding parity.
- **Hardware lessons:**
  - **TPU v5e (`20261229-224512-exp23-tpu-smoke`):** Stalled/preempted during Core reference caching due to XLA graph recompilation + unpinned `transformers==5.20.2` alongside `torch_xla==2.6.0` (and dynamic-shape backward hook training is already incompatible with TPU v5e). Do not use TPU v5e for `exp23` training or unbucketed gate fitting.
  - **ROCm `gfx1030` `float32` vs `float16`:** Local GPU 1 `float32` (`--dtype float32`) finished all 4 cartridges (`~9–11 min` each) + all 14 arms with **`nan_grad_skips = 0`** and matched GCP CPU `float32` `late_mid` cleanly.
- **Repo hygiene reminder (before committing `exp23`):** Remove duplicate `scripts/exp23_data/` (byte-identical copy of `data/wikidata_exp17_snapshot.json` and `data/wikidata_exp22_ood_silence_pool.json` added for GCP tarball packaging) once GCP runs are done, and note that `--seeds` currently executes `args.seeds[0]` and `--include-counterfact` is a load-only stub.
