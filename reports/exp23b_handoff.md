# Experiment 23b (`exp23b`) Forensic Analysis & Handoff — Streaming Multi-Fact Confound Fixes

**Date:** 2026-12-31  
**Repo:** `/home/tadej/workspace/reasoning-core`  
**Prior Pilot & Design:** [reports/exp23_handoff.md](exp23_handoff.md), [docs/exp23_streaming_convergence_design.md](../docs/exp23_streaming_convergence_design.md), [docs/REQUIREMENTS.md](../docs/REQUIREMENTS.md)  
**Primary Result JSON:** [reports/exp23b_streaming_qwen05b.json](exp23b_streaming_qwen05b.json) (`Qwen/Qwen2.5-0.5B-Instruct`, `float32`, GPU 1, `seed=7`, all 7 arms `B0`–`B6`, `eval_greedy=True`, `gate_active_last_k=3`, `binary_gate=True`)  
**Comparison Baseline JSON:** [reports/exp23_streaming_qwen05b.json](exp23_streaming_qwen05b.json) (`A0`–`A13`)  
**Run & Training Code:** [scripts/run_exp23b_streaming_fixed.py](../scripts/run_exp23b_streaming_fixed.py), [scripts/run_exp23_streaming_convergence.py](../scripts/run_exp23_streaming_convergence.py), [ccbg/operators.py](../ccbg/operators.py)

> [!IMPORTANT]
> **Summary Verdict (`exp23b`, `Qwen2.5-0.5B-Instruct`, `float32`, `seed=7`):**
> - **All hard invariants PASS** across all 7 arms (`status="ok"`, `bad_finite=0`, `0` non-finite floats in JSON, `restore_diff=0.0`, `causal_diff=0.0`, `suffix_gamma_diff=0.0`, `pos0_excluded=True`, `audit_disjointness.all_clean=True`), with one isolated `nan_grad_skips=1/1440` (`0.069%`) during `C3b` training.
> - **V3 (`L_write` band): SETTLED in favor of `late_mid` (`[15..19]`) with decoupled early tap (`l_rel=3`, `l_key=1`)** — `late_mid` (`B5`/`B6`) decisively dominates `early_mid` (`B2`/`B3`) on every streaming & OOD-isolation metric: `STREAM_2STORED` `joint_1t` **`0.354 / 0.333`** vs `0.104 / 0.167` (`2.0–3.4×`), `f1` **`0.896 / 0.875`** vs `0.458 / 0.562`, `STREAM_MIXED` `stored_first` **`1.000 / 1.000`** vs `0.667 / 0.750`, and `stream_mixed_ood_delta_kl` **`0.0242 / 0.0278`** vs `0.3734 / 0.4251` (**`~15×` reduction**). Overall, **`B6_lm_revkl_sharp`** is the strongest balanced arm (`eval_em=0.4833` vs `B5` `0.2750`, `2s_joint_em=0.2292` vs `0.2083`, `+45.48 bits` vs `+44.63 bits`), though `compute_verdicts_23b` selects `B5` by a 1-item (`1/48`) margin on `2s_joint_1t` (`0.3542` vs `0.3333`).
> - **V4 (1-pass inline multi-fact composition): PARTIAL PROGRESS, FORMAL FAIL (`v4_pass=False`) — ONE FINAL TARGETED TEST (`exp23c`) WARRANTED BEFORE BUS ESCALATION.** Inline single-clause recall jumped from `0.000` (`exp23`) to **`0.896` (`f1`) / `1.000` (`mx_st1`)** with `0.000` Fluency FPR, `0.000` OOD leak, and **`+45.48 bits`**, proving 1-pass inline prose retrieval works cleanly. However, `joint_1t=0.354 < 0.70` and `eval_em=0.483 < 0.90` both fail due to **three newly verified, fixable training-distribution bugs** (not gate misses, not capacity exhaustion, and not cartridge-to-cartridge write collision): (1) rigid `gate_active_last_k=3` punctuation overfitting (`'.\n'` vs `'?\n'`, verified by `?→.` intervention jumping `rel_first` `0.00–0.15 → 0.70–1.00`), (2) `k=3` window-width fragility (`C4b` drops `0.525 → 0.075 → 0.000` at `last_3 → last_4 → last_6`), and (3) 100% single-sentence short-prefix training (`pos~15`) causing `-50 pp` clause-2 drop (`c2_alone=0.958/0.896 → neutral_pfx+c2=0.771/0.667 → c2_only_k3=0.479/0.396`).

---

## 1. Hard Invariant & Training Health Audit

Independent recursive float-finiteness scan of [reports/exp23b_streaming_qwen05b.json](exp23b_streaming_qwen05b.json) found **`0` NaN/Inf values**. Template disjointness audit (`audit_template_disjointness_v2` in [scripts/run_exp23b_streaming_fixed.py](../scripts/run_exp23b_streaming_fixed.py#L271-L289)) passed with `all_clean=True` (`n_qa_frames=4`, `n_prose_cloze_frames=4`, `n_stream_clauses=16`, zero `"has {rel}"` remnants).

### 1.1 Cartridge Training Summary (`8` frames = `4` QA + `4` prose-cloze, `gate_active_last_k=3`, `rank=4`, `float32`, `seed=7`)

| Cart | Band & `db_layers` | Recipe | `steps_run` | `nan_grad_skips` | `max_delta_norm` | `eff_rank` (cache) | `adapter_bytes_fp16` | `train_wall_sec` | `max_abs_restore_diff` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C1b` | `early_mid` `[4..8]` | `exp22_4f_revkl` | `1440` | `0` | `16.2888` | `3.838` | `691,200` | `1135.97s` | `0.0` |
| `C2b` | `early_mid` `[4..8]` | `exp22_4f_vanilla` | `1440` | `0` | `16.1992` | `3.845` | `691,200` | `1137.31s` | `0.0` |
| `C3b` | `late_mid` `[15..19]` | `exp22_4f_revkl` | `1440` | **`1`** *(0.069%)* | `12.5120` | `3.802` | `691,200` | `1045.31s` | `0.0` |
| `C4b` | `late_mid` `[15..19]` | `exp22_4f_vanilla` | `1440` | `0` | `12.1476` | `3.771` | `691,200` | `1045.20s` | `0.0` |

- **Note on `C3b` `nan_grad_skips = 1/1440`:** A single skipped optimizer step (`0.069%` of training) occurred in `late_mid` `revkl` (none in `C1b`/`C2b`/`C4b`). The guard in [ccbg/operators.py](../ccbg/operators.py#L1280-L1290) caught and zeroed the non-finite gradient cleanly; `C3b` converged with healthy `max_delta_norm=12.5120`, `eff_rank=3.802`, `1.000` training accuracy on both QA and prose frames under `last_3`, and `bad_finite=0` at evaluation.
- **Note on step count & norm growth vs `exp23`:** Doubling frames (`4 → 8`) doubled `steps_run` (`720 → 1440`, `~17–19 min` per cartridge on GPU 1) and raised `max_delta_norm` by `+21%–33%` (`C1–C4`: `9.14–13.42` → `C1b–C4b`: `12.15–16.29`), because all CE factual signal is concentrated into `3` tail tokens per prompt instead of all `14–16` tokens.

### 1.2 Per-Arm Hard Invariants (`B0`–`B6`)
Across **all 7 arms (`B0_core`–`B6_lm_revkl_sharp`)**:
- `status == "ok"` (7/7), `bad_finite == 0` (7/7), `pos0_excluded == True` (7/7).
- `max_abs_restore_diff == 0.0` (7/7 — both `gamma=0` and post-unmount).
- `max_abs_causal_diff == 0.0` (7/7) and `max_abs_suffix_gamma_diff == 0.0` (7/7 — exact binary step invariance).
- `max_abs_suffix_logits_diff <= 6.58e-5` (`B2`/`B3`/`B5`/`B6`; well below `1e-4` spec limit).
- Total gate + key overhead on all gated arms (`B2`/`B3`/`B5`/`B6`): `91,464 B` (`slda_k32`) + `5,760 B` (`sh256`) = **`97,224 B` (`94.9 KB`)**; total extra bytes with `r=4` adapter = `788,424 B` (`770.0 KB`, `57.4 KB` smaller than `exp23` `k64` arms `A6`/`A8`/`A13`).
- **Minor script hygiene note:** `build_stream_2stored_passages_v2` and `build_stream_mixed_passages_v2` in [scripts/run_exp23b_streaming_fixed.py](../scripts/run_exp23b_streaming_fixed.py#L173-L268) are unused dead helpers; `main()` instead patches `exp23_mod.STREAM_*_TEMPLATES = STREAM_*_TEMPLATES_V2` and calls `exp23_mod.build_stream_*_passages(...)` ([L454-L461](../scripts/run_exp23b_streaming_fixed.py#L454-L461)), preserving exact schema/seed parity with `exp23`.

---

## 2. Head-to-Head Comparison: `exp23b` (`B0`–`B6`) vs. Key `exp23` Arms (`A0`, `A1`, `A6`, `A8`, `A9`, `A13`)

*Legend: `mx_st1` = `stream_mixed_stored_first_acc` (stored fact in Clause 1), `mx_ood1` = `stream_mixed_ood_first_acc` (stored fact in Clause 2, after OOD Clause 1), `mx_acc` = overall `stream_mixed_stored_acc` (`0.5*(mx_st1 + mx_ood1)`), `leak` = `tf / greedy` OOD leak rate. All runs: `Qwen2.5-0.5B-Instruct`, `float32`, `seed=7`, `ppl_core = 159.5565`.*

### 2.1 Fluency, QA, Old-World, and `STREAM_2STORED`

| Arm | Band / Recipe / Gate | `dKL_pr` | `ppl_x` | `pr_fpr` | Flu | `eval_em` | `alias_em` | `old_dKL` | `2s_f1` | `2s_f2` | `2s_j_1t` | `2s_j_em` | `2s_bits` |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_core` / `B0_core` | none | `0.00004` | `1.00000` | `0.0000` | **PASS** | `0.0000` | `0.0000` | `0.00004` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.00` |
| `A1_em_ungated` *(23)* | `em` / revkl / ungated | `0.08842` | `1.07032` | `1.0000` | FAIL | **`0.9819`** | **`0.2823`** | `1.07840` | `0.0833` | `0.2292` | `0.0000` | `0.0000` | `28.68` |
| `A6_em_van_sh256` *(23)* | `em` / van / k64+sh256 (soft) | `0.00004` | `1.00000` | `0.0000` | **PASS** | `0.2375` | `0.1008` | `0.15827` | `0.0000` | `0.0625` | `0.0000` | `0.0000` | `18.34` |
| `A8_em_revkl_sh256` *(23)* | `em` / revkl / k64+sh256 (soft) | `0.00004` | `1.00000` | `0.0000` | **PASS** | `0.1389` | `0.0262` | `0.02728` | `0.0000` | `0.0417` | `0.0000` | `0.0000` | `16.07` |
| `A9_lm_ungated` *(23)* | `lm` / revkl / ungated | `0.05328` | `1.06193` | `1.0000` | FAIL | `0.7014` | `0.1492` | `0.77880` | `0.0000` | `0.0208` | `0.0000` | `0.0000` | `28.76` |
| `A13_lm_van_sh256` *(23)* | `lm` / van / k64@l14+sh256 (soft) | `0.00004` | `1.00002` | `0.0000` | **PASS** | `0.5236` | `0.1431` | `0.02486` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `25.83` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_em_van_ungated` *(23b)* | `em` / van / ungated (8f, gk3) | `0.23863` | `1.20824` | `1.0000` | FAIL | `0.0236` | `0.0141` | `0.74483` | `0.6875` | `0.0833` | `0.0417` | `0.0417` | `42.41` |
| `B2_em_van_sharp` *(23b)* | `em` / van / k32@l3+sh256 (bin) | **`0.00004`** | **`1.00000`** | **`0.0000`** | **PASS** | **`0.5194`** | **`0.1492`** | **`0.00004`** | `0.4583` | `0.1875` | `0.1042` | `0.0833` | `37.72` |
| `B3_em_revkl_sharp` *(23b)* | `em` / revkl / k32@l3+sh256 (bin) | **`0.00004`** | **`1.00000`** | **`0.0000`** | **PASS** | `0.4069` | `0.1048` | **`0.00004`** | `0.5625` | `0.2708` | `0.1667` | `0.1458` | `38.91` |
| `B4_lm_van_ungated` *(23b)* | `lm` / van / ungated (8f, gk3) | `0.06669` | `1.06081` | `1.0000` | FAIL | `0.0000` | `0.0020` | `0.05235` | `0.8333` | `0.2500` | `0.2292` | `0.2083` | `46.63` |
| **`B5_lm_van_sharp`** *(23b)* | `lm` / van / k32@l3+sh256 (bin) | **`0.00004`** | **`1.00000`** | **`0.0000`** | **PASS** | `0.2750` | `0.0766` | **`0.00004`** | **`0.8958`** | **`0.3750`** | **`0.3542`** | `0.2083` | `44.63` |
| **`B6_lm_revkl_sharp`** *(23b)* | `lm` / revkl / k32@l3+sh256 (bin) | **`0.00004`** | **`1.00000`** | **`0.0000`** | **PASS** | `0.4833` | `0.1452` | **`0.00004`** | `0.8750` | **`0.3750`** | `0.3333` | **`0.2292`** | **`45.48`** |

### 2.2 `STREAM_MIXED` & Provenance Separation

| Arm | `mx_acc` | `mx_st1` (C1) | `mx_ood1` (C2) | `order_gap` | `mx_ood_dKL` | `leak (tf / gr)` | `gam_st / gam_ood` | `pool5_auroc` | `ood_auroc` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `A0` / `B0_core` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.00004` | `0.000 / 0.000` | `0.000 / 0.000` | `0.5000` | `0.5000` |
| `A1_em_ungated` *(23)* | `0.0208` | `0.0417` | `0.0000` | `0.0417` | `0.62227` | `0.000 / 0.000` | `1.000 / 1.000` | `0.5000` | `0.4839` |
| `A6_em_van_sh256` *(23)* | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.04581` | `0.000 / 0.000` | `0.824 / 0.032` | `0.9976` | `0.9989` |
| `A8_em_revkl_sh256` *(23)* | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.03316` | `0.000 / 0.000` | `0.824 / 0.032` | `0.9976` | `0.9989` |
| `A9_lm_ungated` *(23)* | `0.0208` | `0.0000` | `0.0417` | `0.0417` | `0.60283` | `0.000 / 0.000` | `1.000 / 1.000` | `0.5000` | `0.9128` |
| `A13_lm_van_sh256` *(23)* | `0.0417` | `0.0000` | `0.0833` | `0.0833` | **`0.02300`** | `0.000 / 0.000` | `0.847 / 0.030` | `0.9364` | `0.9988` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `B1_em_van_ungated` *(23b)* | `0.3750` | `0.7083` | `0.0417` | `0.6667` | `1.99481` | `0.021 / 0.479` | `1.000 / 1.000` | `0.5000` | `0.5797` |
| `B2_em_van_sharp` *(23b)* | `0.3750` | `0.6667` | `0.0833` | `0.5833` | `0.37345` | **`0.000 / 0.000`** | **`0.979 / 0.000`** | **`0.9976`** | **`0.9972`** |
| `B3_em_revkl_sharp` *(23b)* | `0.5625` | `0.7500` | `0.3750` | `0.3750` | `0.42514` | **`0.000 / 0.000`** | **`0.979 / 0.000`** | **`0.9976`** | **`0.9972`** |
| `B4_lm_van_ungated` *(23b)* | `0.6458` | `0.9583` | `0.3333` | `0.6250` | `1.71701` | `0.021 / 0.667` | `1.000 / 1.000` | `0.5000` | `0.5049` |
| **`B5_lm_van_sharp`** *(23b)* | **`0.7917`** | **`1.0000`** | **`0.5833`** | `0.4167` | **`0.02424`** | **`0.000 / 0.000`** | **`0.979 / 0.000`** | **`0.9976`** | **`0.9972`** |
| **`B6_lm_revkl_sharp`** *(23b)* | `0.7500` | **`1.0000`** | `0.5000` | `0.5000` | **`0.02784`** | **`0.000 / 0.000`** | **`0.979 / 0.000`** | **`0.9976`** | **`0.9972`** |

**Immediate highlights from the delta vs. `exp23`:**
- **Binary gate (`gamma ∈ {0, 1}`) + decoupled `l_rel = 3` worked exactly as designed:** `gam_st` rose from `0.824–0.847` → **`0.9792`** and `gam_ood` dropped from `0.030–0.032` → **`0.0000`** (`gap = 0.9792`), driving `old_world_delta_kl` on **all four** gated arms (`B2`/`B3`/`B5`/`B6`) down to the Core floor (`0.00004`, vs `A6` `0.1583` and `A13` `0.0249`), and lifting `late_mid` `pool5_auroc` from `0.9364` (`A13`, pinned `l_rel=14`) → **`0.9976`** (`B5`/`B6`, decoupled `l_rel=3`, `p5_fpr@90 = 0.0000`).
- **Look at what the binary gate prevents on `STREAM_MIXED`:** Ungated `B1`/`B4` leak stored values on **`47.9%` / `66.7%`** of greedy OOD continuations (`ood_kl = 1.995 / 1.717`), whereas binary-gated `B2`/`B3`/`B5`/`B6` crush both teacher-forced and greedy leak rates to **`0.000 / 0.000`**!

---

## 3. Forensic Root-Cause Diagnosis (Verified Directly on Cached `C1b`–`C4b` Cartridges)

To replace speculation with causal proof, we ran batched CPU diagnostics and two targeted interventions directly on the four saved `exp23b_cache/*_8f_gk3_s7.pt` cartridges (`Qwen/Qwen2.5-0.5B-Instruct`, `float32`).

### 3.1 Diagnostic Table 1: Synthetic Tail-Mask Sweep on `ISO_EVAL` (`N=40`: `20 rel_first / 20 ent_first`) and `TRAIN_QA` vs. `TRAIN_PROSE` (`N=40` each)

| Cart (Arm) | `ISO all_1` (`rf/ef`) | `ISO last_1` (`rf/ef`) | `ISO last_3` (`rf/ef`) | `ISO last_4` (`rf/ef`) | `ISO last_6` (`rf/ef`) | `ISO last_9` (`rf/ef`) | Live `eval_em` | `TR_QA all_1 / last_3 / last_6` | `TR_PROSE all_1 / last_3 / last_6` |
|---|---|---|---|---|---|---|---|---|---|
| `C1b` (`B3`, `em/revkl`) | `0.025 (0.00/0.05)` | `0.475 (0.05/0.90)` | **`0.550 (0.10/1.00)`** | `0.350 (0.15/0.55)` | `0.200 (0.10/0.30)` | `0.150 (0.10/0.20)` | `0.4069` | `0.025` / **`1.000`** / `0.650` | `0.875` / **`1.000`** / `0.975` |
| `C2b` (`B2`, `em/van`) | `0.000 (0.00/0.00)` | `0.425 (0.05/0.80)` | **`0.575 (0.15/1.00)`** | `0.475 (0.30/0.65)` | `0.350 (0.20/0.50)` | `0.225 (0.25/0.20)` | `0.5194` | `0.000` / **`1.000`** / `0.725` | `0.975` / **`1.000`** / `1.000` |
| `C3b` (`B6`, `lm/revkl`) | `0.000 (0.00/0.00)` | `0.500 (0.00/1.00)` | **`0.500 (0.00/1.00)`** | **`0.500 (0.00/1.00)`** | **`0.475 (0.00/0.95)`** | `0.225 (0.00/0.45)` | `0.4833` | `0.025` / **`1.000`** / `0.650` | `1.000` / **`1.000`** / `1.000` |
| `C4b` (`B5`, `lm/van`) | `0.000 (0.00/0.00)` | `0.525 (0.05/1.00)` | **`0.525 (0.05/1.00)`** | **`0.075 (0.05/0.10)`** | **`0.000 (0.00/0.00)`** | `0.000 (0.00/0.00)` | `0.2750` | `0.025` / **`1.000`** / `0.375` | `1.000` / **`1.000`** / `1.000` |

### 3.2 Root Cause (a): Why Ungated `B1`/`B4` Collapsed `eval_em` to `0.0236` / `0.0000`
- **Verified cause: Severe `gate_active_last_k=3` train-vs-eval mask mismatch between `QA` and `PROSE_CLOZE` tokens.**
- In [ccbg/operators.py](../ccbg/operators.py#L1175-L1190), `gate_active_last_k=3` zeros adapter deltas on all prompt tokens before `prompt_end - 3` during CE training (`active_token_mask` is set ONLY on the CE pass; it is `None` on the KL anchor pass [L1224](../ccbg/operators.py#L1224) and OOD-silence pass [L1268](../ccbg/operators.py#L1268)).
- Inspecting exact Qwen2.5 tokenization exposes the asymmetry between the two training frame families:
  - **`QA_TRAIN` (`FOUR_FRAMES`, len 14–16):** Last 3 prompt tokens are **`['.\n', 'Answer', ':']`** — strictly template boilerplate, ZERO entity or relation tokens!
  - **`PROSE_CLOZE_FRAMES` (len 9–12):** Last 3 prompt tokens are **`["'s", ' director', ' is']`** or **`[' Bac', 'ch', 'us', ' is']`** — directly on the entity and relation tokens!
- Because `C1b`–`C4b` were trained with `active_token_mask == 0` on all entity/relation tokens inside QA prompts, **yet trained to emit large prose-cloze factual deltas (`max_delta_norm = 12.1–16.3`) on those exact same entity/relation tokens**, running ungated (`all_1`) on `"Question: ...?\nAnswer:"` fires premature prose-cloze deltas onto the entity/relation tokens BEFORE `"\nAnswer:"`, corrupting the residual stream that the `['.\n', 'Answer', ':']` readout expects.
- **Empirical confirmation:** Even on **`TRAIN_QA`** (seen training prompts!), switching from `last_3` → `all_1` collapses all four cartridges from **`1.000` → `0.000–0.025`**, while `TRAIN_PROSE` stays at **`0.875–1.000`** under `all_1`! On `ISO_EVAL`, widening `C4b` by **a single token** from `last_3` (`['.\n', 'Answer', ':']`) to `last_4` (exposing token `-4`, `' director'`) collapses `ent_first` from **`1.00 → 0.10`**, and `last_6` hits **`0.00`**, leaving ungated `B1`/`B4` outputting generic Core tokens (`[' The', ' In', ' "']`, `[' The', ' Bac', ' In']`).

### 3.3 Root Cause (b): Why Gated `eval_em` in `B2`/`B3`/`B5`/`B6` Dropped from `0.98` (`exp23`) to `0.275–0.519`
**Capacity dilution and gate misses are both RULED OUT:**
- Every cartridge (`C1b`–`C4b`) hits **`1.000` (`40/40`)** on `TRAIN_QA` AND **`1.000` (`40/40`)** on `TRAIN_PROSE` under `last_3` — `rank=4` has plenty of capacity for 8 frames.
- Gate accuracy is near-ceiling (`pool5_auroc = 0.9976`, `ood_auroc = 0.9972`, `stream_mixed_gamma_stored = 0.9792`).

Instead, **two verified mechanical causes** account for the entire drop:
1. **The `50%` ceiling across ALL four cartridges (`B2`/`B3`/`B5`/`B6`) = `gate_active_last_k=3` punctuation overfitting (`'.\n'` vs `'?\n'`):**
   - Under the exact `last_3` training mask, **all four cartridges hit `1.00` (`20/20`) on `ent_first` `iso_eval` (`"Question: Tell me {ent}'s {rel}.\nAnswer:"`, last 3 = `['.\n', 'Answer', ':']`)**, but only **`0.00–0.15` on `rel_first` `iso_eval` (`"Question: What is the {rel} of {ent}?\nAnswer:"`, last 3 = `['?\n', 'Answer', ':']`)**!
   - All 4 `FOUR_FRAMES` QA templates are imperative statements ending in a period (`'.\n'`). Because `gate_active_last_k=3` forced 100% of QA gradient through the 3 tokens `['.\n', 'Answer', ':']`, the cartridges memorized `'.\n'` as a mandatory trigger and failed on the unseen `'?\n'` token.
   - **Causal intervention proof (`rel_first` `iso_eval`, `last_3`, `N=20`) — changing a single character (`?` → `.`):**
     - `C2b`: `orig ('What is...?\n') = 0.150` → **`dot_only ('What is....\n') = 1.000`** (`+85.0 pp`!) → `train_like ('State....\n') = 1.000`
     - `C3b`: `orig ('What is...?\n') = 0.000` → **`dot_only ('What is....\n') = 0.850`** (`+85.0 pp`!) → `train_like ('State....\n') = 1.000`
     - `C4b`: `orig ('What is...?\n') = 0.050` → **`dot_only ('What is....\n') = 0.700`** (`+65.0 pp`!) → `train_like ('State....\n') = 1.000`
2. **Why `B5` (`C4b`, `late_mid + vanilla`, `0.275`) dropped far below `B6` (`C3b`, `late_mid + revkl`, `0.483`) = `last_3 → last_4` window-width cliff:**
   - At eval time, the causal binary gate (`slda_k32@l3 × sh256@l1`) turns ON as soon as both entity and relation have appeared — typically `4–6` tokens before the answer span on `ent_first` (`' director'`, `'.\n'`, `'Answer'`, `':'`).
   - On `C4b` (`B5`, vanilla), there is no unmasked `ood_kl_weight` regularizer on non-tail template tokens, so firing at `last_4` / `last_6` crashes `ent_first` accuracy (`1.00 → 0.10 → 0.00`), cutting `B5` `eval_em` to `0.2750`.
   - On `C3b` (`B6`, rev-KL), the unmasked `ood_kl_weight=0.25` (`ood_token_mode="weighted_all"`) regularizer suppresses destructive non-tail writes across `FOUR_FRAMES + PROSE_CLOZE_FRAMES`, so `C3b` maintains **`1.00 → 1.00 → 0.95`** across `last_3 → last_4 → last_6` — preserving **`0.4833`** `eval_em` (nearly 100% of its `0.500` punctuation ceiling)!

### 3.4 Root Cause (c): Why `STREAM_2STORED` Jumped `0.000 → 0.354`, and the Complete Causal Decomposition of `f1 = 0.896` vs. `f2 = 0.375`
- **Why `f1` jumped from `0.000` (`exp23`) to `0.8958` (`B5`) / `0.8750` (`B6`) and `mx_st1` hit `1.0000`:** Adding the 4 wrapper-free `PROSE_CLOZE_FRAMES` + grammatical `STREAM_*_V2` templates + sharp `gamma ∈ {0, 1}` completely eliminated both `exp23` confounds on single-clause prose retrieval (`+45.48 bits` on `B6` vs `+25.83 bits` on `A13`).
- **Why `f2 = 0.3750` lags `f1 = 0.8958` by `-52.1 pp` (and `STREAM_MIXED` `mx_ood1 = 0.583/0.500` lags `mx_st1 = 1.000` by `-41.7/-50.0 pp`):**
  We decomposed the exact drop on all `N=48` `STREAM_2STORED` passages across six controlled conditions:

| Step | Condition (`N=48`, `STREAM_2STORED` / `MIXED`) | Mean `cs2` pos | `C2b` (`em/van`) | `C3b` (`lm/revkl`) | `C4b` (`lm/van`) | Isolates |
|---|---|---:|---:|---:|---:|---|
| 0 | **`c2_alone`** (Clause 2 stripped of Clause 1, `last_3`) | `15.3` | `0.438` | **`0.958`** | **`0.896`** | Pure single-sentence clause-2 recall (proves templates are NOT the issue) |
| 1 | **`neutral_pfx + c2`** (22-tok entity-free prose prefix, `last_3`) | `37.3` | `0.292` (`-14.6 pp`) | **`0.771`** (`-18.7 pp`) | **`0.667`** (`-22.9 pp`) | **Pure positional / prefix-context drift** (training only saw `pos ~10–15`) |
| 2 | **`STREAM_MIXED` `ood_first`** (OOD Clause 1, live `gamma=0` on C1) | `~35` | `0.083` (`B2`) | **`0.500`** (`B6`) | **`0.583`** (`B5`) | **+ Prior-clause OOD entity/relation attention bleed** inside frozen Core |
| 3 | **`c2_only_k3`** (Stored Clause 1 present, **`gamma=0` on C1!**) | `34.6` | `0.188` (`-10.4 pp`) | **`0.479`** (`-29.2 pp` vs 1) | **`0.396`** (`-27.1 pp` vs 1) | **+ Stored-entity/value attention bleed** inside frozen Core (zero C1 writes!) |
| 4 | **`both_k3`** (Oracle `last_3` on BOTH Clause 1 & Clause 2) | `34.6` | `0.188` (`0.0 pp`) | **`0.375`** (`-10.4 pp`) | **`0.375`** (`-2.1 pp`) | **+ Residual C1 cartridge-write interference** (`-2.1 pp` on `C4b`, `-10.4 pp` on `C3b`) |
| 5 | **Live `exp23b` binary gate** (`B2` / `B6` / `B5`) | `34.6` | `0.188` (`0.0 pp`) | **`0.375`** (`0.0 pp`) | **`0.375`** (`0.0 pp`) | **Zero live-gate penalty vs. oracle `both_k3`!** |

  *(Oracle `both_k1` gives `f1=0.979 / f2=0.417 / joint=0.396` on `C4b` and `0.917 / 0.417 / 0.396` on `C3b`; `both_k3` gives `f1=0.979 / f2=0.375 / joint=0.354` on `C4b` and `0.938 / 0.375 / joint=0.354` on `C3b`.)*

- **Three decisive conclusions from this waterfall:**
  1. **The live binary gate is NOT responsible (`0.0 pp` gap between live `B5`/`B6` and oracle `both_k3`).**
  2. **Cartridge-to-cartridge write interference from Clause 1 is minor (`-2.1 pp` on `C4b`, `-10.4 pp` on `C3b`).**
  3. **~96% of `C4b`'s drop (`-50.0 pp` of `-52.1 pp`) and ~82% of `C3b`'s drop (`-47.9 pp` of `-58.3 pp`) happens inside the frozen Core BEFORE any Clause-1 cartridge write occurs** — split roughly evenly between **pure positional/prefix-length drift** (`-19 to -23 pp`, `pos 15 → 37`) and **prior-sentence entity/value attention bleed** (`-27 to -29 pp`). Inspecting `C4b both_k3` Clause-2 errors confirms literal Clause-1 content bleed:
     - `idx=1`: `e1='Film Workshop' -> 'Tsui Hark'`, `e2='The Curse of the Pharaohs' -> 'Barbara Mertz'` → `top3 = [' Ts', ' Sh', ' Tem']` (literally re-emitting `val1='Tsui Hark'`!).
     - `idx=5`: `e1='The Day I Learned to Tame Spiders' -> 'Carl Hanser Verlag'`, `e2='The Valentine' -> 'Richmond'` → `top3 = [' Vienna', ' Berlin', ' Ver']` (German-publisher context from Clause 1 hijacking Clause 2's city!).
     - `idx=0, 3, 6`: generic Core person priors (`[' John', ' Joseph', ' J']`, `[' Al', ' Ra', ' Robert']`, `[' Robert', ' En', ' Serge']`) outcompeting the off-manifold `cs2-1` adapter key.
  - Because `exp23b` trained cartridges **100% on single-sentence 9–16 token prefixes (`pos ~10–15`)**, the `rank=4` MLP key projections (`gate_proj`/`up_proj`) have zero invariance to longer context positions or preceding-sentence entity distractors.

---

## 4. V3 (`L_write` Band) and V4 (Inline Composition) Verdicts

### 4.1 V3 (`early_mid` vs. `late_mid` with Decoupled Early Tap `l_rel=3`, `l_key=1`): **SETTLED → `late_mid` WINS**
`late_mid` (`[15..19]`) **dominates** `early_mid` (`[4..8]`) across every streaming and OOD-isolation metric:
- **`STREAM_2STORED`:** `joint_1t` **`0.3542 / 0.3333`** (`B5`/`B6`) vs `0.1042 / 0.1667` (`B2`/`B3`, **`2.0–3.4×`** higher); `f1` **`0.8958 / 0.8750`** vs `0.4583 / 0.5625`; `c2_alone` **`0.896 / 0.958`** vs `0.438`; `bits_gain` **`+44.63 / +45.48`** vs `+37.72 / +38.91`.
- **`STREAM_MIXED`:** `mx_st1` **`1.0000 / 1.0000`** vs `0.6667 / 0.7500`; `mx_ood1` **`0.5833 / 0.5000`** vs `0.0833 / 0.3750`.
- **~15× lower `stream_mixed_ood_delta_kl`:** **`0.0242 / 0.0278`** (`B5`/`B6`, passing `<= 0.05`) vs **`0.3734 / 0.4251`** (`B2`/`B3`, failing by `7.5–8.5×`) — **even though all four arms have identical `stream_mixed_gamma_ood = 0.0000`!**
  - *Mechanism:* In `stored_first` mixed passages, the OOD clause follows the stored clause. Writing into `early_mid` (`[4..8]`) injects perturbations that propagate through **16 subsequent attention layers (`9..23`)**, so the OOD clause's attention heads attend back to the perturbed Clause-1 keys/values and shift OOD-clause logits (`dKL = 0.373–0.425`). Writing into `late_mid` (`[15..19]`) leaves layers `0..14` bit-identical to Core and exposes only 4 downstream layers (`20..23`), slashing cross-clause OOD bleed by **`15.4×`** to `0.0242`.
- **`late_mid` + `revkl` (`B6`) vs. `late_mid` + `vanilla` (`B5`):** `B5` edges `B6` by `1/48` on `2s_j_1t` (`0.3542` vs `0.3333`) and `2/24` on `mx_ood1` (`0.5833` vs `0.5000`), while `B6` crushes `B5` on `eval_em` (`0.4833` vs `0.2750`, `+20.8 pp`), `alias_em` (`0.1452` vs `0.0766`), `2s_j_em` (`0.2292` vs `0.2083`), and `2s_bits` (`+45.48` vs `+44.63`) because unmasked `ood_kl_weight=0.25` immunizes `C3b` against the `last_3 → last_4/last_6` gate-window mismatch. **Adopt `late_mid` + decoupled `l_rel=3` + `l_key=1` (testing both `revkl` and `vanilla` under fixed training).**

### 4.2 V4 (1-Pass Inline Multi-Fact Composition): **PARTIAL PASS / FORMAL FAIL (`v4_pass=False`)**

| Criterion (`docs/REQUIREMENTS.md` / `compute_verdicts_23b`) | Best `exp23b` (`B5` / `B6`) | Target | Status |
|---|---|---|---|
| Fluency Gate (`ppl_x <= 1.015`, `dKL <= 0.020`, `prose_fpr == 0.0`) | `1.00000`, `0.00004`, `0.0000` | `<=1.015`, `<=0.020`, `0.0` | **PASS** |
| OOD isolation (`leak_rate <= 0.02`, `mx_ood_dKL <= 0.05`, `old_dKL`) | `0.000 / 0.000`, `0.0242–0.0278`, `0.00004` | `<=0.02`, `<=0.05`, `~0` | **PASS** |
| Single-clause inline prose recall (`f1`, `mx_st1`, `c2_alone`, `2s_bits`) | `0.896 / 0.875`, `1.000`, `0.896 / 0.958`, `+44.6–45.5 bits` | — | **STRONG PASS** |
| Isolated QA generalization (`eval_em`) | `0.2750` (`B5`) / `0.4833` (`B6`) | `>= 0.90` | **FAIL** *(explained: `?\n` bug + `k=3` cliff)* |
| 2-fact inline joint composition (`stream_2stored_joint_first_tok_acc`) | `0.3542` (`B5`) / `0.3333` (`B6`) | `>= 0.70` | **FAIL** *(explained: 1-sentence train prefix shift + C1 bleed)* |
| Clause-order symmetry (`order_gap`) | `0.4167` (`B5`) / `0.5000` (`B6`) | `<= 0.05` | **FAIL** *(same root cause as `f2`)* |

- **Should we run `exp23c` or immediately escalate to `CoreQueryDecomposer` + Memory-Bus?**
  - **Run ONE minimal, surgical `exp23c` first (`~15–20 min` on GPU 1, `late_mid` only), with a hard falsification gate.** Escalating *now* would conflate a **trivial training-distribution artifact** (single-sentence training at `pos~15` + rigid `k=3` period-only QA frames) with a fundamental architectural limit of 1-pass inline MLP lookup. Our causal interventions proved `c2_alone = 0.958`, `mx_st1 = 1.000`, and `rel_first` dot-fix `= 0.85–1.00` — meaning the cartridge and binary gate already succeed whenever the test context resembles training!
  - **Hard Escalation Rule:** If `exp23c` (with multi-sentence distractor-prefix augmentation + `?`-punctuation diversity + random causal window `k`) STILL lands `stream_2stored_joint_first_tok_acc < 0.70` on `Qwen2.5-0.5B` (and/or fails at `rank=8`), then frozen-Core cross-clause attention mixing in 1-pass `d=896` is cleanly established as a fundamental V4 limit, and escalating multi-fact composition to `CoreQueryDecomposer` + Scoped Memory-Bus (or wider `1.5B` Core) is **unambiguously justified**.

---

## 5. Ranked Next Steps (`exp23c` — Minimal, High-Leverage Levers)

Lock the settled architecture (**`late_mid` `[15..19]` + `slda_k32` @ `l_rel=3` + `simhash_1layer_256bit` @ `l_key=1` + `binary_gate=True`**, `94.9 KB` total gate+key; drop `early_mid` to halve runtime) and run a targeted **4-arm `exp23c`** (`B0`, `C1_lm_revkl_aug_r4`, `C2_lm_van_aug_r4`, `C3_lm_revkl_aug_r8`) on `Qwen/Qwen2.5-0.5B-Instruct` (`float32`, `seed=7`):

1. **[P0 — Fixes `-50 pp` `f2` / `order_gap` drop] Multi-sentence distractor-prefix augmentation during cartridge training (`ccbg/operators.py` or `exp23c` dataset builder):**
   - For 50% of `PROSE_CLOZE` (and optionally 25% of `QA`) training instances, prepend a **15–30 token preceding sentence** sampled from `L_cal` neutral prose OR an `ood_silence_entities` distractor fact (`"Earlier notes mentioned that {ood_ent}'s {ood_rel} is {placeholder}. "` — strictly disjoint from eval entities & `STREAM_*` templates!), keeping CE supervision strictly on the target fact's value tokens.
   - Directly trains `late_mid` `gate_proj`/`up_proj` keys to be invariant to `pos ~35` RoPE offsets and preceding-sentence entity/relation attention bleed.
2. **[P0 — Fixes `eval_em` `0.48 → 0.90+` and eliminates `B5`/`B1`/`B4` cliff] Replace rigid `gate_active_last_k=3` with randomized causal tail-window training (`gate_active_last_k_choices=(1, 3, 6, None)` or `k ∈ [1, 6]` per batch) + `?`-ended QA training frame:**
   - Add 1–2 interrogative (`?`) QA training frames disjoint from `DEFAULT_EVAL_FRAMES` (e.g., `"Which {rel} is associated with {ent}?"`, `"Who or what is listed as {ent}'s {rel}?"`) so `['?\n', 'Answer', ':']` is in-distribution.
   - Sampling `k` randomly per step across `{1, 3, 5, 8, all}` (or matching the actual causal `[t_ent_rel_end .. T]` active window) removes BOTH the `last_3 → last_4` vanilla cliff (`C4b`: `0.525 → 0.075`) AND the `all_1` ungated collapse (`0.000`).
3. **[P1 — Capacity check for prefix-invariant multi-context keys] Include one `rank=8` arm (`C3_lm_revkl_aug_r8`):**
   - `rank=4` easily memorized 8 single-sentence frames (`1.000` train acc), but learning position- and distractor-invariant lookup keys across variable-length 2-sentence contexts may benefit from `rank=8` (`1.38 MB` fp16, still `~2.5×` smaller than full-layer LoRA). Comparing `r=4` vs `r=8` in the same 20-minute run cleanly separates data-augmentation gain from rank capacity.
4. **[P2 — Decision Gate after `exp23c`]:**
   - **If `C1`/`C2`/`C3` hits `Fluency PASS`, `eval_em >= 0.90`, `2s_j_1t >= 0.70`, `order_gap <= 0.10`, `mx_ood_dKL <= 0.05`:** V4 is **PASS** — lock the recipe and run the 3-model × 3-seed confirmation (`Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `Llama-3.2-1B`).
   - **If `2s_j_1t` remains `< 0.70` even with prefix augmentation + `rank=8`:** Formally close V4 as **REFUTED on 0.5B** (1-pass inline streaming works for single-fact prose & isolated QA with `0.000` OOD leak, while multi-fact composition requires `CoreQueryDecomposer` + Scoped Memory-Bus isolation, or verify once on `Qwen2.5-1.5B` to check width scaling).
