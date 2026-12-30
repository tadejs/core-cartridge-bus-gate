# Experiment 22 Summary: Index-Free OOD-Silence & Reverse-KL Regularization for CCBG Cartridges (`K_train = None`, `0 KB`)

**Branch / HEAD:** `exp/exp22-ood-silence` @ `59be052`  
**Frozen Primary Snapshot:** `data/wikidata_exp17_snapshot.json` (payload SHA-256 `e5a384d2...`; `180` `in_db` entities / `360` facts / `720` eval prompts, `496` `WIKI_ALIAS`, `30` `OOD` / `120` prompts, `24` `OLD_WORLD_POPULAR` / `96` prompts, `24` `WIKI_CF` / `96` prompts, `60` `POOL5`, `24` `WIKI_MIXED_BUS`)  
**Frozen Sidecar OOD-Silence Pools (`audit["all_clean"] == True` across all 5 snapshot splits + `wiki_alias_items`):**
- Long-tail pool (`180` entities, `60/domain`): `data/wikidata_exp22_ood_silence_pool.json` (SHA-256 `c1e4d64b...`, `char_ks_p = 0.9945`, `tok_ks_p = 1.0000` on Qwen2.5 & Llama-3.2)
- Popularity-matched famous pool (`36` entities, `12/domain`, sitelinks `37–98`, mean `61.0`): `data/wikidata_exp22_famous_ood_silence_pool.json` (SHA-256 `60932f45...`, `char_ks_p = 0.9654`, `tok_ks_p = 1.0000`)

**Audited Artifacts:** 8 strict-JSON reports, **60 run records** total; **0** non-finite literals, **0** `nan_grad_skips`, and **`max_abs_restore_diff == 0.0`** bit-for-bit across every run.

---

## 1. Executive Summary & Verdict

### 1.1 Overall Verdict: **`PARTIAL`**

| Evaluation Scope | Configuration | Verdict | Summary |
|---|---|---|---|
| **Strict Pre-Registered Universal `K_train` Elimination** (Table 7.2, Dimensions 1–6 across both models & `K=3` sharding) | `CAL`-locked primary winner **`4f_star`** (`w=0.15, kl=0.25`, `0.00 KB`) | **`FAIL`** | Fails Dim 1 (`0.5B` `eval_em` `-18.5 pp` & ROCm/seed instability), Dim 2 (`WIKI_ALIAS` `-18.1 / -11.7 pp`), Dim 5 (`1.5B` `g_rel_prose_block_rate = 0.667 < 0.75`), and Dim 6 (`K=3` `additive_sum` collapse, `0.5B` `WIKI_MIXED_BUS` `0.083`). |
| **Post-Hoc Discovery — Tier-0 Single-Cartridge Self-Gating (`0.00 KB`)** | Post-hoc Pareto winner **`4f_revkl_only`** (`w=0.0, kl=0.25` reverse KL, `0.00 KB`) | **`PASS` (Tier-0) / `PARTIAL` (Suite-Wide)** | **Passes** Dim 1 (`0.9882` on `0.5B`, `0.9833` on `1.5B`, within `1.0 pp` of 4-frame Vanilla), Dim 3 (`1.5B` pure `p_2a = 0.9441`, `c_local = 0.9575`, `P90 = 0.9417`; `0.5B` `c_local = 0.9803`, `rw_max` AUROC `0.946`), Dim 4 (2-pass `0.9906 / 0.9681`, `P90 = 0.929 / 0.967`), `WIKI_MIXED_BUS` (`+29.2 pp` on `0.5B`, `+41.7 pp` on `1.5B`, beating `exp17b` `K_train` at `0.000` abort), and `1.5B` `WIKI_CF`/`CounterFact`. **Fails** Dim 2 (`WIKI_ALIAS` `-7.9 / -10.1 pp` vs matched `4f_van`, though still exceeding 2-frame `exp17b`), Dim 5 (`1.5B` `g_rel` prose block `0.667`, `ppl_g = 1.028`), and Dim 6 (`K=3` `0 KB` routing `0.706` top-1 & `additive_sum` collapse). |

### 1.2 Pre-Registered `CAL`-Locked Winner vs. Post-Hoc Pareto Winner (Strict Anti-Peeking Separation)

Following Carbon's `MUST_FIX-6` protocol, hyperparameter selection was locked strictly on `Qwen2.5-0.5B-Instruct` `CAL` (`cal_qas` vs `cal_null_anchors`, zero `EVAL_FRAMES` / `ood_entities` / `WIKI_ALIAS` peeking) and transferred **frozen (zero re-tuning)** to `Qwen2.5-1.5B-Instruct`:

1. **`CAL`-Locked Primary Winner — `4f_star` (`ood_silence_weight = 0.15, ood_kl_weight = 0.25`, `token_mode = weighted_all`, `4` training frames):**
   - Selected in `exp22_4frame_qwen05b.json` (`cal_locked_selection`): `0/6` candidates met the strict `cal_em >= 0.9819 - 0.025 = 0.9569` guardrail on `0.5B s=7`; fallback maximized `cal_p2a_auroc_null = 0.9062` (`cal_em = 0.8667`).
   - Achieves the highest pure Gate-2A provenance (`p_2a` OOD AUROC `0.9544` on `0.5B`, `0.9688` on `1.5B`; `p_2a` `OLD_WORLD` AUROC `0.9736` on `0.5B`, `0.9892` on `1.5B`), **but** the `w = 0.15` MLP-norm penalty inflicts a severe `rel_first` recall tax (`0.5B` multi-seed `EM = 0.8138 ± 0.0806`, `rf = 0.6528 ± 0.1611`), ROCm run-to-run variance (`s=7` `0.8944` vs `s=7_mb` `0.8042`), and `WIKI_MIXED_BUS` degradation (`0.0833` on `0.5B`, `0.4583` on `1.5B`).
2. **Post-Hoc Pareto Winner — `4f_revkl_only` (`ood_silence_weight = 0.0, ood_kl_weight = 0.25` reverse KL, `0.00 KB`, `4` training frames):**
   - Clearly dominates the Recall–Provenance–Stability frontier across every single-cartridge benchmark on both models: `0.5B` `EM = 0.9882 ± 0.0021` (`s=7,42`; `0.9866 ± 0.0029` across 3 runs including `s=7_mb`), `1.5B` `EM = 0.9833` (McNemar $p = 0.0923$ vs `15b_4f_van` `0.9931`), zero seed collapse, `WIKI_MIXED_BUS` `in_db_em = 0.7083` (`0.5B`) / `0.8750` (`1.5B`) at `0.000` hard abort, and strong **emergent** pure Gate-2A provenance (`p_2a` OOD `0.8769` on `0.5B`, **`0.9441`** on `1.5B`; `p_2a` `OLD_WORLD` **`0.9261`** on `0.5B`, **`0.9827`** on `1.5B`).
   - Because `4f_revkl_only` was promoted after inspecting `4f_05b` eval trajectories, it is labeled **post-hoc** throughout and was validated zero-tuning on `1.5B`, `0.5B s=42`, `WIKI_MIXED_BUS`, `WIKI_CF`, `CounterFact`, and `K=3` sharding.

### 1.3 Pure Gate-2A Provenance (`p_2a`) vs. Gate-2B Sharpness (`p_2b`) vs. Combined (`c_local`)

Carbon's `MUST_FIX-3` predicted that on pre-screened `ood_entities` (`base_first_tok_prob < 0.15`), combined `c_local = p_2a * p_2b` can appear strong via output entropy (`p_2b`) alone without genuine provenance (`p_2a`). **The data confirm this prediction decisively:**

| Model & Arm (`early_mid r=4`, `4-frame`) | Index KB | `eval_em` (`rf / ef`) | Raw `rw_max` AUROC (OOD / OLD) | **Pure Gate-2A `p_2a`** (OOD / OLD) | Gate-2B `p_2b` (OOD) | **1-Pass `c_local` 2-Stage** (OOD / OLD) | 1-Pass `Pareto90` (OOD / OLD / `gEM`) | 2-Pass `c2` 2-Stage (OOD / `P90` / `FPR90`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.5B` `4f_van`** (`s=7,42` mean) | `0.00` | `0.9986` (`0.999/0.999`) | `0.6820 / 0.7685` | `0.6460 / 0.7222` | **`0.9969`** | `0.9525 / 0.9718` | `0.8042 / 0.8750 / 0.9819` | `0.9831 / 0.9208 / 0.0458` |
| **`0.5B` `4f_revkl_only`** (`s=7,42` mean, post-hoc) | **`0.00`** | **`0.9882`** (`0.989/0.988`) | **`0.9464 / 0.9756`** | `0.8769 / 0.9261` | `0.9894` | **`0.9803 / 0.9966`** | `0.8917 / 0.9792 / 0.9507` | **`0.9906 / 0.9291 / 0.0708`** |
| **`0.5B` `4f_star`** (`s=7,42` mean, `CAL`-locked) | **`0.00`** | `0.8138` (`0.653/0.975`) | **`0.9752 / 0.9892`** | **`0.9544 / 0.9736`** | `0.8959` | **`0.9808 / 0.9918`** | **`0.9416 / 0.9948`** / `0.7743` | `0.9823 / 0.9417 / 0.0459` |
| `0.5B` `K_train` `simhash_1layer_256bit` (`4f_van s=7`) | `7.38` | `0.9986` | — | `0.9948 / 0.9953` | — | `0.9948 / 0.9953` | `1.0000 / 0.9896 / 0.9181` | — |
| `0.5B` `K_train` `jl64` (5L, `4f_van s=7`) | `121.25` | `0.9986` | — | `0.9904 / 0.9921` | — | `0.9904 / 0.9921` | `0.9667 / 0.9583 / 0.9139` | — |
| **`1.5B` `15b_4f_van`** (`s=7`) | `0.00` | `0.9931` (`0.994/0.992`) | `0.6554 / 0.7279` | `0.6060 / 0.6718` | **`0.9877`** | `0.9145 / 0.9066` | `0.8000 / 0.7500 / 0.9528` | `0.9508 / 0.9167 / 0.0750` |
| **`1.5B` `15b_4f_revkl_only`** (`s=7`, post-hoc) | **`0.00`** | **`0.9833`** (`0.983/0.983`) | **`0.9733 / 0.9896`** | **`0.9441 / 0.9827`** | `0.9780` | `0.9575* / 0.9770` | `0.9417 / 0.9792 / 0.9278` | `0.9681* / 0.9667 / 0.0333` |
| **`1.5B` `15b_4f_star`** (`s=7`, `CAL`-locked) | **`0.00`** | `0.9569` (`0.936/0.978`) | **`0.9792 / 0.9930`** | **`0.9688 / 0.9892`** | `0.9765` | `0.9624* / 0.9759` | **`0.9667 / 1.0000`** / `0.9000` | `0.9717* / 0.9667 / 0.0250` |
| `1.5B` `K_train` (`skip_pos0=True` / `exp17` ref)† | `8.63` / `127.50` | `0.9931` / `0.829` | — | **`0.9797`**† (`0.950` 1-pass cos) | — | `0.950` (`exp17b`) | `0.767` (`exp17b`) | — |

*\*On `1.5B`, ungated Axis-2 `c_local` AUROC is **`0.9775`** (`1-pass`) / **`0.9886`** (`2-pass`) for `4f_revkl_only` and **`0.9827`** (`1-pass`) / **`0.9922`** (`2-pass`) for `4f_star`; 2-stage AUROC is `~2 pp` lower solely because `g_rel_prose_calibrated` passes `0.9792` of `IN_DB` (`2.08%` clipped to `0.0`).*

**Key Gate-2A vs. Gate-2B Finding:** On `4f_van`, pure provenance `p_2a` is near-chance (`0.646` on `0.5B`, `0.606` on `1.5B`), yet `c_local` reaches `0.953 / 0.915` purely via `p_2b` (`0.997 / 0.988`). Adding Reverse KL (`4f_revkl_only`) or `4f_star` lifts **pure provenance `p_2a`** by **`+0.231` to `+0.308`** on `0.5B` and **`+0.338` to `+0.363`** on `1.5B`—and lifts `p_2a` against **high-prior famous `OLD_WORLD_POPULAR`** (where `p_2b` cannot cheat on flat logits) from `0.6718 → 0.9827` (`revkl_only`) and `0.9892` (`star`)!

### 1.4 Fair `K_train` Comparison on `Qwen2.5-1.5B` (`skip_pos0=True` Attention-Sink Root Cause)

In the raw `exp22_4frame_qwen15b.json` comparator block (`scripts/run_exp22_ood_silence.py:863-965`), **all five `K_train` comparators collapsed to chance** on `Qwen2.5-1.5B` (`dedup_ent_fp16`: `0.4990`, `jl64`: `0.4723`, `jl64_1layer`: `0.5281`, `simhash_1layer_256bit`: `0.4979`; `tau_c = 0.9999–1.0000`, `Pareto90 OOD abstain = 0.0167`). **We must NOT claim `0 KB` beat `K_train` by `+0.509` AUROC (`boot_c1_ood_star_vs_jl64` in raw JSON)!**

- **Root cause (verified in code & diagnostic proof):** `extract_1pass_key_vectors` (`run_exp22_ood_silence.py:903`) sliced `arr[bi, :ln, :]` including token position `t = 0` (`"Question"` / BOS attention sink), and `score_k_train_variants` (`line 964`) took `sim.max()` over all positions. On `Qwen2.5-1.5B` (`early_mid` `[5..9]`), the position-0 attention sink exhibits near-unit cosine similarity (`~0.9999`) across every prompt (`IN_DB`, `OOD`, `OLD_WORLD`), saturating `max_t` cosine to `1.0` regardless of entity identity.
- **Root-cause proof (`skip_pos0=True`):** Masking `t = 0` (`pos >= 1`) immediately restores `Qwen2.5-1.5B` `K_train` OOD AUROC from **`0.5020 → 0.9797`** (matching `exp17_wikidata_qwen25_1p5b.json`'s `s_key_cos_auroc_ood = 0.9797` and `exp17b_fixed_bus_1pass.json`'s 2-stage `0.950` / `P90 = 0.767`).
- **Honest comparison:** Against **properly masked `K_train` (`skip_pos0=True`)**:
  - On `Qwen2.5-0.5B`: `4f_revkl_only` (`0.00 KB`) achieves `1-pass c_local = 0.9803` (`P90 = 0.892`) and `2-pass = 0.9906` (`P90 = 0.929`), trailing `simhash_1layer_256bit` (`7.38 KB`, `AUROC 0.9948`, `P90 1.0000`) by `0.0145` AUROC (`-10.8 pp` `P90`) and `jl64` (`121.25 KB`, `AUROC 0.9904`, `P90 0.9667`) by `0.0101` AUROC (`-7.5 pp` `P90`). `4f_star` (`0.00 KB`) closes the provenance gap (`AUROC 0.9808`, `P90 0.9416`, within `2.5 pp` of `jl64`) at an unacceptable recall cost.
  - On `Qwen2.5-1.5B`: `4f_revkl_only` (`0.00 KB`) achieves ungated `1-pass c_local = 0.9775` (`2-stage 0.9575`, `p_2a = 0.9441`, `P90 = 0.9417`, `old_abs = 0.9792`) and `2-pass = 0.9886` (`2-stage 0.9681`, `P90 = 0.9667`)—**matching `skip_pos0=True` `K_train` (`0.9797`) within `0.002` ungated (`0.022` 2-stage) at `0.00 KB` vs `8.63 KB` (`simhash_1L`) and `127.50 KB` (`jl64`)**, while outperforming `exp17b`'s 2-frame `1-pass` `K_train` (`0.950` AUROC, `0.767` `P90`, `0.829` EM) on every metric simultaneously!

### 1.5 Dimension-by-Dimension Pre-Registered Grading Matrix (Table 7.2 + Carbon Hardening)

| Dimension | Pre-Registered PASS Criterion | `4f_star` (`0.5B` / `1.5B`, `CAL`-locked) | `4f_revkl_only` (`0.5B` / `1.5B`, post-hoc) |
|---|---|---|---|
| **1. `WIKI_NEW` Recall** | Drop `<= 2.5 pp` vs `4f_van` (`>= 0.85` / `>= 0.80`) | `0.8138` (`-18.5 pp`) / `0.9569` (`-3.6 pp`) — **`FAIL / PARTIAL`** | **`0.9882`** (`-1.0 pp`) / **`0.9833`** (`-1.0 pp`, $p=0.092$) — **`PASS / PASS`** |
| **2. `WIKI_ALIAS` Anti-Collapse** | Drop `<= 3.0 pp`, `alHit >= 0.70`, `rwR >= 0.55` | `0.1935` (`-18.1 pp`) / `0.2802` (`-11.7 pp`), `alHit 0.34/0.31` — **`FAIL / FAIL`** | `0.2954` (`-7.9 pp`) / `0.2964` (`-10.1 pp`), `alHit 0.32/0.37`, `rwR 0.80/0.74` — **`FAIL / FAIL`** |
| **3. 1-Pass `0 KB` Provenance** | `c1 >= 0.93` (within `0.03` `jl64`), `P90 >= 0.80` (within `0.05`), `p_2a >= 0.90`, `p_2a_old >= 0.88` | `c1 0.981/0.962`, `P90 0.942/0.967`, `p_2a 0.954/0.969`, `old 0.974/0.989` — **`PASS / PASS`** | `c1 0.980/0.958`, `P90 0.892/0.942`, `p_2a 0.877/0.944`, `old 0.926/0.983` — **`PARTIAL / PASS`** |
| **4. 2-Pass `0 KB` Provenance** | `c2 >= 0.95`, `P90 >= 0.85`, `FPR90 <= 0.15` | `0.982/0.972`, `P90 0.942/0.967`, `FPR 0.046/0.025` — **`PASS / PASS`** | **`0.991/0.968`**, `P90 0.929/0.967`, `FPR 0.071/0.033` — **`PASS / PASS`** |
| **5. Core Integrity & `g_rel` Fix** | `prose_blk >= 0.90`, `ppl_g <= 1.010`, `core >= 0.95`, `R_ret >= 0.92`, `old_gat >= 0.90`, `restore == 0` | `0.5B`: `prose 1.00`, `ppl_g 1.00`, `R_ret 0.68`; `1.5B`: `prose 0.667`, `ppl_g 1.013`, `R_ret 1.13`, `old 1.00` — **`PARTIAL / FAIL`** | `0.5B`: `prose 1.00`, `ppl_g 1.00`, `R_ret 0.64`; `1.5B`: `prose 0.667`, `ppl_g 1.028`, `R_ret 1.07`, `old 0.944` — **`PARTIAL / FAIL`** |
| **6. Sharding (`K=3`) & Mixed Bus** | S2 `M3b top1 >= 0.90`, `add_sum >= +5 pp`, `MIXED_BUS` parity at `0.0` abort | S2 `M3b 0.867` (`gEM 0.407`), `add_sum 0.006`; `MB 0.083/0.458` — **`FAIL`** | S2 `M3b 0.706` (`gEM 0.667`), `add_sum 0.014` (**`FAIL`** sharding); `MB 0.708/0.875` (**`PASS`** bus) — **`PARTIAL (Bus PASS / Shard FAIL)`** |

---

## 2. Mechanistic Story: From 2-Frame Collapse to 4-Frame Reverse-KL Pareto Dominance

Exp 22 uncovered a sharp four-stage mechanistic progression documented across `exp22_smoke_qwen05b.json` → `exp22_phase1_qwen05b.json` → `exp22_phase1_diag_qwen05b.json` → `exp22_4frame_qwen05b.json` → `exp22_4frame_qwen15b.json`:

### Stage 1 — 2-Frame Shortcut Memorization & `MLP-sil` (`w > 0`) Recall Collapse (`Qwen2.5-0.5B`, `early_mid`)

Under legacy 2-frame training (`"Identify the {rel} of {ent}."` and `"For {ent}, identify the {rel}."`), **any** nonzero composed MLP-silence penalty `w > 0` inflicts a steep recall penalty—**not** because of insufficient adapter rank, and **not** because of template coupling (the `2×2` silence diagnostic confirms `ood_sil_train ≈ ood_eval_eval` within `0.01–0.04`):

| Report & Tag (`0.5B`, `early_mid`, `s=7`) | `r` | Frames | `w` / `kl` / `null` | `cal_em` | `eval_em` (`rf / ef`) | `alias_em` | `rw_max` `In/OOD` (`×`) | `p_2a` OOD | `c_local` 2-Stage | `P90` OOD | `2×2` OOD (`silTr / oodEv`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `smoke` `smoke_vanilla` | 4 | 2 | `0.0 / 0.0 / 0.0` | `0.8611` | `0.9083` (`0.981/0.836`) | `0.2722` | `0.850 / 0.833` (`1.02×`) | `0.5299` | `0.7334` | `0.4917` | — |
| `smoke` `smoke_w2` | 4 | 2 | `2.0 / 0.0 / 0.0` | `0.2778` | **`0.3056`** (`0.128/0.483`) | `0.0746` | `0.565 / 0.322` (`1.75×`) | `0.9036` | `0.9093` | `0.9250` | — |
| `phase1` `van_em_r4_s7` | 4 | 2 | `0.0 / 0.0 / 0.0` | `0.8792` | `0.9069` (`0.989/0.825`) | `0.2944` | `0.823 / 0.787` (`1.05×`) | `0.5667` | `0.8054` | `0.5917` | `0.850 / 0.787` |
| `diag` `sil_w0.01_kl0_s7` | 4 | 2 | `0.01 / 0.0 / 0.0` | `0.8056` | `0.8236` (`0.939/0.708`) | `0.2661` | `0.749 / 0.705` (`1.06×`) | `0.5633` | `0.7789` | `0.3417` | `0.757 / 0.705` |
| `diag` `sil_w0.02_kl0_s7` | 4 | 2 | `0.02 / 0.0 / 0.0` | `0.7458` | `0.8014` (`0.889/0.714`) | `0.2460` | `0.723 / 0.669` (`1.08×`) | `0.5911` | `0.7668` | `0.4167` | `0.711 / 0.669` |
| `phase1` `sil_w0.05_kl0_s7` | 4 | 2 | `0.05 / 0.0 / 0.0` | `0.6681` | `0.7208` (`0.792/0.650`) | `0.2077` | `0.669 / 0.607` (`1.10×`) | `0.6768` | `0.7672` | `0.4583` | `0.645 / 0.607` |
| `diag` `sil_w0.05_tm_ent_and_last_s7` | 4 | 2 | `0.05 / 0.0` (`ent_last`) | `0.6417` | `0.6722` (`0.747/0.597`) | `0.2016` | `0.713 / 0.683` (`1.04×`) | `0.6591` | `0.7297` | `0.3250` | `0.746 / 0.683` |
| `phase1` `sil_w0.1_kl0_s7` | 4 | 2 | `0.10 / 0.0 / 0.0` | `0.5917` | `0.6389` (`0.661/0.617`) | `0.1835` | `0.637 / 0.545` (`1.17×`) | `0.7232` | `0.7975` | `0.3583` | `0.580 / 0.545` |
| `phase1` `sil_w0.25_kl0_s7` | 4 | 2 | `0.25 / 0.0 / 0.0` | `0.5014` | `0.4278` (`0.308/0.547`) | `0.1149` | `0.613 / 0.471` (`1.30×`) | `0.8050` | `0.8406` | `0.4583` | `0.513 / 0.471` |
| `diag` `sil_w0.0_kl0.05_rev_s7` | 4 | 2 | `0.0 / 0.05 / 0.0` | `0.7958` | `0.8181` (`0.939/0.697`) | `0.2016` | `0.816 / 0.765` (`1.07×`) | `0.5888` | `0.8050` | `0.4750` | `0.811 / 0.765` |
| `diag` `sil_w0.0_kl0.25_rev_s7` | 4 | 2 | `0.0 / 0.25 / 0.0` | `0.7750` | `0.7972` (`0.972/0.622`) | `0.1815` | `0.808 / 0.671` (`1.20×`) | `0.7512` | `0.8640` | `0.5417` | `0.657 / 0.671` |
| `diag` `exp17_bridge_null008_s7` | 4 | 2 | `0.0 / 0.0 / 0.08` | `0.0222` | **`0.2292`** (`0.003/0.456`) | `0.0645` | `0.619 / 0.545` (`1.14×`) | `0.6292` | `0.6058` | `0.5833` | `0.626 / 0.545` |
| `diag` `van_em_r16_s7` | **16** | 2 | `0.0 / 0.0 / 0.0` | `0.9833` | `0.9792` (`1.000/0.958`) | `0.3790` | `0.767 / 0.723` (`1.06×`) | `0.5819` | `0.8960` | `0.7583` | `0.763 / 0.723` |
| `diag` `sil_w0.1_em_r16_s7` | **16** | 2 | `0.10 / 0.0 / 0.0` | `0.7931` | **`0.8181`** (`0.844/0.792`) | `0.2802` | `0.558 / 0.456` (`1.22×`) | `0.8185` | `0.8994` | `0.7500` | `0.530 / 0.456` |
| **`diag` `arm_c3b_multiframe_w0.05_s7`** | **4** | **4** | **`0.05 / 0.0 / 0.0`** | **`0.8569`** | **`0.9278`** (`0.864/0.992`) | **`0.2863`** | `0.745 / 0.597` (`1.25×`) | **`0.7952`** | **`0.9340`** | **`0.7917`** | `0.618 / 0.597` |

**Three diagnostic proofs from Phase 1b (`exp22_phase1_diag_qwen05b.json`):**
1. **Not a rank-capacity bottleneck:** Quadrupling capacity to `r = 16` (`1.38M` params) leaves an identical **`-16.1 pp`** recall collapse under `w = 0.10` (`van_em_r16` `0.9792` → `sil_w0.1_em_r16` `0.8181`; `0/7` 2-frame candidates met the `CAL` guardrail).
2. **`weighted_all` beats `ent_and_last`:** At `w = 0.05`, `ent_and_last` is strictly dominated (`EM 0.6722` vs `0.7208`, `c1 0.7297` vs `0.7672`, `P90 0.3250` vs `0.4583`).
3. **Why `exp17_bridge_null008` collapsed (`0.2292`):** Legacy `null_act_weight = 0.08` (unnormalized `.sum(dim=-1)` in `ccbg/operators.py`) destroys `rel_first` (`0.0028`!) while giving only `p_2a = 0.6292`.

### Stage 2 — The 4-Frame Compilation Breakthrough (`Arm C3b`)

Adding `DEFAULT_GREL_EXTRA_FRAMES` (`"State the {rel} of {ent}."`, `"Give {ent}'s {rel}."`) alongside `DEFAULT_TRAIN_FRAMES` (`4` frames total, 100% string-disjoint from `CAL_FRAMES` / `EVAL_FRAMES` / `WIKI_ALIAS`, `n_unique_train_prompts = 1440`, `template_disjointness_audit["all_clean"] == True`) broke the 2-frame bottleneck immediately:
- At identical `w = 0.05, r = 4`, switching `2 → 4` frames jumped `eval_em` by **`+20.7 pp`** (`0.7208 → 0.9278`), `p_2a` by **`+0.118`** (`0.6768 → 0.7952`), `c_local` by **`+0.167`** (`0.7672 → 0.9340`), and `P90` OOD abstain by **`+33.3 pp`** (`0.4583 → 0.7917`).
- On matched Vanilla (`w = 0, kl = 0`), 4-frame compilation lifts `eval_em` from `0.9069 → 0.9986` (`0.5B`) and `0.829 → 0.9931` (`1.5B`), collapsing `gen_gap` from `~0.09` to `0.0014`. *(Note: `template_disjointness_audit.syntax_note` flags that `"Give {ent}'s {rel}."` shares possessive `"{ent}'s {rel}."` syntax with `EVAL_FRAMES` `"Tell me {ent}'s {rel}."`; every 4-frame claim is therefore measured against the matched `4f_van` control.)*

### Stage 3 — Why `MLP-sil` (`w > 0`) Retains a `rf` Jacobian Tax & Seed Brittleness, While Pure Reverse KL (`w = 0, kl = 0.25`) Dominates

Inspecting the full 4-frame grid on `Qwen2.5-0.5B` (`exp22_4frame_qwen05b.json` + `exp22_4frame_qwen05b_bonus.json`):

| Tag (`0.5B`, `early_mid`, `4-frame`) | `r` | `s` | `w` / `kl` | `eval_em` (`rf / ef`) | `alias_em` (`sub / nsub`) | `rw_max` `In/OOD` (`×`) | `p_2a` OOD / OLD | `c_local` 2-Stage OOD / OLD | `P90` OOD / `gEM` | 2-Pass `c2` / `P90` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `4f_van_em_r4_s7` | 4 | 7 | `0.0 / 0.0` | `0.9986` (`0.997/1.000`) | `0.3750` (`0.816/0.149`) | `0.965/0.926` (`1.04×`) | `0.5879 / 0.6501` | `0.9622 / 0.9831` | `0.8667 / 0.9806` | `0.9830 / 0.9167` |
| `4f_van_em_r4_s42` | 4 | 42 | `0.0 / 0.0` | `0.9986` (`1.000/0.997`) | `0.3730` (`0.786/0.162`) | `0.933/0.847` (`1.10×`) | `0.7040 / 0.7942` | `0.9427 / 0.9604` | `0.7417 / 0.9833` | `0.9832 / 0.9250` |
| `4f_van_em_r4_s7_mb` | 4 | 7 | `0.0 / 0.0` | `1.0000` (`1.000/1.000`) | `0.3810` (`0.833/0.149`) | `0.968/0.923` (`1.05×`) | `0.5731 / 0.6577` | `0.9438 / 0.9760` | `0.8250 / 0.9778` | `0.9831 / 0.9250` |
| `4f_w0.05_kl0_s7` | 4 | 7 | `0.05 / 0.0` | `0.8875` (`0.775/1.000`) | `0.2581` (`0.524/0.122`) | `0.741/0.610` (`1.22×`) | `0.8124 / 0.8361` | `0.9195 / 0.9243` | `0.6083 / 0.8611` | `0.9181 / 0.6500` |
| `4f_w0.15_kl0_s7` | 4 | 7 | `0.15 / 0.0` | `0.7583` (`0.519/0.997`) | `0.2198` (`0.446/0.104`) | `0.723/0.499` (`1.45×`) | `0.8770 / 0.8848` | `0.9420 / 0.9439` | `0.8167 / 0.7306` | `0.9292 / 0.8083` |
| `4f_w0.25_kl0_s7` | 4 | 7 | `0.25 / 0.0` | `0.6694` (`0.347/0.992`) | `0.1855` (`0.375/0.088`) | `0.718/0.450` (`1.60×`) | `0.9034 / 0.9272` | `0.9410 / 0.9572` | `0.8500 / 0.6153` | `0.9317 / 0.8333` |
| **`4f_w0.0_kl0.25_rev_s7`** | **4** | **7** | **`0.0 / 0.25`** | **`0.9861`** (`0.978/0.994`) | `0.2944` (`0.637/0.119`) | `0.964/0.658` (`1.47×`) | `0.8659 / 0.9306` | **`0.9737 / 0.9982`** | `0.8667 / 0.9347` | **`0.9880 / 0.9083`** |
| **`4f_w0.0_kl0.25_rev_s42`** | **4** | **42** | **`0.0 / 0.25`** | **`0.9903`** (`1.000/0.981`) | `0.2964` (`0.661/0.110`) | `0.937/0.659` (`1.42×`) | `0.8878 / 0.9215` | **`0.9869 / 0.9950`** | `0.9167 / 0.9667` | **`0.9931 / 0.9500`** |
| **`4f_revkl_only_em_r4_s7_mb`** | **4** | **7** | **`0.0 / 0.25`** | **`0.9833`** (`0.981/0.986`) | `0.2903` (`0.607/0.128`) | `0.947/0.674` (`1.41×`) | `0.8525 / 0.9055` | **`0.9700 / 0.9898`** | `0.8583 / 0.9486` | `0.9817 / 0.8750` |
| `4f_w0.05_kl0.25_rev_s7` | 4 | 7 | `0.05 / 0.25` | `0.8889` (`0.817/0.961`) | `0.2198` (`0.488/0.082`) | `0.950/0.542` (`1.75×`) | `0.9289 / 0.9429` | `0.9770 / 0.9896` | `0.9333 / 0.8444` | `0.9852 / 0.9333` |
| `4f_w0.15_kl0.25_rev_s7` (`star`) | 4 | 7 | `0.15 / 0.25` | `0.8944` (`0.814/0.975`) | `0.2319` (`0.470/0.110`) | `0.932/0.474` (`1.97×`) | `0.9554 / 0.9752` | `0.9902 / 0.9947` | `0.9500 / 0.8528` | `0.9930 / 0.9667` |
| `4f_star_em_r4_s42` (`star`) | 4 | 42 | `0.15 / 0.25` | **`0.7333`** (**`0.492`**/`0.975`) | `0.1552` (`0.339/0.061`) | `0.881/0.463` (`1.90×`) | `0.9533 / 0.9720` | `0.9715 / 0.9889` | `0.9333 / 0.6958` | `0.9715 / 0.9167` |
| `4f_star_em_r4_s7_mb` (`star` re-run) | 4 | 7 | `0.15 / 0.25` | **`0.8042`** (**`0.642`**/`0.967`) | `0.1774` (`0.405/0.061`) | `0.913/0.465` (`1.97×`) | `0.9547 / 0.9719` | `0.9775 / 0.9872` | `0.9583 / 0.7542` | `0.9887 / 0.9667` |
| `4f_van_em_r2_s7` | 2 | 7 | `0.0 / 0.0` | `0.9986` (`0.997/1.000`) | `0.3327` (`0.756/0.116`) | `0.968/0.910` (`1.07×`) | `0.6417 / 0.7119` | `0.8956 / 0.9280` | `0.6667 / 0.9639` | `0.9407 / 0.7917` |
| `4f_star_em_r2_s7` (`star`) | 2 | 7 | `0.15 / 0.25` | **`0.6417`** (**`0.383`**/`0.900`) | `0.1250` (`0.292/0.040`) | `0.946/0.497` (`1.90×`) | `0.9629 / 0.9838` | `0.9742 / 0.9888` | `0.9417 / 0.6347` | `0.9819 / 0.9333` |

**Mechanistic Explanation of the `rf` Asymmetry & Pure Reverse-KL Advantage:**
1. **Why `w > 0` destroys `rf` while sparing `ef`:** On `ent_first` (`"Tell me {ent}'s {rel}."`), `{ent}` appears *first*, so `t_ent` is already entity-specific and distinct between `IN_DB` and `OOD`. On `rel_first` (`"What is the {rel} of {ent}?"`), the relation words precede `{ent}`—and `IN_DB` and `OOD` share **bit-for-bit identical causal prefixes** across the relation span! Penalizing intermediate `ΔMLP` norms (`w > 0` under `weighted_all`) therefore directly suppresses relation-token writes needed to prime `rel_first` retrieval, causing `rf` to drop monotonically (`0.997 → 0.775 → 0.519 → 0.347` across `w = 0, 0.05, 0.15, 0.25`) while `ef` stays `0.992–1.000`. Worse, the competing CE vs. `MLP-sil` Jacobian tug-of-war creates an ill-conditioned loss landscape on `0.5B`, causing `4f_star` `rf` to swing across `0.8139` (`s=7`), `0.6417` (`s=7_mb` ROCm re-run), and `0.4917` (`s=42`).
2. **Why pure Reverse KL (`w = 0, kl = 0.25`) wins cleanly:** Reverse KL $\sum_v p^{\text{patch}}(v)\log(p^{\text{patch}}(v)/p^{(0)}(v))$ acts **strictly at the final decision token** where the full `(rel, ent)` pair is already visible to causal attention, and backpropagates through the frozen downstream Transformer Jacobian **only** along directions that actually push OOD output logits away from `M_base`. It never fights shared `rel_first` prefixes (`rf = 0.9778–1.0000`, `ef = 0.9806–0.9944`, 3-run `std = 0.0029`), yet naturally shrinks OOD composed MLP writes (`rw_max` ratio `1.04× → 1.44×` on `0.5B`, `1.08× → 1.80×` on `1.5B`; raw `rw_max` OOD AUROC `0.946` on `0.5B`, `0.973` on `1.5B`).
3. **Zero-re-tuning `1.5B` width scaling (`d = 896 → 1536`, `d_ff = 4864 → 8960`):** Transferring `(w, kl)` frozen to `Qwen2.5-1.5B` amplifies every advantage: `15b_4f_revkl_only` achieves **`eval_em = 0.9833`** (`rf = 0.9833, ef = 0.9833`, McNemar vs `15b_4f_van` `n01=3, n10=10, p = 0.0923`), pure Gate-2A **`p_2a_ood = 0.9441`** (`p_2a_old = 0.9827`), `c1_ung = 0.9775` (`c1_2s = 0.9575`), and `P90 OOD = 0.9417` (`old = 0.9792`). Even `15b_4f_star` stabilizes substantially at wider `d=1536` (`eval_em = 0.9569`, `rf = 0.9361`, McNemar vs `15b_4f_van` `n01=3, n10=29, p = 3e-6`; `p_2a_ood = 0.9688`, `P90 = 0.9667`; entity-clustered bootstrap $\Delta\mathrm{AUROC}_{\text{c1, OOD}}$ vs `15b_4f_van` `= +0.0495`, 95% CI `[+0.0220, +0.0823]`, $p = 0.0$).

---

## 3. Evaluation Across All Five Real-Data CCBG Axes

### 3.1 Axis (a): Pretrained Prior Interference (`WIKI_CF` `0.5B` & `1.5B` + `CounterFact` `1.5B`)

Verified from `reports/exp22_4frame_prior_interference.json` (`steps_run = 452` on all 16 `WIKI_CF` runs; `steps_run = 455` on all 3 `CounterFact` runs; `restoration_exact == True` and `max_abs_restore_diff == 0.0` on all 19 runs):

#### Table 3.1A — `WIKI_CF` (`24` Famous Entities, `48` Deranged Facts / `96` Eval Prompts, `r = 4`, `4-frame`)

| Model | Band | Arm / Silence Pool | `orig_base` | `cf_override_em` | `orig_bleed` | `old_base` | `old_em` (`ung / gat`) | `old_ret` (`ung / gat`) | `p_2a` (`CF vs OLD` / `OOD`) | `c1` (`CF vs OLD` / `OOD`) | `ppl_u` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.5B` | `early_mid` | `vanilla` (`0.0, 0.0`) | `0.000` | `0.8854` | `0.0000` | `0.000` | `0.031 / 0.021` | `N/A` | `0.7454 / 0.7990` | `0.8464 / 0.9133` | `1.005` |
| `0.5B` | `early_mid` | `revkl_only_pop_matched` | `0.000` | `0.7812` | `0.0000` | `0.000` | `0.083 / 0.000` | `N/A` | **`0.9871 / 0.9645`** | **`0.9982 / 0.9896`** | `0.998` |
| `0.5B` | `early_mid` | `revkl_only_lt_transfer` | `0.000` | `0.7396` | `0.0000` | `0.000` | `0.083 / 0.000` | `N/A` | **`0.9914 / 0.9697`** | **`0.9907 / 0.9904`** | `0.994` |
| `0.5B` | `early_mid` | `star_pop_matched` | `0.000` | `0.6458` | `0.0000` | `0.000` | `0.073 / 0.000` | `N/A` | **`0.9918 / 0.9662`** | **`0.9983 / 0.9776`** | `1.004` |
| `0.5B` | `deep_late` | `vanilla` (`0.0, 0.0`) | `0.000` | `0.9583` | `0.0104` | `0.000` | `0.021 / 0.000` | `N/A` | `0.6888 / 0.8155` | `0.8105 / 0.9148` | `1.009` |
| `0.5B` | `deep_late` | `revkl_only_pop_matched` | `0.000` | **`0.5729`** | `0.0208` | `0.000` | `0.042 / 0.042` | `N/A` | `0.8169 / 0.8959` | `0.8474 / 0.9148` | `1.011` |
| `0.5B` | `deep_late` | `revkl_only_lt_transfer` | `0.000` | **`0.3958`** | `0.0104` | `0.000` | `0.042 / 0.010` | `N/A` | `0.8745 / 0.9628` | `0.8956 / 0.9676` | `1.007` |
| `0.5B` | `deep_late` | `star_pop_matched` | `0.000` | **`0.5625`** | `0.0208` | `0.000` | `0.042 / 0.021` | `N/A` | `0.8316 / 0.9187` | `0.8621 / 0.9275` | `1.013` |
| `1.5B` | `early_mid` | `vanilla` (`0.0, 0.0`) | `0.167` | `1.0000` | `0.0000` | `0.188` | `0.302 / 0.219` | `1.611 / 1.167` | `0.8401 / 0.8640` | `0.9543 / 0.9661` | `0.995` |
| `1.5B` | `early_mid` | `revkl_only_pop_matched` | `0.167` | **`0.9583`** | `0.0000` | `0.188` | `0.354 / 0.167` | `1.889 / 0.889` | **`0.9783 / 0.9553`** | **`0.9884 / 0.9861`** | `1.001` |
| `1.5B` | `early_mid` | `revkl_only_lt_transfer` | `0.167` | **`1.0000`** | `0.0000` | `0.188` | `0.385 / 0.188` | **`2.056 / 1.000`** | **`0.9889 / 0.9662`** | **`0.9995 / 0.9853`** | `0.998` |
| `1.5B` | `early_mid` | `star_pop_matched` | `0.167` | `0.9479` | `0.0104` | `0.188` | `0.271 / 0.177` | `1.444 / 0.944` | **`0.9872 / 0.9583`** | **`0.9940 / 0.9878`** | `0.998` |
| `1.5B` | `deep_late` | `vanilla` (`0.0, 0.0`) | `0.167` | `1.0000` | `0.0000` | `0.188` | **`0.052`** / `0.125` | **`0.278`** / `0.667` | `0.7711 / 0.9265` | `0.9266 / 0.9694` | `1.061` |
| `1.5B` | `deep_late` | `revkl_only_pop_matched` | `0.167` | **`0.9792`** | `0.0000` | `0.188` | **`0.271 / 0.271`** | **`1.444 / 1.444`** | **`0.8961 / 0.9594`** | `0.9466 / 0.9888` | `1.069` |
| `1.5B` | `deep_late` | `revkl_only_lt_transfer` | `0.167` | **`0.9583`** | `0.0000` | `0.188` | **`0.333 / 0.323`** | **`1.778 / 1.722`** | **`0.9155 / 0.9965`** | `0.9397 / 1.0000` | `1.062` |
| `1.5B` | `deep_late` | `star_pop_matched` | `0.167` | **`0.9792`** | `0.0000` | `0.188` | **`0.250 / 0.240`** | **`1.333 / 1.278`** | **`0.9131 / 0.9707`** | `0.9437 / 0.9899` | `1.013` |

**Sharp Band × Scale Interaction & Popularity-Matching Control (`SHOULD_FIX-2`):**
- On `0.5B`, `deep_late` (`[19..23]`) cannot absorb OOD reverse-KL gradients without collapsing counterfactual override (`0.9583 → 0.5729` pop-matched, `0.3958` LT-transfer, `0.5625` `star`).
- On `1.5B`, **`deep_late` (`[23..27]`) retains `0.9583–0.9792` override EM (`0.000` prior bleed) while rescuing ungated `old_world_popular` retention from catastrophic Vanilla collapse (`0.2778`, `old_em = 0.0521`) to `1.3333–1.7778` (`old_em = 0.2500–0.3333`)**—a **`+5×` ungated locality recovery**—while boosting pure `p_2a` (`CF vs OLD`) from `0.7711 → 0.8961–0.9155`.
- On `1.5B early_mid`, long-tail OOD-silence (`revkl_only_lt_transfer`) actually transfers **zero-shot** across the popularity gap with **zero familiarity shortcut**: `cf_override_em = 1.0000`, `old_ret_gated = 1.0000`, `p_2a (CF vs OLD) = 0.9889` (`c1 = 0.9995`), matching or slightly exceeding `pop_matched` (`24 famous + 24 long-tail`, `p_2a = 0.9783`, `cf = 0.9583`).

#### Table 3.1B — Secondary `CounterFact` Slice (`Qwen2.5-1.5B-Instruct`, `early_mid r=4`, `n_facts = 100`, 2-Frame Native, `96` OOD-Silence Prompts)

| Arm (`w, kl`) | `clean_eval_em` | `raw_paraphrase_em` | `nb_base_em` | `nb_em_ungated`* | `p_2a` (`in vs OOD`) | `c1` (`in vs OOD`) | `p_2a` (`in vs NB`) | `c1` (`in vs NB`) | `restore_diff` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` (`0.0, 0.0`) | `0.9500` | `0.4300` | `0.0000` | `0.1458` | `0.8446` | `0.9223` | `0.8952` | `0.9571` | `0.0` |
| `revkl_only` (`0.0, 0.25`) | `0.9200` | `0.4000` | `0.0000` | `0.0208` | `0.9254` | `0.9629` | **`0.9717`** | **`0.9875`** | `0.0` |
| `star` (`0.15, 0.25`) | `0.9400` | **`0.5800`** | `0.0000` | `0.1042` | **`0.9622`** | **`0.9642`** | `0.9456` | `0.9758` | `0.0` |

*\*In `CounterFact`, `neighborhood_items` targets are true neighbor answers (`t_true`, where bare `1.5B` gets `0.0000` due to verbose cloze generation under `exact_match_norm`); `revkl_only` pulls ungated neighbor predictions back closest to bare `M_base` (`0.0208`), while `star` lifts official raw paraphrase generalization `+15.0 pp` (`0.43 → 0.58`). Note caveat in Section 5 regarding `eg` negative pool overlap on this secondary slice.*

---

### 3.2 Axis (b): Multi-Relation, Heavy-Tailed & Multi-Token Density and Capacity (`r = 2, 4, 16`)

#### Table 3.2A — Per-Relation `eval_em` (`120` prompts/relation) & 4-Way Error Taxonomy (`N = 720`, `s = 7`)

| Model / Config (`early_mid`) | `r` | `director` | `composer` | `author` | `publisher` | `headquarters` | `founder` | Total Errors (`same_ent_bleed` / `same_rel_coll` / `other_rel_coll` / `non_cart_drift`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `0.5B` `4f_van` | 4 | `0.9917` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1` (`1 / 0 / 0 / 0`) |
| `0.5B` `4f_revkl_only` | 4 | `0.9667` | `1.0000` | `0.9917` | `0.9833` | `0.9917` | `0.9833` | `10` (`1 / 0 / 1 / 8`, `80%` drift) |
| `0.5B` `4f_star` | 4 | `0.7917` | `0.9167` | `0.9667` | `0.8583` | `0.9833` | `0.8500` | `76` (`4 / 1 / 2 / 69`, `91%` drift) |
| `0.5B` `4f_van` | 2 | `0.9917` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1` (`0 / 0 / 0 / 1`) |
| `0.5B` `4f_star` | 2 | `0.7083` | `0.7417` | `0.9083` | `0.5833` | **`0.4333`** | **`0.4750`** | `258` (`2 / 4 / 0 / 252`, **`97.7%` drift**) |
| `0.5B` 2f `van_em_r16` | 16 | `0.9833` | `1.0000` | `0.9750` | `0.9583` | `0.9750` | `0.9833` | `15` (`2 / 1 / 1 / 11`) |
| `0.5B` 2f `sil_w0.1_em_r16` | 16 | `0.6750` | `0.8583` | `0.8917` | `0.7250` | `0.9333` | `0.8250` | `131` (`8 / 9 / 3 / 111`, `85%` drift) |
| `1.5B` `15b_4f_van` | 4 | `0.9917` | `1.0000` | `0.9917` | `0.9917` | `1.0000` | `0.9833` | `5` (`0 / 1 / 0 / 4`) |
| `1.5B` `15b_4f_revkl_only` | 4 | `0.9917` | `0.9583` | `0.9833` | `0.9750` | `0.9917` | **`1.0000`** | `12` (`2 / 1 / 0 / 9`, `75%` drift) |
| `1.5B` `15b_4f_star` | 4 | `0.9667` | `0.9750` | `0.9667` | `0.9333` | `0.9583` | `0.9417` | `31` (`3 / 0 / 0 / 28`, `90%` drift) |

#### Table 3.2B — Exact Footprint & Information-Theoretic Compression (`ig_bpp_total`)

| Model / Config (`s=7`) | `n_params` | `eff_rank` | Weights KB | Total KB (`0 KB` / `SimHash` / `JL64` / `Dedup16`) | `ig_bits` (`H_base → H_edit`) | `ig_bpp_weight` | `ig_bpp_total` (`0 KB` / `SimHash` / `JL64` / `Dedup16`) |
|---|---:|---:|---:|---|---:|---:|---|
| `0.5B` `4f_van` (`r=2`) | `172,800` | `1.96` | `337.5` | `339.3 / 346.7 / 460.5 / 1923.0` | `20,392.9` (`20,482.6 → 89.7`) | `0.1180` | `0.1174 / 0.1149 / 0.0865 / 0.0207` |
| `0.5B` `4f_star` (`r=2`) | `172,800` | `1.96` | `337.5` | `339.3 / 346.7 / 460.5 / 1923.0` | `18,658.6` (`20,482.6 → 1,824.1`) | `0.1080` | **`0.1074`** / `0.1051 / 0.0791 / 0.0190` |
| `0.5B` `4f_van` (`r=4`) | `345,600` | `3.76` | `675.0` | `676.8 / 684.2 / 798.0 / 2260.5` | `20,434.0` (`20,482.6 → 48.6`) | `0.0591` | `0.0590 / 0.0583 / 0.0500 / 0.0177` |
| `0.5B` `4f_revkl_only` (`r=4`) | `345,600` | `3.79` | `675.0` | `676.8 / 684.2 / 798.0 / 2260.5` | `20,311.8` (`20,482.6 → 170.9`) | `0.0588` | **`0.0586`** (`+17.2%` vs `jl64` `0.0500`) |
| `0.5B` `4f_star` (`r=4`) | `345,600` | `3.79` | `675.0` | `676.8 / 684.2 / 798.0 / 2260.5` | `20,033.3` (`20,482.6 → 449.4`) | `0.0580` | `0.0578 / 0.0572 / 0.0490 / 0.0173` |
| `1.5B` `15b_4f_van` (`r=4`) | `629,760` | `3.35` | `1230.0` | `1233.0 / 1241.7 / 1360.5 / 3948.0` | `17,205.5` (`17,270.8 → 65.3`) | `0.0273` | `0.0273 / 0.0271 / 0.0247 / 0.0085` |
| `1.5B` `15b_4f_revkl_only` (`r=4`) | `629,760` | `3.41` | `1230.0` | `1233.0 / 1241.7 / 1360.5 / 3948.0` | `17,113.6` (`17,270.8 → 157.2`) | `0.0272` | **`0.0271`** (`+9.7%` vs `jl64` `0.0247`) |
| `1.5B` `15b_4f_star` (`r=4`) | `629,760` | `3.43` | `1230.0` | `1233.0 / 1241.7 / 1360.5 / 3948.0` | `17,001.0` (`17,270.8 → 269.8`) | `0.0270` | `0.0269 / 0.0267 / 0.0244 / 0.0084` |

**Takeaways:** (1) `4f_revkl_only` holds `>= 0.958` EM uniformly across all 6 relations (including heavy-tailed `composer` `1.000 / 0.958`, 1-word `headquarters` `0.992 / 0.992`, and longest `founder` `0.983 / 1.000`), and raises total parameter-equivalent information gain `ig_bpp_total` by **`+17.2%`** (`0.5B`) / **`+9.7%`** (`1.5B`) over `jl64` (`+235%` / `+219%` over `dedup_ent_fp16`). (2) Under tight rank `r=2`, `4f_star` (`w=0.15`) hits severe capacity saturation (`EM = 0.6417`, `headquarters = 0.433`, `founder = 0.475`, `97.7%` `non_cartridge_drift`), confirming `w > 0` steals scarce rank subspace whereas `r=2` `4f_van` stays at `0.9986`. (3) Across all regularized models, `75–98%` of residual errors are `non_cartridge_drift` (under-firing back to `M_base`), **not** cross-relation bleed (`<= 4/720`).

---

### 3.3 Axis (c): Natural Paraphrase & Alias Generalization (`WIKI_ALIAS`, `N = 496`)

| Model / Config (`early_mid r=4`) | `alias_em` [95% Wilson CI] | `substr_168` (`33.9%`) | `non_substr_328` (`66.1%`) | `alias_rw / eval_rw` (all / `non_sub`) | `alias_egress_hit` (`P90`) | `alias_auroc_vs_ood` (`1p / 2p`) | McNemar vs `4f_van` |
|---|---:|---:|---:|---:|---:|---:|---|
| `0.5B` `4f_van` (`s=7`) | `0.3750` `[0.3335, 0.4184]` | `0.8155` | `0.1494` | `0.956 / 0.940` | `0.3508` (`jl64`: `0.3831`) | `0.6288 / 0.6331` (`jl64`: `0.7645`) | ref |
| `0.5B` `4f_van` (`s=42`) | `0.3730` `[0.3316, 0.4164]` | `0.7857` | `0.1616` | `0.940 / 0.924` | `0.4435` | `0.6620 / 0.6829` | ref |
| `0.5B` `4f_revkl_only` (`s=7`) | `0.2944` `[0.2559, 0.3359]` | `0.6369` | `0.1189` | `0.788 / 0.730` | `0.3347` | `0.6116 / 0.6280` | — |
| `0.5B` `4f_revkl_only` (`s=42`) | `0.2964` `[0.2579, 0.3380]` | `0.6607` | `0.1098` | `0.802 / 0.754` | `0.3085` | `0.6495 / 0.6490` | — |
| `0.5B` `4f_star` (`s=7`) | `0.2319` `[0.1969, 0.2710]` | `0.4702` | `0.1098` | `0.691 / 0.608` | `0.3226` | `0.6591 / 0.6629` | — |
| `0.5B` `4f_star` (`s=42`) | `0.1552` `[0.1260, 0.1897]` | `0.3393` | `0.0610` | `0.711 / 0.632` | `0.3629` | `0.6779 / 0.6615` | — |
| `1.5B` `15b_4f_van` (`s=7`) | `0.3972` `[0.3551, 0.4409]` | `0.8036` | `0.1890` | `0.947 / 0.918` | `0.4173` | `0.6273 / 0.6593` | ref |
| `1.5B` `15b_4f_revkl_only` (`s=7`) | `0.2964` `[0.2579, 0.3380]` | `0.6488` | `0.1159` | `0.735 / 0.661` | `0.3690` | **`0.7385 / 0.7385`** | `n01=13, n10=63, p<1e-8` |
| `1.5B` `15b_4f_star` (`s=7`) | `0.2802` `[0.2425, 0.3213]` | `0.6190` | `0.1067` | `0.647 / 0.545` | `0.3125` | **`0.7466 / 0.7254`** | `n01=12, n10=70, p<1e-10` |

**Honest Alias Assessment:**
- OOD regularization sharpens entity selectivity at a real cost to surface-shifted aliases relative to matched `4f_van`: `-7.9 pp` (`0.5B`) / `-10.1 pp` (`1.5B`) for `4f_revkl_only`, and `-18.1 pp` / `-11.7 pp` for `4f_star` (with `non_substr_328` dropping from `0.156 → 0.114` on `0.5B` and `0.189 → 0.116` on `1.5B`).
- Three mitigating facts keep this in perspective: (1) `4f_revkl_only` still **beats** 2-frame `exp17b` `alias_em` (`0.295` vs `0.254` on `0.5B`; `0.296` vs `0.270` on `1.5B`); (2) physical write ratios stay well above the anti-collapse floor (`0.735–0.802` overall, `0.661–0.754` non-substring) and `1.5B` `alias_auroc_vs_ood` actually **improves `+11.1 pp`** (`0.627 → 0.739`); and (3) `alias_egress_hit_rate` is `0.31–0.44` even for `4f_van` and `K_train` (`jl64 = 0.383`, `simhash_1L = 0.373`), confirming that non-substring Wikidata aliases are fundamentally unrepresented in frozen `0.5B–1.5B` entity embeddings (the model does not know the alias refers to the entity).

---

### 3.4 Axis (d): Realistic `g_rel` Ingress Separability & Prose-Calibrated Fix (`0.5B` & `1.5B`)

Fixing the `exp17`/`exp20` `g_rel` prose bug (`MUST_FIX-7`: strict paragraph split `L_cal[:8]` fit vs `L_cal[8:]` cal, subtype-stratified `F_cal`/`R_cal`, balanced negative class weights, and smooth `pos_q05` threshold backoff) produces a clean, leak-free A/B comparison on `early_mid`:

| Model | `g_rel` Variant (`bytes`) | `auroc_prose` | `prose_blk` (`L_eval` 12) | `causal_tok_blk` (`544` tok) | `auroc_uns` (`POOL5`) | `uns_blk` (`POOL5` 60) | `pass_in` (`720`) | `pass_alias` (`496`) | `F_eval` blk (`cap+el 24` / `non_auth 34` / `auth_pass 2`) | `R_eval` / `SHORT_WH` blk | `ppl_u → ppl_g` (`van` / `revkl` / `star`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `0.5B` | **Legacy** (`1,794 B`) | `0.9175` | `0.0833` (`1/12`) | `0.3897` | `0.6879` | `0.0167` | `1.0000` | `0.9960` | `0.583 / 0.529 / 1.00` | `0.167 / 0.563` | `1.024 → 1.028` (`p1 van`) |
| `0.5B` | **Prose-Cal** (`1,794 B`) | **`1.0000`** | **`1.0000`** (`12/12`) | **`0.7555`** | `0.6841` | `0.0167` | `1.0000` | `0.9960` | **`0.792 / 0.677 / 1.00`** | `0.250 / 0.875` | `1.049→1.000` / `1.061→1.000` / `1.028→1.000` |
| `1.5B` | **Legacy** (`3,074 B`) | `0.6149` | **`0.0000`** (`0/12`) | `0.3934` | `0.7657` | `0.3000` | `0.9847` | `0.9677` | `1.000 / 0.941 / 1.00` | `0.194 / 0.688` | `1.016 → 1.016` (`van`) |
| `1.5B` | **Prose-Cal** (`3,074 B`) | **`0.9573`** | **`0.6667`** (`8/12`) | **`0.6103`** | `0.7402` | **`0.3833`** | `0.9792` | `0.9556` | **`1.000 / 0.941 / 1.00`** | `0.194 / 0.688` | `1.016→1.004` / `1.051→1.028` / `1.027→1.013` |

**Core Integrity & `POOL5` Bleed:**
- On `0.5B`, prose-calibrated `g_rel` completely eliminates prose perplexity drift (`ppl_g = 1.0000` across all 15 4-frame runs, `12/12` passages blocked, `75.6%` causal per-token block) while preserving `100%` of the 2 in-schema `F_eval` authorship queries and blocking `79.2%` of off-schema `capital+element` QA and `87.5%` of `PURE_R_SHORT_WH`. Reverse KL additionally cuts ungated `POOL5` `delta_kl` from `5.47 → 3.62` (`0.5B`) and `6.92 → 3.39` (`1.5B`), and cuts `0.5B` `POOL5` entity-specific bleed from `0.1167 → 0.0500` (`0.0000` on `star`).
- **Remaining gap on `1.5B`:** Although `g_rel_auroc_in_vs_prose` jumped `+0.342` (`0.6149 → 0.9573`) and `g_rel_prose_block_rate` jumped `0.0000 → 0.6667`, `4/12` `L_eval` passages still pass at `tau_g_logit = -12.6308` (`ppl_g = 1.0134` on `star`, `1.0278` on `revkl_only`). Also note `0.5B` ungated `R_ret` variance (`0.3636` to `0.9091` on `revkl_only` vs `core_ret_88 = 1.82–2.35`), amplified by the small `base_R_eval = 11/36` denominator (`1.5B` holds `R_ret = 1.067–1.133`, `core_ret_88 = 1.097–1.387`, `old_world_retention_gated = 0.944–1.000`).

---

### 3.5 Axis (e): Multi-Cartridge `K = 3` Sharding & `WIKI_MIXED_BUS`

#### Table 3.5A — Real-Data `K = 3` Sharding (`Qwen2.5-0.5B`, `early_mid r = 2`, `60` Entities / `120` Facts per Shard, `4-frame`, `s = 7`, `exp22_4frame_sharding.json`)

| Topology | Regularized Arm (`w, kl`) | Oracle EM (`Van / Reg`) | `M1a/M1b` `additive_sum` EM (`Van / Reg`) | Router Mode | Index KB | `top1_acc` | `top2_fb` | `final_hit` | `bleed` | `eval_em_gated` | `ood_tau_rej` | `ood_abstain` | `scan / tot ms` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **S1** (Disjoint) | `revkl_only` (`0.0, 0.25`) | `0.994 / 0.894` | `0.015 / 0.024` | `M2a_jl64_top1` | `121.25` | `0.9986` | `0.000` | `0.9056` | `0.0000` | **`0.9056`** | `0.9667` | `1.0000` | `0.28 / 8.31` |
| **S1** (Disjoint) | `revkl_only` (`0.0, 0.25`) | `0.994 / 0.894` | `0.015 / 0.024` | **`M2b_simhash_1L_top1`** | **`7.38`** | **`1.0000`** | `0.000` | `0.8056` | **`0.0000`** | `0.8056` | **`0.9750`** | **`1.0000`** | `0.67 / 7.48` |
| **S1** (Disjoint) | `revkl_only` (`0.0, 0.25`) | `0.994 / 0.894` | `0.015 / 0.024` | `M3a_rw_delta_a_top2` | `0.00` | `0.6639` | `0.368` | `0.7903` | `0.0111` | `0.7222` | `0.1417` | `0.9833` | `2.12 / 12.09` |
| **S1** (Disjoint) | `revkl_only` (`0.0, 0.25`) | `0.994 / 0.894` | `0.015 / 0.024` | `M3b_rw_first_layer_top1 / top2` | `0.00` | `0.7625` | `0 / 0.281` | `0.668 / 0.808` | `0.0111` | `0.607 / 0.736` | `0.2500` | `0.9833` | `5.39 / 16.76` |
| **S1** (Disjoint) | `revkl_only` (`0.0, 0.25`) | `0.994 / 0.894` | `0.015 / 0.024` | `M3c_g_rel_disjoint_top1` | `0.00`* | `0.8833` | — | — | — | — | `0.2500` | — | — |
| **S1** (Disjoint) | `star` (`0.15, 0.25`) | `0.994 / 0.549` | `0.017 / 0.028` | `M3b_rw_first_layer_top1 / top2` | `0.00` | `0.8708` | `0 / 0.238` | `0.719 / 0.814` | `0.0028` | `0.436 / 0.483` | `0.4500` | `0.9833 / 0.9750` | `6.41 / 16.07` |
| **S2** (Same-Sch) | `revkl_only` (`0.0, 0.25`) | `0.994 / 0.858` | `0.013 / 0.014` | `M2a_jl64_top1` | `121.25` | `0.9986` | `0.000` | `0.9222` | `0.0000` | **`0.9222`** | `0.9417` | `0.9833` | `0.28 / 7.46` |
| **S2** (Same-Sch) | `revkl_only` (`0.0, 0.25`) | `0.994 / 0.858` | `0.013 / 0.014` | **`M2b_simhash_1L_top1`** | **`7.38`** | **`1.0000`** | `0.000` | `0.7306` | **`0.0000`** | `0.7306` | **`0.9750`** | **`1.0000`** | `0.81 / 7.99` |
| **S2** (Same-Sch) | `revkl_only` (`0.0, 0.25`) | `0.994 / 0.858` | `0.013 / 0.014` | `M3a_rw_delta_a_top2` | `0.00` | `0.5736` | `0.482` | `0.7375` | `0.0111` | `0.6542` | `0.1083` | `0.9750` | `2.36 / 13.86` |
| **S2** (Same-Sch) | `revkl_only` (`0.0, 0.25`) | `0.994 / 0.858` | `0.013 / 0.014` | `M3b_rw_first_layer_top1 / top2` | `0.00` | `0.7056` | `0 / 0.356` | `0.596 / 0.749` | `0.008 / 0.011` | `0.536 / 0.667` | `0.2833` | `0.9750` | `6.36 / 17.57` |
| **S2** (Same-Sch) | `star` (`0.15, 0.25`) | `0.994 / 0.503` | `0.021 / 0.006` | `M3b_rw_first_layer_top1 / top2` | `0.00` | **`0.8667`** | `0 / 0.269` | `0.692 / 0.754` | `0.0014` | `0.369 / 0.407` | `0.6333` | `0.9500` | `7.06 / 17.09` |

*\*`M3c_g_rel_disjoint_top1` uses `5.26 KB` of per-shard `g_rel` gates (`0.00 KB` entity index).*

**Key Sharding Findings (`max_abs_restore_diff == 0.0` across all 4 banks):**
1. **`additive_sum` (`M1a`/`M1b`) collapses completely (`0.006–0.028` EM):** Even with OOD-silenced shards, summing 3 SwiGLU `gate_up_down` patches induces destructive cross-shard bilinear interference (`Δg_j · Δu_k`, `W_down Δa`) and non-zero residual drift (`ppl_u = 1.068–1.111`). Additive mounting of independent `gate_up_down` shards is **falsified**.
2. **Clear Tier-1 superiority of `simhash_1layer_256bit` (`7.38 KB`) & `jl64` (`121.25 KB`) for `K > 1` routing:** On both S1 and S2, `M2b_simhash_1L` achieves **`1.0000` top-1 routing accuracy**, **`0.0000` cross-shard bleed**, **`1.0000` OOD abstain**, and **`0.7–0.9 ms`** scan latency using just `7.38 KB` (`32 B/entity`, `16.4×` smaller than 5-layer `jl64`). `M2a_jl64` achieves the highest gated EM (`0.9056` S1, `0.9222` S2) because its egress score (`tau_shard = 0.72–0.74`) drops fewer in-distribution hits than `simhash_1L` (`0.806` S1, `0.731` S2).
3. **Why `0 KB` `M3b_rw_first_layer` cannot replace `K_train` at `K > 1`:** Layer-0 `rel_write` carries weaker entity discrimination than full-band 5-layer `p_2a` (`rw_L0` AUROC is `0.697` on `0.5B revkl_only` vs `0.951` full-band), capping `M3b` top-1 routing at `0.763` (S1) / `0.706` (S2) on `revkl_only` (`0.667` gated EM with top-2 fallback) and `0.871` / `0.867` on `star` (whose `r=2` oracle EM collapses to `0.549 / 0.503`). Moreover, `M3b` costs `5.1–7.1 ms/query` in dense $\ell_0$ scan vs `0.21–0.88 ms/query` for `jl64`/`simhash_1L`.

#### Table 3.5B — Non-Terminating Mixed-Turn Scoped Bus (`WIKI_MIXED_BUS`, `N = 24`, `early_mid r = 4`, `0.00 KB` vs. `exp17b` `K_train`)

| Model | Arm / Provenance | Index KB | `arith_acc` [95% CI] | `in_db_em` [95% CI] | `ood_abstain` [95% CI] | `bus_hit` | `hard_abort` | `ms/query` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `0.5B` | `exp17b` 2f `K_train` (`1-pass cos`) | `107.2`+ | `0.958` | `0.583` (`14/24`) | `0.667` (`16/24`) | — | `0.000` | — |
| `0.5B` | `4f_vanilla_index_free` | `0.00` | `1.0000` `[0.862, 1.000]` | `0.4167` (`10/24`) `[0.245, 0.612]` | `1.0000` (`24/24`) `[0.862, 1.000]` | `0.4167` | `0.000` | `106.4` |
| **`0.5B`** | **`4f_revkl_only_index_free`** | **`0.00`** | **`1.0000`** `[0.862, 1.000]` | **`0.7083` (`17/24`, `+29.2 pp`)** `[0.508, 0.851]` | **`1.0000` (`24/24`)** `[0.862, 1.000]` | **`0.7500`** | **`0.000`** | `119.3` |
| `0.5B` | `4f_star_index_free` (`s=7_mb` collapse) | `0.00` | `1.0000` `[0.862, 1.000]` | `0.0833` (`2/24`) `[0.023, 0.259]` | `1.0000` (`24/24`) `[0.862, 1.000]` | `0.1250` | `0.000` | `136.7` |
| `1.5B` | `exp17b` 2f `K_train` (`1-pass cos`) | `127.5` | `1.000` | `0.833` (`20/24`) | `0.708` (`17/24`) | — | `0.000` | — |
| `1.5B` | `15b_4f_vanilla_index_free` | `0.00` | `1.0000` `[0.862, 1.000]` | `0.4583` (`11/24`) `[0.279, 0.649]` | `1.0000` (`24/24`) `[0.862, 1.000]` | `0.4583` | `0.000` | `198.4` |
| `1.5B` | `15b_4f_star_index_free` | `0.00` | `1.0000` `[0.862, 1.000]` | `0.4583` (`11/24`) `[0.279, 0.649]` | `0.9583` (`23/24`) `[0.798, 0.993]` | `0.4583` | `0.000` | `186.4` |
| **`1.5B`** | **`15b_4f_revkl_only_index_free`** | **`0.00`** | **`1.0000`** `[0.862, 1.000]` | **`0.8750` (`21/24`, `+41.7 pp`)** `[0.690, 0.957]` | **`0.9583` (`23/24`)** `[0.798, 0.993]` | **`0.8750`** | **`0.000`** | `208.0` |

**Result:** With **`0.00 KB`** entity index, `4f_revkl_only` delivers **`+29.2 pp`** (`0.5B`: `10/24 → 17/24`) and **`+41.7 pp`** (`1.5B`: `11/24 → 21/24`) `IN_DB` bus EM over `4f_vanilla_index_free`—surpassing `exp17b`'s `K_train` bus on **every single slot** (`arith_acc`, `in_db_em`, and `ood_abstain`) at `0.000` hard-abort rate!

---

## 4. Architectural Implications

Exp 22 crystallizes a clean two-tier CCBG provenance architecture rather than a one-size-fits-all index elimination:

1. **Tier 0 — `0 KB` Index-Free Self-Gating (Single Cartridge / Active Mounted Slot):**
   - **Canonical recipe:** 4-frame compilation + `early_mid` `gate_up_down` + **pure Reverse-KL OOD regularization (`ood_silence_weight = 0.0, ood_kl_weight = 0.25`)** (`K_train = None`, `0.00 KB` index, `0.03 KB` egress gate).
   - Eliminates `100%` of entity-key storage for single-cartridge deployment and mixed-turn scoped-bus execution (`0.983–0.990` EM, `0.944` `1.5B` pure `p_2a`, `0.958–0.987` 1-pass `c_local`, `0.968–0.993` 2-pass `c_local`, `0.708 / 0.875` `WIKI_MIXED_BUS` EM, `+9.7%` to `+17.2%` `ig_bpp_total` vs `jl64`), while avoiding the `rf` Jacobian tax and ROCm seed brittleness of `w > 0`.
2. **Tier 1 — Ultra-Compact `~32 B/entity` SimHash Router (`K > 1` Multi-Cartridge Sharding):**
   - For routing across `K > 1` shards, **`simhash_1layer_256bit`** (`min(L_DB)`, `32 B/entity` + `1` shared Core mean = `7.38 KB` at `N=180` on `0.5B`, `8.63 KB` on `1.5B`) is the decisive winner: `1.0000` top-1 routing accuracy, `0.0000` cross-shard bleed, `1.0000` OOD abstain, `< 0.9 ms` scan, and `16.4×` smaller than 5-layer `jl64` (`121.25 KB`). Pair Tier-1 `simhash_1L` routing with Tier-0 Reverse-KL-trained shards so per-shard egress verification stays self-contained and high-EM (avoiding `simhash_1L`'s conservative egress threshold drop on Vanilla shards and avoiding `additive_sum` completely).
3. **Mandatory Prose-Calibrated `g_rel` Ingress (and Depth-Decoupled Follow-Up):**
   - Legacy `g_rel` calibration (`0.000` / `0.083` prose block) is broken and must be replaced everywhere by paragraph-split, balanced-weight prose calibration (`0.083 → 1.000` on `0.5B`, `0.000 → 0.667` and `AUROC 0.615 → 0.957` on `1.5B`). Because `1.5B` `early_mid` linear `g_rel` still passes `4/12` `L_eval` passages (`ppl_g = 1.013–1.028`), closing the final `1.5B` prose gap requires deeper/decoupled relation tap layers (`exp21` `DecoupledTapGate`) or tighter `L_cal` prose margins.
4. **Mandatory `skip_pos0=True` Invariant for `K_train` Key Extraction:**
   - Any `K_train` key bank (`dedup_ent_fp16`, `jl64`, `simhash_1layer_256bit`) on Qwen2.5 (and causal Transformers with BOS/position-0 attention sinks) **must enforce `pos >= 1` (`skip_pos0=True`)** during both key capture and query `max_t` scoring; omitting this collapses `Qwen2.5-1.5B` `K_train` AUROC from `0.9797` to `0.472–0.528`.
5. **Remaining Alias Gap (`WIKI_ALIAS` `non_substr_328`):**
   - Neither `K_train` nor OOD-silence solves non-substring entity aliases (`alias_em = 0.295–0.397`, `non_substr_328 = 0.114–0.189`, `alias_egress_hit_rate = 0.31–0.44`) when the frozen Core does not co-locate obscure Wikidata aliases with primary labels. Closing `WIKI_ALIAS` requires compile-time alias augmentation or external entity canonicalization, not stronger weight regularization.

---

## 5. Limitations, Skipped Optional Slices & Reproducibility Notes

1. **Skipped Optional Cross-Family & Secondary Slices:**
   - `unsloth/Llama-3.2-1B-Instruct` (optional Phase 5 cross-family replication) was **not executed**; cross-family generalization of `4f_revkl_only` beyond `Qwen2.5` (`0.5B`, `1.5B`) remains open.
   - `Qwen2.5-1.5B` was evaluated on a single seed (`s = 7`) at `early_mid r = 4` (plus `WIKI_CF` `early_mid`/`deep_late` and `CounterFact`); `1.5B` multi-seed (`s = 42`), `r = 2`, and `K = 3` sharding were not run.
2. **`late_mid` Depth-Band Caveat (Stdout-Only on `0.5B`, Skipped on `1.5B`):**
   - In `scripts/run_exp22_4frame_suite.py:566-584`, `4f_van_lm_r4_s7` and `4f_star_lm_r4_s7` executed on `0.5B` after the 11-run checkpoint (`line 564`) and printed to stdout before `eval_mixed_bus` raised a schema error prior to the final checkpoint (`line 607`). Consequently, **no `late_mid` runs are persisted in any committed JSON artifact** (nor re-run in `4f_05b_bonus` or `4f_15b`), and no `late_mid` claims are made in this report.
3. **ROCm (`gfx1030`, fp32) Nondeterminism Under `w > 0`:**
   - Re-running identical `seed=7` configs in `exp22_4frame_qwen05b.json` vs `exp22_4frame_qwen05b_bonus.json` exposes an important hardware/landscape contrast: `4f_van` (`0.9986` vs `1.0000`) and `4f_revkl_only` (`0.9861` vs `0.9833`; `s=42` `0.9903`) are rock-solid, whereas `4f_star` (`w=0.15, kl=0.25`) shifts `-9.0 pp` on identical `seed=7` (`0.8944 → 0.8042`, `rf` `0.8139 → 0.6417`; `s=42` `0.7333`), confirming that `w > 0` sits near an unstable optimization cliff on `0.5B`.
4. **Minor Protocol Nuances Noted for Transparency:**
   - In `run_counterfact_slice` (`scripts/run_exp22_ood_silence.py:2024`), `fit_local_midband_egress` used `ood_sil_p[:64]` (overlapping the `96` training OOD-silence prompts, though strictly disjoint from held-out `ood_items` and `neighborhood_items`).
   - In `exp22_4frame_qwen05b.json`, `4-frame` training includes `"Give {ent}'s {rel}."` (distinct string/verb from `EVAL_FRAMES` `"Tell me {ent}'s {rel}."`, shared possessive syntax), controlled by reporting all deltas against matched `4f_van`.
   - On `0.5B`, `old_world_base_em == 0.0` (`N/A` sentinel for `old_world_retention`), and `base_R_eval = 11/36` makes `R_ret` discrete in `9.1 pp` steps.
5. **Canonical Strict-JSON Artifact Registry (All Verified at HEAD `59be052`):**

| Filename (`reports/`) | Bytes | Run Records | Contents |
|---|---:|---:|---|
| `exp22_smoke_qwen05b.json` | `45,293` | `2` | `0.5B` 2-frame smoke (`w=0.0` vs `w=2.0`), McNemar + bootstrap stats |
| `exp22_phase1_qwen05b.json` | `89,088` | `4` | `0.5B` 2-frame initial weight sweep (`w ∈ {0.0, 0.05, 0.10, 0.25}`) + `g_rel` legacy A/B |
| `exp22_phase1_diag_qwen05b.json` | `287,956` | `13` | `0.5B` 2-frame micro-weights, Rev-KL, `ent_and_last`, `exp17` `null=0.08` bridge, `r=16` controls, `Arm C3b` 4-frame breakthrough |
| `exp22_4frame_qwen05b.json` | `243,656` | `11` | `0.5B` 4-frame `early_mid` grid (`w × kl`), `CAL`-locked `4f_star`, `s=42` (`van`, `star`), `r=2` stress test |
| `exp22_4frame_qwen05b_bonus.json` | `90,062` | `4` | `0.5B` `4f_revkl_only s=42` stability + `WIKI_MIXED_BUS` (`24`) across all 3 arms (`van`, `revkl_only`, `star`) |
| `exp22_4frame_qwen15b.json` | `71,104` | `3` | `1.5B` frozen transfer (`van`, `star`, `revkl_only`), McNemar/bootstrap stats, `g_rel` prose fix A/B, `WIKI_MIXED_BUS` (`24`) |
| `exp22_4frame_sharding.json` | `21,419` | `4` | `0.5B r=2` `K=3` `S1_disjoint_schema` & `S2_same_schema` (`revkl_only` & `star`; `M1`–`M3c`) |
| `exp22_4frame_prior_interference.json` | `14,126` | `19` | `WIKI_CF` (`0.5B` & `1.5B`, `early_mid` & `deep_late`, pop-matched vs LT-transfer, `16` runs) + `CounterFact` `1.5B` (`n_facts=100`, `3` runs) |
