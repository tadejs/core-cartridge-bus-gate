# Independent Red-Team Audit — Experiment 17b (`exp/exp17-wikidata-compression`)

## Verdict: `FAIL_NEEDS_FIX`
- **Part A.1 (`first_layer_1pass` + `baseline_hard_abort` fix, `reports/exp17b_fixed_bus_1pass.json`)**: **PASS** (mathematically 1-pass equivalent, zero leakage, clean fix).
- **Part A.2 (`Llama-3.2-1B-Instruct` CF, `reports/exp17b_llama32_1b_cf.json`)**: **PASS** (all metrics internally consistent, `max_abs_restore_diff=0.0`, exact snapshot hash).
- **Part B (`scripts/run_exp17b_baselines.py`, `reports/exp17b_baselines_llama32_1b.json`, `reports/exp17b_comparison_summary.md` Part B)**: **FAIL_NEEDS_FIX** — **two Blocker bugs** severely deflate **MEMIT** (`0.014 / 0.017` EM) and **LoRA's OOD AUROC** (`0.5899`), plus important evaluation asymmetries in RAG and the comparison table.

---

## Specific Verdict on MEMIT Fairness & Correctness: **BROKEN (ARTIFICIALLY DEFLATED)**
`solve_memit_update` (`scripts/run_exp17b_baselines.py:699-724`) is algebraically correct (`dW = R K^T (C_0 + K K^T + lambda I)^{-1}`), **but `run_memit_baseline` (`:758-969`) has 4 severe implementation bugs** that explain the `0.014 / 0.017` EM collapse (even `train_em = 0.0097 / 0.0167`!):

1. **[Blocker] Token-position mismatch between `delta_z` optimization and `K` extraction (`run_exp17b_baselines.py:846, 848-853` vs `:910`):**
   - `find_entity_token_pos` (`scripts/run_exp17_wikidata_compression.py:349-364`) returns a **left-padded** index: `(max_len - full_len) + (pref_len - 1)`.
   - `run_memit_baseline` **right-pads** `in_ids` (`in_ids[i, :len(s)]`, lines `849-853`).
   - Line `846` calls `find_entity_token_pos(..., max_len=len(p_ids) + len(t_ids))`, adding `+len(t_ids)` (always ≥ 2, typically 4–6 tokens for names) to `pref_len - 1`. Because `train_qas[0]` ends with only 3 tokens (`".\nAnswer:"`) after `{ent}`, `min(len(p_ids) - 1, pos)` clamps `idx_p` onto **`len(p_ids) - 1` (the `:` token of `Answer:`)** for almost every fact.
   - Meanwhile, Step 3 (line `910`) passes `max_len=len(seqs[i]) == len(p_ids)`, so `(max_len - full_len) == 0` and `K_l` is extracted at **`pref_len - 1` (the actual entity token, ~3 tokens earlier)**.
   - Result: `delta_z` is optimized to steer logits at `"Answer:"`, then `dW` injects it at the entity token 3 tokens earlier — completely invalidating the edit. (Even comments at `:825` vs `:857` contradict each other.)
2. **[Blocker] Static `R_target` divided by `len(band) - idx` over-injects by 2.283× (`run_exp17b_baselines.py:897, 944-946`):**
   - Meng et al. MEMIT recomputes the *remaining* residual `R_cur = Z* - H_cur^{z_layer}` after prior band layers are applied, then divides by `len(band) - idx`.
   - Here `R_target` is **never updated** across the loop (`idx = 0..4`), yet line `945` computes `R_l = R_target / (len(band) - idx)` -> injecting `1/5 + 1/4 + 1/3 + 1/2 + 1 = 2.2833× R_target` (with the final layer alone injecting `1.0× R_target` on top of `1.283×` already injected). This also blows up `delta_rel_fro_norm` to `0.231` (`early_mid`) and wrecks `prose_ppl_ratio_ungated = 1.161` / `R_ret = 0.640`.
3. **[Blocker] `delta_z` optimizer/clamp misconfiguration (`run_exp17b_baselines.py:770, 773, 859, 882, 888`):**
   - `Adam(lr=0.5)` on a 2048-dim vector takes steps of norm ~`0.5 * sqrt(2048) ≈ 22.6`, immediately saturating the **absolute** norm clamp `max_target_norm * 4.0 = 6.0` (line `888`). In Meng et al. MEMIT, `clamp_norm_factor = 4.0` is **relative to `||h_i||`** (typically `4 * ~20..50`), not an absolute cap of `6.0`. No post-optimization NLL/EM convergence diagnostic is logged.
4. **[Caveat] Single-order training contradicts comment (`run_exp17b_baselines.py:831` vs `:842, 908`) + inherent `ent_first` limitation:**
   - Line `831` claims joint optimization over `train_qas[0]` and `train_qas[1]`, but lines `842` & `908` only use `train_qas[0]` (`rel_first`).
   - Note: on `ent_first` (`eval_qas[1]`), entity-position MEMIT genuinely cannot distinguish 2 relations per entity before the relation token appears (legitimate architectural limitation), but on `rel_first` (`train_qas[0]` / `eval_qas[0]`), a bug-free MEMIT sees `{rel}` before `{ent}` and should score far above `0.019 / 0.031`.
5. **[Minor] Pad tokens leak into `C_0` covariance (`run_exp17b_baselines.py:793-819`):** `_cov_pre` flattens all `(B, mlen, d_in)` tokens without masking `amask == 1`. Also `cov_scale=50.0` is far smaller than standard MEMIT (~10^4), though not the cause of the `0.014` EM collapse.

---

## Findings by Severity

### Blockers
1. **MEMIT implementation bugs (above)** — `scripts/run_exp17b_baselines.py:758-969`, affecting `reports/exp17b_baselines_llama32_1b.json` (`memit.early_mid`, `memit.late_mid`) and `reports/exp17b_comparison_summary.md:31-32`.
2. **LoRA OOD AUROC (`0.5899`) corrupted by right-pad vs left-pad `find_entity_token_pos` bug (`scripts/run_exp17b_baselines.py:644-648, 671`):**
   - `_compute_s_key_cos_ood_at_layer` right-pads batches (`in_ids[bi, :len(s)]`) and then calls **left-padded** `find_entity_token_pos(tok, p, entities[st + bi], max_len=mlen)` (line `671`).
   - Whenever `mlen - slen >= 3` (most prompts in a batch of 16), `pos` shifts right onto `slen - 1` (the `:` of `"Answer:"`). Both `IN_DB` and `OOD` prompts end with `".\nAnswer:"`, collapsing bare Llama-3.2-1B layer-3 `s_key_cos` AUROC from its true **0.9974** (verified on the exact same model & layer 3 in `reports/exp17b_fixed_bus_1pass.json` -> `models[2].runs[0].gating.egress_cos.s_key_cos_auroc_ood`) down to **`0.5899`** (`lora.*.s_key_cos_ood_at_early_min`).
   - `reports/exp17b_comparison_summary.md:29-30` reports `0.590 / —` next to CCBG's `0.883–0.957`, severely misrepresenting LoRA's key-cosine OOD separability.
   - Fix: pass `max_len=slen` (since `in_ids` is right-padded) — AND note that for `lora_qv_all` (layers `0..15`), layer-3 pre-MLP activations are modified by layers `0..2` LoRA hooks (so if reporting mounted 1-pass key-cosine for `lora_qv_all`, capture with hooks active; for `lora_qkvo_band` layers `3..7`, layer 3 `mlp.up_proj` is after layer-3 `self_attn` LoRA!).

### Caveats
3. **RAG `prose_ppl_ratio_gated=1.0` and `R_ret=1.0` are hardcoded without running the BM25 gate on `L_eval` / `R_eval` (`scripts/run_exp17b_baselines.py:273-274`, `scripts/build_exp17b_comparison.py:141`):**
   - Independent check of `BM25FactRetriever.score_all` against `tau_bm25_cal_tpr90 = 12.5774`:
     - **2/12 `L_eval` prose passages falsely trigger the BM25 gate** (`scores = 13.14, 15.06 >= 12.5774`).
     - **`R_eval` items also falsely trigger the gate** (e.g. `"Red stands left of Blue..."` scores `17.12 >= 12.5774`), which would prepend irrelevant Wikidata context to a reasoning MCQ.
   - Therefore `prose_ppl_ratio_gated` and `R_ret` should be measured through the actual BM25 gate rather than hardcoded to `1.0`.
4. **Apples-to-oranges `Old Ret` in Part B (`scripts/run_exp17b_baselines.py:255-259` vs `:546` and `exp17b_comparison_summary.md:24-32`):**
   - RAG evaluates `old_world_popular_em` **gated** (falling back to bare model whenever `sc_old < tau_90`, which happens 100% of the time -> `old_world_retention = 1.000`).
   - CCBG, LoRA, and MEMIT evaluate `old_world_popular_em` **ungated** (`gamma=1.0`), producing `0.511 / 0.311 / 0.578` (CCBG) and `0.667 / 0.622` (LoRA). Either report both ungated and gated `Old Ret`, or label clearly.
5. **Acausal `PreBandIngressGate` credited to all-layer `lora_qv_all` (`scripts/run_exp17b_baselines.py:1081, 1086, 1103`):**
   - `pre_gate_early` taps layer `2` (`min(early_mid) - 1`) on the **unmounted** model, which is causally valid for 1-pass gating of `lora_qkvo_band` (layers `3..7`), but **acausal** for `lora_qv_all` (layers `0..15`, which already modify layers `0, 1, 2`). Yet `lora_qv_all` is credited with `prose_ppl_ratio_gated = 1.000` (`g_rel_prose_block_rate = 1.0`).
6. **Stale CCBG footprint & unmounted-band AUROC in Part B of `reports/exp17b_comparison_summary.md:24-26` (`scripts/build_exp17b_comparison.py:115-133`):**
   - Rows 24–26 pull from the unmodified `reports/exp17_wikidata_llama32_1b.json`, which predates two fixes:
     - `total_cartridge_kb_fp16` (`608KB`, `1212KB`) included the non-working `adapter_A_proj_fp16` (`7.03 KB`, AUROC `0.774`) rather than the working `jl_proj_64_fp16` (`112.5 KB`, AUROC `0.9915`). Actual working totals are **`717 KB`** (`r=2`) and **`1,317 KB`** (`r=4`, matching `exp17b_fixed_bus_1pass.json:798`).
     - Meanwhile, LoRA rows (`624KB`, `650KB`) report `weights_kb_fp16` only (excluding gate/key storage).
     - CCBG `egress_cos` AUROC/Abs@90 in Part B (`0.883/0.833`, `0.957/0.700`, `0.891/0.933`) are from the old `unmounted_band` mode, not `first_layer_1pass` (`0.899/1.000` for `early_mid r=4` in `exp17b_fixed_bus_1pass.json`).
7. **Missing end-to-end tests in `tests/test_exp17b_baselines.py`:**
   - `test_memit_closed_form_normal_equation` (`:127-139`) only tests `solve_memit_update`, missing all bugs in `run_memit_baseline`.
   - No unit test covers `_compute_s_key_cos_ood_at_layer` (which would have caught the right-pad vs left-pad offset bug).

### Minor
8. **`extract_s_key_cos_max` (`first_layer_1pass`) is mathematically 1-pass equivalent but still runs as a separate Python call (`scripts/run_exp17_wikidata_compression.py:1426-1429, 1756-1763`):**
   - Tapping only `min(db_layers)` (`mlp.up_proj` pre-hook for `mlp_u`, `mlp.down_proj` pre-hook for `mlp_act`) is genuinely bit-identical between mounted and unmounted forward passes (confirmed both by code inspection and `test_first_layer_1pass_egress_cos_matches_unmounted_base`), and `extract_local_egress_features` (`ccbg/bus_controller.py:671-678`) already captures the exact same `u_buf[min(db_layers)]` tensor in its single pass. Calling `extract_s_key_cos_max` separately only makes `wiki_mixed_bus` latency slightly conservative; fusing it directly into `extract_local_egress_features` would clean up the implementation.
9. **OOD prompt count mismatch (`120` vs `60`) between `run_exp17b_baselines.py:200-201, 1025-1027` and `run_exp17_wikidata_compression.py:1648-1654`:**
   - `run_exp17_wikidata_compression.py` builds 1 relation × 2 frames × 30 OOD entities = **60** OOD prompts; `run_exp17b_baselines.py` flattens both relations = **120** OOD prompts (same 30 entities; BM25 `ood_abstain_rate_tpr90` is `0.9667` on both `58/60` and `116/120`, so minimal numerical impact).
10. **Gated prose PPL formula in `_eval_edited_model_common` (`scripts/run_exp17b_baselines.py:574-581`):** If `prose_open` is a non-empty strict subset of `L_eval[:12]`, dividing `p_open` by `base_cache["base_ppl"]` (computed over all 12 texts) compares different passage subsets. (Does not trigger on Llama-3.2-1B where `prose_open` is empty / 12 of 12 blocked.)
11. **Minor LoRA vs CCBG training differences (fairness OK):** `_train_lora_patch` (`:472-473`) uses example-mean CE and no `null_act_weight=0.08`, whereas `_train_cartridge` uses token-weighted CE + `null_act_weight`. Both use identical rsLoRA scaling, fp32 adapters, AdamW `lr=2.5e-3`, 360 steps, `kl_weight=3.5`, and reach `train_em=1.0`, `nan_grad_skips=0`, `max_abs_restore_diff=0.0`. `lora_qv_all` (`r=3`, 319,488 params) and `lora_qkvo_band` (`r=5`, 332,800 params) are fair iso-param matches to CCBG `early_mid r=2` (307,200 params).

---

## Verified Checks (Passing Items)
- **Snapshot integrity:** `snapshot_sha256 == "e5a384d21f9f4267228e865279ec90a4401a960e7258a8db7ac228cbfda87614"` matches across `data/wikidata_exp17_snapshot.json`, `reports/exp17b_fixed_bus_1pass.json` (all 3 models), `reports/exp17b_llama32_1b_cf.json`, and `reports/exp17b_baselines_llama32_1b.json` (plus exact `snapshot_file_sha256 = 1eca9f7d...`).
- **Part A.1 (`exp17b_fixed_bus_1pass.json`):** All internal identities (`eval_em == 0.5*(rf+ef)`, `gen_gap == train_em - eval_em`, `R_ret == R_acc / base_R`, `total_cartridge_kb_fp16`, `max_abs_restore_diff == 0.0`) pass. `baseline_hard_abort` fix (`run_exp17_wikidata_compression.py:1513-1519` using `_attach_cartridge_parallel`) works as intended: on `qwen2p5_1p5b_instruct`, the 7/24 non-aborted turns (`hard_abort_rate=0.7083`) now mount the cartridge and achieve `in_db_em=0.0833` (2/24) vs `0.000` before; on `0.5B` and `Llama-1B`, `first_layer_1pass` raises `bus_ood_miss_rate` to `1.000`, so `baseline_hard_abort` legitimately aborts 24/24 turns.
- **Part A.2 (`exp17b_llama32_1b_cf.json`):** `orig_em_base = orig_em_restored = 0.4583` (`44/96`), `cf_override_em = 0.8854` (`early_mid`) / `1.0000` (`deep_late`), `orig_prior_bleed_em = 0.0`, `max_abs_restore_diff = 0.0`, `PPLx = 0.9936 / 1.0233`, `R_ret = 1.000 / 0.920`, matching stock Exp 17 P3_CF protocol (`N=48`, `steps_run=360`).
- **RAG KB hygiene:** `BM25FactRetriever` (`run_exp17b_baselines.py:93-105`) indexes strictly `entity + rel_surface(relation) + train_qas` (zero `eval_qas` or `value` leakage), with clean prompt symmetry and `CAL_IN`-calibrated `tau_bm25_cal_tpr90 = 12.5774` (high `in_pass_rate_tpr90 = 0.9972` is due to BM25 score ties at the 10th percentile).
- **Summary table transcription:** Every numeric cell in `reports/exp17b_comparison_summary.md` matches its source JSON to 3 decimals (zero transcription typos; the table issues stem from the underlying JSON/methodology bugs listed above).


---

# Post-Fix Re-Audit — Experiment 17b Part B (`exp/exp17-wikidata-compression`)

## Verdict: `PASS_WITH_CAVEATS`
All **Blocker** bugs from the initial review above are fixed and verified (`7/7` CPU unit tests pass in `.venv-rocm/bin/python -m pytest tests/test_exp17b_baselines.py`). Zero transcription mismatches across all 32 rows of `reports/exp17b_comparison_summary.md` (Part A.1: `3/3`, Part A.2: `2/2`, Part B: `27/27`). No blockers remain; 4 methodological/presentation caveats and 4 minor items were documented in `scripts/build_exp17b_comparison.py` / `reports/exp17b_comparison_summary.md` before committing and merging to `main`.

### Caveats (Documented in Summary Notes)
1. **Apples-to-oranges `OOD AUROC` column (CCBG 2-stage gated vs LoRA raw 1-stage `s_key_cos`):** CCBG raw 1-stage `s_key_cos_auroc_ood` at `min(early_mid)` is `0.9974` (Llama), `0.9959` (Qwen-0.5B), and `0.9896` (Qwen-1.5B) — essentially identical to LoRA (`0.990–0.999`).
2. **MEMIT collapse root causes + `Qwen2.5-0.5B early_mid` fp16 `NaN`:** Implementation bugs are fixed (Llama `z_target_nll: 4.0695 -> 0.0355 / 0.0899`, monotonic residual reduction). Collapse now stems from covariance under-regularization (`cov_scale=50`, 24-text `L_cal`, no KL preservation) at `N=360` on 0.5B–1.5B models, plus `Qwen2.5-0.5B early_mid` `fp16` SDPA autograd overflow (`NaN` at step 0; 11 bare `NaN` literals in `reports/exp17b_baselines_qwen25_05b.json`).
3. **Part B `CCBG early_mid r=4` two-run splice:** EM/PPL× from `exp17_wikidata_*.json`, 1-pass OOD AUROC/Abs@90 from `exp17b_fixed_bus_1pass.json` (documented explicitly).
4. **RAG `k3` `prose_ppl_ratio_gated < 1.0` (`0.937 / 0.965 / 0.965`):** Prefix-averaging artifact from unmasked boilerplate context tokens on the `2/12` (`16.67%`) falsely triggered `L_eval` passages.

### Minor Items Noted
5. Generalized Part B header note from `0..2` (Llama-only) to `0..(min(early_mid)-1)`.
6. Noted `Old Ret = 1.000` on `qwen2p5_0p5b_instruct` is a `0/0` fallback sentinel.
7. `lora_qkvo_band` `(unmtd)` tag in Markdown accurately reflects unmounted extraction.
8. Worktree staging hygiene: selectively stage only Exp 17b files, leaving unrelated untracked files alone.
