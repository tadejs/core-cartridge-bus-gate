# Independent Post-Run Red-Team Audit — Experiment 17c (`exp/exp17c-fair-baselines`)

## Verdict: **`PASS_WITH_CAVEATS`**
*(Upgrade to **`FAIL_NEEDS_FIX`** for the MEMIT v2 section ONLY if the report/paper claims MEMIT v2 used a 512-text / WikiText / `docs/*.md` covariance corpus — see Major Caveat #1 below.)*

---

## Verification Summary (All 3 Colab Reports: `llama32_1b`, `qwen25_1p5b`, `qwen25_05b`)

1. **Strict RFC 8259 JSON, Hashes & Zero-Mutation Restore — PASS**
   - All 3 files parse cleanly under `json.loads(..., parse_constant=reject)` (zero `NaN`/`Infinity`).
   - `nonfinite_sanitized_count == 0` and `has_nonfinite_warning == false` in all 3 reports.
   - `snapshot_sha256 == "e5a384d21f9f4267228e865279ec90a4401a960e7258a8db7ac228cbfda87614"` and `snapshot_file_sha256 == "1eca9f7dd2359c6d95dbf2aba4333ffff2006d7ec4817053474881c12a0f1aaa"` match `data/wikidata_exp17_snapshot.json` identically in all 3 reports.
   - `max_abs_restore_diff == 0.0` in all 15 checkpoints (3 CCBG + 2 MEMIT per model).

2. **CCBG Gated `Old Ret` & Exp 17 / 17b Consistency — PASS**
   - All 9 rows satisfy `old_gate_open_rate + old_gate_abstain_rate == 1.0`, `old_gate_open_rate <= old_g_rel_open_rate`, `|gat_hits - base_hits| <= open_n`, `eval_em == 0.5*(rel_first + ent_first)`, and `gated_em_tpr90 <= eval_em`.
   - Exact ratio checks (`N=96` old prompts):
     - **Llama-3.2-1B** (`base_old_em=0.4688`, 45/96): `early_mid r=2` `ret_u=0.6222` (28/45) → `ret_g=1.0222` (46/45, `open=0.0208`); `late_mid r=2` `ret_u=0.3111` → `ret_g=0.9778` (`open=0.2708`); `early_mid r=4` `ret_u=0.6222` → `ret_g=1.0000` (`open=0.0104`).
     - **Qwen-2.5-1.5B** (`base_old_em=0.1979`, 19/96): `early_mid r=2` `ret_u=1.0000` → `ret_g=1.0000` (`open=0.0521`); `late_mid r=2` `ret_u=0.7368` → `ret_g=0.7368` (`open=1.0000`, egress fails on late_mid); `early_mid r=4` `ret_u=1.2632` → `ret_g=1.3684` (`open=0.1875`).
     - **Qwen-2.5-0.5B** (`base_old_em=0.0`): `base_old_em_zero_warning=true` and `old_world_retention_ungated == old_world_retention_gated == null` sentinel properly set on all 3 rows (`early_mid r=2/4` abstain `1.0000` / `0.9375`; `late_mid r=2` abstains only `0.1146`).
   - Mechanistically: `old_g_rel_open_rate` is `0.9479–1.0000` everywhere (expected, since `OLD_WORLD_POPULAR` shares the 6 stored relations), confirming stage-2 cosine egress performs virtually all `OLD_WORLD_POPULAR` abstention on `early_mid`.
   - Consistency vs Exp 17 / `exp17b_fixed_bus_1pass.json`: closely aligned within CUDA-vs-ROCm `fp16+sdpa` hardware variance.

3. **MEMIT v2 — PASS WITH MAJOR CAVEAT (see #1 below)**
   - Confirmed in all 6 runs: `cov_scale=15000.0`, `lambda_cov=1.0`, `kl_weight=0.0625`, `nonfinite_skips=0`, `max_abs_restore_diff=0.0`, KL preservation active (`kl_loss: 0.0 → 0.0726–0.6499`), `residual_norm_before_layer` decreases monotonically across all 5 layers.
   - **Qwen-2.5-0.5B (`float32`):** completely avoided Exp 17b's `NaN` (`nonfinite_skips=0`, `z_target_nll: 4.394 → 0.0453` early / `0.6612` late, finite `ppl_ung=1.6841/1.4173`), still collapsed on recall (`eval_em=0.0069/0.0000`, `R_ret=0.60`).
   - **Qwen-2.5-1.5B `early_mid`:** improved dramatically over Exp 17b (`0.000` / `ppl=718k` / `fro=269`) to **`eval_em=0.3306`** (`rel_first=0.5389`, `ent_first=0.1222`, `train_em=0.3583`), `R_ret=1.0323`, `prose_ppl_ratio_ungated=1.0517`, `delta_rel_fro_norm=0.23055`.

4. **RAG v2 (`hybrid_bm25_entity` & `dense_model`) — PASS WITH CAVEATS**
   - `auroc_in_vs_pool5` is populated in all 3 reports (`1.0000` for `hybrid_bm25_entity`; `0.9285 / 0.7674 / 0.8617` for `dense_model`). `pool5_abstain_rate_tpr90` is `1.0000` for `hybrid_bm25_entity` vs `0.0167 / 0.1667 / 0.0333` for `dense_model`.
   - `prose_false_trigger_rate_tpr90 == 0.0` and `r_eval_false_trigger_rate_tpr90 == 0.0` across all 6 (model × retriever) runs.
   - `old_world_retention_ungated` / `_gated` exact math verified across all 3 models.

---

### Findings Grouped by Severity

#### Major Caveat
1. **MEMIT v2 silently fell back to `"cov_source": "l_cal_only"` (12 texts, 545–557 tokens) on Colab** because `colab_sync.py` omits `docs/` and Colab had no pre-cached HF `wikitext`. All 6 runs used `cov_scale=15000.0` over rank ≤ 557 `L_cal` inside `d_in ∈ {4864, 8192, 8960}` (not a 512-text / WikiText `C_0`). Disclose explicitly rather than claiming 512-text WikiText `C_0`.

#### Caveats
2. `prose_ppl_ratio_gated_target_only == 1.0` and `R_ret_gated == 1.0` are vacuous on GPU in Exp 17c (`0/12` false triggers).
3. `dense_model` uses uncentered raw decoder hidden states (`tau_cal_tpr90 = 0.9994–0.9999`) + `cal_qas` template shift, collapsing abstention despite solid rank-order AUROC (`0.77–0.93`).
4. `hybrid_bm25_entity` `1.0000` `POOL5` AUROC/Abstain relies on exact-keyword closed-schema matching (zero leakage; fragile to paraphrased queries).
5. Instruct format-sharpening inflates `old_world_retention > 1.0` on Qwen-1.5B `early_mid r=4` (`1.3684`) and penalizes RAG EM (`0.10–0.62` vs `token_f1 = 0.37–0.73`).

#### Minor
6. Cross-hardware micro-drift (Colab CUDA vs Exp 17/17b ROCm): `qwen25_05b` `R_eval_acc` flipped 1/36 MCQ item (`0.8056 → 0.8333`).
7. Cosmetic `-0.0` in `memit_v2.*.z_opt_stats.kl_loss_start` on Llama-1B & Qwen-1.5B (valid RFC 8259 JSON).
8. Missing trailing newline in all 3 JSON files (valid JSON).
