# CCBG Experiment 21 — Final Red-Team Audit (Neon)

**Audited Worktree:** `/home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths`  
**Scope:** `ccbg/tap_gate.py`, `ccbg/sharding.py`, `scripts/run_exp21_phase2_tap_gates.py`, `scripts/run_exp21_phase3_sharded_backplane.py`, `scripts/analyze_exp21_results.py`, all 11 raw JSON reports (5 Phase 1, 4 Phase 2, 2 Phase 3), 3 figures, `docs/15_lab_report_09_decoupled_causal_tap_depths.md`, `docs/12_FUTURE_RESEARCH_DIRECTIONS.md` §6, `reports/exp21_decoupled_tap_depths_summary.md`, and `reports/exp21_phase1_atlas_summary.md`.  
**Reference Checklist:** `.agents/skills/ccbg-transformer-knowledge/references/redteam_checklist.md` (all 12 anti-confound checks).

---

## Executive Verdict: **`CONDITIONAL_GO`**

The underlying experimental data, causal invariants, disjoint calibration audit, live KV-cache parity, statistical testing, and scientific honesty across Phase 1–3 are **sound and require zero GPU re-runs**. However, **5 concrete `MUST_FIX` defects** — 1 working-tree indentation bug in `scripts/run_exp21_phase2_tap_gates.py` that breaks non-CUDA invariance execution, 3 exact factual/diagnostic errors in the written reports/summary, and 1 visual overclaim omission on Figure 3 — must be patched before commit/sign-off.

---

## 1. Code & Causal Invariant Audit

### Verified Passing
- **`ccbg/tap_gate.py`:**
  - `get_mlp_u_hook_module` hooks `layer_mod.mlp` as a `forward_pre_hook` strictly upstream of `gate_proj` / `up_proj` / `down_proj`, guaranteeing zero cartridge perturbation for all `l <= min(L_write)`.
  - `assert_causal_ordering` enforces `max(key_layers, rel_layers, attn_scope_layer) <= min(write_layers)` in `DecoupledTapGate.__post_init__` and `attach_1pass`.
  - `build_disjoint_cal_folds` programmatically asserts zero QID overlap (`CAL_NULL` vs `IN_DB`, `OOD`, `OLD_WORLD`, and across folds) and zero prompt overlap (`L_cal`, `R_cal`, `F_cal` vs `*_eval`).
  - `entmax_15`, `ABTTNormalizer`, `LastTokenAttnExtractor`, `clustered_paired_bootstrap_ci`, and `entity_paired_wilcoxon` are mathematically clean.
- **No weakened causal assertions on CUDA runs:**
  - The `SDPBackend.MATH` retry in `scripts/run_exp21_phase2_tap_gates.py:1111-1121` retries only when `max_abs_restore_diff != 0.0` on CUDA and **unconditionally enforces both** `assert inv["max_abs_causal_u_diff"] == 0.0` and `assert inv["max_abs_restore_diff"] == 0.0` afterward.
  - Across all 15 completed Phase 2 runs (4 models), raw JSONs confirm: `max_abs_causal_u_diff == 0.0`, `max_abs_restore_diff == 0.0`, `nan_grad_skips == 0`, `effective_rank_mean` in `[2.6684, 3.7632] <= 4.0` (Checklist #11), `mean_max_cos_in <= 0.99506 < 0.9999` (Checklist #3), and `disjoint_cal_audit == {'all_clean': True, 'n_cal_null_alias_pairs': 48}`.
  - Live KV-cache parity (`late_mid_s7`, all 4 models, both `CAL-Select-k1` and `JointTapGate-k1`): `decision_match_rate == 1.0`, `prefill_calls_ok == 24/24`, `decode_calls_ok == 24/24`, `max_abs_causal_u_diff == 0.0`, `max_abs_restore_diff == 0.0`, `max_g_diff == 0.0`.
- **Vocab clamping guard (`scripts/run_exp21_phase2_tap_gates.py:170-196`):**
  - Does **not** affect `PPLx` (which uses forward NLL, not `_batched_greedy_generate_dispatch`) and does **not** silently distort EM on standard answers because `skip_special_tokens=True` strips both `eos_token_id` and `pad_id`. See `NICE_TO_HAVE #1` below regarding `tok.vocab_size` vs `len(tok)`.

### Findings
- **`[MUST_FIX #1]` Indentation bug puts causal invariance check inside `if torch.cuda.is_available():` (`scripts/run_exp21_phase2_tap_gates.py:1097-1121`)**
  - Lines `1100–1121` (`use_math_ctx`, `tap_check`, `inv = verify_causal_tap_invariance(...)`, and both `assert inv[...] == 0.0` assertions) were accidentally indented 4 spaces inside `if torch.cuda.is_available():`.
  - **Impact:** On any CPU-only or TPU/XLA host (`torch.cuda.is_available() == False`), causal invariance verification is skipped completely and line `1143` (`"invariance": inv`) immediately crashes with `UnboundLocalError`. (Saved JSONs are unaffected because all GPU runs executed the block and `Qwen2.5-0.5B` ran pre-edit; verified `0.0` in all 4 JSONs.)
  - **Fix:** Dedent lines `1100–1121` back to function body level.
- **`[NICE_TO_HAVE #1]` Vocab clamping bound uses `tok.vocab_size` instead of `len(tok)` (`scripts/run_exp21_phase2_tap_gates.py:170,192`)**
  - On Qwen2.5 (`vocab_size=151643`, `len(tok)=151665`, `eos_token_id=151645`, `pad_token_id=151643`) and Llama-3.2 (`vocab_size=128000`, `len(tok)=128256`, `eos_token_id=128009`), legitimate EOS/special tokens satisfy `t >= tok.vocab_size`, firing spurious `[warn]` logs and clamping `eos_token_id` to `pad_id` (harmless for EM under `skip_special_tokens=True`, but semantically wrong if any non-special added token were emitted). Use `len(tok)` instead of `tok.vocab_size`.

---

## 2. Raw JSON vs. Written Reports Cross-Check

### Verified Matching Numbers
- **Phase 1 (5/5 JSONs, `bad_finite == 0` on all 5):** Cross-attn mover (`L20/L11/L21/L19/L31`), best `l_key` (`L5/L4/L8/L10/L12`), best `l_rel` (`L21/L3/L19/L12/L6`), late `ent_mean` (`0.617/0.949/0.540/0.739/0.533`), late `ABTT-3+cm` (`0.932/0.985/0.906/0.962/0.917`), late `ZCA+cm` (`0.970/0.986/0.957/0.976/0.932`), best `g_rel mean` Pool5 (`L1 0.994 / L0 1.000 / L1 0.997 / L0 0.999 / L3 1.000`), and `Llama-3.2-1B` late `r_eff` (`114.8` L11, `111.2` L15; `LocAcc >= 0.97`) all match raw JSONs.
- **Phase 2 (4/4 JSONs):**
  - `bad_finite`: `0` (`Qwen2.5-0.5B`, `Llama-3.2-1B`, `Qwen2.5-3B`), `6` (`SmolLM2-1.7B`, confirmed 100% confined to `runs.deep_late_s7.ungated_summary.ppl_ratio_ungated` and 5 `deep_late_s7` `ppl_ratio_gated_90` leaves where `IN_EM == 0.0`).
  - Every `late_mid_s7` bootstrap delta, 95% CI, Wilcoxon `p`-value, `JointTapGate-k2`, `DynamicDepthRouter-Margin`, `bare_old_world_em`, `erank` range, cross-schema transfer (`Qwen2.5-0.5B` `L0/L15`: `OOD 0.833->0.987`, `OOD@90 0.617->1.000`, `Pool5 0.786->0.699`, `EM@90 0.467->0.471`, `AliasEM@90 0.111->0.089`), and Level 3A/3B stress table entry matches the raw JSONs to reported precision.
  - All 3 `key_mode` variants (`dedup_fp16`, `jl64_fp16`, `sign_1bit`) are qualitatively consistent (and `Qwen2.5-0.5B` `late_mid_s7` `dedup_fp16` even improves `JointTapGate-k1` to `0.949` `DECOUPLED_WIN`).
- **Phase 3 (2/2 JSONs, `bad_finite == 0`, `max_abs_restore_diff == 0.0`):** Every numeric cell in the summary table and Lab Report 09 §4 table matches raw JSONs (`Qwen2.5-1.5B` `K=3` `jl64`: `Top-1=0.989`, `OOD Abs=0.967`, `P5 Blk=0.933`, `Routed EM=0.833` vs `0.606`, `Bleed=0.000`, `K_train=22.5 KB` = `5.00x` smaller than `112.5 KB`, total `index_kb=43.51` vs `181.51` = `4.17x`, scan `0.1170` vs `0.6876 ms/q` = `5.88x` faster).

### Discrepancies & Diagnostic Errors Found
- **`[MUST_FIX #2]` Wrong metric name in Lab Report 09 Phase 1 prose (`docs/15_lab_report_09_decoupled_causal_tap_depths.md:70`)**
  - Text reads: *"`g_rel` with `content_mean` pooling achieves `0.993–1.000` **OOD AUROC** by `L0–L3` across all 5 models."*
  - **Fact:** In Phase 1 JSONs (`summary_peaks.best_g_mean_pool5_auroc` and Table §2), `0.994–1.000` (`0.9939, 0.9998, 0.9972, 0.9987, 0.9998`) is **`Pool5 AUROC`** (unstored-relation blocking), **not** `OOD AUROC` (entity-key OOD detection). Conflating `g_rel` (`Pool5`) with `s_key` (`OOD`) is a direct factual error.
  - **Fix:** Change `"0.993–1.000 OOD AUROC"` → `"0.994–1.000 Pool5 AUROC"`.

- **`[MUST_FIX #3]` Inaccurate Track 3B root cause, wrong `sharding.py` line anchor, and unexplained `Alias EM > 0` when `Routed EM = 0.000` (`docs/15_lab_report_09_decoupled_causal_tap_depths.md:32,138,140,142`; `docs/12_FUTURE_RESEARCH_DIRECTIONS.md:309`)**
  - **Three distinct inaccuracies in the current Track 3B diagnosis:**
    1. **Wrong line numbers:** Line 142 links `ccbg/sharding.py#L1159-L1167`, which is only the runtime comparison (`scores_g_rel - taus_g`) inside `route_decoupled_1pass`. The actual threshold calibration bug is in `fit_shard_ingress_gate` at **`ccbg/sharding.py#L514-L529`**, called by `scripts/run_exp21_phase3_sharded_backplane.py:463-466` with `cal_pos_prompts_for_tau=None` and `neg_relations=[]` — calibrating `tau_g_logit` on **in-template `TRAIN` logits** rather than disjoint `CAL` logits (violating Red-Team Checklist #12).
    2. **Not strictly an "early-layer" bug:** On `Qwen2.5-0.5B` Phase 3, `Decoupled-TapGate-Backplane` uses mid/late **`l_rel = 13:mean`** (`L=24`), NOT an early layer (while `Qwen2.5-1.5B` uses `l_rel = 4:mean`). What causes `g_rel_in = 0.000` on Track 3B across both `Pinned-Early` and `Decoupled-TapGate-Backplane` is **in-template `TRAIN` `tau_g_logit` calibration (`cal_pos_prompts_for_tau=None`) suffering cross-template overshoot on `eval_frames[0]`** (especially strong under `mean` pooling and early `layer_out`).
    3. **Unexplained `Alias EM = 0.200 / 0.217` (bolded as best!) on rows where `Routed EM = 0.000*`:** In `scripts/run_exp21_phase3_sharded_backplane.py:252`, `eval_prompts` evaluates **only `eval_frames[0]` (`rel_first`)** — violating Red-Team Checklist #1 (`rel_first`/`ent_first` stratification) — which fails `g_rel` 100% (`Routed EM = 0.000`). By contrast, `al_prompts` (`wiki_alias_items`, line 259) mixes `eval_frames[0]` and `eval_frames[1]` (`"Tell me {ent}'s {rel}."`), allowing `ent_first` alias queries to pass `g_rel` and score `0.200–0.217`. Bolding `Alias EM` on `Routed EM = 0.000*` rows without explaining this template asymmetry will confuse any careful reviewer.
  - **Fix:** Update the Track 3B root-cause note in Lab Report 09 (lines 32, 142, 154) and Roadmap §6 (line 309–310) to cite `ccbg/sharding.py#L514-L529` (`cal_pos_prompts_for_tau=None` in-template `TRAIN` calibration, affecting both `Pinned-Early` and `mean`-pooled `Decoupled` taps including `0.5B` `L13:mean`), unbold `Alias EM` on `Routed EM = 0.000*` rows, and note the Phase 3 `eval_frames[0]`-only vs. mixed-template `wiki_alias_items` asymmetry.

- **`[MUST_FIX #4]` Hardcoded wrong index footprint in Phase 2 summary heading (`reports/exp21_decoupled_tap_depths_summary.md:6` & `scripts/analyze_exp21_results.py:417`)**
  - Heading states: `## Phase 2 — Unconfounded Decoupled vs Fixed Gates (jl64_fp16, 22.5–30 KB index)`.
  - **Fact:** Zero rows in the table have a `22.5–30 KB` total footprint. Single-tap (`k=1`) `jl64_fp16` gates total **`31.3 KB`** (`Qwen2.5-0.5B`) and **`42.5 KB`** (`Llama-3.2-1B`, `SmolLM2-1.7B`, `Qwen2.5-3B`) once `ABTT-3` + `g_rel` are added to `22.5 KB` `K_train` (`Pinned-Stock` is `114.3–116.5 KB`; `DynamicDepthRouter-Margin` is `125.1–170.1 KB`).
  - **Fix:** Change heading in `scripts/analyze_exp21_results.py:417` (and regenerated summary) to ``(`jl64_fp16`, `22.5 KB` `K_train` / `31.3–42.5 KB` total `k=1` overhead)``.

---

## 3. Visual Figure Audit

1. **`reports/figures/exp21_phase3_sharded_backplane.png` — `[MUST_FIX #5]` Visual overclaim omission on Track 3B:**
   - The bottom two panels (`K=6 Overlapping-Schema`) plot towering `0.989–0.994` Top-1 Shard Accuracy bars for `Pin-Early` and `Decoupled TapGate` labeled `22KB`, with **zero visual annotation** that `Routed EM = 0.000` (`g_rel_in = 0.000`) on all four of those bar groups (and on `Pin-Early` in `0.5B` `K=3`). A reader skimming Figure 3 will misread Track 3B as an unqualified win.
   - **Fix:** In `scripts/analyze_exp21_results.py:_plot_phase3`, overlay a crisp annotation (e.g., `rEM=0.00` in red/dark-gray or hatching) whenever `routed_em == 0.0` (and optionally format `22.5KB` / `112.5KB` with `:.1f` instead of banker-rounded `22KB` / `112KB`).
2. **`reports/figures/exp21_phase1_dynamics_atlas.png` — `[NICE_TO_HAVE #2]`:**
   - Curves and data are accurate and clear, but Panel A's title (`"A. Entity-Key OOD AUROC..."`) slightly clips on the left margin and nearly collides with Panel B's title. Shorten title slightly or reduce title font size by `1pt`.
3. **`reports/figures/exp21_phase2_decoupled_vs_fixed.png` — `[NICE_TO_HAVE #3]`:**
   - Clean, faithful to raw JSONs across all 4 panels. Minor polish: label the blank `(Qwen2.5-3B, deep_late)` cell in Panel A as `"N/A\n(ROCm)"`, and move Panel C's legend slightly or lower `ylim` bottom to avoid covering the base of the bars.

---

## 4. Scientific Honesty, Unpinning vs. Decoupling, and Minor Precision Items (`NICE_TO_HAVE`)

Overall scientific honesty is **strong**: all major negative/nuanced findings (`Llama-3.2-1B` `late_mid_s7` `AliasEM=0.0`, `SmolLM2-1.7B` `CAL-Select-k1` miss vs `JointTapGate` win and `deep_late_s7` `IN_EM=0.0 / PPLx=nan`, Track 3B `Routed EM=0.000`, `Qwen2.5-0.5B` Track 3A `rEM` trade-off, cross-schema `Pool5` drop `0.786->0.699`, Level 3A/3B horizon limit & `Qwen2.5-3B` `0.419` below-chance regression, and both ROCm `gfx1030` `fp16` exclusions) are explicitly stated.

Small precision tightenings (`NICE_TO_HAVE`):
- **`[NICE_TO_HAVE #4]` Hardware/dtype precision (`docs/15_lab_report_09_decoupled_causal_tap_depths.md:50`):** Clarify that `Qwen2.5-0.5B` Phase 2 ran on `cpu` (`float32`), while `Llama-3.2-1B`, `SmolLM2-1.7B`, and `Qwen2.5-3B` Phase 2 (plus Phase 3) ran on ROCm `gfx1030` `float16`, and Phase 1 used mixed backends (`xla:0` `bf16`, `cpu` `fp32`, `cuda:0` `fp16`).
- **`[NICE_TO_HAVE #5]` `Qwen2.5-0.5B` multi-seed gate determinism (`docs/15_lab_report_09_decoupled_causal_tap_depths.md:91`):** Note that `CAL` folds (`seed=7`), `jl_mat` (`seed=7`), and full-batch `JointTapGate`/`DynamicDepthRouter` optimization are deterministic and causally independent of cartridge weights — so identical AUROCs across `{7, 42, 101}` confirm causal invariance + cartridge-seed independence rather than stochastic gate-training variance.
- **`[NICE_TO_HAVE #6]` Sharpen unpinning vs. decoupling on `SmolLM2-1.7B` (`docs/15_lab_report_09_decoupled_causal_tap_depths.md:102-104`):** Explicitly note that on `SmolLM2-1.7B` `late_mid_s7`, `JointTapGate-k1` selects **coupled** `L0 / L0:mean` (`+0.0168` non-significant over `Coupled-Best-1Pass`, hence `MIXED_TRADEOFF`), whereas **`JointTapGate-k2`** truly decouples (`L0/L6` key + `L0:mean/L15:last` rel) to reach `0.983 P5 / 0.995 OOD`.
- **`[NICE_TO_HAVE #7]` Minor numeric inconsistencies / rounding in Lab Report 09:**
  - Line 30 vs Line 152: `Routed EM = 0.828–0.833 (+0.222 over ...)` vs `+0.227 Routed EM`; harmonize to `(+0.222 to +0.227 over Pinned-Late-Upgraded 0.606)`.
  - Line 104: `Qwen2.5-3B` `early_mid` `CAL-Select-k1` vs `Coupled-Best-1Pass` says `0.972 vs. 0.927, +0.045` (difference of rounded 3-decimal values); exact JSON `mean_diff` is `+0.0443` (`0.9717 - 0.9275 = +0.0442`).
  - Line 22 & Table §2: `r_eff` trend `128–152 -> 55–97` mixes final-layer `54.8` (`0.5B`) with `late_ref` `97.1` (`SmolLM2` L17; final L23 is `74.5`), and Table §2 reports sampled-layer peaks (`138.6` / `144.7`) rather than true max (`144.9` L6 / `147.1` L11) and `67.9 @ L29` instead of `57.8 @ L35`. Using consistent `early peak -> final layer` (`135.8–151.6 -> 54.8–74.5`) is cleaner.
  - Line 3 / Roadmap §6 header (`l_key < l_rel <= min(L_write)`): Note briefly that under `content_mean` pooling, optimal CAL-selected decoupled pairs occasionally invert (`l_rel < l_key`, e.g., `Llama-3.2-1B` `early_mid` `L3 / L1:mean`, `Qwen2.5-1.5B` Phase 3 `L5 / L4:mean`) while still strictly preserving `max(l_key, l_rel) <= min(L_write)`.

---

## Summary Action Table

| ID | Priority | Location | Required Change |
|---|---|---|---|
| **#1** | **`MUST_FIX`** | `scripts/run_exp21_phase2_tap_gates.py:1100-1121` | Dedent causal invariance check + assertions out of `if torch.cuda.is_available():` |
| **#2** | **`MUST_FIX`** | `docs/15_lab_report_09_decoupled_causal_tap_depths.md:70` | Fix `"0.993–1.000 OOD AUROC"` → `"0.994–1.000 Pool5 AUROC"` |
| **#3** | **`MUST_FIX`** | `docs/15_lab_report_09_decoupled_causal_tap_depths.md:32,138,140,142`; `docs/12_FUTURE_RESEARCH_DIRECTIONS.md:309` | Fix `sharding.py` line link (`#L514-L529`), remove inaccurate `"early-layer"`-only framing (`0.5B` uses `L13:mean`), unbold Track 3B `Alias EM` on `Routed EM=0.000*` rows, and note `eval_frames[0]`-only vs. mixed-template alias split |
| **#4** | **`MUST_FIX`** | `scripts/analyze_exp21_results.py:417`; `reports/exp21_decoupled_tap_depths_summary.md:6` | Fix hardcoded `"22.5–30 KB index"` heading → `"22.5 KB K_train / 31.3–42.5 KB total k=1 overhead"` |
| **#5** | **`MUST_FIX`** | `scripts/analyze_exp21_results.py:367-404`; `reports/figures/exp21_phase3_sharded_backplane.png` | Annotate `rEM=0.00` on Track 3B (`K=6`) and `0.5B` `K=3` `Pin-Early` bars so Figure 3 does not visually overclaim |
| **#6–#11** | `NICE_TO_HAVE` | `run_exp21_phase2_tap_gates.py:170`, `docs/15_lab_report_09...`, Figs 1–2 | `len(tok)` clamp bound, `0.5B` CPU/`fp32` note, deterministic gate-seed caveat, `SmolLM2` `Joint-k1` coupled vs `Joint-k2` decoupled note, minor rounding/`r_eff` harmonization, Fig 1/2 polish |

**Final Verdict: `CONDITIONAL_GO`** — Clear for `GO` immediately upon applying `MUST_FIX #1–#5` (no experimental re-runs needed).

---

### Final Verification Verdict: **`GO`**

Spot-checked all patched files (`git diff`) and visually verified the regenerated Figure 3:
1. **`MUST_FIX #1` — Verified:** `scripts/run_exp21_phase2_tap_gates.py:1100–1121` cleanly dedented out of `if torch.cuda.is_available():`; both `max_abs_causal_u_diff == 0.0` and `max_abs_restore_diff == 0.0` assertions now execute unconditionally on CUDA, CPU, and XLA. `vocab_sz = int(len(tok))` also verified.
2. **`MUST_FIX #2` — Verified:** `docs/15_lab_report_09_decoupled_causal_tap_depths.md:70` accurately reads `` `0.994–1.000` **`Pool5` AUROC** ``.
3. **`MUST_FIX #3` — Verified:** Both Lab Report 09 (lines 32, 138, 140, 142–143, 155) and `docs/12_FUTURE_RESEARCH_DIRECTIONS.md` §6 (lines 309–310) cite `ccbg/sharding.py#L514-L529` (`cal_pos_prompts_for_tau=None`, in-template `TRAIN` calibration overshoot across both `Pinned-Early` and `mean`-pooled `Decoupled` taps including `0.5B L13:mean`), unbold Track 3B `Alias EM`, and explain the `eval_frames[0]`-only vs. mixed-template `wiki_alias_items` asymmetry.
4. **`MUST_FIX #4` — Verified:** `reports/exp21_decoupled_tap_depths_summary.md:6` updated to ``(`jl64_fp16`, `22.5 KB` `K_train` / `31.3–42.5 KB` total `k=1` overhead)``.
5. **`MUST_FIX #5` — Visually Verified:** `reports/figures/exp21_phase3_sharded_backplane.png` clearly renders bold crimson `rEM=0.00` annotations above all 5 zero-EM bar groups (`0.5B` `K=3` `Pin-Early`, plus `Pin-Early` and `Decoupled TapGate` on both `K=6` panels) alongside clean `112.5KB` / `22.5KB` labels, with zero clipping or overlap.
6. **`NICE_TO_HAVE #4–#7` — Verified:** Hardware/dtype note, `0.5B` deterministic gate-seed caveat, `SmolLM2` `Joint-k1` coupled vs. `Joint-k2` decoupled distinction, `l_rel < l_key` inversion note, `+0.222 to +0.227` / `+0.0443` / `r_eff` harmonization all cleanly landed.

**Final Verdict: `GO`** — Cleared for commit and sign-off.
