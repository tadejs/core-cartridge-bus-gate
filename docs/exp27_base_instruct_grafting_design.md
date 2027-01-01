# Experiment 27 Design — Base→Instruct Cartridge Grafting & Wrapper-Replay Subtraction

**Date:** 2026-12-31  
**Script:** `scripts/run_exp27_base_instruct_grafting.py`  
**Unit Tests:** `tests/test_exp27_base_instruct_grafting.py`  
**Related Literature:**
- **Grafting** — Nutter et al. (2026), *Pre-training interventions, ex post facto: Grafting model beliefs across checkpoints* (`arXiv:2610.00767`)
- **Character Constitutions** — `wassname/character-constitutions` (`θ_Instruct + d_b Δ_doc - c_fw Δ_replay + 0.65 Δ_chat`)
- **Task Arithmetic** — Ilharco et al. (2023), `arXiv:2212.04089`

---

## 1. Motivation & Research Questions

CCBG currently compiles cartridges directly onto the `Instruct` checkpoint and relies on `kl_weight=3.5` + `ood_kl_weight=0.25` (`canonical` = `exp22_4f_revkl`, `ccbg/recipes.py`) to suppress OOD spillover and format drift. Two recent findings motivate testing **same-lineage Base→Instruct grafting** and **algebraic wrapper-replay subtraction**:
1. **`arXiv:2610.00767` (Grafting):** Training factual/belief updates on the **Base** checkpoint and adding `Δ_Base` onto the **Instruct** checkpoint (`θ_Instruct + Δ_Base`) simulates pretraining those facts *before* post-training, cutting reality drift and post-training distortion by `>50%`.
2. **`character-constitutions` + `exp23` diagnosis:** In `exp23` (`reports/exp23_handoff.md`), 100% QA-wrapper training (`FOUR_FRAMES`) induced strong wrapper overfitting in natural prose (`STREAM_2STORED` `first_tok_acc = 0.0000` despite `+28.7 bits` of factual gain). Subtracting a matched-budget wrapper-replay adapter (`Δ_fact - c Δ_replay`) trained on strictly disjoint facts tests whether QA-wrapper bias is a separable low-rank direction in weight space or parallel MLP output space.

Unlike `exp24` (cross-model / different-basis Plato's Key transfer), Base and Instruct share the **exact same pretrained coordinate basis, tokenizer, and tensor shapes**, so zero rotation or projection is applied.

---

## 2. Hypotheses & Pre-Registered Falsifiers

| ID | Hypothesis | Pass Criterion | Falsifier (Kills Hypothesis) |
|---|---|---|---|
| **H1a** | **Post-training transferability:** A `gate_up_down r=4` cartridge compiled on Base mounts zero-shot (`0` target steps) onto Instruct and preserves factual recall. | `A3_base_graft_van` `eval_em >= 0.85` (and `>= 0.50` above `C0_rand_sign_ctrl` & `C1_wrong_layer_ctrl`). | `A3_base_graft_van` `eval_em < 0.70`, OR fails to beat `C0`/`C1` by `> +0.50` EM. |
| **H1b** | **Reality-drift reduction (`2610.00767`):** Base→Instruct grafting reduces ungated reality drift relative to matched Native Instruct (same recipe: `A3 vs A1` vanilla, `A4 vs A2` revkl) at matched recall (`|Δeval_em| <= 0.05`). | Beats matched Native Instruct on `>= 2` of `{old_world_em, old_world_dkl, ood_dkl, l_pplx}` (lower dKL/PPLx or higher `old_world_em`) while `||ΔW_Base||_F / ||ΔW_Inst||_F >= 0.80` (not merely shrinking delta norm). | Loses on `>= 3/4` drift metrics, OR any apparent drift reduction disappears once matched for `||ΔW||_F`, OR `eval_em` trails Native Instruct by `> 0.05`. |
| **H2** | **Wrapper-replay subtraction (`- c Δ_replay`):** Subtracting a matched-budget, value-disjoint replay adapter `Δ_replay` trained on the exact same `FOUR_FRAMES` reduces wrapper/reality drift or improves wrapper-free prose-cloze transfer. | Some `c ∈ {0.25, 0.50, 0.75, 1.00}` reduces ungated `ood_dkl` / `old_dkl` / `l_pplx` by `>= 10%` OR increases `STREAM_2STORED_V2` / `STREAM_MIXED_V2` `bits_gain` / `1t` accuracy, while holding `eval_em` within `<= 0.05` of `c = 0`. | Every `c > 0` either degrades `eval_em` by `> 0.05` OR fails to improve any drift / prose-cloze metric (note: `weight_all` vs `weight_down_only` vs `output_branch` isolates SwiGLU nonlinearity). |

Secondary diagnostic (non-blocking):
- **G1 (Zero-shot Gate portability):** Compare 1-pass `slda_k32` (`l_rel = min(db_layers) - 1`) + `simhash_1layer_256bit` (`l_key = 1`, `pos0_excluded=True`, `ABTT-3`) fitted on **Base** vs. fitted on **Instruct**, evaluated on Instruct.
- **G2 (Base↔Instruct weight & activation geometry):** Layer-wise relative Frobenius drift `||W_Inst - W_Base||_F / ||W_Base||_F` (Attn `q/k/v/o` vs MLP `gate/up/down`) and pre-MLP `L_cal` activation cosine similarity across all layers, diagnosing *why* `early_mid` / `late_mid` transfer succeeds or drops.

---

## 3. Data & Zero-Leakage Controls

- **Target `in_db` facts:** `data/wikidata_exp17_snapshot.json` (`180` entities × `2` relations = `360` facts across 6 stored relations in `cinema`, `literature`, `organizations`).
- **Training frames:** `FOUR_FRAMES` (`DEFAULT_TRAIN_FRAMES + DEFAULT_GREL_EXTRA_FRAMES` from `scripts/run_exp22_4frame_suite.py`), strictly disjoint from `CAL_FRAMES`, `EVAL_FRAMES`, `WIKI_ALIAS`, `F_eval`, `R_eval`, `L_eval`, and `STREAM_*_V2`.
- **Replay dataset (`Δ_replay`):** Filtered from `data/wikidata_exp22_ood_silence_pool.json` (`180` entities, `360` facts) to keep **only facts strictly entity-disjoint AND normalized-value-disjoint** from `in_db`, `ood_entities`, and `old_world_popular`:
  - `261 / 360` (`72.5%`) facts remain (`normalize_answer(val)` disjoint from `in_db`, `ood`, `old_world`).
  - Asserted in code & unit tests: `0` entity overlap, `0` normalized-value overlap, and all `6` stored relations represented.
  - **Step-matching:** Both `in_db` (`360` facts) and `replay` (`261` facts) compile with identical `min_steps=720`, `epochs=24`, `batch_size=48`, `cosine_lr=True`, `lr=2.5e-3`, `kl_weight=3.5`, `kl_tail_tokens=16` so `||ΔW_replay||` is matched on optimizer steps and LR schedule.
- **Evaluation suites (on Instruct):**
  - `EVAL` (`in_db` `eval_qas`, `360 × 2 = 720` prompts; `rel_first` and `ent_first` logged separately)
  - `TRAIN` (subset sanity check, `rel_first` + `ent_first` stratified)
  - `WIKI_ALIAS` (496 items)
  - `OLD_WORLD_POPULAR` (24 entities × 2 rels × 2 eval frames = 96 prompts: EM, retention vs bare Instruct, first-token `old_dkl`)
  - `OOD_WIKI` (`ood_entities`, 30 entities × 2 rels × 2 eval frames = 120 prompts: first-token `ood_dkl`, `in_db` value leak rate)
  - `LocalMidBandEgress` (`p2a_auroc_in_vs_ood_old`, fit on disjoint `CAL` split)
  - `L_eval` prose (`l_pplx`, token-level `l_dkl` vs bare Instruct)
  - `R_eval` reasoning & `F_eval` general facts retention
  - `STREAM_2STORED_V2` (48 passages) & `STREAM_MIXED_V2` (48 passages) from `scripts/run_exp23b_streaming_fixed.py` (wrapper-free prose-cloze `f1_1t`, `f2_1t`, `joint_1t`, `bits_gain`, `ood_dkl`)
  - `CHAT_EVAL` (32 prompts formatted via Instruct `apply_chat_template`: 16 `OLD_WORLD_POPULAR` + 16 `R_eval`; `chat_dkl`, `chat_old_em`, `chat_r_acc`)

---

## 4. Training Recipe & Arms

Starts from `canonical` (`exp22_4f_revkl`, `ccbg/recipes.py`): `arch=gate_up_down`, `rank=4`, `epochs=24`, `min_steps=720` (explicit step-matched override over `450` so `261`-fact replay matches `360`-fact `in_db` at `720` steps), `lr=2.5e-3`, `kl_weight=3.5`, `kl_tail_tokens=16`, `cosine_lr=True`, `batch_size=48` (`micro_batch_size=48` on 0.5B, `16` on 1.5B), `weight_decay=0.0`, `null_act_weight=0.0`, `core_nullspace_proj=False`, `ood_silence_weight=0.0`, `ood_kl_weight=0.25` (revkl) / `0.0` (vanilla matched control).

### Cartridges Cached per Run (6 total, strictly `float32`, `nan_grad_skips == 0`)
- **Base:** `C_base_van`, `C_base_revkl`, `C_base_replay`
- **Instruct:** `C_inst_van`, `C_inst_revkl`, `C_inst_replay`

### Evaluation Matrix on Instruct
- **Baselines & Negative Controls:** `A0_bare_instruct`, `C0_rand_sign_ctrl` (layer-wise Frobenius-norm-matched random row sign flips on `down_proj`), `C1_wrong_layer_ctrl` (cyclic band shift to disjoint equal-size layer band).
- **H1 Primary Pairs:** `A1_inst_van`, `A2_inst_revkl`, `A3_base_graft_van`, `A4_base_graft_revkl`.
- **H2 Replay-Subtraction Sweeps (0 extra training):**
  - `A5_inst_van_wsub_c{0.25,0.50,0.75,1.00}` (`C_inst_van - c C_inst_replay`, `weight_all`)
  - `A6_base_van_wsub_c{0.25,0.50,0.75,1.00}` (`C_base_van - c C_base_replay`, `weight_all`)
  - `A7_base_van_downsub_c{0.25,0.50,0.75}` (`weight_down_only` — linear residual control)
  - `A8_base_van_outsub_c{0.25,0.50,0.75}` (`output_branch` — parallel `Δh_fact - c Δh_replay`, isolates SwiGLU nonlinearity)
  - `A9_base_revkl_wsub_c{0.25,0.50}` (`revkl` + replay subtraction synergy)
- **Gated CCBG Compatibility:** `A1`, `A2`, `A3`, `A4`, and best-`c` `A6` evaluated with 1-pass `slda_k32` + `simhash_1layer_256bit` (`skip_pos0=True`, `ABTT-3`) fitted on **Instruct** vs. transferred zero-shot from **Base**.
- **Conditional Fast Snap Fallback:** Only triggered if `A3_base_graft_van` `eval_em < 0.85`: run a `15`-step `down_proj`-only snap on Instruct starting from `C_base_van`.

---

## 5. Hardware, Precision, Controls & Statistics

- **Models:**
  - Pilot: `Qwen/Qwen2.5-0.5B` → `Qwen/Qwen2.5-0.5B-Instruct` (`early_mid=[4..8]`, `seed=7`; optional `--include-late-mid`).
  - Confirmation: `Qwen/Qwen2.5-0.5B` (`seeds=7,42,101`) and `Qwen/Qwen2.5-1.5B` → `Qwen/Qwen2.5-1.5B-Instruct` (`early_mid=[5..9]`, `seeds=7,42,101`, `micro_batch_size=16`).
- **Precision & GPU:** Strictly `torch.float32` on ROCm `gfx1030` (never `bfloat16`), GPU 1 only via `ccbg queue` (single model on GPU at a time).
- **Exact Tests:** Two-sided exact McNemar test on `eval_em` and `old_em` (`A3 vs A1`, `A4 vs A2`, `best_A6 vs A3`, `best_A5 vs A1`); paired entity-clustered bootstrap 95% CIs (`n_boot=2000`) on `ood_dkl`, `old_dkl`, and `p2a_auroc`.
- **Hard Invariants:** `bad_finite == 0`, `nan_grad_skips == 0`, `max_abs_restore_diff == 0.0` (both weight-space and output-branch hooks), `skip_pos0=True` on all `simhash` key extraction, strict JSON validation (`allow_nan=False`).
- **Compute Estimate (verified after CPU `--smoke`):** ~55–70 min per `0.5B` seed and ~75–110 min per `1.5B` seed on GPU 1 (`6` cartridges × `720` steps + eval sweep). Per-arm atomic checkpointing guarantees resumability.

---

## 6. Claim Boundaries
- Applies to **same-lineage** `Base → Instruct` pairs sharing identical tokenizer and architecture (`Qwen2.5` family). Does not claim cross-family or cross-size transfer (covered by `exp24`).
- `replay` facts are real Wikidata QA pairs on the same 4 wrapper frames, **not** raw FineWeb prose documents (unlike `character-constitutions`); this cleanly isolates **QA-wrapper drift** without changing token distribution.
